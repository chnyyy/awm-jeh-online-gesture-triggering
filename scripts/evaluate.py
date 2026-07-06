import os
import sys
import yaml
import torch
import numpy as np
import argparse
from tqdm import tqdm
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from data.dataset import build_continuous_dataset, build_dataloader, collate_continuous_stream
from utils.metrics import MetricCalculator, compute_calibration_metrics


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def to_jsonable(value):
    """Convert numpy/torch scalars and tensors into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    return value


def collate_stream_batch(batch):
    """Keep event annotations intact for continuous-stream evaluation."""
    return {
        'video': torch.stack([item['video'] for item in batch], dim=0),
        'labels': torch.stack([item['labels'] for item in batch], dim=0),
        'activation': torch.stack([item['activation'] for item in batch], dim=0),
        'progress': torch.stack([item['progress'] for item in batch], dim=0),
        'trigger': torch.stack([item['trigger'] for item in batch], dim=0),
        'events': [item['events'] for item in batch]
    }


def evaluate_offline(model, dataloader, device):
    """
    Evaluate on offline complete-clip protocol.
    Standard classification accuracy on complete videos.
    """
    model.eval()
    metric_calc = MetricCalculator()

    all_logits = []
    all_labels = []
    all_confidences = []
    all_correctness = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating Offline Protocol")

        for batch in pbar:
            videos = batch['video'].to(device)
            labels = batch['label'].to(device)

            outputs = model(videos)

            # Use last frame prediction
            class_logits = outputs['accumulated_logits'][:, -1, :]
            probs = torch.softmax(class_logits, dim=-1)

            preds = torch.argmax(class_logits, dim=-1)
            confidences = torch.max(probs, dim=-1)[0]

            metric_calc.update(preds, labels)

            all_logits.append(class_logits.cpu())
            all_labels.append(labels.cpu())
            all_confidences.extend(confidences.cpu().numpy().tolist())

            correct = (preds == labels).cpu().numpy()
            all_correctness.extend(correct.tolist())

            pbar.set_postfix({'acc': f"{metric_calc.compute_accuracy():.4f}"})

    # Compute metrics
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    top1_acc = metric_calc.compute_accuracy()
    top5_acc = metric_calc.compute_topk_accuracy(all_logits, all_labels, k=5)

    # Calibration
    ece, bin_stats = compute_calibration_metrics(all_confidences, all_correctness)

    results = {
        'protocol': 'offline',
        'top1_accuracy': top1_acc,
        'top5_accuracy': top5_acc,
        'ece': ece,
        'calibration_bins': bin_stats
    }

    return results


def evaluate_partial_observation(model, config, device):
    """
    Evaluate on partial observation protocol.
    Test model performance at different observation ratios.
    """
    model.eval()

    ratios = config['evaluation']['partial_ratios']
    results = {'protocol': 'partial_observation', 'ratios': {}}

    for ratio in ratios:
        print(f"\nEvaluating at {int(ratio*100)}% observation...")

        # Build dataloader with observation ratio
        dataloader = build_dataloader(config, split='test', observation_ratio=ratio)
        metric_calc = MetricCalculator()

        with torch.no_grad():
            pbar = tqdm(dataloader, desc=f"Ratio {ratio:.1f}")

            for batch in pbar:
                videos = batch['video'].to(device)
                labels = batch['label'].to(device)

                outputs = model(videos)

                # Use last frame prediction
                class_logits = outputs['accumulated_logits'][:, -1, :]
                preds = torch.argmax(class_logits, dim=-1)

                metric_calc.update(preds, labels)
                pbar.set_postfix({'acc': f"{metric_calc.compute_accuracy():.4f}"})

        accuracy = metric_calc.compute_accuracy()
        results['ratios'][f'{int(ratio*100)}%'] = accuracy
        print(f"Accuracy at {int(ratio*100)}%: {accuracy:.4f}")

    return results


def evaluate_continuous_stream(model, dataloader, device, config, collect_details=False):
    """
    Evaluate on continuous stream protocol.
    Test online triggering with event-level metrics.
    """
    model.eval()

    thresholds = {
        'activation': config['evaluation']['tau_activation'],
        'trigger': config['evaluation']['tau_trigger'],
        'confidence': config['evaluation']['tau_confidence']
    }
    use_activation_gate = config['evaluation'].get('use_activation_gate', True)
    use_trigger_gate = config['evaluation'].get('use_trigger_gate', True)
    use_confidence_gate = config['evaluation'].get('use_confidence_gate', True)

    cooldown_frames = config['evaluation']['cooldown_frames']
    min_trigger_frames = config['evaluation'].get('min_trigger_frames', 1)
    class_smoothing_frames = config['evaluation'].get('class_smoothing_frames', 1)

    all_pred_events = []
    all_gt_events = []
    stream_details = []

    metric_calc = MetricCalculator()

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating Continuous Stream")

        for batch_idx, batch in enumerate(pbar):
            videos = batch['video'].to(device)  # (B, T, C, H, W)
            labels = batch['labels'].to(device)  # (B, T)
            gt_events = batch['events']  # List of event dicts

            B, T = videos.shape[:2]

            outputs = model(videos)

            activation = outputs['activation']  # (B, T, 1)
            trigger_source = config['evaluation'].get('trigger_source', 'trigger')
            if trigger_source not in outputs:
                raise KeyError(f"Unsupported trigger_source '{trigger_source}' for this model output")
            trigger_pred = outputs[trigger_source]  # (B, T, 1)
            class_source = config['evaluation'].get('class_source', 'accumulated')
            if class_source == 'hazard':
                class_logits = outputs['class_hazard_logits'][..., 1:]
            else:
                class_logits = (
                    outputs['class_logits']
                    if class_source == 'raw'
                    else outputs['accumulated_logits']
                )

            # Process each sample in batch
            for b in range(B):
                stream_id = batch_idx * B + b
                pred_events = []
                cooldown = 0
                trigger_streak = 0
                frame_detail = {
                    'activation_score': [],
                    'trigger_score': [],
                    'confidence': [],
                    'pred_class': [],
                    'gt_label': labels[b].detach().cpu().numpy().astype(int).tolist(),
                } if collect_details else None

                for t in range(T):
                    curr_activation = activation[b, t, 0].item()
                    curr_trigger = trigger_pred[b, t, 0].item()
                    class_start = max(0, t - class_smoothing_frames + 1)
                    curr_logits = class_logits[b, class_start:t + 1, :].mean(dim=0)
                    curr_probs = torch.softmax(curr_logits, dim=0)
                    curr_class = torch.argmax(curr_probs).item()
                    curr_confidence = curr_probs[curr_class].item()

                    if collect_details:
                        frame_detail['activation_score'].append(curr_activation)
                        frame_detail['trigger_score'].append(curr_trigger)
                        frame_detail['confidence'].append(curr_confidence)
                        frame_detail['pred_class'].append(curr_class)

                    if cooldown > 0:
                        cooldown -= 1
                        trigger_streak = 0
                        continue

                    # Trigger decision
                    activation_ok = (not use_activation_gate) or curr_activation > thresholds['activation']
                    trigger_ok = (not use_trigger_gate) or curr_trigger > thresholds['trigger']
                    confidence_ok = (not use_confidence_gate) or curr_confidence > thresholds['confidence']

                    gates_ok = activation_ok and trigger_ok and confidence_ok
                    trigger_streak = trigger_streak + 1 if gates_ok else 0

                    if trigger_streak >= min_trigger_frames:

                        # Recover the causal activation onset already observed before triggering.
                        start_t = t
                        while (
                            start_t > 0
                            and activation[b, start_t - 1, 0].item() >= thresholds['activation']
                        ):
                            start_t -= 1
                        end_t = min(t + 30, T)  # Assume max gesture duration

                        for t_end in range(t, T):
                            if activation[b, t_end, 0].item() < thresholds['activation']:
                                end_t = t_end
                                break

                        event = {
                            'start': start_t,
                            'end': end_t,
                            'class': curr_class,
                            'confidence': curr_confidence,
                            'trigger_frame': t,
                            'stream_id': stream_id
                        }
                        pred_events.append(event)

                        cooldown = cooldown_frames
                        trigger_streak = 0

                all_pred_events.extend(pred_events)
                sample_gt_events = gt_events[b] if isinstance(gt_events[b], list) else [gt_events[b]]
                all_gt_events.extend([
                    {**event, 'stream_id': stream_id}
                    for event in sample_gt_events
                ])
                if collect_details:
                    stream_details.append({
                        'stream_id': stream_id,
                        'length': int(T),
                        'gt_events': [
                            {**event, 'stream_id': stream_id}
                            for event in sample_gt_events
                        ],
                        'pred_events': pred_events,
                        'frames': frame_detail
                    })

    # Compute event-level metrics
    event_metrics = metric_calc.compute_event_metrics(
        all_pred_events, all_gt_events,
        iou_threshold=config['evaluation']['iou_threshold']
    )

    # Compute trigger delay
    delay_metrics = metric_calc.compute_trigger_delay(all_pred_events, all_gt_events)
    trigger_event_metrics = metric_calc.compute_trigger_event_metrics(all_pred_events, all_gt_events)
    trigger_localization_metrics = metric_calc.compute_trigger_localization_metrics(
        all_pred_events, all_gt_events
    )

    results = {
        'protocol': 'continuous_stream',
        **event_metrics,
        **delay_metrics,
        **trigger_event_metrics,
        **trigger_localization_metrics,
        'num_predictions': len(all_pred_events),
        'num_ground_truths': len(all_gt_events)
    }
    if collect_details:
        results['_details'] = {
            'thresholds': thresholds,
            'trigger_source': config['evaluation'].get('trigger_source', 'trigger'),
            'use_activation_gate': use_activation_gate,
            'use_trigger_gate': use_trigger_gate,
            'use_confidence_gate': use_confidence_gate,
            'cooldown_frames': cooldown_frames,
            'min_trigger_frames': min_trigger_frames,
            'class_smoothing_frames': class_smoothing_frames,
            'pred_events': all_pred_events,
            'gt_events': all_gt_events,
            'streams': stream_details
        }

    return results


def main(args):
    # Load config
    config_path = args.config
    if not os.path.exists(config_path):
        # Try to load from checkpoint directory
        checkpoint_dir = os.path.dirname(args.checkpoint)
        config_path = os.path.join(checkpoint_dir, 'config.yaml')

    config = load_config(config_path)
    threshold_overrides = {
        'tau_activation': args.tau_activation,
        'tau_trigger': args.tau_trigger,
        'tau_confidence': args.tau_confidence
    }
    for key, value in threshold_overrides.items():
        if value is not None:
            config['evaluation'][key] = value
    if args.min_trigger_frames is not None:
        config['evaluation']['min_trigger_frames'] = args.min_trigger_frames
    if args.class_source is not None:
        config['evaluation']['class_source'] = args.class_source
    if args.trigger_source is not None:
        config['evaluation']['trigger_source'] = args.trigger_source
    if args.class_smoothing_frames is not None:
        config['evaluation']['class_smoothing_frames'] = args.class_smoothing_frames

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Build model
    print("Building model...")
    model = build_model(config).to(device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    # Evaluation results
    all_results = {}

    # 1. Offline Protocol
    if 'offline' in args.protocols:
        print("\n" + "="*50)
        print("Evaluating Offline Protocol")
        print("="*50)

        test_loader = build_dataloader(config, split='test', observation_ratio=1.0)
        offline_results = evaluate_offline(model, test_loader, device)
        all_results['offline'] = offline_results

        print(f"\nOffline Results:")
        print(f"  Top-1 Accuracy: {offline_results['top1_accuracy']:.4f}")
        print(f"  Top-5 Accuracy: {offline_results['top5_accuracy']:.4f}")
        print(f"  ECE: {offline_results['ece']:.4f}")

    # 2. Partial Observation Protocol
    if 'partial' in args.protocols:
        print("\n" + "="*50)
        print("Evaluating Partial Observation Protocol")
        print("="*50)

        partial_results = evaluate_partial_observation(model, config, device)
        all_results['partial_observation'] = partial_results

        print(f"\nPartial Observation Results:")
        for ratio, acc in partial_results['ratios'].items():
            print(f"  Acc@{ratio}: {acc:.4f}")

    # 3. Continuous Stream Protocol
    if 'continuous' in args.protocols:
        print("\n" + "="*50)
        print("Evaluating Continuous Stream Protocol")
        print("="*50)

        # Build continuous stream dataloader from configured dataset.
        stream_dataset = build_continuous_dataset(config, split='test')

        stream_loader = torch.utils.data.DataLoader(
            stream_dataset,
            batch_size=1,  # Process one stream at a time
            shuffle=False,
            num_workers=0,
            collate_fn=collate_continuous_stream
        )

        continuous_results = evaluate_continuous_stream(
            model,
            stream_loader,
            device,
            config,
            collect_details=args.save_details
        )
        continuous_details = continuous_results.pop('_details', None)
        all_results['continuous_stream'] = continuous_results

        print(f"\nContinuous Stream Results:")
        print(f"  Segment Event F1: {continuous_results['event_f1']:.4f}")
        print(f"  Segment Event Precision: {continuous_results['event_precision']:.4f}")
        print(f"  Segment Event Recall: {continuous_results['event_recall']:.4f}")
        print(f"  Segment IoU Failure Rate: {continuous_results['false_trigger_rate']:.4f}")
        print(f"  Segment Miss Rate: {continuous_results['miss_rate']:.4f}")
        print(f"  Avg Trigger Delay: {continuous_results['avg_trigger_delay']:.2f} frames")
        print(f"  Normalized Time to Detect: {continuous_results['normalized_time_to_detect']:.4f}")
        print(f"  Trigger Event F1: {continuous_results['trigger_event_f1']:.4f}")
        print(f"  Trigger Precision: {continuous_results['trigger_event_precision']:.4f}")
        print(f"  Trigger Recall: {continuous_results['trigger_event_recall']:.4f}")
        print(f"  Trigger False Rate: {continuous_results['trigger_false_trigger_rate']:.4f}")
        print(f"  Trigger Miss Rate: {continuous_results['trigger_miss_rate']:.4f}")
        print(f"  Class-agnostic Trigger F1: {continuous_results['trigger_localization_f1']:.4f}")

    # Save results
    output_dir = args.output_dir or os.path.join(config['paths']['results'], 'evaluation')
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, f"evaluation_results.json")
    tmp_file = output_file + '.tmp'
    with open(tmp_file, 'w') as f:
        json.dump(to_jsonable(all_results), f, indent=2)
    os.replace(tmp_file, output_file)

    if args.save_details and 'continuous' in args.protocols and continuous_details is not None:
        details_file = os.path.join(output_dir, "continuous_details.json")
        tmp_details_file = details_file + '.tmp'
        with open(tmp_details_file, 'w') as f:
            json.dump(to_jsonable(continuous_details), f, indent=2)
        os.replace(tmp_details_file, details_file)
        print(f"Details saved to {details_file}")

    print(f"\nResults saved to {output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate AWM-JEH')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                       help='Path to config file')
    parser.add_argument('--protocols', nargs='+', default=['offline', 'partial', 'continuous'],
                       choices=['offline', 'partial', 'continuous'],
                       help='Evaluation protocols to run')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for results')
    parser.add_argument('--tau_activation', type=float, default=None,
                       help='Override activation threshold')
    parser.add_argument('--tau_trigger', type=float, default=None,
                       help='Override trigger threshold')
    parser.add_argument('--tau_confidence', type=float, default=None,
                       help='Override class-confidence threshold')
    parser.add_argument('--min_trigger_frames', type=int, default=None,
                       help='Consecutive valid frames required before triggering')
    parser.add_argument('--class_source', choices=['raw', 'accumulated', 'hazard'], default=None,
                       help='Classification logits used at trigger time')
    parser.add_argument('--trigger_source',
                       choices=['trigger', 'binary_trigger', 'progress', 'activation'],
                       default=None,
                       help='Model output used as the trigger gate score')
    parser.add_argument('--class_smoothing_frames', type=int, default=None,
                       help='Causal window used to average classification logits')
    parser.add_argument('--save_details', action='store_true',
                       help='Save continuous-stream predictions and per-frame scores for qualitative/error analysis')

    args = parser.parse_args()
    main(args)
