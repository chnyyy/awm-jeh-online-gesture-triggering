"""
Tune online trigger thresholds on a validation/test continuous stream.

The script runs the model once, caches per-frame scores, and then sweeps
activation/trigger/confidence thresholds. It reports event-level trigger
metrics and a simple score that balances F1 with normalized detection time.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import build_continuous_dataset
from models import build_model
from scripts.evaluate import to_jsonable
from data.dataset import collate_continuous_stream
from utils.metrics import MetricCalculator


def parse_grid(text):
    return [float(item) for item in text.split(',') if item.strip()]


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def build_stream_loader(config, split, max_streams=None):
    stream_dataset = build_continuous_dataset(config, split=split)

    if max_streams is not None:
        stream_dataset.streams = stream_dataset.streams[:max_streams]

    return torch.utils.data.DataLoader(
        stream_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_continuous_stream
    )


def collect_stream_scores(model, dataloader, device, config):
    model.eval()
    streams = []
    trigger_source = config['evaluation'].get('trigger_source', 'trigger')

    with torch.no_grad():
        for stream_id, batch in enumerate(tqdm(dataloader, desc='Collecting stream scores')):
            videos = batch['video'].to(device)
            outputs = model(videos)

            activation = outputs['activation'][0, :, 0].detach().cpu().numpy()
            if trigger_source not in outputs:
                raise KeyError(f"Unsupported trigger_source '{trigger_source}' for this model output")
            trigger = outputs[trigger_source][0, :, 0].detach().cpu().numpy()
            class_source = config['evaluation'].get('class_source', 'accumulated')
            if class_source == 'hazard':
                logits = outputs['class_hazard_logits'][0, :, 1:].detach().cpu()
            else:
                logits = outputs[
                    'class_logits' if class_source == 'raw' else 'accumulated_logits'
                ][0].detach().cpu()
            streams.append({
                'activation': activation,
                'trigger': trigger,
                'trigger_source': trigger_source,
                'logits': logits.numpy(),
                'events': [
                    {**event, 'stream_id': stream_id}
                    for event in batch['events'][0]
                ],
                'stream_id': stream_id,
                'length': int(videos.shape[1])
            })

    return streams


def detect_events(stream, thresholds, config):
    use_activation_gate = config['evaluation'].get('use_activation_gate', True)
    use_trigger_gate = config['evaluation'].get('use_trigger_gate', True)
    use_confidence_gate = config['evaluation'].get('use_confidence_gate', True)
    cooldown_frames = config['evaluation']['cooldown_frames']
    min_trigger_frames = int(thresholds.get(
        'min_trigger_frames', config['evaluation'].get('min_trigger_frames', 1)
    ))
    class_smoothing_frames = int(thresholds.get(
        'class_smoothing_frames', config['evaluation'].get('class_smoothing_frames', 1)
    ))

    pred_events = []
    cooldown = 0
    trigger_streak = 0
    length = stream['length']

    for t in range(length):
        if cooldown > 0:
            cooldown -= 1
            trigger_streak = 0
            continue

        activation_ok = (not use_activation_gate) or stream['activation'][t] > thresholds['activation']
        trigger_ok = (not use_trigger_gate) or stream['trigger'][t] > thresholds['trigger']
        class_start = max(0, t - class_smoothing_frames + 1)
        mean_logits = stream['logits'][class_start:t + 1].mean(axis=0)
        shifted = mean_logits - mean_logits.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        curr_class = int(np.argmax(probs))
        curr_confidence = float(probs[curr_class])
        confidence_ok = (not use_confidence_gate) or curr_confidence > thresholds['confidence']

        gates_ok = activation_ok and trigger_ok and confidence_ok
        trigger_streak = trigger_streak + 1 if gates_ok else 0

        if trigger_streak >= min_trigger_frames:
            start_t = t
            while (
                start_t > 0
                and stream['activation'][start_t - 1] >= thresholds['activation']
            ):
                start_t -= 1
            end_t = min(t + 30, length)
            for candidate_end in range(t, length):
                if stream['activation'][candidate_end] < thresholds['activation']:
                    end_t = candidate_end
                    break
            pred_events.append({
                'start': int(start_t),
                'end': int(end_t),
                'class': curr_class,
                'confidence': curr_confidence,
                'activation': float(stream['activation'][t]),
                'trigger': float(stream['trigger'][t]),
                'trigger_frame': int(t),
                'stream_id': stream['stream_id']
            })
            cooldown = cooldown_frames
            trigger_streak = 0

    return pred_events


def evaluate_thresholds(streams, thresholds, config):
    metric_calc = MetricCalculator()
    all_pred_events = []
    all_gt_events = []

    for stream in streams:
        all_pred_events.extend(detect_events(stream, thresholds, config))
        all_gt_events.extend(stream['events'])

    iou_metrics = metric_calc.compute_event_metrics(
        all_pred_events,
        all_gt_events,
        iou_threshold=config['evaluation']['iou_threshold']
    )
    trigger_metrics = metric_calc.compute_trigger_event_metrics(all_pred_events, all_gt_events)

    score = (
        trigger_metrics['trigger_event_f1']
        - config['evaluation'].get('delay_score_weight', 0.1)
        * trigger_metrics['trigger_normalized_time_to_detect']
    )

    return {
        'thresholds': thresholds,
        **iou_metrics,
        **trigger_metrics,
        'score': score,
        'num_predictions': len(all_pred_events),
        'num_ground_truths': len(all_gt_events)
    }


def main(args):
    config = load_config(args.config)
    if args.class_source is not None:
        config['evaluation']['class_source'] = args.class_source
    if args.trigger_source is not None:
        config['evaluation']['trigger_source'] = args.trigger_source
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    dataloader = build_stream_loader(config, args.split, args.max_streams)
    streams = collect_stream_scores(model, dataloader, device, config)

    activation_grid = parse_grid(args.activation_grid)
    trigger_grid = parse_grid(args.trigger_grid)
    confidence_grid = parse_grid(args.confidence_grid)
    persistence_grid = [int(value) for value in parse_grid(args.persistence_grid)]
    class_window_grid = [int(value) for value in parse_grid(args.class_window_grid)]

    results = []
    for tau_a, tau_t, tau_c, persistence, class_window in tqdm(
        list(itertools.product(
            activation_grid, trigger_grid, confidence_grid,
            persistence_grid, class_window_grid
        )),
        desc='Sweeping thresholds'
    ):
        thresholds = {
            'activation': tau_a,
            'trigger': tau_t,
            'confidence': tau_c,
            'min_trigger_frames': persistence,
            'class_smoothing_frames': class_window
        }
        results.append(evaluate_thresholds(streams, thresholds, config))

    results = sorted(results, key=lambda item: item['score'], reverse=True)
    payload = {
        'checkpoint': args.checkpoint,
        'config': args.config,
        'split': args.split,
        'num_streams': len(streams),
        'best': results[0] if results else None,
        'results': results
    }

    os.makedirs(args.output_dir, exist_ok=True)
    output_file = os.path.join(args.output_dir, 'trigger_threshold_sweep.json')
    tmp_file = output_file + '.tmp'
    with open(tmp_file, 'w') as f:
        json.dump(to_jsonable(payload), f, indent=2)
    os.replace(tmp_file, output_file)

    if payload['best']:
        best = payload['best']
        print("Best thresholds:", best['thresholds'])
        print(
            "Trigger Event F1: "
            f"{best['trigger_event_f1']:.4f}, "
            f"NTtD: {best['trigger_normalized_time_to_detect']:.4f}, "
            f"Miss: {best['trigger_miss_rate']:.4f}, "
            f"FTR: {best['trigger_false_trigger_rate']:.4f}"
        )
    print(f"Saved sweep results to {output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tune online trigger thresholds')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, default='configs/default_config.yaml')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--activation_grid', type=str, default='0.3,0.4,0.5,0.6,0.7')
    parser.add_argument('--trigger_grid', type=str, default='0.3,0.4,0.5,0.6,0.7')
    parser.add_argument('--confidence_grid', type=str, default='0.3,0.5,0.7,0.9')
    parser.add_argument('--persistence_grid', type=str, default='1')
    parser.add_argument('--class_source', choices=['raw', 'accumulated', 'hazard'], default=None)
    parser.add_argument(
        '--trigger_source',
        choices=['trigger', 'binary_trigger', 'progress', 'activation'],
        default=None
    )
    parser.add_argument('--class_window_grid', type=str, default='1')
    parser.add_argument('--max_streams', type=int, default=None)
    parser.add_argument('--output_dir', type=str, default='results/threshold_sweep')
    main(parser.parse_args())
