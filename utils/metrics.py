import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


class MetricCalculator:
    """
    Calculate all evaluation metrics for online gesture recognition.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.predictions = []
        self.ground_truths = []
        self.event_predictions = []
        self.event_ground_truths = []

    def update(self, preds, targets):
        """Update with batch predictions."""
        self.predictions.extend(preds.cpu().numpy().tolist())
        self.ground_truths.extend(targets.cpu().numpy().tolist())

    def compute_accuracy(self, preds=None, targets=None):
        """Compute classification accuracy."""
        if preds is None:
            preds = np.array(self.predictions)
            targets = np.array(self.ground_truths)

        return accuracy_score(targets, preds)

    def compute_topk_accuracy(self, logits, targets, k=5):
        """Compute top-k accuracy."""
        if isinstance(logits, torch.Tensor):
            logits = logits.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()

        topk_preds = np.argsort(logits, axis=-1)[:, -k:]
        correct = np.any(topk_preds == targets[:, None], axis=1)
        return correct.mean()

    def compute_partial_observation_accuracy(self, model, dataloader, ratios=[0.2, 0.4, 0.6, 0.8, 1.0]):
        """
        Compute accuracy at different observation ratios.

        Args:
            model: online gesture model
            dataloader: DataLoader
            ratios: List of observation ratios

        Returns:
            acc_dict: {ratio: accuracy}
        """
        model.eval()
        acc_dict = {r: [] for r in ratios}

        with torch.no_grad():
            for batch in dataloader:
                videos = batch['video'].cuda()
                labels = batch['label'].cuda()
                B, T = videos.shape[:2]

                for ratio in ratios:
                    num_frames = max(1, int(T * ratio))
                    partial_video = videos[:, :num_frames]

                    outputs = model(partial_video)
                    class_logits = outputs['accumulated_logits']

                    # Use last frame prediction
                    pred = torch.argmax(class_logits[:, -1, :], dim=-1)
                    correct = (pred == labels).float()
                    acc_dict[ratio].extend(correct.cpu().numpy().tolist())

        # Average accuracy for each ratio
        acc_dict = {r: np.mean(acc) for r, acc in acc_dict.items()}
        return acc_dict

    def compute_event_metrics(self, pred_events, gt_events, iou_threshold=0.5):
        """
        Compute event-level metrics.

        Args:
            pred_events: List of dicts {'start', 'end', 'class', 'confidence'}
            gt_events: List of dicts {'start', 'end', 'class'}
            iou_threshold: IoU threshold for matching

        Returns:
            metrics: Dict with event-F1, precision, recall, false_trigger_rate
        """
        tp = 0
        fp = 0
        fn = 0

        matched_gt = set()

        for pred in pred_events:
            pred_start, pred_end = pred['start'], pred['end']
            pred_class = pred['class']

            best_iou = 0
            best_gt_idx = -1

            for i, gt in enumerate(gt_events):
                if i in matched_gt:
                    continue
                if pred.get('stream_id') is not None and gt.get('stream_id') is not None:
                    if pred['stream_id'] != gt['stream_id']:
                        continue

                gt_start, gt_end = gt['start'], gt['end']
                gt_class = gt['class']

                # Check class match
                if pred_class != gt_class:
                    continue

                # Compute temporal IoU
                intersection = max(0, min(pred_end, gt_end) - max(pred_start, gt_start))
                union = max(pred_end, gt_end) - min(pred_start, gt_start)
                iou = intersection / union if union > 0 else 0

                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i

            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1

        fn = len(gt_events) - len(matched_gt)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        false_trigger_rate = fp / len(pred_events) if len(pred_events) > 0 else 0
        miss_rate = fn / len(gt_events) if len(gt_events) > 0 else 0

        return {
            'event_f1': f1,
            'event_precision': precision,
            'event_recall': recall,
            'false_trigger_rate': false_trigger_rate,
            'miss_rate': miss_rate,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }

    def compute_trigger_delay(self, pred_events, gt_events):
        """
        Compute average trigger delay.

        Args:
            pred_events: List of predicted events with 'trigger_frame'
            gt_events: List of ground truth events with 'start'

        Returns:
            avg_delay: Average delay in frames
            normalized_delay: Normalized by gesture duration
        """
        delays = []
        normalized_delays = []

        for pred in pred_events:
            # Find matching GT event
            trigger_frame = pred.get('trigger_frame', pred['start'])
            pred_class = pred['class']

            for gt in gt_events:
                if pred.get('stream_id') is not None and gt.get('stream_id') is not None:
                    if pred['stream_id'] != gt['stream_id']:
                        continue
                if gt['class'] == pred_class:
                    # Check temporal overlap
                    if gt['start'] <= trigger_frame <= gt['end']:
                        delay = trigger_frame - gt['start']
                        duration = gt['end'] - gt['start']

                        delays.append(delay)
                        normalized_delays.append(delay / duration if duration > 0 else 0)
                        break

        avg_delay = np.mean(delays) if delays else 0
        avg_normalized_delay = np.mean(normalized_delays) if normalized_delays else 0

        return {
            'avg_trigger_delay': avg_delay,
            'normalized_time_to_detect': avg_normalized_delay,
            'median_delay': np.median(delays) if delays else 0
        }

    def compute_trigger_event_metrics(self, pred_events, gt_events):
        """
        Match trigger decisions directly to ground-truth events.

        A prediction is a true positive if its trigger frame falls inside an
        unmatched ground-truth event of the same class. Extra triggers inside
        an already matched event are counted as false positives.
        """
        tp = 0
        fp = 0
        matched_gt = set()
        delays = []
        normalized_delays = []

        ordered_preds = sorted(
            pred_events,
            key=lambda item: item.get('trigger_frame', item.get('start', 0))
        )

        for pred in ordered_preds:
            trigger_frame = pred.get('trigger_frame', pred.get('start', 0))
            pred_class = pred['class']
            best_gt_idx = None

            for idx, gt in enumerate(gt_events):
                if idx in matched_gt:
                    continue
                if pred.get('stream_id') is not None and gt.get('stream_id') is not None:
                    if pred['stream_id'] != gt['stream_id']:
                        continue
                if gt['class'] != pred_class:
                    continue
                if gt['start'] <= trigger_frame <= gt['end']:
                    best_gt_idx = idx
                    break

            if best_gt_idx is None:
                fp += 1
                continue

            gt = gt_events[best_gt_idx]
            matched_gt.add(best_gt_idx)
            tp += 1

            delay = trigger_frame - gt['start']
            duration = gt['end'] - gt['start']
            delays.append(delay)
            normalized_delays.append(delay / duration if duration > 0 else 0)

        fn = len(gt_events) - len(matched_gt)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'trigger_event_f1': f1,
            'trigger_event_precision': precision,
            'trigger_event_recall': recall,
            'trigger_false_trigger_rate': fp / len(ordered_preds) if ordered_preds else 0,
            'trigger_miss_rate': fn / len(gt_events) if gt_events else 0,
            'trigger_tp': tp,
            'trigger_fp': fp,
            'trigger_fn': fn,
            'trigger_avg_delay': np.mean(delays) if delays else 0,
            'trigger_median_delay': np.median(delays) if delays else 0,
            'trigger_normalized_time_to_detect': np.mean(normalized_delays) if normalized_delays else 0
        }

    def compute_trigger_localization_metrics(self, pred_events, gt_events):
        """Match trigger frames to events without requiring a class match."""
        tp = 0
        fp = 0
        matched_gt = set()

        ordered_preds = sorted(
            pred_events,
            key=lambda item: item.get('trigger_frame', item.get('start', 0))
        )
        for pred in ordered_preds:
            trigger_frame = pred.get('trigger_frame', pred.get('start', 0))
            match_idx = None
            for idx, gt in enumerate(gt_events):
                if idx in matched_gt:
                    continue
                if pred.get('stream_id') is not None and gt.get('stream_id') is not None:
                    if pred['stream_id'] != gt['stream_id']:
                        continue
                if gt['start'] <= trigger_frame <= gt['end']:
                    match_idx = idx
                    break
            if match_idx is None:
                fp += 1
            else:
                matched_gt.add(match_idx)
                tp += 1

        fn = len(gt_events) - len(matched_gt)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        return {
            'trigger_localization_f1': f1,
            'trigger_localization_precision': precision,
            'trigger_localization_recall': recall,
            'trigger_localization_tp': tp,
            'trigger_localization_fp': fp,
            'trigger_localization_fn': fn
        }

    def compute_confusion_matrix(self, num_classes):
        """Compute confusion matrix."""
        preds = np.array(self.predictions)
        targets = np.array(self.ground_truths)
        return confusion_matrix(targets, preds, labels=range(num_classes))

    def compute_per_class_metrics(self, num_classes):
        """Compute per-class precision, recall, f1."""
        preds = np.array(self.predictions)
        targets = np.array(self.ground_truths)

        precision, recall, f1, support = precision_recall_fscore_support(
            targets, preds, labels=range(num_classes), average=None, zero_division=0
        )

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        }


def compute_calibration_metrics(confidences, correctness, num_bins=10):
    """
    Compute Expected Calibration Error (ECE).

    Args:
        confidences: Predicted confidence scores
        correctness: Binary correctness (1 if correct, 0 if wrong)
        num_bins: Number of bins

    Returns:
        ece: Expected Calibration Error
        bin_stats: Statistics per bin
    """
    confidences = np.array(confidences)
    correctness = np.array(correctness)

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_stats = []

    ece = 0.0
    total_samples = len(confidences)

    for i in range(num_bins):
        bin_mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])

        if i == num_bins - 1:  # Last bin includes right boundary
            bin_mask = (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])

        if bin_mask.sum() > 0:
            bin_accuracy = correctness[bin_mask].mean()
            bin_confidence = confidences[bin_mask].mean()
            bin_size = bin_mask.sum()

            ece += (bin_size / total_samples) * abs(bin_accuracy - bin_confidence)

            bin_stats.append({
                'bin': i,
                'confidence': bin_confidence,
                'accuracy': bin_accuracy,
                'size': bin_size
            })

    return ece, bin_stats
