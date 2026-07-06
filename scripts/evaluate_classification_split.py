import argparse
import json
import os
import sys

import torch
import yaml
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import build_dataloader
from models import build_model


def evaluate_ratio(model, config, split, ratio, device):
    loader = build_dataloader(config, split=split, observation_ratio=ratio)
    num_classes = int(config['model']['num_classes'])
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    top1_correct = 0
    top5_correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{split} ratio={ratio:.2f}"):
            videos = batch['video'].to(device)
            labels = batch['label'].to(device)
            logits = model(videos)['accumulated_logits'][:, -1, :]
            predictions = logits.argmax(dim=-1)
            top5 = logits.topk(min(5, num_classes), dim=-1).indices

            top1_correct += int((predictions == labels).sum())
            top5_correct += int((top5 == labels.unsqueeze(-1)).any(dim=-1).sum())
            total += labels.numel()
            for true_label, prediction in zip(labels.cpu(), predictions.cpu()):
                confusion[int(true_label), int(prediction)] += 1

    class_totals = confusion.sum(dim=1)
    class_recall = confusion.diag().float() / class_totals.clamp(min=1)
    confused = confusion.clone()
    confused.fill_diagonal_(0)
    pairs = []
    for flat_index in torch.argsort(confused.flatten(), descending=True).tolist():
        count = int(confused.flatten()[flat_index])
        if count <= 0 or len(pairs) >= 20:
            break
        pairs.append({
            'true': flat_index // num_classes,
            'predicted': flat_index % num_classes,
            'count': count
        })

    return {
        'split': split,
        'observation_ratio': ratio,
        'num_samples': total,
        'top1_accuracy': top1_correct / max(1, total),
        'top5_accuracy': top5_correct / max(1, total),
        'per_class_recall': class_recall.tolist(),
        'confusion_matrix': confusion.tolist(),
        'top_confusions': pairs
    }


def main(args):
    with open(args.config, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    config['data']['training_protocol'] = 'clip'
    config['training']['batch_size'] = args.batch_size
    config['training']['num_workers'] = args.num_workers

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    ratios = [float(value) for value in args.ratios.split(',')]
    results = {
        'checkpoint': args.checkpoint,
        'config': args.config,
        'split': args.split,
        'results': [
            evaluate_ratio(model, config, args.split, ratio, device)
            for ratio in ratios
        ]
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    temporary = args.output + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as file:
        json.dump(results, file, indent=2)
    os.replace(temporary, args.output)

    for result in results['results']:
        print(
            f"ratio={result['observation_ratio']:.2f} "
            f"top1={result['top1_accuracy']:.4f} "
            f"top5={result['top5_accuracy']:.4f}"
        )
    print(f"Saved diagnostics to {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--ratios', default='0.2,0.4,0.6,0.8,1.0')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--output', required=True)
    main(parser.parse_args())
