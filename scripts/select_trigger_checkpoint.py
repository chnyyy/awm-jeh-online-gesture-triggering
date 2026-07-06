"""Select a Phase 2 checkpoint by validation-stream trigger metrics."""

import argparse
import glob
import itertools
import json
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from scripts.evaluate import to_jsonable
from scripts.tune_trigger_thresholds import (
    build_stream_loader,
    collect_stream_scores,
    evaluate_thresholds,
    load_config,
    parse_grid,
)


def main(args):
    config = load_config(args.config)
    if args.class_source:
        config['evaluation']['class_source'] = args.class_source
    if args.trigger_source:
        config['evaluation']['trigger_source'] = args.trigger_source

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = build_stream_loader(config, 'val')
    checkpoint_paths = sorted(glob.glob(args.checkpoint_glob))
    combinations = list(itertools.product(
        parse_grid(args.activation_grid),
        parse_grid(args.trigger_grid),
        parse_grid(args.confidence_grid),
        [int(v) for v in parse_grid(args.persistence_grid)],
        [int(v) for v in parse_grid(args.class_window_grid)],
    ))

    summaries = []
    for checkpoint_path in checkpoint_paths:
        model = build_model(config).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        streams = collect_stream_scores(model, loader, device, config)

        best = None
        for tau_a, tau_t, tau_c, persistence, class_window in combinations:
            result = evaluate_thresholds(streams, {
                'activation': tau_a,
                'trigger': tau_t,
                'confidence': tau_c,
                'min_trigger_frames': persistence,
                'class_smoothing_frames': class_window,
            }, config)
            if best is None or result['score'] > best['score']:
                best = result

        summary = {
            'checkpoint': checkpoint_path,
            'epoch': checkpoint.get('epoch'),
            'frame_val_accuracy': checkpoint.get('best_acc'),
            'best_trigger': best,
        }
        summaries.append(summary)
        print(
            f"epoch={summary['epoch'] + 1} "
            f"trigger_f1={best['trigger_event_f1']:.4f} "
            f"nttd={best['trigger_normalized_time_to_detect']:.4f} "
            f"thresholds={best['thresholds']}"
        )

    summaries.sort(key=lambda item: item['best_trigger']['score'], reverse=True)
    payload = {'config': args.config, 'results': summaries, 'best': summaries[0] if summaries else None}
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'checkpoint_selection.json')
    with open(output_path + '.tmp', 'w') as handle:
        json.dump(to_jsonable(payload), handle, indent=2)
    os.replace(output_path + '.tmp', output_path)
    print(f"Saved checkpoint selection to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_glob', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--activation_grid', default='0.5,0.6,0.7,0.8,0.9')
    parser.add_argument('--trigger_grid', default='0.3,0.4,0.5,0.6,0.7')
    parser.add_argument('--confidence_grid', default='0.4,0.5,0.6,0.7,0.8')
    parser.add_argument('--persistence_grid', default='1,2,3')
    parser.add_argument('--class_window_grid', default='1')
    parser.add_argument(
        '--class_source', choices=['raw', 'accumulated', 'hazard'], default='accumulated'
    )
    parser.add_argument(
        '--trigger_source',
        choices=['trigger', 'binary_trigger', 'progress', 'activation'],
        default=None
    )
    parser.add_argument('--output_dir', required=True)
    main(parser.parse_args())
