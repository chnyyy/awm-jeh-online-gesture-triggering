"""
Audit dataset split files before running paper experiments.

This script checks whether the configured dataset has valid split files,
valid labels, and real video/frame paths. It is intentionally strict by
default so smoke-test lists cannot be mistaken for research data.
"""

import argparse
import json
import os
import sys
import ast
from collections import Counter

import yaml
import cv2
import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


VIDEO_EXTENSIONS = {'.avi', '.mp4', '.mov', '.mkv', '.webm'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def split_file_path(config, split):
    dataset_name = config['data']['dataset']
    data_root = config['data']['data_root']
    if dataset_name == 'briareo':
        modality = config['data'].get('modality', 'rgb')
        modality_name = {'rgb': 'rgb', 'ir': 'ir', 'depth': 'depth'}.get(modality)
        if modality_name is None:
            raise ValueError(f"Unsupported Briareo modality for audit: {modality}")
        split_name = {'train': 'train', 'val': 'val', 'test': 'test'}[split]
        split_dir = 'test' if split == 'test' else 'train'
        return os.path.join(
            data_root, 'briareo', 'splits', 'splits', split_dir,
            f'{modality_name}_{split_name}.npz'
        )
    if dataset_name not in {'nvgesture', 'ipn_hand'}:
        raise ValueError(f"Dataset audit currently supports nvgesture/ipn_hand/briareo, got {dataset_name}")
    return os.path.join(data_root, dataset_name, f'{split}_list.txt')


def path_has_frames(path):
    if os.path.isfile(path):
        if os.path.splitext(path)[1].lower() not in VIDEO_EXTENSIONS:
            return False
        cap = cv2.VideoCapture(path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count > 0
    if os.path.isdir(path):
        for name in os.listdir(path):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                return True
    return False


def parse_int(value):
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (tuple, list)):
            return int(parsed[0])
        return int(parsed)


def parse_annotation_line(line, dataset_dir):
    tokens = line.split()
    if any(token.startswith('path:') for token in tokens):
        items = {}
        for token in tokens:
            if ':' not in token:
                continue
            key, value = token.split(':', 1)
            items[key] = value

        if 'path' not in items or 'label' not in items:
            raise ValueError(f"missing path/label fields: {line}")

        modal_key = 'color' if 'color' in items else 'depth'
        if modal_key not in items:
            raise ValueError(f"missing color/depth field: {line}")

        modal_parts = items[modal_key].split(':')
        if len(modal_parts) < 3:
            raise ValueError(f"invalid {modal_key} field: {line}")

        rel_base = items['path']
        if rel_base.startswith('./'):
            rel_base = rel_base[2:]
        rel_path = os.path.join(rel_base, modal_parts[0] + '.avi')
        label = parse_int(items['label']) - 1
        return rel_path, label

    if len(tokens) < 2:
        raise ValueError(f"expected at least path and label: {line}")
    return tokens[0], int(tokens[1])


def audit_split(config, split):
    if config['data']['dataset'] == 'briareo':
        return audit_briareo_split(config, split)

    list_path = split_file_path(config, split)
    dataset_dir = os.path.dirname(list_path)
    num_classes = int(config['model']['num_classes'])

    report = {
        'split': split,
        'list_path': list_path,
        'exists': os.path.exists(list_path),
        'num_samples': 0,
        'missing_paths': 0,
        'invalid_labels': 0,
        'empty_or_invalid_media': 0,
        'label_histogram': {},
        'examples': {
            'missing_paths': [],
            'invalid_labels': [],
            'empty_or_invalid_media': []
        }
    }

    if not report['exists']:
        return report

    labels = Counter()
    with open(list_path, 'r') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rel_path, label = parse_annotation_line(line, dataset_dir)
            except (ValueError, SyntaxError) as exc:
                report['invalid_labels'] += 1
                if len(report['examples']['invalid_labels']) < 5:
                    report['examples']['invalid_labels'].append({'line': line_no, 'value': str(exc)})
                continue

            report['num_samples'] += 1
            labels[label] += 1

            if label < 0 or label >= num_classes:
                report['invalid_labels'] += 1
                if len(report['examples']['invalid_labels']) < 5:
                    report['examples']['invalid_labels'].append({'line': line_no, 'value': label})

            media_path = os.path.join(dataset_dir, rel_path)
            if not os.path.exists(media_path):
                report['missing_paths'] += 1
                if len(report['examples']['missing_paths']) < 5:
                    report['examples']['missing_paths'].append(media_path)
            elif not path_has_frames(media_path):
                report['empty_or_invalid_media'] += 1
                if len(report['examples']['empty_or_invalid_media']) < 5:
                    report['examples']['empty_or_invalid_media'].append(media_path)

    report['label_histogram'] = {str(k): v for k, v in sorted(labels.items())}
    return report


def briareo_frame_readable(path):
    extension = os.path.splitext(path)[1].lower()
    try:
        if extension == '.npz':
            with np.load(path, allow_pickle=False) as payload:
                return bool(payload.files and payload[payload.files[0]].size > 0)
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, ValueError, KeyError):
        return False


def audit_briareo_split(config, split):
    annotation_file = split_file_path(config, split)
    dataset_dir = os.path.join(config['data']['data_root'], 'briareo')
    num_classes = int(config['model']['num_classes'])
    report = {
        'split': split,
        'list_path': annotation_file,
        'exists': os.path.isfile(annotation_file),
        'num_samples': 0,
        'num_frames': 0,
        'missing_paths': 0,
        'invalid_labels': 0,
        'empty_or_invalid_media': 0,
        'label_histogram': {},
        'subjects': [],
        'examples': {
            'missing_paths': [],
            'invalid_labels': [],
            'empty_or_invalid_media': []
        }
    }
    if not report['exists']:
        return report

    with np.load(annotation_file, allow_pickle=True) as payload:
        if 'arr_0' not in payload:
            report['empty_or_invalid_media'] = 1
            report['examples']['empty_or_invalid_media'].append(annotation_file)
            return report
        records = payload['arr_0']

    labels = Counter()
    subjects = set()
    for sample_idx, record in enumerate(records):
        report['num_samples'] += 1
        label = int(record['label'])
        labels[label] += 1
        subjects.add(int(record['session']))
        if label < 0 or label >= num_classes:
            report['invalid_labels'] += 1
            if len(report['examples']['invalid_labels']) < 5:
                report['examples']['invalid_labels'].append({'sample': sample_idx, 'value': label})

        frame_paths = list(record.get('data', []))
        report['num_frames'] += len(frame_paths)
        if not frame_paths:
            report['empty_or_invalid_media'] += 1
            if len(report['examples']['empty_or_invalid_media']) < 5:
                report['examples']['empty_or_invalid_media'].append({'sample': sample_idx, 'reason': 'empty frame list'})
            continue

        absolute_paths = [os.path.normpath(os.path.join(dataset_dir, path)) for path in frame_paths]
        missing = [path for path in absolute_paths if not os.path.isfile(path)]
        report['missing_paths'] += len(missing)
        for path in missing[:max(0, 5 - len(report['examples']['missing_paths']))]:
            report['examples']['missing_paths'].append(path)

        if not missing:
            for path in {absolute_paths[0], absolute_paths[-1]}:
                if not briareo_frame_readable(path):
                    report['empty_or_invalid_media'] += 1
                    if len(report['examples']['empty_or_invalid_media']) < 5:
                        report['examples']['empty_or_invalid_media'].append(path)

    report['label_histogram'] = {str(k): v for k, v in sorted(labels.items())}
    report['subjects'] = sorted(subjects)
    return report


def summarize(reports):
    total_samples = sum(item['num_samples'] for item in reports)
    total_missing = sum(item['missing_paths'] for item in reports)
    total_invalid_labels = sum(item['invalid_labels'] for item in reports)
    total_invalid_media = sum(item['empty_or_invalid_media'] for item in reports)
    return {
        'total_samples': total_samples,
        'total_missing_paths': total_missing,
        'total_invalid_labels': total_invalid_labels,
        'total_empty_or_invalid_media': total_invalid_media,
        'ready_for_real_training': (
            total_samples > 0
            and total_missing == 0
            and total_invalid_labels == 0
            and total_invalid_media == 0
        )
    }


def main(args):
    config = load_config(args.config)
    reports = [audit_split(config, split) for split in args.splits]
    summary = summarize(reports)

    payload = {
        'config': args.config,
        'dataset': config['data']['dataset'],
        'allow_synthetic_missing': config['data'].get('allow_synthetic_missing', False),
        'summary': summary,
        'splits': reports
    }

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        tmp_path = args.output + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, args.output)

    print(json.dumps(payload['summary'], indent=2))
    for report in reports:
        print(
            f"{report['split']}: samples={report['num_samples']} "
            f"missing={report['missing_paths']} invalid_labels={report['invalid_labels']} "
            f"invalid_media={report['empty_or_invalid_media']}"
        )

    if not summary['ready_for_real_training'] and not args.allow_fail:
        raise SystemExit(
            "Dataset audit failed. Fix split files/media paths before real training, "
            "or pass --allow_fail for diagnostic runs."
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Audit dataset readiness for AWM-JEH experiments')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--output', type=str, default='results/dataset_audit.json')
    parser.add_argument('--allow_fail', action='store_true', help='Report problems without non-zero exit')
    main(parser.parse_args())
