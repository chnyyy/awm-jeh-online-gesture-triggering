"""Prepare split files for gesture datasets."""

import os
import argparse
import json
import ast
import random
import csv


def create_smoke_test_nvgesture_lists(output_dir, num_train=1000, num_val=200, num_test=200):
    """Create small NvGesture-style split lists for loader smoke tests."""
    nvgesture_dir = os.path.join(output_dir, 'nvgesture')
    os.makedirs(nvgesture_dir, exist_ok=True)

    num_classes = 25

    # Train split
    print("Creating train list...")
    with open(os.path.join(nvgesture_dir, 'train_list.txt'), 'w') as f:
        for i in range(num_train):
            video_path = f'videos/train/video_{i:05d}'
            label = i % num_classes
            f.write(f'{video_path} {label}\n')

    # Validation split
    print("Creating val list...")
    with open(os.path.join(nvgesture_dir, 'val_list.txt'), 'w') as f:
        for i in range(num_val):
            video_path = f'videos/val/video_{i:05d}'
            label = i % num_classes
            f.write(f'{video_path} {label}\n')

    # Test split
    print("Creating test list...")
    with open(os.path.join(nvgesture_dir, 'test_list.txt'), 'w') as f:
        for i in range(num_test):
            video_path = f'videos/test/video_{i:05d}'
            label = i % num_classes
            f.write(f'{video_path} {label}\n')

    # Class labels used by the loader check
    class_names = [f'gesture_{i}' for i in range(num_classes)]
    with open(os.path.join(nvgesture_dir, 'class_names.json'), 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f"\nSmoke-test NvGesture split files created at {nvgesture_dir}")
    print(f"  Train samples: {num_train}")
    print(f"  Val samples: {num_val}")
    print(f"  Test samples: {num_test}")
    print(f"  Classes: {num_classes}")
    print("\nThese files are only for checking the loader. Do not use them for reported results.")


def prepare_real_nvgesture(nvgesture_root, output_dir):
    """
    Prepare real NvGesture dataset.
    Implement this when you have the actual dataset.

    Args:
        nvgesture_root: Path to downloaded NvGesture dataset
        output_dir: Output directory for processed data
    """
    print("Preparing real NvGesture dataset...")

    nvgesture_root = os.path.abspath(nvgesture_root)
    output_root = os.path.abspath(output_dir)
    output_nvgesture = os.path.join(output_root, 'nvgesture')
    os.makedirs(output_nvgesture, exist_ok=True)

    train_ann = find_annotation_file(nvgesture_root, [
        'nvgesture_train_correct_cvpr2016.lst',
        'nvgesture_train_correct_cvpr2016_v2.lst',
        'train_list.txt'
    ])
    test_ann = find_annotation_file(nvgesture_root, [
        'nvgesture_test_correct_cvpr2016.lst',
        'nvgesture_test_correct_cvpr2016_v2.lst',
        'test_list.txt'
    ])

    if train_ann is None or test_ann is None:
        raise FileNotFoundError(
            "Could not find NvGesture train/test annotation files. Expected files "
            "such as nvgesture_train_correct_cvpr2016.lst and "
            "nvgesture_test_correct_cvpr2016.lst inside --nvgesture_root."
        )

    train_samples = parse_nvgesture_official_list(train_ann, nvgesture_root)
    test_samples = parse_nvgesture_official_list(test_ann, nvgesture_root)

    random.seed(42)
    random.shuffle(train_samples)
    val_count = max(1, int(len(train_samples) * 0.1))
    val_samples = train_samples[:val_count]
    train_samples = train_samples[val_count:]

    write_split(os.path.join(output_nvgesture, 'train_list.txt'), train_samples, output_nvgesture)
    write_split(os.path.join(output_nvgesture, 'val_list.txt'), val_samples, output_nvgesture)
    write_split(os.path.join(output_nvgesture, 'test_list.txt'), test_samples, output_nvgesture)

    class_names = [f'gesture_{i}' for i in range(25)]
    with open(os.path.join(output_nvgesture, 'class_names.json'), 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f"Real NvGesture split files written to {output_nvgesture}")
    print(f"  Train samples: {len(train_samples)}")
    print(f"  Val samples: {len(val_samples)}")
    print(f"  Test samples: {len(test_samples)}")
    print("Run: python scripts/audit_dataset.py --config configs/default_config.yaml")


def find_annotation_file(root, names):
    for name in names:
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct

    for current_root, _, files in os.walk(root):
        for name in names:
            if name in files:
                return os.path.join(current_root, name)
    return None


def parse_int(value):
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (tuple, list)):
            return int(parsed[0])
        return int(parsed)


def parse_nvgesture_official_list(annotation_file, nvgesture_root):
    samples = []
    with open(annotation_file, 'r') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            items = {}
            for token in line.split():
                if ':' not in token:
                    continue
                key, value = token.split(':', 1)
                items[key] = value

            if 'path' not in items or 'label' not in items:
                raise ValueError(f"Invalid annotation at {annotation_file}:{line_no}: {line}")

            modal_key = 'color' if 'color' in items else 'depth'
            if modal_key not in items:
                raise ValueError(f"Missing color/depth field at {annotation_file}:{line_no}")

            modal_parts = items[modal_key].split(':')
            if len(modal_parts) < 3:
                raise ValueError(f"Invalid {modal_key} field at {annotation_file}:{line_no}")

            rel_base = items['path']
            if rel_base.startswith('./'):
                rel_base = rel_base[2:]

            fname = modal_parts[0]
            start_frame = parse_int(modal_parts[1])
            end_frame = parse_int(modal_parts[2])
            label = parse_int(items['label']) - 1

            abs_path = os.path.join(nvgesture_root, rel_base, fname + '.avi')
            samples.append({
                'abs_path': abs_path,
                'label': label,
                'start_frame': start_frame,
                'end_frame': end_frame
            })

    return samples


def write_split(output_file, samples, output_nvgesture):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        for sample in samples:
            rel_path = os.path.relpath(sample['abs_path'], output_nvgesture)
            rel_path = rel_path.replace(os.sep, '/')
            f.write(
                f"{rel_path} {sample['label']} "
                f"{sample['start_frame']} {sample['end_frame']}\n"
            )


def read_ipn_video_list(path):
    videos = []
    frame_counts = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            videos.append(parts[0])
            if len(parts) > 1:
                frame_counts[parts[0]] = int(parts[1])
    return videos, frame_counts


def parse_ipn_annotations(annotation_file):
    rows = []
    with open(annotation_file, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_id = int(row['id'])
            if class_id == 1:
                continue
            rows.append({
                'video': row['video'],
                'label': class_id - 2,
                'start_frame': max(0, int(row['t_start']) - 1),
                'end_frame': int(row['t_end'])
            })
    return rows


def write_ipn_event_split(path, rows, videos, output_ipn, ipn_root):
    allowed = set(videos)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for row in rows:
            if row['video'] not in allowed:
                continue
            video_path = os.path.join(ipn_root, 'videos', row['video'] + '.avi')
            rel_path = os.path.relpath(video_path, output_ipn).replace(os.sep, '/')
            f.write(
                f"{rel_path} {row['label']} "
                f"{row['start_frame']} {row['end_frame']}\n"
            )


def write_ipn_video_split(path, videos, frame_counts):
    with open(path, 'w') as f:
        for video in videos:
            if video in frame_counts:
                f.write(f"{video} {frame_counts[video]}\n")
            else:
                f.write(f"{video}\n")


def prepare_real_ipn_hand(ipn_root, output_dir):
    """Prepare IPN Hand event splits from official annotations."""
    print("Preparing real IPN Hand dataset...")

    ipn_root = os.path.abspath(ipn_root)
    output_root = os.path.abspath(output_dir)
    output_ipn = os.path.join(output_root, 'ipn_hand')
    os.makedirs(output_ipn, exist_ok=True)

    required = [
        'Annot_List.txt',
        'Video_TrainList.txt',
        'Video_TestList.txt',
        'classIdx.txt'
    ]
    missing = [name for name in required if not os.path.exists(os.path.join(ipn_root, name))]
    if missing:
        raise FileNotFoundError(f"Missing IPN Hand files under {ipn_root}: {missing}")

    train_videos, train_counts = read_ipn_video_list(os.path.join(ipn_root, 'Video_TrainList.txt'))
    test_videos, test_counts = read_ipn_video_list(os.path.join(ipn_root, 'Video_TestList.txt'))

    random.seed(42)
    shuffled_train = train_videos[:]
    random.shuffle(shuffled_train)
    val_count = max(1, int(len(shuffled_train) * 0.1))
    val_videos = sorted(shuffled_train[:val_count])
    train_videos = sorted(shuffled_train[val_count:])
    test_videos = sorted(test_videos)

    rows = parse_ipn_annotations(os.path.join(ipn_root, 'Annot_List.txt'))

    write_ipn_event_split(
        os.path.join(output_ipn, 'train_list.txt'),
        rows,
        train_videos,
        output_ipn,
        ipn_root
    )
    write_ipn_event_split(
        os.path.join(output_ipn, 'val_list.txt'),
        rows,
        val_videos,
        output_ipn,
        ipn_root
    )
    write_ipn_event_split(
        os.path.join(output_ipn, 'test_list.txt'),
        rows,
        test_videos,
        output_ipn,
        ipn_root
    )

    frame_counts = {**train_counts, **test_counts}
    write_ipn_video_split(os.path.join(output_ipn, 'train_videos.txt'), train_videos, frame_counts)
    write_ipn_video_split(os.path.join(output_ipn, 'val_videos.txt'), val_videos, frame_counts)
    write_ipn_video_split(os.path.join(output_ipn, 'test_videos.txt'), test_videos, frame_counts)

    class_names = []
    with open(os.path.join(ipn_root, 'classIdx.txt'), 'r') as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id, label = line.split(',', 1)
            if int(class_id) > 1:
                class_names.append(label)

    with open(os.path.join(output_ipn, 'class_names.json'), 'w') as f:
        json.dump(class_names, f, indent=2)

    counts = {}
    for split in ['train', 'val', 'test']:
        list_path = os.path.join(output_ipn, f'{split}_list.txt')
        with open(list_path, 'r') as f:
            counts[split] = sum(1 for line in f if line.strip())

    print(f"Real IPN Hand split files written to {output_ipn}")
    print(f"  Train videos: {len(train_videos)}, clips: {counts['train']}")
    print(f"  Val videos: {len(val_videos)}, clips: {counts['val']}")
    print(f"  Test videos: {len(test_videos)}, clips: {counts['test']}")
    print(f"  Gesture classes: {len(class_names)}")
    print("Run: python scripts/audit_dataset.py --config configs/ipn_hand.yaml")


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    if args.mode == 'smoke_test':
        create_smoke_test_nvgesture_lists(
            args.output_dir,
            num_train=args.num_train,
            num_val=args.num_val,
            num_test=args.num_test
        )
    elif args.mode == 'real':
        if not args.nvgesture_root:
            raise ValueError("--nvgesture_root is required for 'real' mode")
        prepare_real_nvgesture(args.nvgesture_root, args.output_dir)
    elif args.mode == 'ipn_hand_real':
        if not args.ipn_root:
            raise ValueError("--ipn_root is required for 'ipn_hand_real' mode")
        prepare_real_ipn_hand(args.ipn_root, args.output_dir)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare gesture datasets')
    parser.add_argument('--mode', type=str, choices=['smoke_test', 'real', 'ipn_hand_real'],
                       default='ipn_hand_real',
                       help='Preparation mode')
    parser.add_argument('--output_dir', type=str, default='./datasets',
                       help='Output directory')
    parser.add_argument('--nvgesture_root', type=str, default=None,
                       help='Path to downloaded NvGesture dataset (for real mode)')
    parser.add_argument('--ipn_root', type=str, default=None,
                       help='Path to downloaded IPN Hand dataset (for ipn_hand_real mode)')
    parser.add_argument('--num_train', type=int, default=1000,
                       help='Number of training samples for smoke-test lists')
    parser.add_argument('--num_val', type=int, default=200,
                       help='Number of validation samples for smoke-test lists')
    parser.add_argument('--num_test', type=int, default=200,
                       help='Number of test samples for smoke-test lists')

    args = parser.parse_args()
    main(args)
