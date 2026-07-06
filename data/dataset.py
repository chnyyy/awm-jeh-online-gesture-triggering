import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
import cv2
import hashlib
import ast
import csv
from torchvision.transforms import functional as TF


class GestureDataset(Dataset):
    """
    Base dataset class for gesture recognition.
    Supports offline complete-clip and partial observation protocols.
    """

    def __init__(self,
                 data_root,
                 split='train',
                 num_frames=32,
                 frame_interval=2,
                 image_size=224,
                 modality='rgb',
                 augmentation=True,
                 horizontal_flip=True,
                 spatial_crop='stretch',
                 train_observation_ratios=None,
                 observation_ratio=1.0,
                 allow_synthetic_missing=False):
        """
        Args:
            data_root: Root directory of dataset
            split: 'train', 'val', or 'test'
            num_frames: Number of frames to sample
            frame_interval: Interval between sampled frames
            image_size: Image resolution
            modality: 'rgb', 'depth', or 'rgb-d'
            augmentation: Whether to apply data augmentation
            observation_ratio: Ratio of video to observe (for partial observation protocol)
        """
        self.data_root = data_root
        self.split = split
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.image_size = image_size
        self.modality = modality
        self.modalities = self.parse_modalities(modality)
        self.num_channels = 3 * len(self.modalities)
        self.augmentation = augmentation and split == 'train'
        self.horizontal_flip = horizontal_flip
        self.spatial_crop = spatial_crop
        self.train_observation_ratios = train_observation_ratios or []
        self.observation_ratio = observation_ratio
        self.allow_synthetic_missing = allow_synthetic_missing
        self.synthetic_warning_count = 0
        self.max_synthetic_warnings = 5

        # Load annotations
        self.samples = self.load_annotations()

        # Transforms
        self.transform = self.build_transforms()

    @staticmethod
    def parse_modalities(modality):
        if isinstance(modality, (list, tuple)):
            return list(modality)
        normalized = str(modality).replace('+', '_').replace('-', '_')
        parts = [part for part in normalized.split('_') if part]
        if parts == ['rgb', 'd']:
            return ['rgb', 'depth']
        return parts or ['rgb']

    def load_annotations(self):
        """Load dataset annotations. To be implemented by subclasses."""
        raise NotImplementedError

    def build_transforms(self):
        """Build image transforms."""
        if self.spatial_crop == 'center':
            spatial_ops = [
                transforms.Resize(self.image_size),
                transforms.CenterCrop(self.image_size),
            ]
        elif self.spatial_crop == 'stretch':
            spatial_ops = [transforms.Resize((self.image_size, self.image_size))]
        else:
            raise ValueError(f"Unsupported spatial_crop: {self.spatial_crop}")

        if self.augmentation:
            augmentations = list(spatial_ops)
            if self.horizontal_flip:
                augmentations.append(transforms.RandomHorizontalFlip(p=0.5))
            augmentations.extend([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
            transform = transforms.Compose(augmentations)
        else:
            transform = transforms.Compose(spatial_ops + [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        return transform

    def apply_spatial_ops(self, image):
        if self.spatial_crop == 'center':
            image = TF.resize(image, self.image_size)
            image = TF.center_crop(image, self.image_size)
        elif self.spatial_crop == 'stretch':
            image = TF.resize(image, (self.image_size, self.image_size))
        else:
            raise ValueError(f"Unsupported spatial_crop: {self.spatial_crop}")
        return image

    def transform_multimodal_frame(self, images, jitter=None, angle=None, hflip=False):
        tensors = []
        for image in images:
            image = self.apply_spatial_ops(image)
            if hflip:
                image = TF.hflip(image)
            if angle is not None:
                image = TF.rotate(image, angle)
            if jitter is not None:
                image = jitter(image)
            tensor = TF.to_tensor(image)
            tensor = TF.normalize(
                tensor,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            tensors.append(tensor)
        return torch.cat(tensors, dim=0)

    def transform_multimodal_sequence(self, frame_groups):
        video = []
        for images in frame_groups:
            jitter = None
            angle = None
            hflip = False
            if self.augmentation:
                if self.horizontal_flip:
                    hflip = bool(torch.rand(1).item() < 0.5)
                angle = float(torch.empty(1).uniform_(-10.0, 10.0).item())
                jitter = transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2
                )
            video.append(self.transform_multimodal_frame(images, jitter, angle, hflip))
        return torch.stack(video, dim=0)

    def synthetic_frames(self, seed_key):
        """Create deterministic synthetic frames for explicit smoke tests only."""
        digest = hashlib.md5(str(seed_key).encode('utf-8')).hexdigest()
        seed = int(digest[:8], 16)
        rng = np.random.default_rng(seed)
        frames = []
        for _ in range(self.num_frames):
            image = rng.integers(
                0, 255,
                (self.image_size, self.image_size, 3),
                dtype=np.uint8
            )
            frames.append(Image.fromarray(image))
        return frames

    def missing_data_error(self, path, reason):
        if self.allow_synthetic_missing:
            if self.synthetic_warning_count < self.max_synthetic_warnings:
                print(f"Warning: {path} {reason}; using deterministic synthetic frames")
            elif self.synthetic_warning_count == self.max_synthetic_warnings:
                print("Warning: more synthetic-frame messages suppressed")
            self.synthetic_warning_count += 1
            return self.synthetic_frames(path)
        raise FileNotFoundError(
            f"{path} {reason}. Real experiments must provide valid video/frame paths. "
            "Set data.allow_synthetic_missing=true only for smoke tests."
        )

    def load_video_frames(self, video_path, start_frame=0, end_frame=None, observation_ratio=None):
        """Load video frames."""
        frames = []

        # Check if path exists
        if not os.path.exists(video_path):
            return self.missing_data_error(video_path, "not found")

        if os.path.isdir(video_path):
            # Load from image folder
            frame_files = sorted([f for f in os.listdir(video_path)
                                if f.endswith(('.jpg', '.png'))])

            if len(frame_files) == 0:
                return self.missing_data_error(video_path, "contains no image frames")

            if end_frame is None:
                end_frame = len(frame_files)

            frame_files = frame_files[start_frame:end_frame]

            # Sample frames
            indices = self.sample_frame_indices(len(frame_files), observation_ratio)

            for idx in indices:
                img_path = os.path.join(video_path, frame_files[idx])
                img = Image.open(img_path).convert('RGB')
                frames.append(img)
        else:
            # Load from video file
            if not os.path.isfile(video_path):
                return self.missing_data_error(video_path, "is not a file")

            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames == 0:
                cap.release()
                return self.missing_data_error(video_path, "has no readable frames")

            if end_frame is None:
                end_frame = total_frames

            available_frames = end_frame - start_frame
            indices = self.sample_frame_indices(available_frames, observation_ratio)

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + idx)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame)
                    frames.append(img)
                elif frames:
                    # Random seeking can occasionally fail on compressed videos.
                    # Preserve the fixed temporal shape with the nearest valid frame.
                    frames.append(frames[-1].copy())

            cap.release()

            if not frames:
                return self.missing_data_error(video_path, "has no readable sampled frames")
            while len(frames) < self.num_frames:
                frames.append(frames[-1].copy())

        return frames

    def load_frame_paths(self, frame_paths, observation_ratio=None):
        """Load a sampled sequence from an explicit list of frame files."""
        if not frame_paths:
            return self.missing_data_error('<empty-frame-list>', "contains no frame paths")

        ratio = self.observation_ratio if observation_ratio is None else observation_ratio
        observed_frames = max(1, int(len(frame_paths) * ratio))
        selected_paths = frame_paths[:observed_frames]
        indices = self.sample_frame_indices(len(selected_paths), observation_ratio=1.0)
        frames = []
        for idx in indices:
            frame_path = selected_paths[int(idx)]
            if not os.path.isfile(frame_path):
                return self.missing_data_error(frame_path, "not found")
            frames.append(self.load_frame_image(frame_path))
        return frames

    def load_multimodal_frame_paths(self, frame_paths_by_modality, observation_ratio=None):
        """Load aligned sampled frames from multiple modality-specific path lists."""
        modalities = list(frame_paths_by_modality.keys())
        if not modalities:
            return self.missing_data_error('<empty-modality-list>', "contains no modalities")

        first_paths = frame_paths_by_modality[modalities[0]]
        if not first_paths:
            return self.missing_data_error('<empty-frame-list>', "contains no frame paths")

        ratio = self.observation_ratio if observation_ratio is None else observation_ratio
        observed_frames = max(1, int(len(first_paths) * ratio))
        selected_paths = first_paths[:observed_frames]
        indices = self.sample_frame_indices(len(selected_paths), observation_ratio=1.0)

        frame_groups = []
        for idx in indices:
            idx = int(idx)
            images = []
            for modality in modalities:
                paths = frame_paths_by_modality[modality]
                if idx >= len(paths):
                    idx = len(paths) - 1
                frame_path = paths[idx]
                if not os.path.isfile(frame_path):
                    return self.missing_data_error(frame_path, "not found")
                images.append(self.load_frame_image(frame_path))
            frame_groups.append(images)
        return frame_groups

    @staticmethod
    def normalize_grayscale(array):
        """Convert high-bit-depth IR/depth arrays to an RGB PIL image."""
        array = np.asarray(array, dtype=np.float32)
        finite = np.isfinite(array)
        if not finite.any():
            scaled = np.zeros(array.shape, dtype=np.uint8)
        else:
            values = array[finite]
            low, high = np.percentile(values, [1, 99])
            if high <= low:
                low, high = float(values.min()), float(values.max())
            if high <= low:
                scaled = np.zeros(array.shape, dtype=np.uint8)
            else:
                scaled = np.clip((array - low) / (high - low), 0, 1)
                scaled = (scaled * 255).astype(np.uint8)
        return Image.fromarray(scaled, mode='L').convert('RGB')

    def load_frame_image(self, frame_path):
        extension = os.path.splitext(frame_path)[1].lower()
        if extension == '.npz':
            with np.load(frame_path, allow_pickle=False) as payload:
                if not payload.files:
                    raise ValueError(f"Depth frame {frame_path} contains no arrays")
                return self.normalize_grayscale(payload[payload.files[0]])

        with Image.open(frame_path) as image:
            if image.mode in {'I', 'I;16', 'F'}:
                return self.normalize_grayscale(np.asarray(image))
            return image.convert('RGB')

    def sample_frame_indices(self, total_frames, observation_ratio=None):
        """Sample frame indices from video."""
        # Apply observation ratio
        ratio = self.observation_ratio if observation_ratio is None else observation_ratio
        observed_frames = int(total_frames * ratio)
        observed_frames = max(1, observed_frames)

        if observed_frames >= self.num_frames * self.frame_interval:
            # Uniform sampling
            indices = np.linspace(0, observed_frames - 1, self.num_frames, dtype=int)
        else:
            # Repeat last frame if not enough frames
            max_start = max(0, observed_frames - self.num_frames)
            indices = np.arange(max_start, max_start + self.num_frames)
            indices = np.clip(indices, 0, observed_frames - 1)

        return indices

    def compute_progress(self, frame_idx, observation_ratio=1.0):
        """Compute progress for each frame."""
        if len(frame_idx) > 1:
            progress = np.linspace(0.0, observation_ratio, len(frame_idx), dtype=np.float32)
        else:
            progress = np.array([observation_ratio], dtype=np.float32)
        return progress

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        video_path = sample['video_path']
        label = sample['label']
        start_frame = sample.get('start_frame', 0)
        end_frame = sample.get('end_frame', None)

        active_ratio = self.observation_ratio
        if self.augmentation and self.train_observation_ratios:
            choice = torch.randint(len(self.train_observation_ratios), (1,)).item()
            active_ratio = float(self.train_observation_ratios[choice])

        # Load frames
        if 'frame_paths_by_modality' in sample:
            frame_groups = self.load_multimodal_frame_paths(
                sample['frame_paths_by_modality'], active_ratio
            )
            video = self.transform_multimodal_sequence(frame_groups)
            frames = frame_groups
        elif 'frame_paths' in sample:
            frames = self.load_frame_paths(sample['frame_paths'], active_ratio)
            frames = [self.transform(frame) for frame in frames]
            video = torch.stack(frames, dim=0)  # (T, C, H, W)
        else:
            frames = self.load_video_frames(video_path, start_frame, end_frame, active_ratio)
            frames = [self.transform(frame) for frame in frames]
            video = torch.stack(frames, dim=0)  # (T, C, H, W)

        # Compute progress
        progress = self.compute_progress(range(len(frames)), active_ratio)
        progress = torch.from_numpy(progress).float()

        # Activation (all frames are gesture frames in clip-level dataset)
        activation = torch.ones(len(frames))

        # Trigger ground truth (can trigger after certain progress)
        trigger = (progress > 0.5).float()

        return {
            'video': video,
            'label': label,
            'progress': progress,
            'activation': activation,
            'trigger': trigger,
            'video_path': video_path
        }


class NvGestureDataset(GestureDataset):
    """NVIDIA Dynamic Hand Gesture Dataset."""

    def parse_int_field(self, value):
        value = value.strip()
        try:
            return int(value)
        except ValueError:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (tuple, list)):
                return int(parsed[0])
            return int(parsed)

    def parse_official_annotation(self, line):
        """Parse official NvGesture key:value annotation rows."""
        items = {}
        for token in line.strip().split():
            if ':' not in token:
                continue
            key, value = token.split(':', 1)
            items[key] = value

        if 'path' not in items or 'label' not in items:
            raise ValueError(f"Invalid NvGesture annotation row: {line}")

        modal_key = 'color' if self.modality in {'rgb', 'color'} else 'depth'
        if modal_key not in items:
            if 'color' in items:
                modal_key = 'color'
            elif 'depth' in items:
                modal_key = 'depth'
            else:
                raise ValueError(f"No supported modality field in row: {line}")

        modal_parts = items[modal_key].split(':')
        if len(modal_parts) < 3:
            raise ValueError(f"Invalid {modal_key} field in row: {line}")

        fname = modal_parts[0]
        start_frame = self.parse_int_field(modal_parts[1])
        end_frame = self.parse_int_field(modal_parts[2])
        label = self.parse_int_field(items['label']) - 1

        rel_base = items['path']
        if rel_base.startswith('./'):
            rel_base = rel_base[2:]
        rel_path = os.path.join(rel_base, fname + '.avi')

        return {
            'video_path': os.path.join(self.data_root, 'nvgesture', rel_path),
            'label': label,
            'start_frame': start_frame,
            'end_frame': end_frame
        }

    def parse_simple_annotation(self, line):
        """Parse project-local rows: path label [start_frame end_frame]."""
        parts = line.strip().split()
        if len(parts) < 2:
            raise ValueError(f"Invalid annotation row: {line}")

        video_path = os.path.join(self.data_root, 'nvgesture', parts[0])
        label = int(parts[1])
        start_frame = int(parts[2]) if len(parts) > 2 else 0
        end_frame = int(parts[3]) if len(parts) > 3 else None

        return {
            'video_path': video_path,
            'label': label,
            'start_frame': start_frame,
            'end_frame': end_frame
        }

    def load_annotations(self):
        """Load NvGesture annotations."""
        annotation_file = os.path.join(self.data_root, 'nvgesture', f'{self.split}_list.txt')

        samples = []

        if not os.path.exists(annotation_file):
            if not self.allow_synthetic_missing:
                raise FileNotFoundError(
                    f"Annotation file {annotation_file} not found. "
                    "Provide real split files, or enable synthetic samples only for loader smoke tests."
                )
            print(f"Warning: {annotation_file} not found. Creating synthetic samples for a loader smoke test.")
            for i in range(100 if self.split == 'train' else 20):
                samples.append({
                    'video_path': f'smoke_test_video_{i}',
                    'label': i % 25,  # NvGesture has 25 classes
                    'start_frame': 0,
                    'end_frame': None
                })
            return samples

        with open(annotation_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if any(token.startswith('path:') for token in line.split()):
                    samples.append(self.parse_official_annotation(line))
                else:
                    samples.append(self.parse_simple_annotation(line))

        return samples


class IPNHandDataset(GestureDataset):
    """IPN Hand event-clip dataset.

    IPN Hand label id=1 (D0X) is non-gesture. Clip-level classification keeps
    only the 13 gesture classes and remaps ids 2..14 to labels 0..12.
    """

    def parse_simple_annotation(self, line):
        """Parse project-local rows: path label [start_frame end_frame]."""
        parts = line.strip().split()
        if len(parts) < 2:
            raise ValueError(f"Invalid annotation row: {line}")

        video_path = os.path.join(self.data_root, 'ipn_hand', parts[0])
        label = int(parts[1])
        start_frame = int(parts[2]) if len(parts) > 2 else 0
        end_frame = int(parts[3]) if len(parts) > 3 else None

        return {
            'video_path': video_path,
            'label': label,
            'start_frame': start_frame,
            'end_frame': end_frame
        }

    def load_annotations(self):
        """Load prepared IPN Hand event clip annotations."""
        annotation_file = os.path.join(self.data_root, 'ipn_hand', f'{self.split}_list.txt')

        if not os.path.exists(annotation_file):
            if not self.allow_synthetic_missing:
                raise FileNotFoundError(
                    f"Annotation file {annotation_file} not found. "
                    "Run scripts/prepare_data.py --mode ipn_hand_real first."
                )
            print(f"Warning: {annotation_file} not found. Creating synthetic samples for a loader smoke test.")
            return [
                {
                    'video_path': f'smoke_test_ipn_video_{i}',
                    'label': i % 13,
                    'start_frame': 0,
                    'end_frame': None
                }
                for i in range(100 if self.split == 'train' else 20)
            ]

        samples = []
        with open(annotation_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(self.parse_simple_annotation(line))
        return samples


class BriareoDataset(GestureDataset):
    """Briareo isolated-gesture dataset using the official subject splits."""

    SPLIT_FILES = {
        'train': 'train',
        'val': 'val',
        'test': 'test'
    }
    MODALITY_FILES = {
        'rgb': 'rgb',
        'ir': 'ir',
        'depth': 'depth'
    }

    def annotation_path(self):
        split_name = self.SPLIT_FILES[self.split]
        if len(self.modalities) > 1:
            modality_name = self.MODALITY_FILES.get(self.modalities[0])
        else:
            modality_name = self.MODALITY_FILES.get(self.modality)
        if modality_name is None:
            raise ValueError(
                f"Unsupported Briareo modality: {self.modality}. "
                "Expected one of rgb, ir, depth, or a combination such as rgb_depth."
            )
        split_dir = 'test' if self.split == 'test' else 'train'
        return os.path.join(
            self.data_root,
            'briareo',
            'splits',
            'splits',
            split_dir,
            f'{modality_name}_{split_name}.npz'
        )

    def load_annotations(self):
        if len(self.modalities) > 1:
            return self.load_multimodal_annotations()

        annotation_file = self.annotation_path()
        if not os.path.isfile(annotation_file):
            raise FileNotFoundError(f"Briareo annotation file not found: {annotation_file}")

        dataset_dir = os.path.join(self.data_root, 'briareo')
        with np.load(annotation_file, allow_pickle=True) as payload:
            if 'arr_0' not in payload:
                raise ValueError(f"Unexpected Briareo split format: {annotation_file}")
            records = payload['arr_0']

        samples = []
        for record in records:
            frame_paths = [
                os.path.normpath(os.path.join(dataset_dir, relative_path))
                for relative_path in record['data']
            ]
            samples.append({
                'video_path': os.path.dirname(frame_paths[0]) if frame_paths else '',
                'frame_paths': frame_paths,
                'label': int(record['label']),
                'subject': int(record['session']),
                'record': int(record['record']),
                'start_frame': 0,
                'end_frame': len(frame_paths)
            })
        return samples

    def load_modality_records(self, modality):
        modality_name = self.MODALITY_FILES.get(modality)
        if modality_name is None:
            raise ValueError(f"Unsupported Briareo modality in fusion config: {modality}")
        split_name = self.SPLIT_FILES[self.split]
        split_dir = 'test' if self.split == 'test' else 'train'
        annotation_file = os.path.join(
            self.data_root,
            'briareo',
            'splits',
            'splits',
            split_dir,
            f'{modality_name}_{split_name}.npz'
        )
        if not os.path.isfile(annotation_file):
            raise FileNotFoundError(f"Briareo annotation file not found: {annotation_file}")
        with np.load(annotation_file, allow_pickle=True) as payload:
            if 'arr_0' not in payload:
                raise ValueError(f"Unexpected Briareo split format: {annotation_file}")
            return payload['arr_0']

    def load_multimodal_annotations(self):
        dataset_dir = os.path.join(self.data_root, 'briareo')
        records_by_modality = {
            modality: self.load_modality_records(modality)
            for modality in self.modalities
        }
        lengths = {modality: len(records) for modality, records in records_by_modality.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Misaligned Briareo fusion split lengths: {lengths}")

        samples = []
        primary = self.modalities[0]
        for idx, primary_record in enumerate(records_by_modality[primary]):
            key = (
                int(primary_record['session']),
                int(primary_record['record']),
                int(primary_record['label'])
            )
            frame_paths_by_modality = {}
            for modality in self.modalities:
                record = records_by_modality[modality][idx]
                record_key = (
                    int(record['session']),
                    int(record['record']),
                    int(record['label'])
                )
                if record_key != key:
                    raise ValueError(
                        f"Misaligned Briareo fusion records at index {idx}: "
                        f"{primary}={key}, {modality}={record_key}"
                    )
                frame_paths_by_modality[modality] = [
                    os.path.normpath(os.path.join(dataset_dir, relative_path))
                    for relative_path in record['data']
                ]

            first_paths = frame_paths_by_modality[primary]
            samples.append({
                'video_path': os.path.dirname(first_paths[0]) if first_paths else '',
                'frame_paths_by_modality': frame_paths_by_modality,
                'label': int(primary_record['label']),
                'subject': int(primary_record['session']),
                'record': int(primary_record['record']),
                'start_frame': 0,
                'end_frame': len(first_paths)
            })
        return samples


class IPNHandStreamDataset(Dataset):
    """Real continuous IPN Hand videos with frame-level labels."""

    def __init__(self,
                 data_root,
                 split='test',
                 num_frames=512,
                 image_size=112,
                 frame_stride=4,
                 augmentation=False,
                 trigger_progress=0.5,
                 allow_synthetic_missing=False):
        self.data_root = data_root
        self.dataset_dir = os.path.join(data_root, 'ipn_hand')
        self.split = split
        self.num_frames = num_frames
        self.image_size = image_size
        self.frame_stride = max(1, frame_stride)
        self.trigger_progress = trigger_progress
        self.allow_synthetic_missing = allow_synthetic_missing
        self.clip_helper = IPNHandDataset(
            data_root=data_root,
            split=split,
            num_frames=16,
            frame_interval=1,
            image_size=image_size,
            augmentation=augmentation,
            allow_synthetic_missing=allow_synthetic_missing
        )
        self.transform = self.clip_helper.transform
        self.streams = self.load_stream_annotations()

    def load_stream_annotations(self):
        split_list = os.path.join(self.dataset_dir, f'{self.split}_videos.txt')
        annotation_file = os.path.join(self.dataset_dir, 'Annot_List.txt')
        if not os.path.exists(split_list) or not os.path.exists(annotation_file):
            raise FileNotFoundError(
                f"Missing IPN Hand stream files for split={self.split}. "
                "Run scripts/prepare_data.py --mode ipn_hand_real first."
            )

        with open(split_list, 'r') as f:
            allowed_videos = {line.strip().split()[0] for line in f if line.strip()}

        events_by_video = {video: [] for video in allowed_videos}
        with open(annotation_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                video = row['video']
                if video not in events_by_video:
                    continue
                class_id = int(row['id'])
                if class_id == 1:
                    continue
                events_by_video[video].append({
                    'start': max(0, int(row['t_start']) - 1),
                    'end': int(row['t_end']),
                    'class': class_id - 2
                })

        streams = []
        for video in sorted(allowed_videos):
            streams.append({
                'video_path': os.path.join(self.dataset_dir, 'videos', video + '.avi'),
                'video': video,
                'events': sorted(events_by_video.get(video, []), key=lambda item: item['start'])
            })
        return streams

    def __len__(self):
        return len(self.streams)

    def sample_indices(self, total_frames):
        stride_indices = np.arange(0, total_frames, self.frame_stride, dtype=int)
        if len(stride_indices) == 0:
            stride_indices = np.array([0], dtype=int)
        if len(stride_indices) > self.num_frames:
            return np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        return stride_indices

    def empty_stream(self, video_path, reason):
        frames = self.clip_helper.missing_data_error(video_path, reason)
        video = torch.stack([self.transform(frame) for frame in frames], dim=0)
        labels = torch.full((video.shape[0],), -1, dtype=torch.long)
        zeros = torch.zeros(video.shape[0], dtype=torch.float32)
        return {
            'video': video,
            'labels': labels,
            'activation': zeros,
            'progress': zeros,
            'trigger': zeros,
            'events': []
        }

    def __getitem__(self, idx):
        stream = self.streams[idx]
        video_path = stream['video_path']
        if not os.path.exists(video_path):
            return self.empty_stream(video_path, "not found")

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return self.empty_stream(video_path, "has no readable frames")

        raw_indices = self.sample_indices(total_frames)
        frames = []
        for frame_idx in raw_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame))
        cap.release()

        if not frames:
            return self.empty_stream(video_path, "has no sampled readable frames")

        video = torch.stack([self.transform(frame) for frame in frames], dim=0)
        T = video.shape[0]
        labels = torch.full((T,), -1, dtype=torch.long)
        activation = torch.zeros(T, dtype=torch.float32)
        progress = torch.zeros(T, dtype=torch.float32)
        trigger = torch.zeros(T, dtype=torch.float32)
        mapped_events = []

        for event in stream['events']:
            in_event = np.where((raw_indices >= event['start']) & (raw_indices < event['end']))[0]
            if len(in_event) == 0:
                continue
            start = int(in_event[0])
            end = int(in_event[-1] + 1)
            labels[start:end] = int(event['class'])
            activation[start:end] = 1.0
            denom = max(1, end - start - 1)
            event_progress = torch.arange(end - start, dtype=torch.float32) / denom
            progress[start:end] = event_progress
            trigger[start:end] = (event_progress >= self.trigger_progress).float()
            mapped_events.append({
                'start': start,
                'end': end,
                'class': int(event['class'])
            })

        return {
            'video': video,
            'labels': labels,
            'activation': activation,
            'progress': progress,
            'trigger': trigger,
            'events': mapped_events
        }


class ContinuousStreamDataset(Dataset):
    """
    Dataset for continuous stream protocol.
    Constructs continuous video streams with multiple gesture clips and non-gesture segments.
    """

    def __init__(self,
                 base_dataset,
                 num_gestures_per_stream=5,
                 idle_duration_range=(10, 30),
                 non_gesture_ratio=0.3,
                 trigger_progress=0.5,
                 seed=42):
        """
        Args:
            base_dataset: Base gesture dataset
            num_gestures_per_stream: Number of gestures to concatenate
            idle_duration_range: Range of idle frames between gestures
            non_gesture_ratio: Ratio of non-gesture segments
        """
        self.base_dataset = base_dataset
        self.num_gestures_per_stream = num_gestures_per_stream
        self.idle_duration_range = idle_duration_range
        self.non_gesture_ratio = non_gesture_ratio
        self.trigger_progress = trigger_progress
        split_offset = {'train': 0, 'val': 1, 'test': 2}.get(base_dataset.split, 0)
        self.rng = np.random.default_rng(int(seed) + split_offset)

        # Construct streams
        self.streams = self.construct_streams()

    def construct_streams(self):
        """Construct continuous streams."""
        num_streams = len(self.base_dataset) // self.num_gestures_per_stream
        streams = []

        for i in range(num_streams):
            stream_data = {
                'gesture_indices': [],
                'events': []
            }

            current_frame = 0

            for j in range(self.num_gestures_per_stream):
                # Add idle/non-gesture segment
                if self.rng.random() < self.non_gesture_ratio or j > 0:
                    idle_duration = self.rng.integers(*self.idle_duration_range)
                    current_frame += idle_duration

                # Add gesture
                gesture_idx = i * self.num_gestures_per_stream + j
                if gesture_idx >= len(self.base_dataset):
                    break

                stream_data['gesture_indices'].append(gesture_idx)

                # Estimate gesture duration (will be computed during loading)
                gesture_duration = self.base_dataset.num_frames

                event = {
                    'start': current_frame,
                    'end': current_frame + gesture_duration,
                    'class': self.base_dataset.samples[gesture_idx]['label']
                }
                stream_data['events'].append(event)

                current_frame += gesture_duration

            streams.append(stream_data)

        return streams

    def __len__(self):
        return len(self.streams)

    def __getitem__(self, idx):
        stream_data = self.streams[idx]

        all_frames = []
        all_labels = []
        all_activation = []
        all_progress = []
        all_trigger = []

        current_frame = 0

        for i, gesture_idx in enumerate(stream_data['gesture_indices']):
            event = stream_data['events'][i]

            # Add idle frames before gesture
            idle_frames = event['start'] - current_frame
            if idle_frames > 0:
                # Create black frames or random background
                idle_frame = torch.zeros(self.base_dataset.num_channels, self.base_dataset.image_size,
                                       self.base_dataset.image_size)
                for _ in range(idle_frames):
                    all_frames.append(idle_frame)
                    all_labels.append(-1)  # -1 for non-gesture
                    all_activation.append(0.0)
                    all_progress.append(0.0)
                    all_trigger.append(0.0)

            # Add gesture frames
            gesture_sample = self.base_dataset[gesture_idx]
            gesture_frames = gesture_sample['video']
            gesture_label = gesture_sample['label']

            for j, frame in enumerate(gesture_frames):
                all_frames.append(frame)
                all_labels.append(gesture_label)
                all_activation.append(1.0)
                progress = j / (len(gesture_frames) - 1) if len(gesture_frames) > 1 else 1.0
                all_progress.append(progress)
                all_trigger.append(1.0 if progress >= self.trigger_progress else 0.0)

            current_frame = event['end']

        # Stack all frames
        video = torch.stack(all_frames, dim=0)  # (T, C, H, W)
        labels = torch.tensor(all_labels, dtype=torch.long)
        activation = torch.tensor(all_activation, dtype=torch.float32)
        progress = torch.tensor(all_progress, dtype=torch.float32)
        trigger = torch.tensor(all_trigger, dtype=torch.float32)

        return {
            'video': video,
            'labels': labels,
            'activation': activation,
            'progress': progress,
            'trigger': trigger,
            'events': stream_data['events']
        }


def collate_continuous_stream(batch):
    """Pad variable-length stream samples for batched training/evaluation."""
    max_len = max(item['video'].shape[0] for item in batch)
    C, H, W = batch[0]['video'].shape[1:]

    videos = []
    labels = []
    activation = []
    progress = []
    trigger = []
    masks = []
    events = []

    for item in batch:
        T = item['video'].shape[0]
        pad_len = max_len - T

        if pad_len > 0:
            pad_video = torch.zeros(pad_len, C, H, W, dtype=item['video'].dtype)
            video = torch.cat([item['video'], pad_video], dim=0)
            label = torch.cat([item['labels'], torch.full((pad_len,), -1, dtype=torch.long)], dim=0)
            act = torch.cat([item['activation'], torch.zeros(pad_len)], dim=0)
            prog = torch.cat([item['progress'], torch.zeros(pad_len)], dim=0)
            trig = torch.cat([item['trigger'], torch.zeros(pad_len)], dim=0)
            mask = torch.cat([torch.ones(T), torch.zeros(pad_len)], dim=0)
        else:
            video = item['video']
            label = item['labels']
            act = item['activation']
            prog = item['progress']
            trig = item['trigger']
            mask = torch.ones(T)

        videos.append(video)
        labels.append(label)
        activation.append(act)
        progress.append(prog)
        trigger.append(trig)
        masks.append(mask)
        events.append(item['events'])

    return {
        'video': torch.stack(videos, dim=0),
        'labels': torch.stack(labels, dim=0),
        'activation': torch.stack(activation, dim=0),
        'progress': torch.stack(progress, dim=0),
        'trigger': torch.stack(trigger, dim=0),
        'mask': torch.stack(masks, dim=0),
        'events': events
    }


def build_base_dataset(config, split='train', observation_ratio=1.0, augmentation=None):
    """Build clip-level dataset based on config."""
    dataset_name = config['data']['dataset']
    use_augmentation = config['data']['augmentation'] and split == 'train'
    if augmentation is not None:
        use_augmentation = augmentation

    if dataset_name == 'nvgesture':
        return NvGestureDataset(
            data_root=config['data']['data_root'],
            split=split,
            num_frames=config['data']['num_frames'],
            frame_interval=config['data']['frame_interval'],
            image_size=config['data']['image_size'],
            modality=config['data']['modality'],
            augmentation=use_augmentation,
            train_observation_ratios=config['data'].get('train_observation_ratios'),
            observation_ratio=observation_ratio,
            allow_synthetic_missing=config['data'].get('allow_synthetic_missing', False)
        )

    if dataset_name == 'ipn_hand':
        return IPNHandDataset(
            data_root=config['data']['data_root'],
            split=split,
            num_frames=config['data']['num_frames'],
            frame_interval=config['data']['frame_interval'],
            image_size=config['data']['image_size'],
            modality=config['data'].get('modality', 'rgb'),
            augmentation=use_augmentation,
            train_observation_ratios=config['data'].get('train_observation_ratios'),
            observation_ratio=observation_ratio,
            allow_synthetic_missing=config['data'].get('allow_synthetic_missing', False)
        )

    if dataset_name == 'briareo':
        return BriareoDataset(
            data_root=config['data']['data_root'],
            split=split,
            num_frames=config['data']['num_frames'],
            frame_interval=config['data']['frame_interval'],
            image_size=config['data']['image_size'],
            modality=config['data'].get('modality', 'rgb'),
            augmentation=use_augmentation,
            horizontal_flip=config['data'].get('horizontal_flip', False),
            spatial_crop=config['data'].get('spatial_crop', 'stretch'),
            train_observation_ratios=config['data'].get('train_observation_ratios'),
            observation_ratio=observation_ratio,
            allow_synthetic_missing=False
        )

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def build_continuous_dataset(config, split='test'):
    """Build continuous-stream dataset based on config."""
    stream_cfg = config['data']['stream_construction']
    dataset_name = config['data']['dataset']

    if dataset_name == 'ipn_hand' and stream_cfg.get('use_real_streams', False):
        real_cfg = stream_cfg.get('real_streams', {})
        return IPNHandStreamDataset(
            data_root=config['data']['data_root'],
            split=split,
            num_frames=real_cfg.get('num_frames', 512),
            image_size=config['data']['image_size'],
            frame_stride=real_cfg.get('frame_stride', 4),
            augmentation=False,
            trigger_progress=stream_cfg.get('trigger_progress', 0.5),
            allow_synthetic_missing=config['data'].get('allow_synthetic_missing', False)
        )

    base_dataset = build_base_dataset(
        config,
        split=split,
        observation_ratio=1.0,
        augmentation=False
    )
    return ContinuousStreamDataset(
        base_dataset,
        num_gestures_per_stream=stream_cfg['num_gestures_per_stream'],
        idle_duration_range=tuple(stream_cfg['idle_duration_range']),
        non_gesture_ratio=stream_cfg['non_gesture_ratio'],
        trigger_progress=stream_cfg.get('trigger_progress', 0.5),
        seed=stream_cfg.get('seed', config['training'].get('seed', 42))
    )


def build_dataloader(config, split='train', observation_ratio=1.0):
    """Build dataloader based on config."""
    dataset = build_base_dataset(config, split=split, observation_ratio=observation_ratio)

    protocol = config['data'].get('training_protocol', 'clip')
    if protocol == 'continuous' and split in {'train', 'val'}:
        dataset = build_continuous_dataset(config, split=split)
        collate_fn = collate_continuous_stream
    else:
        collate_fn = None

    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=(split == 'train'),
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory'],
        drop_last=(split == 'train'),
        collate_fn=collate_fn
    )

    return dataloader
