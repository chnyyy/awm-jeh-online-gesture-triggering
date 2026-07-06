import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import random
import argparse
import copy
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from data.dataset import build_dataloader
from utils.losses import AWMJEHLoss
from utils.metrics import MetricCalculator


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def build_optimizer(model, config):
    """Build optimizer."""
    optimizer_name = config['training']['optimizer'].lower()
    lr = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']

    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return optimizer


def build_scheduler(optimizer, config, steps_per_epoch):
    """Build learning rate scheduler."""
    scheduler_name = config['training']['scheduler'].lower()
    epochs = config['training']['epochs']

    if scheduler_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif scheduler_name == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    return scheduler


def collect_dataset_labels(dataset):
    """Collect clip labels from plain or constructed stream datasets."""
    if hasattr(dataset, 'samples'):
        return [int(sample['label']) for sample in dataset.samples]
    if hasattr(dataset, 'base_dataset'):
        return collect_dataset_labels(dataset.base_dataset)
    return []


def maybe_apply_class_weights(criterion, train_dataset, config, device):
    weighting = config['loss'].get('class_weighting', 'none')
    if weighting == 'none':
        return

    labels = collect_dataset_labels(train_dataset)
    if not labels:
        print("Class weighting requested but no clip labels were found; skipping.")
        return

    num_classes = int(config['model']['num_classes'])
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes).float()
    counts = counts.clamp(min=1)

    if weighting == 'inverse_freq':
        weights = counts.sum() / (num_classes * counts)
    elif weighting == 'sqrt_inverse_freq':
        weights = torch.sqrt(counts.sum() / (num_classes * counts))
    else:
        raise ValueError(f"Unsupported class_weighting: {weighting}")

    weights = weights / weights.mean()
    criterion.set_class_weights(weights.to(device))
    print(f"Applied {weighting} class weights: {[round(x, 4) for x in weights.tolist()]}")


def prepare_batch(batch, device):
    """Normalize clip-level and continuous-stream batches for training."""
    videos = batch['video'].to(device)
    progress = batch['progress'].to(device)
    activation = batch['activation'].to(device)
    trigger = batch['trigger'].to(device)

    if 'labels' in batch:
        labels = batch['labels'].to(device)
        valid_mask = batch.get('mask', torch.ones_like(labels, dtype=torch.float32)).to(device).bool()
        gesture_mask = (labels >= 0) & valid_mask
        labels_for_loss = labels.clamp(min=0)
        targets = {
            'labels': labels_for_loss,
            'progress': progress,
            'activation': activation,
            'trigger': trigger,
            'classification_mask': gesture_mask,
            'progress_mask': gesture_mask,
            'stability_mask': gesture_mask,
            'activation_mask': valid_mask,
            'trigger_mask': valid_mask
        }
        metric_labels = labels_for_loss
        metric_mask = gesture_mask
    else:
        labels = batch['label'].to(device)
        targets = {
            'labels': labels,
            'progress': progress,
            'activation': activation,
            'trigger': trigger
        }
        metric_labels = labels
        metric_mask = None

    return videos, targets, metric_labels, metric_mask


def update_accuracy(metric_calc, outputs, labels, mask=None):
    if mask is not None:
        logits = outputs['accumulated_logits']
        preds = torch.argmax(logits, dim=-1)
        preds = preds[mask]
        labels = labels[mask]
        if labels.numel() > 0:
            metric_calc.update(preds, labels)
        return

    class_logits = outputs['accumulated_logits'][:, -1, :]
    preds = torch.argmax(class_logits, dim=-1)
    metric_calc.update(preds, labels)


def set_classification_path_trainable(model, trainable):
    """Freeze or unfreeze the pretrained classification/evidence path."""
    module_names = (
        'feature_extractor', 'temporal_encoder',
        'classification_head', 'evidence_accumulator'
    )
    for module_name in module_names:
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad = trainable
        if not trainable:
            module.eval()


def classification_replay_step(
        model, batch, criterion, optimizer, device, config, scaler=None):
    """Protect prefix classification using a lightweight clip replay update."""
    videos, _, labels, _ = prepare_batch(batch, device)
    optimizer.zero_grad()
    weight = float(config['training'].get('classification_replay_weight', 1.0))

    if scaler is not None:
        with torch.amp.autocast(device_type='cuda'):
            outputs = model(videos)
            loss = weight * criterion.classification_loss(
                outputs['accumulated_logits'], labels
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config['training'].get('gradient_clip', 1.0)
        )
        scaler.step(optimizer)
        scaler.update()
    else:
        outputs = model(videos)
        loss = weight * criterion.classification_loss(
            outputs['accumulated_logits'], labels
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config['training'].get('gradient_clip', 1.0)
        )
        optimizer.step()
    return float(loss.detach())


def train_one_epoch(
        model, dataloader, criterion, optimizer, device, epoch, writer,
        config, scaler=None, replay_loader=None, classification_frozen=False):
    """Train for one epoch."""
    model.train()
    if config['training'].get('freeze_classification_path', False) or classification_frozen:
        for module_name in (
            'feature_extractor', 'temporal_encoder',
            'classification_head', 'evidence_accumulator'
        ):
            module = getattr(model, module_name, None)
            if module is not None:
                module.eval()

    total_loss = 0
    loss_components = {}
    metric_calc = MetricCalculator()
    replay_iterator = iter(replay_loader) if replay_loader is not None else None
    replay_interval = int(config['training'].get('classification_replay_interval', 0))
    replay_total = 0.0
    replay_steps = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, batch in enumerate(pbar):
        videos, targets, metric_labels, metric_mask = prepare_batch(batch, device)

        optimizer.zero_grad()

        # Forward pass with mixed precision
        if scaler is not None:
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(videos)
                loss, loss_dict = criterion(outputs, targets)

            # Backward pass
            scaler.scale(loss).backward()

            # Gradient clipping
            if 'gradient_clip' in config['training']:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])

            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(videos)
            loss, loss_dict = criterion(outputs, targets)

            loss.backward()

            if 'gradient_clip' in config['training']:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['gradient_clip'])

            optimizer.step()

        # Update metrics
        total_loss += loss.item()

        for key, value in loss_dict.items():
            if key not in loss_components:
                loss_components[key] = 0
            loss_components[key] += value.item() if isinstance(value, torch.Tensor) else value

        # Compute accuracy
        update_accuracy(metric_calc, outputs, metric_labels, metric_mask)

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'acc': f"{metric_calc.compute_accuracy():.4f}"
        })

        # Log to tensorboard
        global_step = epoch * len(dataloader) + batch_idx
        if batch_idx % 10 == 0:
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            for key, value in loss_dict.items():
                val = value.item() if isinstance(value, torch.Tensor) else value
                writer.add_scalar(f'Train/{key}', val, global_step)

        if (
            replay_iterator is not None
            and replay_interval > 0
            and not classification_frozen
            and (batch_idx + 1) % replay_interval == 0
        ):
            try:
                replay_batch = next(replay_iterator)
            except StopIteration:
                replay_iterator = iter(replay_loader)
                replay_batch = next(replay_iterator)
            replay_loss = classification_replay_step(
                model, replay_batch, criterion, optimizer, device, config, scaler
            )
            replay_total += replay_loss
            replay_steps += 1

    # Epoch statistics
    avg_loss = total_loss / len(dataloader)
    avg_loss_components = {k: v / len(dataloader) for k, v in loss_components.items()}
    accuracy = metric_calc.compute_accuracy()

    result = {
        'loss': avg_loss,
        'accuracy': accuracy,
        **avg_loss_components
    }
    if replay_steps:
        result['loss_replay'] = replay_total / replay_steps
    return result


def validate(model, dataloader, criterion, device, epoch, writer):
    """Validate model."""
    model.eval()

    total_loss = 0
    loss_components = {}
    metric_calc = MetricCalculator()

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")

        for batch_idx, batch in enumerate(pbar):
            videos, targets, metric_labels, metric_mask = prepare_batch(batch, device)

            outputs = model(videos)
            loss, loss_dict = criterion(outputs, targets)

            # Update metrics
            total_loss += loss.item()

            for key, value in loss_dict.items():
                if key not in loss_components:
                    loss_components[key] = 0
                loss_components[key] += value.item() if isinstance(value, torch.Tensor) else value

            # Compute accuracy
            update_accuracy(metric_calc, outputs, metric_labels, metric_mask)

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{metric_calc.compute_accuracy():.4f}"
            })

    # Epoch statistics
    avg_loss = total_loss / len(dataloader)
    avg_loss_components = {k: v / len(dataloader) for k, v in loss_components.items()}
    accuracy = metric_calc.compute_accuracy()

    # Log to tensorboard
    writer.add_scalar('Val/Loss', avg_loss, epoch)
    writer.add_scalar('Val/Accuracy', accuracy, epoch)
    for key, value in avg_loss_components.items():
        writer.add_scalar(f'Val/{key}', value, epoch)

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        **avg_loss_components
    }


def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, config, filename):
    """Save checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_acc': best_acc,
        'config': config
    }

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(checkpoint, filename)
    print(f"Checkpoint saved to {filename}")


def main(args):
    # Load config
    config = load_config(args.config)

    # Override config with command line arguments
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.seed is not None:
        config['training']['seed'] = args.seed
        if 'stream_construction' in config.get('data', {}):
            config['data']['stream_construction']['seed'] = args.seed
    if args.freeze_classification_path:
        config['training']['freeze_classification_path'] = True

    # Set seed
    set_seed(config['training']['seed'])

    # Setup device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create experiment directory
    exp_name = args.exp_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = os.path.join(config['paths']['logs'], exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Save config
    with open(os.path.join(exp_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    # Setup tensorboard
    writer = SummaryWriter(os.path.join(config['paths']['tensorboard'], exp_name))

    # Build dataloaders
    print("Building dataloaders...")
    train_loader = build_dataloader(config, split='train')
    val_loader = build_dataloader(config, split='val')
    replay_loader = None
    if int(config['training'].get('classification_replay_interval', 0)) > 0:
        replay_config = copy.deepcopy(config)
        replay_config['data']['training_protocol'] = 'clip'
        replay_config['training']['batch_size'] = int(
            config['training'].get('classification_replay_batch_size', 1)
        )
        replay_loader = build_dataloader(replay_config, split='train')

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    if replay_loader is not None:
        print(f"Classification replay samples: {len(replay_loader.dataset)}")

    # Build model
    print("Building model...")
    model = build_model(config).to(device)

    if args.init_checkpoint:
        if args.resume:
            raise ValueError("Use either --init_checkpoint or --resume, not both")
        print(f"Initializing model weights from: {args.init_checkpoint}")
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        source_state = init_checkpoint['model_state_dict']
        target_state = model.state_dict()
        compatible_state = {
            key: value for key, value in source_state.items()
            if key in target_state and target_state[key].shape == value.shape
        }
        load_result = model.load_state_dict(compatible_state, strict=False)
        print(
            f"Loaded {len(compatible_state)}/{len(target_state)} compatible tensors; "
            f"new tensors: {len(load_result.missing_keys)}"
        )
        print(f"Initialized from checkpoint epoch {init_checkpoint.get('epoch', 'unknown')}")

    if config['training'].get('freeze_classification_path', False):
        frozen_modules = (
            'feature_extractor', 'temporal_encoder',
            'classification_head', 'evidence_accumulator'
        )
        for module_name in frozen_modules:
            module = getattr(model, module_name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = False
        print(f"Frozen classification path: {', '.join(frozen_modules)}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Build criterion
    criterion = AWMJEHLoss(config)
    maybe_apply_class_weights(criterion, train_loader.dataset, config, device)

    # Build optimizer and scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config, len(train_loader))

    # Mixed precision scaler
    scaler = (
        torch.amp.GradScaler('cuda')
        if config.get('mixed_precision', False) and device.type == 'cuda'
        else None
    )

    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint.get('best_acc', 0.0)
        print(f"Resumed from epoch {start_epoch}, best acc: {best_acc:.4f}")

    # Training loop
    print("\nStarting training...")

    for epoch in range(start_epoch, config['training']['epochs']):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{config['training']['epochs']}")
        print(f"{'='*50}")

        freeze_epochs = int(config['training'].get('freeze_classification_epochs', 0))
        classification_frozen = epoch < freeze_epochs
        if not config['training'].get('freeze_classification_path', False):
            set_classification_path_trainable(model, not classification_frozen)
        stage = 'trigger-only' if classification_frozen else 'joint+prefix-replay'
        print(f"Training stage: {stage}")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer,
            config, scaler, replay_loader, classification_frozen
        )

        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, epoch, writer)

        print(f"Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")

        # Update scheduler
        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_metrics['accuracy'])
        else:
            scheduler.step()

        # Save checkpoint
        is_best = val_metrics['accuracy'] > best_acc
        if is_best:
            best_acc = val_metrics['accuracy']
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_acc, config,
                os.path.join(config['paths']['checkpoints'], exp_name, 'best_model.pth')
            )

        # Best-only checkpoint retention is the default to avoid filling disk.
        # Set training.save_epoch_checkpoints=true only for an explicit audit run.
        save_epoch_checkpoints = bool(config['training'].get('save_epoch_checkpoints', False))
        checkpoint_interval = config['training'].get('checkpoint_interval', 10)
        if save_epoch_checkpoints and checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_acc, config,
                os.path.join(config['paths']['checkpoints'], exp_name, f'checkpoint_epoch_{epoch+1}.pth')
            )

    print(f"\nTraining completed! Best validation accuracy: {best_acc:.4f}")
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train AWM-JEH')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                       help='Path to config file')
    parser.add_argument('--exp_name', type=str, default=None,
                       help='Experiment name')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--init_checkpoint', type=str, default=None,
                       help='Load model weights only and start a new optimizer/schedule')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (overrides config)')
    parser.add_argument('--freeze_classification_path', action='store_true',
                       help='Freeze backbone, temporal encoder, classifier, and evidence mapping')

    args = parser.parse_args()

    main(args)
