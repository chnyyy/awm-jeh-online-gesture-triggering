# Reproducibility Notes

## Protocol

The paper evaluates class-aware first accepted triggers on continuous streams. A prediction is useful only when the first accepted command is both temporally valid and class-correct.

The formal IPN protocol follows this order:

1. Train on the training split.
2. Select checkpoint and trigger thresholds on validation streams.
3. Freeze the selected checkpoint, thresholds, and post-processing.
4. Evaluate once on the test split.

No test-set retuning is used.

## Formal IPN Configuration

Use:

```text
configs/ipn_hand_phase2_awm_jeh_v1.yaml
```

Important fields:

```yaml
loss:
  trigger_objective: "window_marginalized_joint_hazard"
  awm_window_start: 0.25
  awm_window_end: 0.65
evaluation:
  class_source: "raw"
data:
  training_protocol: "continuous"
  allow_synthetic_missing: false
```

The 25%-65% window is a fixed duration-normalized task prior. It is not an adaptive window.

## Seeds

Use seeds 42, 43, and 44 for the formal three-seed runs:

```bash
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed42 --seed 42 --epochs 60
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed43 --seed 43 --epochs 60
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed44 --seed 44 --epochs 60
```

The trainer keeps only the best checkpoint by default. Set `training.save_epoch_checkpoints: true` only when every epoch checkpoint is needed for an audit.

## Window Ablations

Use these configs for the formal mechanism checks:

```text
configs/ipn_hand_phase2_awm_no_window.yaml
configs/ipn_hand_phase2_awm_no_prefix_replay.yaml
configs/ipn_hand_phase2_awm_no_focal_survival.yaml
configs/ipn_hand_phase2_awm_win20_60.yaml
configs/ipn_hand_phase2_awm_win30_70.yaml
configs/ipn_hand_phase2_awm_win20_80.yaml
```

Window sensitivity should be read as stability around a fixed task prior, not as test-set tuning.
