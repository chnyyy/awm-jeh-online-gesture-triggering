# AWM-JEH

This repository contains the training and evaluation code for:

**Window-Marginalized Evidence Hazards for Class-Aware Online Gesture Triggering**

The code studies class-aware online gesture triggering. The main protocol is IPN Hand official continuous streams. The method, AWM-JEH, couples trigger hazard with class evidence and marginalizes the first class-correct trigger over a fixed 25%-65% duration-normalized decision window.

The repository does not redistribute datasets, trained checkpoints, logs, or paper source files.

## Repository Layout

```text
configs/    Experiment configurations used in the paper
data/       Dataset loaders and continuous-stream construction
models/     Causal visual-temporal model and baseline heads
scripts/    Training, validation selection, evaluation, and dataset checks
utils/      Losses, metrics, and support code
docs/       Data and reproducibility notes
```

## Main Results Covered by This Code

On IPN Hand official continuous streams, the formal AWM-JEH configuration with seeds 42/43/44 reports:

| Method | Trigger F1 | False Trigger | NTtD | Loc F1 |
| --- | ---: | ---: | ---: | ---: |
| AWM-JEH formal | 54.54 +/- 0.90 | 27.53 +/- 6.25 | 0.3738 +/- 0.0158 | 63.07 +/- 1.28 |

These numbers support the IPN official-stream trigger objective. They are not intended as a claim of generic cross-dataset dominance.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

CUDA is recommended for training. CPU runs are useful for import checks and small smoke tests only.

## Data

Download datasets from their official sources and place them under `datasets/`. The code expects prepared split files rather than bundled video files.

For IPN Hand:

```bash
python scripts/prepare_data.py --mode ipn_hand_real --ipn_root <IPN_HAND_ROOT> --output_dir ./datasets
python scripts/audit_dataset.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml
```

See `docs/DATA.md` for the expected layout.

## Training

The formal IPN runs use three seeds. The default training code keeps only `best_model.pth` unless `training.save_epoch_checkpoints=true` is set in the config.

```bash
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed42 --seed 42 --epochs 60
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed43 --seed 43 --epochs 60
python scripts/train.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml --exp_name ipn_awm_seed44 --seed 44 --epochs 60
```

## Validation Selection and Test Evaluation

Select checkpoints and trigger thresholds on validation streams. The formal AWM-JEH IPN rows use `class_source=raw`.

```bash
python scripts/select_trigger_checkpoint.py ^
  --checkpoint_glob "checkpoints/ipn_hand_phase2_awm_jeh_v1/ipn_awm_seed42/best_model.pth" ^
  --config configs/ipn_hand_phase2_awm_jeh_v1.yaml ^
  --class_source raw ^
  --output_dir results/selection/ipn_awm_seed42

python scripts/tune_trigger_thresholds.py ^
  --checkpoint checkpoints/ipn_hand_phase2_awm_jeh_v1/ipn_awm_seed42/best_model.pth ^
  --config configs/ipn_hand_phase2_awm_jeh_v1.yaml ^
  --split val ^
  --class_source raw ^
  --output_dir results/thresholds/ipn_awm_seed42

python scripts/evaluate.py ^
  --checkpoint checkpoints/ipn_hand_phase2_awm_jeh_v1/ipn_awm_seed42/best_model.pth ^
  --config configs/ipn_hand_phase2_awm_jeh_v1.yaml ^
  --protocols continuous ^
  --class_source raw ^
  --output_dir results/test/ipn_awm_seed42
```

Do not tune checkpoint, thresholds, or post-processing on the test split.

## Baselines and Ablations

The paper configs include:

- `ipn_hand_phase2_bce_fair.yaml`
- `ipn_hand_phase2_jeh_fair.yaml`
- `ipn_hand_progression_trigger.yaml`
- `ipn_hand_phase2_awm_no_window.yaml`
- `ipn_hand_phase2_awm_no_prefix_replay.yaml`
- `ipn_hand_phase2_awm_no_focal_survival.yaml`
- `ipn_hand_phase2_awm_win20_60.yaml`
- `ipn_hand_phase2_awm_win30_70.yaml`
- `ipn_hand_phase2_awm_win20_80.yaml`

Briareo configs are included for input-geometry and transfer-boundary analysis.

## Citation

Please use `CITATION.cff` until the paper has a final DOI.
