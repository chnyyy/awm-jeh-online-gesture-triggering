# Data Notes

This repository does not include datasets. Use the official dataset releases and follow their licenses.

## IPN Hand

The main experiments use IPN Hand official continuous streams. After downloading the dataset, prepare split files with:

```bash
python scripts/prepare_data.py --mode ipn_hand_real --ipn_root <IPN_HAND_ROOT> --output_dir ./datasets
```

The expected prepared layout is:

```text
datasets/
  ipn_hand/
    train_list.txt
    val_list.txt
    test_list.txt
    class_names.json
```

Each row in a split file contains:

```text
relative_video_path label start_frame end_frame
```

Run the dataset audit before training:

```bash
python scripts/audit_dataset.py --config configs/ipn_hand_phase2_awm_jeh_v1.yaml
```

All public configs set `allow_synthetic_missing: false`. Synthetic frames are only available for loader smoke tests and are not used for reported results.

## Briareo

Briareo configs are provided for diagnostic transfer analysis across RGB, depth, IR, and RGB-depth settings. They are not used to claim universal superiority of AWM-JEH.

Prepare Briareo according to the official split and point `data_root` in the corresponding config to the prepared dataset directory.
