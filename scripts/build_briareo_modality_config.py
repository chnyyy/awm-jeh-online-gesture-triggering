"""Generate Briareo modality-generalization configs from existing RGB configs.

The generated configs keep the same architecture, loss, training budget, stream
construction, and validation protocol as the RGB center-crop setting. They only
change the Briareo modality and output directories, which makes depth/IR runs a
direct cross-input-geometry stress test.
"""

import argparse
import os

import yaml


def load_yaml(path):
    with open(path, "r") as handle:
        return yaml.safe_load(handle)


def dump_yaml(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", required=True)
    parser.add_argument(
        "--modality",
        choices=["depth", "ir", "rgb_depth", "rgb_ir", "depth_ir", "rgb_depth_ir"],
        required=True
    )
    parser.add_argument("--stage", choices=["phase1", "phase2"], required=True)
    parser.add_argument(
        "--method",
        choices=["classifier", "bce", "jeh", "awm_jeh"],
        required=True,
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_yaml(args.base_config)
    config["data"]["modality"] = args.modality
    num_modalities = len([part for part in args.modality.split("_") if part])
    config.setdefault("model", {})["input_channels"] = 3 * num_modalities

    if args.stage == "phase1":
        run_name = f"briareo_{args.modality}_phase1_center_crop"
        config["data"]["training_protocol"] = "clip"
        config["training"]["epochs"] = 15
    else:
        run_name = f"briareo_{args.modality}_phase2_{args.method}_center_crop"
        config["data"]["training_protocol"] = "continuous"
        config["training"]["epochs"] = 5

    config["paths"] = {
        "checkpoints": f"./checkpoints/{run_name}",
        "logs": f"./logs/{run_name}",
        "results": f"./results/{run_name}",
        "tensorboard": f"./runs/{run_name}",
    }

    dump_yaml(config, args.output)


if __name__ == "__main__":
    main()
