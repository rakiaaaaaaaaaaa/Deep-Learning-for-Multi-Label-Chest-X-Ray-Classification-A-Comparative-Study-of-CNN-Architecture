#!/usr/bin/env python
"""Command-line entry point for the NIH ChestX-ray14 experiment."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from chestxray14.config import load_config
from chestxray14.data import discover_dataset, patient_disjoint_split, build_loaders
from chestxray14.engine import run_experiment
from chestxray14.utils import seed_everything, get_device

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/kaggle/input")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/default.json"))
    parser.add_argument("--output-dir", default="/kaggle/working/chestxray14_research/results")
    parser.add_argument("--models", nargs="+", choices=["resnet50", "densenet121", "efficientnet_b0"])
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_config(args.config)
    if args.models:
        config["models"] = args.models
    seed_everything(config["seed"])
    device = get_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {__import__('torch').cuda.get_device_name(0)}")

    csv_path, frame, targets = discover_dataset(args.data_root)
    print(f"Metadata: {csv_path}")
    print(f"Images found: {len(frame):,}; patients: {frame['Patient ID'].nunique():,}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_idx, val_idx, test_idx, support = patient_disjoint_split(
        frame, targets, config["seed"], output_dir
    )
    print("Split image counts:", len(train_idx), len(val_idx), len(test_idx))
    print("Positive label support by split:")
    print(support.to_string())
    for split_name in support.columns:
        low = support.index[support[split_name] < 20].tolist()
        if low:
            print(f"WARNING: {split_name} has fewer than 20 positive examples for: {low}")

    loaders = build_loaders(
        frame, targets, train_idx, val_idx, test_idx, config, device
    )
    summary = run_experiment(
        frame, targets, (train_idx, val_idx, test_idx),
        loaders, config, device, output_dir
    )
    print("\nFinal test summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved to: {output_dir}")

if __name__ == "__main__":
    main()
