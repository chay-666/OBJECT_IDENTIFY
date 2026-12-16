#!/usr/bin/env python3
"""
Training entry point for the Tiny Object Detection research system.

Usage:
    python scripts/train.py --name my_experiment --model yolov8n.pt
    python scripts/train.py --name ablation_p2 --epochs 10 --batch 4
    python scripts/train.py --help
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    p = argparse.ArgumentParser(
        description="Train domain-adversarial tiny-object detector"
    )
    p.add_argument("--name",    required=True, help="Experiment name (unique)")
    p.add_argument("--model",   default="yolov8n.pt", help="YOLO checkpoint filename")
    p.add_argument("--data",    default=None,  help="Path to dataset root (data/processed by default)")
    p.add_argument("--epochs",  type=int,   default=None)
    p.add_argument("--batch",   type=int,   default=None)
    p.add_argument("--lr",      type=float, default=None)
    p.add_argument("--seed",    type=int,   default=None)
    p.add_argument("--da-weight", type=float, default=None, help="Domain-adversarial loss weight")
    p.add_argument("--no-da",   action="store_true", help="Disable domain adaptation")
    p.add_argument("--tiny-sampling", action="store_true", help="Enable tiny-object oversampling")
    return p.parse_args()


def main():
    args = parse_args()
    from ml.training.trainer import Trainer

    overrides = {}
    if args.epochs: overrides["epochs"]     = args.epochs
    if args.batch:  overrides["batch_size"] = args.batch
    if args.lr:     overrides["lr"]         = args.lr
    if args.seed:   overrides["seed"]       = args.seed

    trainer = Trainer(
        experiment_name=args.name,
        model_path=args.model,
        data_dir=args.data,
        config_overrides=overrides,
    )
    result = trainer.train_ultralytics_mode()
    print("\nTraining result:", result.get("status", "UNKNOWN"))
    if result.get("status") == "NOT_RUN":
        print("Reason:", result.get("reason"))
        sys.exit(1)


if __name__ == "__main__":
    main()
