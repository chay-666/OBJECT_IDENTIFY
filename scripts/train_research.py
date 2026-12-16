#!/usr/bin/env python3
"""
Research Model Training Entrypoint.
Trains the proposed Tiny-Object Detector integrating:
1. SPD-Conv (Space-to-Depth Convolution) in backbone stages 1 & 3
2. P2 High-Resolution Stride-4 feature extraction and 4th detection head
3. Adaptive Multi-Scale Feature Fusion with learnable Softplus weights
4. Scale-Aware Tiny-Object Loss weighting positive bounding box regression
5. Domain-Adversarial Learning (GRL) for weather-invariant feature representations

Usage:
    python scripts/train_research.py --smoke
    python scripts/train_research.py --epochs 50 --batch 8 --lr 0.001 --device cuda
    python scripts/train_research.py --help
"""
import os
import sys
import argparse
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ml.models.research_model import build_research_model
from ml.training.joint_trainer import JointDATrainer
from configs.config_loader import cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train proposed tiny-object detector under adverse weather"
    )
    parser.add_argument(
        "--experiment-name",
        default="proposed_spd_p2_adaptive",
        help="Experiment run name for checkpoints and logs",
    )
    parser.add_argument(
        "--model-spec",
        default="yolov8n-p2.yaml",
        help="Ultralytics YAML architecture spec with P2 head",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Initial learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Training image resolution (default: config training.image_size)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="DataLoader worker processes (default: 2)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--no-spd",
        action="store_true",
        help="Disable SPD-Conv downsampling layers",
    )
    parser.add_argument(
        "--fusion-type",
        default="adaptive",
        choices=["adaptive", "concat", "weighted_sum", "none"],
        help="Multi-scale neck feature fusion strategy",
    )
    parser.add_argument(
        "--no-scale-aware-loss",
        action="store_true",
        help="Disable scale-aware loss weighting",
    )
    parser.add_argument(
        "--loss-alpha",
        type=float,
        default=0.15,
        help="Scale-aware loss alpha factor (default: 0.15)",
    )
    parser.add_argument(
        "--da-weight",
        type=float,
        default=0.10,
        help="Domain adversarial loss weight lambda (default: 0.10)",
    )
    parser.add_argument(
        "--data-yaml",
        "--data",
        dest="data_yaml",
        default="data/dataset.yaml",
        help="Path to dataset descriptor YAML (default: data/dataset.yaml)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Allow overwriting existing experiment checkpoints (default: True)",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Optional checkpoint path to resume/fine-tune from",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1-batch synthetic smoke test to verify forward/backward pass",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("  Proposed Tiny-Object Adverse Weather Detector Training Entrypoint")
    print("=" * 70)
    print(f"Experiment Name:       {args.experiment_name}")
    print(f"Model Spec:            {args.model_spec}")
    print(f"Data YAML:             {args.data_yaml}")
    print(f"Device:                {args.device}")
    print(f"SPD-Conv Enabled:      {not args.no_spd}")
    print(f"Feature Fusion:        {args.fusion_type}")
    print(f"Scale-Aware Loss:      {not args.no_scale_aware_loss} (alpha={args.loss_alpha})")
    print(f"Domain Adv Weight:     {args.da_weight}")
    print(f"Smoke Test Mode:       {args.smoke}")
    print("=" * 70)

    if args.smoke:
        print("\n[SMOKE TEST] Running synthetic gradient verification...")
        res = JointDATrainer.run_smoke_test()
        print("\nSmoke Test Results:")
        for k, v in res.items():
            print(f"  {k}: {v}")
        if res.get("smoke_pass"):
            print("\n[SUCCESS] Smoke test passed! Architecture forward & backward propagation verified.")
            return 0
        else:
            print("\n[FAILURE] Smoke test failed gradient propagation check.")
            return 1

    # Initialize Joint Domain-Adversarial Trainer with config overrides
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch,
        "lr": args.lr,
        "spd_conv": not args.no_spd,
        "fusion_type": args.fusion_type,
        "scale_aware_loss": not args.no_scale_aware_loss,
        "loss_alpha": args.loss_alpha,
        "da_weight": args.da_weight,
        "overwrite": args.overwrite,
        "augmentation": True,
        "workers": args.workers,
    }
    if args.imgsz:
        overrides["image_size"] = int(args.imgsz)
    if args.resume_from:
        overrides["resume_from"] = args.resume_from
    trainer = JointDATrainer(
        experiment_name=args.experiment_name,
        model_spec=args.model_spec,
        data_yaml=args.data_yaml,
        config_overrides=overrides,
    )

    # Full training loop
    print(f"\n[TRAINING] Starting full training loop for {args.epochs} epochs (batch={args.batch})...")
    metrics = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
    )

    print("\nTraining complete! Summary:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
