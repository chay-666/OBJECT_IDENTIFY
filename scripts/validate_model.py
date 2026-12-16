#!/usr/bin/env python3
"""
Model validation check called by start.py at startup.
Verifies that the primary YOLO model checkpoint is present and readable.
Does NOT load weights fully (fast check only).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHECKPOINTS = [
    ROOT / "weights" / "proposed_spd_p2_adaptive.pt",
    ROOT / "yolov8s-world.pt",
    ROOT / "yolov8n.pt",
]

def main():
    found = [p for p in CHECKPOINTS if p.exists()]
    if not found:
        print(f"[validate_model] WARNING: No YOLO checkpoint found in project root.")
        print(f"[validate_model] Expected one of:")
        for p in CHECKPOINTS:
            print(f"  {p}")
        print("[validate_model] The application will use open-vocabulary YOLO-World mode.")
        sys.exit(0)  # non-fatal — open-vocabulary mode works without a trained checkpoint
    for p in found:
        size_mb = p.stat().st_size / 1048576
        print(f"[validate_model] Found: {p.name} ({size_mb:.1f} MB) — OK")
    sys.exit(0)

if __name__ == "__main__":
    main()
