#!/usr/bin/env python3
"""
Validates the weather dataset structure for the Tiny Object Detection project.
Checks:
  - train/val/test directories exist
  - Images match labels exactly
  - Bounding box annotations are valid YOLO format (0-1, cx, cy, w, h)
  - No data leakage between train/val/test splits
"""
import sys
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    print("=== DATASET VALIDATION ===")
    yaml_path = ROOT / "data" / "dataset.yaml"
    if not yaml_path.exists():
        print(f"FAIL: {yaml_path} not found.")
        sys.exit(1)
        
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    base = ROOT / cfg.get("data_dir", "data/processed")
    
    splits = {
        "train": base / cfg.get("train", "images/train"),
        "val": base / cfg.get("val", "images/val"),
        "test": base / cfg.get("test", "images/test")
    }
    
    all_images = {}
    
    for split_name, img_dir in splits.items():
        lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        
        if not img_dir.exists():
            print(f"WARN: Split '{split_name}' image dir missing: {img_dir}")
            continue
        if not lbl_dir.exists():
            print(f"WARN: Split '{split_name}' label dir missing: {lbl_dir}")
            continue
            
        imgs = set(p.stem for p in img_dir.glob("*.jpg"))
        imgs.update(p.stem for p in img_dir.glob("*.png"))
        lbls = set(p.stem for p in lbl_dir.glob("*.txt"))
        
        missing_lbls = imgs - lbls
        missing_imgs = lbls - imgs
        
        print(f"Split [{split_name}]: {len(imgs)} images, {len(lbls)} labels")
        
        if missing_lbls:
            print(f"  -> ERROR: {len(missing_lbls)} images missing labels")
        if missing_imgs:
            print(f"  -> ERROR: {len(missing_imgs)} labels missing images")
            
        valid_boxes = 0
        invalid_boxes = 0
        
        # Validate boxes
        for lbl_path in lbl_dir.glob("*.txt"):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, x, y, w, h = map(float, parts)
                        if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1:
                            valid_boxes += 1
                        else:
                            invalid_boxes += 1
                    else:
                        invalid_boxes += 1
                        
        print(f"  -> Boxes: {valid_boxes} valid, {invalid_boxes} invalid")
        
        # Check leakage
        for img in imgs:
            if img in all_images:
                print(f"  -> LEAKAGE DETECTED: {img} exists in {split_name} and {all_images[img]}")
            all_images[img] = split_name

    print("\nDataset validation complete.")

if __name__ == "__main__":
    main()
