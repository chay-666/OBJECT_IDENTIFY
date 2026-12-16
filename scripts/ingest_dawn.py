#!/usr/bin/env python3
"""
DAWN (Vehicle Detection in Adverse Weather Nature) Dataset Ingestor & Converter.

Auto-discovers, maps, validates, and ingests DAWN images and Pascal VOC XML annotations
into the unified YOLO adverse-weather format in `data/processed/`.

Directory structure supported in DAWN:
    <source>/
        Fog/Fog/
            foggy-*.jpg
            Fog_PASCAL_VOC/foggy-*.xml
        Rain/Rain/
            rain_storm-*.jpg
            Rain_PASCAL_VOC/rain_storm-*.xml
        Sand/Sand/
            dusttornado-*.jpg, sandstorm-*.jpg
            Sand_PASCAL_VOC/*.xml
        Snow/Snow/
            snow_storm-*.jpg, snow-*.jpg
            Snow_PASCAL_VOC/*.xml

Features:
- Normalized YOLO bounding box coordinate conversion [class_id, cx, cy, w, h]
- 7-Class Adverse-Weather Taxonomy:
    0: person (person, pedestrian, rider)
    1: bicycle (bicycle, bike, cyclist)
    2: car (car, automobile, suv, van, pickup)
    3: motorcycle (motorcycle, motorbike, moped, scooter)
    4: bus (bus)
    5: train (train)
    6: truck (truck, lorry, semi)
- Weather domain prefixing for domain-adversarial learning (fog_, rain_, sand_, snow_)
- Reversible ingestion tracking: logs every file in `data/dawn_manifest.json`
- One-command cleanup: `python scripts/ingest_dawn.py --clean` removes all DAWN files cleanly.
- Standalone dataset YAML generator: `data/dawn_dataset.yaml`

Usage:
    python scripts/ingest_dawn.py --source data/external/dawn
    python scripts/ingest_dawn.py --status
    python scripts/ingest_dawn.py --clean
"""
import os
import sys
import json
import shutil
import random
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Class mapping to 7-class project taxonomy
DAWN_CLASS_MAP: Dict[str, int] = {
    # 0: person
    "person": 0, "pedestrian": 0, "rider": 0, "people": 0, "man": 0, "woman": 0, "child": 0, "walker": 0,
    # 1: bicycle
    "bicycle": 1, "bike": 1, "cyclist": 1,
    # 2: car
    "car": 2, "automobile": 2, "suv": 2, "van": 2, "pickup": 2, "pickup truck": 2,
    # 3: motorcycle
    "motorcycle": 3, "motorbike": 3, "moped": 3, "motor": 3, "scooter": 3,
    # 4: bus
    "bus": 4,
    # 5: train
    "train": 5,
    # 6: truck
    "truck": 6, "lorry": 6, "semi": 6, "semi truck": 6,
}

WEATHER_CONDITIONS = {
    "Fog": "fog",
    "Rain": "rain",
    "Sand": "sand",
    "Snow": "snow",
}


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Parse Pascal VOC XML annotation file into normalized YOLO format."""
    boxes = []
    if not xml_path.exists():
        return boxes

    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        for obj in root.findall("object"):
            name_elem = obj.find("name")
            if name_elem is None or not name_elem.text:
                continue
            cat = name_elem.text.strip().lower()
            cls_id = DAWN_CLASS_MAP.get(cat)
            if cls_id is None:
                continue

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            # Clamp coordinates to image dimensions
            xmin = max(0.0, min(xmin, float(img_w)))
            xmax = max(0.0, min(xmax, float(img_w)))
            ymin = max(0.0, min(ymin, float(img_h)))
            ymax = max(0.0, min(ymax, float(img_h)))

            bw = xmax - xmin
            bh = ymax - ymin
            if bw < 2.0 or bh < 2.0:
                continue

            cx = (xmin + bw / 2.0) / float(img_w)
            cy = (ymin + bh / 2.0) / float(img_h)
            norm_w = bw / float(img_w)
            norm_h = bh / float(img_h)

            boxes.append((cls_id, cx, cy, norm_w, norm_h))
    except Exception as e:
        print(f"Warning: Failed parsing XML {xml_path}: {e}")
    return boxes


def discover_dawn_samples(source_path: Path) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Auto-discovers DAWN image and annotation pairs under source directory.
    Returns dict mapping weather condition to list of (image_path, xml_path) tuples.
    """
    discovered = {}
    for weather_folder, weather_tag in WEATHER_CONDITIONS.items():
        pairs = []
        # Search candidate directories: <source>/<weather>/<weather>, <source>/<weather>, etc.
        candidates = [
            source_path / weather_folder / weather_folder,
            source_path / weather_folder,
            source_path / weather_tag,
        ]
        img_dir = None
        for cand in candidates:
            if cand.exists() and any(cand.glob("*.jpg")):
                img_dir = cand
                break

        if not img_dir:
            continue

        images = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg")))
        # Potential VOC XML directories
        voc_candidates = [
            img_dir / f"{weather_folder}_PASCAL_VOC",
            img_dir.parent / f"{weather_folder}_PASCAL_VOC",
            img_dir / "annotations",
            img_dir / "Annotations",
            img_dir,
        ]
        
        for img_p in images:
            stem = img_p.stem
            xml_p = None
            for vdir in voc_candidates:
                candidate_xml = vdir / f"{stem}.xml"
                if candidate_xml.exists():
                    xml_p = candidate_xml
                    break
            if xml_p and xml_p.exists():
                pairs.append((img_p, xml_p))

        discovered[weather_tag] = pairs

    return discovered


def ingest_dawn(
    source_dir: Path,
    target_dir: Path = ROOT / "data" / "processed",
    val_ratio: float = 0.20,
    test_ratio: float = 0.0,
    seed: int = 42,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Ingests DAWN dataset into data/processed with train/val splits and manifest tracking."""
    random.seed(seed)
    manifest_path = ROOT / "data" / "dawn_manifest.json"
    
    # Check if already ingested
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as mf:
            old_manifest = json.load(mf)
        print(f"[DAWN INGESTOR] Found existing DAWN manifest with {len(old_manifest.get('images', []))} files.")
        print("Cleaning previous ingestion to ensure fresh sync...")
        clean_dawn(manifest_path)

    print(f"\n=======================================================")
    print(f"  DAWN Adverse Weather Dataset Ingestor")
    print(f"  Source: {source_dir}")
    print(f"  Target: {target_dir}")
    print(f"  Val Ratio: {val_ratio * 100:.0f}% (Train: {(1 - val_ratio) * 100:.0f}%)")
    print(f"=======================================================\n")

    discovered = discover_dawn_samples(source_dir)
    total_found = sum(len(pairs) for pairs in discovered.values())
    if total_found == 0:
        print(f"Error: No valid DAWN images and annotations found in {source_dir}.")
        return {"total": 0}

    print(f"Discovered {total_found} valid image-annotation pairs:")
    for wtag, pairs in discovered.items():
        print(f"  - {wtag.capitalize()}: {len(pairs)} pairs")

    manifest = {
        "source": str(source_dir),
        "target": str(target_dir),
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "seed": seed,
        "images": [],
        "labels": [],
        "by_condition": {},
    }

    train_txt_lines = []
    val_txt_lines = []
    stats = {"train": 0, "val": 0, "test": 0, "total_boxes": 0, "by_condition": {}}

    for wtag, pairs in discovered.items():
        if limit:
            pairs = pairs[:limit]
        
        # Shuffle deterministically
        shuffled = list(pairs)
        random.shuffle(shuffled)
        
        test_count = max(1, int(len(shuffled) * test_ratio)) if test_ratio > 0 else 0
        val_count = max(1, int(len(shuffled) * val_ratio))
        test_pairs = shuffled[:test_count]
        val_pairs = shuffled[test_count:test_count + val_count]
        train_pairs = shuffled[test_count + val_count:]

        cond_stats = {"train": 0, "val": 0, "test": 0, "boxes": 0}

        for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
            if not split_pairs:
                continue
            img_out_dir = target_dir / "images" / split_name
            lbl_out_dir = target_dir / "labels" / split_name
            img_out_dir.mkdir(parents=True, exist_ok=True)
            lbl_out_dir.mkdir(parents=True, exist_ok=True)

            for img_p, xml_p in split_pairs:
                img = cv2.imread(str(img_p))
                if img is None:
                    continue
                h, w = img.shape[:2]

                boxes = parse_voc_xml(xml_p, w, h)
                if not boxes:
                    continue

                # Standardized filename prefix: {weather}_dawn_{original_stem}
                dest_stem = f"{wtag}_dawn_{img_p.stem}"
                dest_img_path = img_out_dir / f"{dest_stem}{img_p.suffix.lower()}"
                dest_lbl_path = lbl_out_dir / f"{dest_stem}.txt"

                # Copy image permanently
                shutil.copy2(img_p, dest_img_path)

                # Write converted YOLO label
                with open(dest_lbl_path, "w", encoding="utf-8") as lf:
                    for b in boxes:
                        lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

                # Track manifest
                manifest["images"].append(str(dest_img_path.relative_to(ROOT)))
                manifest["labels"].append(str(dest_lbl_path.relative_to(ROOT)))

                line_entry = str(dest_img_path.resolve())
                if split_name == "train":
                    train_txt_lines.append(line_entry)
                    stats["train"] += 1
                    cond_stats["train"] += 1
                elif split_name == "val":
                    val_txt_lines.append(line_entry)
                    stats["val"] += 1
                    cond_stats["val"] += 1
                else:
                    stats["test"] += 1
                    cond_stats["test"] += 1

                stats["total_boxes"] += len(boxes)
                cond_stats["boxes"] += len(boxes)

        stats["by_condition"][wtag] = cond_stats
        manifest["by_condition"][wtag] = cond_stats

    # Write manifest
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    # Write file lists
    dawn_train_txt = ROOT / "data" / "dawn_train.txt"
    dawn_val_txt = ROOT / "data" / "dawn_val.txt"
    with open(dawn_train_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(train_txt_lines) + "\n")
    with open(dawn_val_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(val_txt_lines) + "\n")

    # Generate standalone data/dawn_dataset.yaml
    dawn_yaml = ROOT / "data" / "dawn_dataset.yaml"
    with open(dawn_yaml, "w", encoding="utf-8") as yf:
        yf.write(f"""# DAWN Dataset Descriptor (Vehicle & Pedestrian Detection in Adverse Weather)
path: {target_dir.resolve().as_posix()}
train: {dawn_train_txt.resolve().as_posix()}
val:   {dawn_val_txt.resolve().as_posix()}

nc: 7
names:
  - person      # 0
  - bicycle     # 1
  - car         # 2
  - motorcycle  # 3
  - bus         # 4
  - train       # 5
  - truck       # 6
""")

    total_ingested = stats["train"] + stats["val"]
    print(f"\n[DAWN INGESTION COMPLETE]")
    print(f"  Total Ingested Images: {total_ingested} (Train: {stats['train']}, Val: {stats['val']})")
    print(f"  Total Bounding Boxes:  {stats['total_boxes']:,}")
    print(f"  Manifest written to:   {manifest_path}")
    print(f"  DAWN Dataset YAML:     {dawn_yaml}")
    print(f"  To clean later:        python scripts/ingest_dawn.py --clean\n")
    return stats


def clean_dawn(manifest_path: Path = ROOT / "data" / "dawn_manifest.json") -> int:
    """Safely un-imports all DAWN files recorded in manifest."""
    if not manifest_path.exists():
        print("[DAWN CLEAN] No manifest file found at data/dawn_manifest.json.")
        return 0

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    deleted_count = 0
    all_files = manifest.get("images", []) + manifest.get("labels", [])
    for rel_p in all_files:
        full_p = ROOT / rel_p
        if full_p.exists():
            try:
                full_p.unlink()
                deleted_count += 1
            except Exception as e:
                print(f"Warning: Failed to delete {full_p}: {e}")

    # Remove extra artifacts
    for extra in ["data/dawn_manifest.json", "data/dawn_train.txt", "data/dawn_val.txt", "data/dawn_dataset.yaml"]:
        p = ROOT / extra
        if p.exists():
            p.unlink()

    print(f"[DAWN CLEAN] Successfully removed {deleted_count} DAWN files and dataset artifacts.")
    return deleted_count


def print_status(manifest_path: Path = ROOT / "data" / "dawn_manifest.json"):
    """Displays current ingestion status of DAWN dataset."""
    if not manifest_path.exists():
        print("[DAWN STATUS] DAWN dataset is NOT currently ingested in the project.")
        print("To ingest from archive: python scripts/ingest_dawn.py --source data/external/dawn")
        return

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    total_images = len(manifest.get("images", []))
    total_labels = len(manifest.get("labels", []))
    print(f"\n=======================================================")
    print(f"  DAWN Dataset Status")
    print(f"=======================================================")
    print(f"Source Archive:    {manifest.get('source')}")
    print(f"Total Images:      {total_images}")
    print(f"Total Labels:      {total_labels}")
    print(f"Split Breakdown by Condition:")
    for wtag, s in manifest.get("by_condition", {}).items():
        print(f"  - {wtag.capitalize()}: {s.get('train', 0)} train, {s.get('val', 0)} val ({s.get('boxes', 0)} boxes)")
    print(f"Standalone YAML:   data/dawn_dataset.yaml")
    print(f"To un-import:      python scripts/ingest_dawn.py --clean\n")


def main():
    parser = argparse.ArgumentParser(description="DAWN Adverse Weather Dataset Ingestor & Manager")
    parser.add_argument("--source", type=str, default=str(ROOT / "data" / "external" / "dawn"), help="Path to raw DAWN folder")
    parser.add_argument("--target", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation ratio (default: 0.20)")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Test split ratio (default: 0.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split (default: 42)")
    parser.add_argument("--limit", type=int, default=None, help="Limit images per condition")
    parser.add_argument("--clean", action="store_true", help="Remove all ingested DAWN files")
    parser.add_argument("--status", action="store_true", help="Show current DAWN ingestion status")
    args = parser.parse_args()

    if args.clean:
        clean_dawn()
        return 0

    if args.status:
        print_status()
        return 0

    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: Source directory {source_path} does not exist.")
        return 1

    target_path = ROOT / args.target
    ingest_dawn(
        source_dir=source_path,
        target_dir=target_path,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
