#!/usr/bin/env python3
"""
Multi-Dataset Ingestion & Annotation Converter for Adverse Weather Tiny Object Detection.

Supports converting and mapping from:
1. DAWN (Vehicle Detection in Adverse Weather Nature): Rain, Fog, Snow, Sandstorm. VOC XML or YOLO txt.
2. HazyDet (Benchmark for Object Detection in Hazy Driving Scenes): VOC XML.
3. VisDrone (Benchmark for Tiny and Dense Drone/Traffic Detection): VisDrone format (x,y,w,h,score,category,...).
4. Open Images V7: Selected driving/small object classes with CSV annotations.
5. ACDC: Adverse Conditions Dataset with Correspondences.

Converts all annotations to standard normalized YOLO format (class cx cy w h) in:
data/processed/
  images/{train, val, test}/
  labels/{train, val, test}/

7-Class Target Taxonomy:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: train
  6: truck
"""
import os
import sys
import shutil
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Target 7-Class Taxonomy
TARGET_CLASSES = [
    "person",       # 0
    "bicycle",      # 1
    "car",          # 2
    "motorcycle",   # 3
    "bus",          # 4
    "train",        # 5
    "truck",        # 6
]

# Rigorous class synonym mapping across DAWN, HazyDet, VisDrone, ACDC, AIWD6, ExDark
CLASS_MAPPING: Dict[str, int] = {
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

# VisDrone numeric category IDs to target 7-class IDs
# VisDrone categories: 0:ignored, 1:pedestrian, 2:people, 3:bicycle, 4:car, 5:van, 6:truck, 7:tricycle, 8:awning-tricycle, 9:bus, 10:motor
VISDRONE_MAP: Dict[int, int] = {
    1: 0,   # pedestrian -> person
    2: 0,   # people -> person
    3: 1,   # bicycle -> bicycle
    4: 2,   # car -> car
    5: 2,   # van -> car
    6: 6,   # truck -> truck
    9: 4,   # bus -> bus
    10: 3,  # motor -> motorcycle
}

# DENSE Seeing Through Fog (KITTI 2D labels) -> canonical 7-class IDs
STF_CLASS_MAP: Dict[str, int] = {
    "pedestrian": 0,
    "person": 0,
    "person_sitting": 0,
    "cyclist": 1,
    "bicycle": 1,
    "passengercar": 2,
    "car": 2,
    "van": 2,
    "motorbike": 3,
    "motorcycle": 3,
    "bus": 4,
    "train": 5,
    "tram": 5,
    "truck": 6,
    "largevehicle": 6,
}


def convert_voc_xml(xml_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Converts Pascal VOC XML annotations to normalized YOLO format."""
    boxes = []
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        for obj in root.findall("object"):
            name = obj.find("name")
            if name is None or not name.text:
                continue
            cat_name = name.text.strip().lower()
            cls_id = CLASS_MAPPING.get(cat_name)
            if cls_id is None:
                continue

            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)

            # Clamp coordinates to image boundaries
            xmin = max(0.0, min(xmin, float(img_w)))
            xmax = max(0.0, min(xmax, float(img_w)))
            ymin = max(0.0, min(ymin, float(img_h)))
            ymax = max(0.0, min(ymax, float(img_h)))

            bw = xmax - xmin
            bh = ymax - ymin
            if bw < 3.0 or bh < 3.0:
                continue

            cx = (xmin + bw / 2.0) / float(img_w)
            cy = (ymin + bh / 2.0) / float(img_h)
            norm_w = bw / float(img_w)
            norm_h = bh / float(img_h)

            boxes.append((cls_id, cx, cy, norm_w, norm_h))
    except Exception as e:
        print(f"Error parsing XML {xml_path}: {e}")
    return boxes


def convert_visdrone_txt(txt_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Converts VisDrone txt annotations (bbox_left, bbox_top, bbox_width, bbox_height, score, category, ...) to YOLO format."""
    boxes = []
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, w, h = map(float, parts[:4])
                score = float(parts[4])
                cat_id = int(parts[5])

                # VisDrone: score == 0 means ignored region
                if score == 0 or cat_id not in VISDRONE_MAP:
                    continue

                cls_id = VISDRONE_MAP[cat_id]
                if w < 3.0 or h < 3.0:
                    continue

                cx = (x + w / 2.0) / float(img_w)
                cy = (y + h / 2.0) / float(img_h)
                norm_w = w / float(img_w)
                norm_h = h / float(img_h)

                boxes.append((cls_id, cx, cy, norm_w, norm_h))
    except Exception as e:
        print(f"Error parsing VisDrone {txt_path}: {e}")
    return boxes


def convert_stf_kitti_txt(txt_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """Converts DENSE SeeingThroughFog KITTI-format 2D labels to normalized 7-class YOLO boxes."""
    boxes = []
    if img_w <= 0 or img_h <= 0:
        return boxes
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                raw_cls = parts[0].strip().lower()
                if raw_cls in ("dontcare", "traffic", "misc"):
                    continue
                cls_id = STF_CLASS_MAP.get(raw_cls)
                if cls_id is None:
                    continue
                if len(parts) >= 24 and parts[23].strip().lower() == "false":
                    continue
                x1, y1, x2, y2 = map(float, parts[4:8])
                x1 = max(0.0, min(float(img_w), x1))
                y1 = max(0.0, min(float(img_h), y1))
                x2 = max(0.0, min(float(img_w), x2))
                y2 = max(0.0, min(float(img_h), y2))
                bw, bh = x2 - x1, y2 - y1
                if bw < 3.0 or bh < 3.0:
                    continue
                cx = (x1 + bw / 2.0) / float(img_w)
                cy = (y1 + bh / 2.0) / float(img_h)
                nw = bw / float(img_w)
                nh = bh / float(img_h)
                if 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0:
                    boxes.append((cls_id, min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0), nw, nh))
    except Exception as e:
        print(f"Error parsing STF label {txt_path}: {e}")
    return boxes


def ingest_dataset(
    source_dir: Path,
    dataset_name: str,
    output_dir: Path,
    weather_tag: str = "normal",
    split: str = "train",
    limit: Optional[int] = None,
) -> int:
    """
    Ingests an external dataset (DAWN, HazyDet, VisDrone, etc.) into unified data/processed/ structure.
    Prefixes filenames with weather_tag to enable domain-adversarial labeling.
    """
    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = [p for p in source_dir.rglob("*") if p.suffix.lower() in img_extensions]

    print(f"\n[{dataset_name.upper()}] Found {len(all_images)} images. Target split: {split}, Weather: {weather_tag}")

    for img_path in all_images:
        if limit and count >= limit:
            break

        # Load image to read resolution
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # Check for corresponding annotation
        boxes = []
        xml_path = img_path.with_suffix(".xml")
        txt_path = img_path.with_suffix(".txt")

        # Also search nested VOC and Darknet folders (e.g. for DAWN dataset)
        if not xml_path.exists():
            for parent in [img_path.parent, img_path.parent.parent]:
                for voc_name in ["Fog_PASCAL_VOC", "Rain_PASCAL_VOC", "Sand_PASCAL_VOC", "Snow_PASCAL_VOC", "Annotations", "annotations"]:
                    cand = parent / voc_name / f"{img_path.stem}.xml"
                    if cand.exists():
                        xml_path = cand
                        break
                if xml_path.exists():
                    break

        if not txt_path.exists():
            for parent in [img_path.parent, img_path.parent.parent]:
                for yolo_name in [
                    "Fog_YOLO_darknet", "Rain_YOLO_darknet", "Sand_YOLO_darknet",
                    "Snow_YOLO_darknet", "labels", "gt_labels_cmore_copied_together/cam_left_labels_TMP",
                    "gt_labels/cam_left_labels_TMP", "cam_left_labels_TMP",
                ]:
                    cand = parent / yolo_name / f"{img_path.stem}.txt"
                    if cand.exists():
                        txt_path = cand
                        break
                if txt_path.exists():
                    break

        if xml_path.exists():
            boxes = convert_voc_xml(xml_path, w, h)
        elif txt_path.exists():
            if dataset_name.lower() == "visdrone":
                boxes = convert_visdrone_txt(txt_path, w, h)
            elif dataset_name.lower() == "stf":
                boxes = convert_stf_kitti_txt(txt_path, w, h)
            else:
                # Direct YOLO format validation
                try:
                    with open(txt_path, "r", encoding="utf-8") as tf:
                        for line in tf:
                            p = line.strip().split()
                            if len(p) >= 5:
                                raw_c = int(p[0])
                                cx, cy, bw, bh = map(float, p[1:5])
                                # Verify coordinates valid
                                if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
                                    boxes.append((raw_c, cx, cy, bw, bh))
                except Exception:
                    pass

        if not boxes:
            continue

        # Standardized destination filename with weather and dataset prefix
        dest_stem = f"{weather_tag}_{dataset_name}_{img_path.stem}"
        dest_img = img_dir / f"{dest_stem}{img_path.suffix}"
        dest_lbl = lbl_dir / f"{dest_stem}.txt"

        # Copy image permanently (never symlink)
        shutil.copy2(img_path, dest_img)

        # Write converted YOLO label
        with open(dest_lbl, "w", encoding="utf-8") as lf:
            for b in boxes:
                lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

        count += 1

    print(f"[{dataset_name.upper()}] Successfully ingested {count} images with labels into {split} split.")
    return count


def main():
    parser = argparse.ArgumentParser(description="Ingest external datasets (DAWN, HazyDet, VisDrone, OpenImages)")
    parser.add_argument("--source", type=str, required=True, help="Path to raw dataset folder")
    parser.add_argument("--dataset", type=str, choices=["dawn", "hazydet", "visdrone", "stf", "openimages", "generic"], required=True)
    parser.add_argument("--weather", type=str, default="rain", choices=["rain", "fog", "snow", "haze", "night", "normal"])
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--output", type=str, default="data/processed")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images ingested")
    args = parser.parse_args()

    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: Source directory {source_path} does not exist.")
        return 1

    out_path = ROOT / args.output
    ingest_dataset(
        source_dir=source_path,
        dataset_name=args.dataset,
        output_dir=out_path,
        weather_tag=args.weather,
        split=args.split,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
