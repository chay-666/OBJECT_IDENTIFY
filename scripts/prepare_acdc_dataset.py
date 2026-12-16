#!/usr/bin/env python3
"""
ACDC Dataset Ingestion & Auto-Annotation Tool for Adverse Weather Object Detection.

Permanently copies (never hard-links) images from the ACDC archive into
data/processed/ so the archive can be safely deleted after running this script.

Class mapping (7 classes matching adverse-weather target taxonomy):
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
from pathlib import Path
from typing import Dict, List, Optional

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_ARCHIVE_DIR = ROOT / "data" / "external" / "acdc"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"

# 7-class adverse-weather taxonomy matching project dataset.yaml
ACDC_CLASS_NAMES = [
    "person",       # 0
    "bicycle",      # 1
    "car",          # 2
    "motorcycle",   # 3
    "bus",          # 4
    "train",        # 5
    "truck",        # 6
]
NC = len(ACDC_CLASS_NAMES)

# Maps YOLO detector class names -> our 7-class IDs
LABEL_TO_CLASS_ID: Dict[str, int] = {
    # person (0)
    "person": 0, "pedestrian": 0, "rider": 0, "man": 0, "woman": 0, "child": 0,
    # bicycle (1)
    "bicycle": 1, "bike": 1, "cyclist": 1,
    # car (2)
    "car": 2, "automobile": 2, "suv": 2, "van": 2, "pickup truck": 2,
    # motorcycle (3)
    "motorcycle": 3, "motorbike": 3, "scooter": 3, "moped": 3,
    # bus (4)
    "bus": 4,
    # train (5)
    "train": 5,
    # truck (6)
    "truck": 6, "lorry": 6, "semi": 6, "semi truck": 6,
}


# ---------------------------------------------------------------------------
# Archive scanning
# ---------------------------------------------------------------------------

def scan_acdc_archive(archive_path: Path) -> Dict[str, Dict[str, List[Path]]]:
    """
    Scans rgb_anon/ under the archive.
    Returns dict: condition -> split -> [image_paths]
    Conditions: fog, night, rain, snow  (references excluded)
    Splits: train, val, test
    """
    rgb_anon = archive_path / "rgb_anon"
    if not rgb_anon.exists():
        raise FileNotFoundError(f"rgb_anon not found in {archive_path}")

    conditions = ["fog", "night", "rain", "snow"]
    dataset: Dict[str, Dict[str, List[Path]]] = {
        c: {"train": [], "val": [], "test": []} for c in conditions
    }

    for cond in conditions:
        cond_dir = rgb_anon / cond
        if not cond_dir.exists():
            print(f"  WARNING: condition dir missing: {cond_dir}")
            continue
        for split in ["train", "val", "test"]:
            split_dir = cond_dir / split
            if split_dir.exists():
                imgs = sorted(split_dir.rglob("*.png"))
                dataset[cond][split] = imgs

    return dataset


# ---------------------------------------------------------------------------
# Copy (never hard-link)
# ---------------------------------------------------------------------------

def copy_image(src: Path, dst: Path):
    """Always copy the file (so archive can be deleted safely)."""
    if dst.exists():
        return
    shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# Auto-annotation (pseudo-labeling)
# ---------------------------------------------------------------------------

def generate_pseudo_labels(
    image_paths: List[Path],
    labels_dir: Path,
    detector=None,
    conf_thresh: float = 0.20,
    device: str = "cpu",
    overwrite: bool = False,
):
    """
    Auto-annotates images using a pre-trained YOLO detector.
    Saves YOLO-format txt: <class_id> <cx> <cy> <w> <h>
    """
    labels_dir.mkdir(parents=True, exist_ok=True)

    if detector is None:
        from ultralytics import YOLO
        model_path = ROOT / "yolov8s-world.pt"
        if not model_path.exists():
            model_path = ROOT / "yolov8n.pt"
        print(f"  Loading detector: {model_path}")
        detector = YOLO(str(model_path))

    total = len(image_paths)
    annotated = 0
    skipped = 0

    for idx, img_path in enumerate(image_paths):
        out_lbl = labels_dir / (img_path.stem + ".txt")
        if out_lbl.exists() and not overwrite:
            skipped += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            out_lbl.write_text("")
            continue

        h, w = img.shape[:2]
        try:
            results = detector(img, conf=conf_thresh, device=device, verbose=False)
        except Exception as e:
            print(f"  ERROR annotating {img_path.name}: {e}")
            out_lbl.write_text("")
            continue

        lines = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                cls_idx = int(box.cls[0])
                cls_name = ""
                if hasattr(detector, "names") and detector.names:
                    cls_name = detector.names.get(cls_idx, "").lower()

                # Direct lookup
                mapped_cls = LABEL_TO_CLASS_ID.get(cls_name)
                # Substring fallback
                if mapped_cls is None:
                    for k, v in LABEL_TO_CLASS_ID.items():
                        if k in cls_name or cls_name in k:
                            mapped_cls = v
                            break

                if mapped_cls is None:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                bw = max(0.0, min(1.0, (x2 - x1) / w))
                bh = max(0.0, min(1.0, (y2 - y1) / h))

                if bw > 0.001 and bh > 0.001:
                    lines.append(f"{mapped_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        annotated += 1
        if (idx + 1) % 50 == 0 or idx + 1 == total:
            print(f"    [{idx+1}/{total}] annotated={annotated}, skipped(exist)={skipped}")

    print(f"  Done: {annotated} annotated, {skipped} skipped (already exist)")
    return detector  # reuse across splits


# ---------------------------------------------------------------------------
# Main ingestion
# ---------------------------------------------------------------------------

def ingest_acdc_dataset(
    archive_dir: Path,
    output_dir: Path,
    train_limit: Optional[int] = None,
    val_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    auto_annotate: bool = True,
    overwrite_labels: bool = False,
    device: str = "cpu",
    conditions: Optional[List[str]] = None,
    annotate_only: bool = False,
):
    """
    Copies adverse weather images from ACDC archive → output_dir/images/{split}/
    and generates YOLO-format labels in output_dir/labels/{split}/.
    """
    print("=" * 60)
    print("  ACDC DATASET INGESTION (COPY MODE — archive-safe)")
    print("=" * 60)
    print(f"  Source : {archive_dir}")
    print(f"  Target : {output_dir}")

    copied_images: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}

    if annotate_only or not archive_dir.exists():
        print(f"\n  [Mode] Direct annotation of processed images in {output_dir}/images")
        for split in ["train", "val", "test"]:
            s_dir = output_dir / "images" / split
            if s_dir.exists():
                copied_images[split] = sorted(list(s_dir.glob("*.png")) + list(s_dir.glob("*.jpg")))
                print(f"  Found {len(copied_images[split])} images in {split}")
    else:
        dataset = scan_acdc_archive(archive_dir)

        print("\nACDC Archive Statistics:")
        for cond, splits in dataset.items():
            counts = {s: len(imgs) for s, imgs in splits.items()}
            total_cond = sum(counts.values())
            print(f"  {cond.upper():<7}: train={counts['train']:>4}, val={counts['val']:>4}, "
                  f"test={counts['test']:>4}  (total={total_cond})")

        if conditions:
            dataset = {c: v for c, v in dataset.items() if c in conditions}
            print(f"\n  Filtering to conditions: {conditions}")

        limits = {"train": train_limit, "val": val_limit, "test": test_limit}

        print("\nCopying images (this may take a while for large datasets)...")
        for cond, splits in dataset.items():
            for split, images in splits.items():
                limit = limits.get(split)
                selected = images[:limit] if limit is not None else images

                img_dst_dir = output_dir / "images" / split
                before = len(copied_images[split])
                for src_path in selected:
                    # Standard filename: {cond}_{original_stem_cleaned}.png
                    stem = (src_path.stem
                            .replace("_rgb_anon", "")
                            .replace("_rgb_ref_anon", ""))
                    dst_name = f"{cond}_{stem}.png"
                    dst_path = img_dst_dir / dst_name
                    copy_image(src_path, dst_path)
                    copied_images[split].append(dst_path)
                after = len(copied_images[split])
                print(f"  {cond}/{split}: {after - before} images copied")

    print("\nFinal copy counts:")
    for split, paths in copied_images.items():
        print(f"  images/{split}: {len(paths)}")

    if auto_annotate:
        print("\nStarting auto-annotation (pseudo-labeling with YOLO detector)...")
        detector = None
        for split in ["train", "val", "test"]:
            imgs = copied_images[split]
            if not imgs:
                continue
            lbl_dst_dir = output_dir / "labels" / split
            print(f"\n  Annotating {split} ({len(imgs)} images)...")
            detector = generate_pseudo_labels(
                imgs, lbl_dst_dir, detector=detector,
                device=device, overwrite=overwrite_labels
            )

    print("\n" + "=" * 60)
    print("  ACDC Ingestion COMPLETE — archive can now be deleted safely!")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare ACDC Dataset for Adverse Weather Object Detection")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE_DIR), help="Path to ACDC archive root")
    parser.add_argument("--output", default=str(DEFAULT_PROCESSED_DIR), help="Output data directory")
    parser.add_argument("--train-limit", type=int, default=None,
                        help="Max images per condition per train split (default: all)")
    parser.add_argument("--val-limit", type=int, default=None,
                        help="Max images per condition per val split (default: all)")
    parser.add_argument("--test-limit", type=int, default=None,
                        help="Max images per condition per test split (default: all)")
    parser.add_argument("--conditions", nargs="+", choices=["fog", "night", "rain", "snow"],
                        default=None, help="Specific conditions to ingest (default: all 4)")
    parser.add_argument("--no-labels", action="store_true", help="Skip auto-annotation")
    parser.add_argument("--overwrite-labels", action="store_true",
                        help="Re-annotate even if label files already exist")
    parser.add_argument("--annotate-only", action="store_true",
                        help="Annotate existing images in data/processed without scanning archive")
    parser.add_argument("--device", default="cpu", help="Device for annotation: cpu or cuda:0")
    args = parser.parse_args()

    ingest_acdc_dataset(
        archive_dir=Path(args.archive),
        output_dir=Path(args.output),
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
        auto_annotate=not args.no_labels,
        overwrite_labels=args.overwrite_labels,
        device=args.device,
        conditions=args.conditions,
        annotate_only=args.annotate_only,
    )


if __name__ == "__main__":
    main()
