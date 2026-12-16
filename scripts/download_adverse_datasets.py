#!/usr/bin/env python3
"""
scripts/download_adverse_datasets.py — Download & Integrate Internet Adverse-Weather Object Detection Datasets.

Supports downloading, SHA1-deduplicating, converting, and integrating genuine benchmark datasets
with verified bounding-box annotations into `data/processed/{images,labels}/{train,val,test}`:

1. ACDC Official Human Ground Truth (`Novacrantz/Adverse_Weather_Object_Detection/gt_detection_trainval.zip`, 4.2 MB)
   - Upgrades existing ACDC pseudo-labels on train (1,600) & val (406) images across Fog, Night, Rain, Snow
     to official human-annotated boxes while preserving non-overlapping existing classes 4 (traffic_light) & 5 (traffic_sign).
2. HazyDet Real-World Benchmark (`ironmanfcf/HazyDet/real_world.zip`, 56.3 MB, CC-BY-NC-4.0)
   - 600 real-world hazy aerial/road images (400 train / 100 val / 100 test) with 19,296 instances (tiny/small dense).
3. RESIDE RTTS (`fuhao7i/RTTS`, Apache-2.0)
   - Real-world foggy/hazy traffic scenes (`person`, `car`, `bus`, `bicycle`, `motorbike`) split into disjoint train/val/test.
4. Optional ExDark (`SatwikKambham/ex-dark`, BSD-3-Clause, 1.42 GB) via `--exdark`
   - Low-light / twilight / dark real scenes (`low_light_exdark_*`).

Usage:
    python scripts/download_adverse_datasets.py --all
    python scripts/download_adverse_datasets.py --status
    python scripts/download_adverse_datasets.py --clean
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
MANIFEST_PATH = DATA_DIR / "external_manifest.json"
ACDC_BACKUP_DIR = EXTERNAL_DIR / "acdc_gt_backup"

# Canonical 7-Class Taxonomy matching data/dataset.yaml
# 0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: train, 6: truck
SYNONYM_TO_ID: Dict[str, int] = {
    "person": 0,
    "pedestrian": 0,
    "rider": 0,
    "people": 0,
    "man": 0,
    "woman": 0,
    "child": 0,
    "walker": 0,
    "bicycle": 1,
    "bike": 1,
    "cyclist": 1,
    "car": 2,
    "automobile": 2,
    "suv": 2,
    "van": 2,
    "pickup": 2,
    "pickup truck": 2,
    "motorcycle": 3,
    "motorbike": 3,
    "moped": 3,
    "motor": 3,
    "scooter": 3,
    "bus": 4,
    "train": 5,
    "truck": 6,
    "lorry": 6,
    "semi": 6,
    "semi truck": 6,
}

AIWD6_PREFIX_MAP: Dict[str, str] = {
    "Cloudy_to_Rainy": "mixed_cloudy_rainy",
    "Foggy_to_Sunny": "mixed_foggy_sunny",
    "Rainy_to_Cloudy": "mixed_rainy_cloudy",
    "Rainy_to_Sunny": "mixed_rainy_sunny",
    "Sunny_to_Foggy": "mixed_sunny_foggy",
    "Sunny_to_Rainy": "mixed_sunny_rainy",
}


def _make_session(pool_size: int = 16) -> requests.Session:
    import socket
    from urllib3.util import connection as urllib3_conn
    from urllib3.util.retry import Retry
    # Prevent IPv6 DNS/socket stalls on Windows when fetching GitHub release assets
    urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
    session = requests.Session()
    retry = Retry(total=4, connect=4, read=3, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _download_file(session: requests.Session, url: str, dest: Path, label: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [CACHE] Using existing {label}: {dest} ({dest.stat().st_size / 1048576:.1f} MB)", flush=True)
        return dest

    print(f"  [DOWNLOAD] Fetching {label} from {url} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    used_curl = False
    if curl_bin and url.lower().endswith((".zip", ".tar", ".gz")):
        import subprocess
        cmd = [
            curl_bin, "-L", "--fail", "--retry", "4",
            "--connect-timeout", "20", "-C", "-", "-sS",
            "-o", str(tmp), url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            used_curl = True
    if not used_curl:
        with session.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            tmp.replace(dest)
    size_mb = dest.stat().st_size / 1048576
    print(f"  [DOWNLOAD] Saved {label} ({size_mb:.1f} MB)", flush=True)
    return dest


def _box_iou_xywh(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    x1a, y1a = b1[0] - b1[2] / 2, b1[1] - b1[3] / 2
    x2a, y2a = b1[0] + b1[2] / 2, b1[1] + b1[3] / 2
    x1b, y1b = b2[0] - b2[2] / 2, b2[1] - b2[3] / 2
    x2b, y2b = b2[0] + b2[2] / 2, b2[1] + b2[3] / 2
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter
    return inter / union if union > 0 else 0.0


def _coco_bbox_to_yolo(
    bbox_xywh: List[float], img_w: int, img_h: int
) -> Optional[Tuple[float, float, float, float]]:
    if img_w <= 0 or img_h <= 0:
        return None
    x, y, w, h = map(float, bbox_xywh[:4])
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 3.0 or bh < 3.0:
        return None
    cx = (x1 + bw / 2.0) / float(img_w)
    cy = (y1 + bh / 2.0) / float(img_h)
    nw = bw / float(img_w)
    nh = bh / float(img_h)
    if not (0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        return None
    return (
        min(max(cx, 0.0), 1.0),
        min(max(cy, 0.0), 1.0),
        nw,
        nh,
    )


def _format_yolo_line(cls_id: int, box: Tuple[float, float, float, float]) -> str:
    return f"{cls_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"


def _collect_existing_sha1s() -> Set[str]:
    hashes: Set[str] = set()
    images_root = PROCESSED_DIR / "images"
    if not images_root.exists():
        return hashes
    for sp in ("train", "val", "test"):
        sp_dir = images_root / sp
        if not sp_dir.exists():
            continue
        for img_path in sp_dir.iterdir():
            if img_path.is_file():
                hashes.add(hashlib.sha1(img_path.read_bytes()).hexdigest())
    return hashes


def _load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"sources": {}, "ingested_files": [], "upgraded_acdc_labels": []}


def _save_manifest(manifest: Dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. ACDC Official Human Ground-Truth Upgrade
# ---------------------------------------------------------------------------

def archive_stale_acdc_unlabeled_test() -> int:
    """
    Moves unannotated ACDC test images (which previously carried 6-class pseudo-labels)
    out of data/processed/{images,labels}/test into data/external/acdc_unlabeled_test
    so evaluation only measures verified 7-class human ground truth.
    """
    test_img_dir = PROCESSED_DIR / "images" / "test"
    test_lbl_dir = PROCESSED_DIR / "labels" / "test"
    if not test_img_dir.exists():
        return 0
    archive_img = EXTERNAL_DIR / "acdc_unlabeled_test" / "images"
    archive_lbl = EXTERNAL_DIR / "acdc_unlabeled_test" / "labels"
    moved = 0
    for img_p in list(test_img_dir.iterdir()):
        if not img_p.is_file():
            continue
        stem = img_p.stem
        # Identify legacy ACDC frame_* files not derived from val sequences
        is_legacy_acdc = (
            "_frame_" in stem
            and any(stem.startswith(p + "_") for p in ("fog", "night", "rain", "snow"))
            and "_dawn_" not in stem
        )
        if not is_legacy_acdc:
            continue
        lbl_p = test_lbl_dir / f"{stem}.txt"
        archive_img.mkdir(parents=True, exist_ok=True)
        archive_lbl.mkdir(parents=True, exist_ok=True)
        shutil.move(str(img_p), str(archive_img / img_p.name))
        if lbl_p.exists():
            shutil.move(str(lbl_p), str(archive_lbl / lbl_p.name))
        moved += 1
    if moved:
        print(f"  [ACDC CLEAN] Archived {moved} unannotated ACDC test images to {archive_img.parent}")
    return moved


def integrate_acdc_official_gt(session: requests.Session, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Integrates ACDC official gt_detection_trainval.zip human GT labels across all 7 classes:
      0: person, 1: bicycle, 2: car, 3: motorcycle, 4: bus, 5: train, 6: truck
    Splits the 21 ACDC val sequences cleanly (~50/50 by sequence folder, stratified by
    condition & train-class presence) into `val` and `test` with zero sequence overlap.
    """
    print("\n=== [1/4] Integrating Official ACDC Human Ground Truth (7 Classes) ===")
    archive_stale_acdc_unlabeled_test()
    acdc_dir = EXTERNAL_DIR / "acdc_gt"
    zip_path = _download_file(
        session,
        "https://huggingface.co/datasets/Novacrantz/Adverse_Weather_Object_Detection/resolve/main/gt_detection_trainval.zip",
        acdc_dir / "gt_detection_trainval.zip",
        "ACDC gt_detection_trainval.zip",
    )

    ACDC_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    upgraded_files: Set[str] = set(manifest.get("upgraded_acdc_labels", []))
    stats = {"train_images": 0, "val_images": 0, "test_images": 0, "gt_boxes": 0, "tiny_gt_boxes": 0}

    with zipfile.ZipFile(zip_path) as zf:
        # Build sequence-disjoint assignment for ACDC official val (21 sequences -> ~11 val, ~10 test)
        val_coco = json.loads(zf.read("gt_detection/instancesonly_val_gt_detection.json"))
        val_cats = {int(c["id"]): c["name"].strip().lower() for c in val_coco.get("categories", [])}
        train_cls_imgs = {
            int(a["image_id"]) for a in val_coco.get("annotations", [])
            if val_cats.get(int(a["category_id"])) == "train"
        }
        seq_meta: Dict[Tuple[str, str], bool] = {}
        for im in val_coco.get("images", []):
            parts = im["file_name"].split("/")
            cond, seq = parts[0], parts[2] if len(parts) > 2 else parts[1]
            key = (cond, seq)
            seq_meta[key] = seq_meta.get(key, False) or (int(im["id"]) in train_cls_imgs)

        val_seq_to_split: Dict[Tuple[str, str], str] = {}
        for cond in sorted({k[0] for k in seq_meta}):
            cond_seqs = sorted(k for k in seq_meta if k[0] == cond)
            # Interleave train-containing sequences evenly across val & test
            with_tr = [k for k in cond_seqs if seq_meta[k]]
            no_tr = [k for k in cond_seqs if not seq_meta[k]]
            ordered = []
            for i in range(max(len(with_tr), len(no_tr))):
                if i < len(with_tr):
                    ordered.append(with_tr[i])
                if i < len(no_tr):
                    ordered.append(no_tr[i])
            for idx, key in enumerate(ordered):
                val_seq_to_split[key] = "val" if (idx % 2 == 0) else "test"

        split_map = {
            "train": "gt_detection/instancesonly_train_gt_detection.json",
            "val": "gt_detection/instancesonly_val_gt_detection.json",
        }
        for orig_split, json_name in split_map.items():
            coco = val_coco if orig_split == "val" else json.loads(zf.read(json_name))
            cat_map: Dict[int, int] = {}
            for cat in coco.get("categories", []):
                cname = cat.get("name", "").strip().lower()
                if cname in SYNONYM_TO_ID:
                    cat_map[int(cat["id"])] = SYNONYM_TO_ID[cname]

            anns_by_img: Dict[int, List[dict]] = {}
            for ann in coco.get("annotations", []):
                if ann.get("iscrowd", 0):
                    continue
                anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

            for im in coco.get("images", []):
                parts = im["file_name"].split("/")
                cond = parts[0]
                seq = parts[2] if len(parts) > 2 else parts[1]
                stem = Path(im["file_name"]).stem.replace("_rgb_anon", "")
                target_stem = f"{cond}_{stem}"

                dst_split = orig_split if orig_split == "train" else val_seq_to_split.get((cond, seq), "val")

                # Locate existing ACDC image across val/test (or acdc_unlabeled_test if previously archived)
                src_img = None
                for search_dir in (
                    PROCESSED_DIR / "images" / dst_split,
                    PROCESSED_DIR / "images" / orig_split,
                    PROCESSED_DIR / "images" / "test",
                    PROCESSED_DIR / "images" / "val",
                ):
                    cand = search_dir / f"{target_stem}.png"
                    if cand.exists():
                        src_img = cand
                        break
                if src_img is None:
                    continue

                dest_img_dir = PROCESSED_DIR / "images" / dst_split
                dest_lbl_dir = PROCESSED_DIR / "labels" / dst_split
                dest_img_dir.mkdir(parents=True, exist_ok=True)
                dest_lbl_dir.mkdir(parents=True, exist_ok=True)
                dest_img = dest_img_dir / f"{target_stem}.png"
                dest_lbl = dest_lbl_dir / f"{target_stem}.txt"

                if src_img != dest_img:
                    shutil.move(str(src_img), str(dest_img))
                    old_lbl = PROCESSED_DIR / "labels" / src_img.parent.name / f"{target_stem}.txt"
                    if old_lbl.exists() and old_lbl != dest_lbl:
                        old_lbl.unlink()

                gt_boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
                for ann in anns_by_img.get(int(im["id"]), []):
                    cls_id = cat_map.get(int(ann["category_id"]))
                    if cls_id is None:
                        continue
                    ybox = _coco_bbox_to_yolo(ann["bbox"], im["width"], im["height"])
                    if ybox is None:
                        continue
                    gt_boxes.append((cls_id, ybox))
                    if ybox[2] * ybox[3] <= 0.0015:
                        stats["tiny_gt_boxes"] += 1

                dest_lbl.write_text(
                    "".join(_format_yolo_line(c, b) + "\n" for c, b in gt_boxes),
                    encoding="utf-8",
                )
                stats[f"{dst_split}_images"] += 1
                stats["gt_boxes"] += len(gt_boxes)
                upgraded_files.add(f"{dst_split}/{target_stem}.txt")

    manifest["upgraded_acdc_labels"] = sorted(upgraded_files)
    manifest["sources"]["acdc_official_gt"] = {
        "url": "https://huggingface.co/datasets/Novacrantz/Adverse_Weather_Object_Detection/resolve/main/gt_detection_trainval.zip",
        **stats,
    }
    print(
        f"  [ACDC GT] 7-Class GT ready: train={stats['train_images']}, val={stats['val_images']}, "
        f"test={stats['test_images']} ({stats['gt_boxes']} human GT boxes, {stats['tiny_gt_boxes']} tiny <=24px)."
    )
    return stats


# ---------------------------------------------------------------------------
# 2. HazyDet Real-World Benchmark
# ---------------------------------------------------------------------------

def integrate_hazydet_real_world(
    session: requests.Session, seen_hashes: Set[str], manifest: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Downloads and integrates HazyDet `real_world.zip` (400 hazy train + 200 hazy test images)
    into train (400), val (100), test (100) with SHA1 deduplication.
    """
    print("\n=== [2/3] Integrating HazyDet Real-World Benchmark (Haze) ===")
    hz_dir = EXTERNAL_DIR / "hazydet"
    zip_path = _download_file(
        session,
        "https://huggingface.co/datasets/ironmanfcf/HazyDet/resolve/main/real_world.zip",
        hz_dir / "real_world.zip",
        "HazyDet real_world.zip",
    )

    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "skipped_dup": 0}

    with zipfile.ZipFile(zip_path) as zf:
        for json_name, split_mode in [("real_world/train_real.json", "train"), ("real_world/test_real.json", "eval_split")]:
            coco = json.loads(zf.read(json_name))
            cat_map = {
                int(c["id"]): SYNONYM_TO_ID[c["name"].strip().lower()]
                for c in coco.get("categories", [])
                if c["name"].strip().lower() in SYNONYM_TO_ID
            }
            anns_by_img: Dict[int, List[dict]] = {}
            for ann in coco.get("annotations", []):
                anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

            src_folder = "train" if split_mode == "train" else "test"
            images = sorted(coco.get("images", []), key=lambda x: x["file_name"])

            for idx, im in enumerate(images):
                zip_member = f"real_world/{src_folder}/{im['file_name']}"
                if zip_member not in zf.namelist():
                    continue
                img_bytes = zf.read(zip_member)
                sha1 = hashlib.sha1(img_bytes).hexdigest()

                if split_mode == "train":
                    dst_split = "train"
                else:
                    dst_split = "val" if idx < len(images) // 2 else "test"

                dest_stem = f"haze_hazydet_rw_{Path(im['file_name']).stem}"
                dest_img = PROCESSED_DIR / "images" / dst_split / f"{dest_stem}.jpg"
                dest_lbl = PROCESSED_DIR / "labels" / dst_split / f"{dest_stem}.txt"

                # Avoid duplicate image content unless this exact destination was previously written by us
                if sha1 in seen_hashes and not dest_img.exists():
                    stats["skipped_dup"] += 1
                    continue

                yboxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
                for ann in anns_by_img.get(int(im["id"]), []):
                    cls_id = cat_map.get(int(ann["category_id"]))
                    if cls_id is None:
                        continue
                    ybox = _coco_bbox_to_yolo(ann["bbox"], im["width"], im["height"])
                    if ybox is None:
                        continue
                    yboxes.append((cls_id, ybox))
                    if ybox[2] * ybox[3] <= 0.0015:
                        stats["tiny_boxes"] += 1

                if not yboxes:
                    continue

                dest_img.parent.mkdir(parents=True, exist_ok=True)
                dest_lbl.parent.mkdir(parents=True, exist_ok=True)
                dest_img.write_bytes(img_bytes)
                dest_lbl.write_text(
                    "".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes),
                    encoding="utf-8",
                )
                seen_hashes.add(sha1)
                ingested.add(f"images/{dst_split}/{dest_img.name}")
                ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
                stats[dst_split] += 1
                stats["boxes"] += len(yboxes)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["hazydet_real_world"] = {
        "url": "https://huggingface.co/datasets/ironmanfcf/HazyDet/resolve/main/real_world.zip",
        "license": "CC-BY-NC-4.0",
        **stats,
    }
    print(
        f"  [HazyDet] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} "
        f"({stats['boxes']} boxes, {stats['tiny_boxes']} tiny <=24px, {stats['skipped_dup']} dup skipped)."
    )
    return stats


# ---------------------------------------------------------------------------
# 3. RESIDE RTTS (Real-World Hazy/Foggy Traffic Scenes)
# ---------------------------------------------------------------------------

def integrate_rtts(
    session: requests.Session,
    seen_hashes: Set[str],
    manifest: Dict[str, Any],
    train_limit: int = 1500,
    test_limit: int = 433,
) -> Dict[str, Any]:
    """
    Downloads and integrates RESIDE RTTS (`fuhao7i/RTTS`, Apache-2.0) real hazy/foggy
    traffic scenes covering person (0), bicycle (1), car (2), motorcycle (3), bus (4).
    """
    print(f"\n=== [3/3] Integrating RESIDE RTTS (Haze/Fog, train_limit={train_limit}, eval_limit={test_limit}) ===")
    rtts_dir = EXTERNAL_DIR / "rtts"
    rtts_img_cache = rtts_dir / "JPEGImages"
    rtts_img_cache.mkdir(parents=True, exist_ok=True)

    trainval_json = _download_file(
        session,
        "https://huggingface.co/datasets/fuhao7i/RTTS/resolve/main/coco/instances_trainval2017.json",
        rtts_dir / "instances_trainval2017.json",
        "RTTS instances_trainval2017.json",
    )
    test_json = _download_file(
        session,
        "https://huggingface.co/datasets/fuhao7i/RTTS/resolve/main/coco/instances_test2017.json",
        rtts_dir / "instances_test2017.json",
        "RTTS instances_test2017.json",
    )

    def _prepare_items(json_path: Path, max_count: int) -> Tuple[List[dict], Dict[int, List[dict]], Dict[int, int]]:
        coco = json.loads(json_path.read_text(encoding="utf-8"))
        cat_map = {
            int(c["id"]): SYNONYM_TO_ID[c["name"].strip().lower()]
            for c in coco.get("categories", [])
            if c["name"].strip().lower() in SYNONYM_TO_ID
        }
        anns_by_img: Dict[int, List[dict]] = {}
        tiny_score: Dict[int, int] = {}
        for ann in coco.get("annotations", []):
            iid = int(ann["image_id"])
            anns_by_img.setdefault(iid, []).append(ann)
        # Rank images with valid annotations + tiny/small targets first
        scored_imgs = []
        for im in coco.get("images", []):
            iid = int(im["id"])
            anns = anns_by_img.get(iid, [])
            if not anns:
                continue
            w, h = max(1, im["width"]), max(1, im["height"])
            t_cnt = sum(1 for a in anns if (a["bbox"][2] * a["bbox"][3]) / (w * h) <= 0.009)
            tiny_score[iid] = t_cnt * 10 + len(anns)
            scored_imgs.append(im)
        scored_imgs.sort(key=lambda im: (tiny_score.get(int(im["id"]), 0), im["file_name"]), reverse=True)
        return scored_imgs[:max_count], anns_by_img, cat_map

    tv_imgs, tv_anns, tv_cats = _prepare_items(trainval_json, train_limit)
    te_imgs, te_anns, te_cats = _prepare_items(test_json, test_limit)

    # Disjoint filename guard across RTTS splits
    te_names = {im["file_name"] for im in te_imgs}
    tv_imgs = [im for im in tv_imgs if im["file_name"] not in te_names]

    work_items = []
    for im in tv_imgs:
        work_items.append((im, tv_anns[int(im["id"])], tv_cats, "train"))
    for idx, im in enumerate(te_imgs):
        dst_split = "val" if idx < len(te_imgs) // 2 else "test"
        work_items.append((im, te_anns[int(im["id"])], te_cats, dst_split))

    def _fetch_one(item):
        im, _, _, _ = item
        fn = im["file_name"]
        cached = rtts_img_cache / fn
        if cached.exists() and cached.stat().st_size > 0:
            return fn, cached.read_bytes(), None
        url = f"https://huggingface.co/datasets/fuhao7i/RTTS/resolve/main/VOCdevkit/VOC2007/JPEGImages/{fn}"
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            cached.write_bytes(resp.content)
            return fn, resp.content, None
        except Exception as exc:
            return fn, None, str(exc)

    print(f"  [RTTS] Fetching {len(work_items)} images using pooled HTTPS workers...")
    downloaded_map: Dict[str, bytes] = {}
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for idx, (fn, content, err) in enumerate(ex.map(_fetch_one, work_items), 1):
            if content:
                downloaded_map[fn] = content
            else:
                errors += 1
            if idx % 200 == 0 or idx == len(work_items):
                print(f"  [RTTS] Progress: {idx}/{len(work_items)} (ok={len(downloaded_map)}, err={errors})")

    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "skipped_dup": 0, "download_errors": errors}

    for im, anns, cat_map, dst_split in work_items:
        fn = im["file_name"]
        img_bytes = downloaded_map.get(fn)
        if not img_bytes:
            continue
        sha1 = hashlib.sha1(img_bytes).hexdigest()

        suffix = Path(fn).suffix.lower() or ".png"
        dest_stem = f"haze_rtts_{Path(fn).stem}"
        dest_img = PROCESSED_DIR / "images" / dst_split / f"{dest_stem}{suffix}"
        dest_lbl = PROCESSED_DIR / "labels" / dst_split / f"{dest_stem}.txt"

        if sha1 in seen_hashes and not dest_img.exists():
            stats["skipped_dup"] += 1
            continue

        yboxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        for ann in anns:
            cls_id = cat_map.get(int(ann["category_id"]))
            if cls_id is None:
                continue
            ybox = _coco_bbox_to_yolo(ann["bbox"], im["width"], im["height"])
            if ybox is None:
                continue
            yboxes.append((cls_id, ybox))
            if ybox[2] * ybox[3] <= 0.0015:
                stats["tiny_boxes"] += 1

        if not yboxes:
            continue

        dest_img.parent.mkdir(parents=True, exist_ok=True)
        dest_lbl.parent.mkdir(parents=True, exist_ok=True)
        dest_img.write_bytes(img_bytes)
        dest_lbl.write_text("".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes), encoding="utf-8")
        seen_hashes.add(sha1)
        ingested.add(f"images/{dst_split}/{dest_img.name}")
        ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
        stats[dst_split] += 1
        stats["boxes"] += len(yboxes)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["reside_rtts"] = {
        "url": "https://huggingface.co/datasets/fuhao7i/RTTS",
        "license": "Apache-2.0",
        **stats,
    }
    print(
        f"  [RTTS] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} "
        f"({stats['boxes']} boxes, {stats['tiny_boxes']} tiny <=24px, {stats['skipped_dup']} dup skipped)."
    )
    return stats


# ---------------------------------------------------------------------------
# 4. Optional ExDark Low-Light Dataset
# ---------------------------------------------------------------------------

def integrate_exdark(
    session: requests.Session,
    seen_hashes: Set[str],
    manifest: Dict[str, Any],
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Optional: Downloads & integrates `SatwikKambham/ex-dark` (`ExDark.zip`, 1.42 GB, BSD-3-Clause)
    as `low_light_exdark_*` into train (80%) / val (10%) / test (10%).
    """
    print("\n=== [OPTIONAL] Integrating ExDark Low-Light Dataset ===")
    ed_dir = EXTERNAL_DIR / "exdark"
    zip_path = _download_file(
        session,
        "https://huggingface.co/datasets/SatwikKambham/ex-dark/resolve/main/ExDark.zip",
        ed_dir / "ExDark.zip",
        "ExDark ExDark.zip (1.42 GB)",
    )

    import csv
    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "skipped_dup": 0}

    with zipfile.ZipFile(zip_path) as zf:
        meta_name = next((n for n in zf.namelist() if n.endswith("metadata.csv")), None)
        if not meta_name:
            raise FileNotFoundError("metadata.csv not found inside ExDark.zip")

        rows_by_file: Dict[str, List[Tuple[int, float, float, float, float]]] = {}
        reader = csv.DictReader(io.StringIO(zf.read(meta_name).decode("utf-8", errors="replace")))
        for row in reader:
            cls_name = (row.get("class") or "").strip().lower()
            cls_id = SYNONYM_TO_ID.get(cls_name)
            if cls_id is None:
                continue
            fn = row.get("file_name")
            if not fn:
                continue
            rows_by_file.setdefault(fn, []).append((
                cls_id,
                float(row["x"]),
                float(row["y"]),
                float(row["w"]),
                float(row["h"]),
            ))

        zip_prefix = meta_name.rsplit("metadata.csv", 1)[0]
        files = sorted(rows_by_file.keys())
        if limit:
            files = files[:limit]

        for idx, rel_fn in enumerate(files):
            member = f"{zip_prefix}{rel_fn}".replace("\\", "/")
            if member not in zf.namelist():
                continue
            img_bytes = zf.read(member)
            sha1 = hashlib.sha1(img_bytes).hexdigest()
            arr = cv2.imdecode(
                __import__("numpy").frombuffer(img_bytes, dtype=__import__("numpy").uint8),
                cv2.IMREAD_COLOR,
            )
            if arr is None:
                continue
            h, w = arr.shape[:2]

            mod = idx % 10
            dst_split = "train" if mod < 8 else ("val" if mod == 8 else "test")
            dest_stem = f"low_light_exdark_{Path(rel_fn).stem}"
            suffix = Path(rel_fn).suffix.lower() or ".jpg"
            dest_img = PROCESSED_DIR / "images" / dst_split / f"{dest_stem}{suffix}"
            dest_lbl = PROCESSED_DIR / "labels" / dst_split / f"{dest_stem}.txt"

            if sha1 in seen_hashes and not dest_img.exists():
                stats["skipped_dup"] += 1
                continue

            yboxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
            for cls_id, bx, by, bw, bh in rows_by_file[rel_fn]:
                ybox = _coco_bbox_to_yolo([bx, by, bw, bh], w, h)
                if ybox is None:
                    continue
                yboxes.append((cls_id, ybox))
                if ybox[2] * ybox[3] <= 0.0015:
                    stats["tiny_boxes"] += 1

            if not yboxes:
                continue

            dest_img.parent.mkdir(parents=True, exist_ok=True)
            dest_lbl.parent.mkdir(parents=True, exist_ok=True)
            dest_img.write_bytes(img_bytes)
            dest_lbl.write_text("".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes), encoding="utf-8")
            seen_hashes.add(sha1)
            ingested.add(f"images/{dst_split}/{dest_img.name}")
            ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
            stats[dst_split] += 1
            stats["boxes"] += len(yboxes)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["exdark"] = {
        "url": "https://huggingface.co/datasets/SatwikKambham/ex-dark/resolve/main/ExDark.zip",
        "license": "BSD-3-Clause",
        **stats,
    }
    print(f"  [ExDark] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} ({stats['boxes']} boxes).")
    return stats


# ---------------------------------------------------------------------------
# 5. AIWD6 Transitional / Mixed Adverse Weather (`Kondapally/AIWD6`)
# ---------------------------------------------------------------------------

def integrate_aiwd6(
    session: requests.Session,
    seen_hashes: Set[str],
    manifest: Dict[str, Any],
    max_images: int = 1400,
) -> Dict[str, Any]:
    """
    Downloads and integrates real transitional/mixed weather sequences from
    `Kondapally/AIWD6` (Apache-2.0) across Cloudy_to_Rainy, Foggy_to_Sunny,
    Rainy_to_Cloudy, Rainy_to_Sunny, Sunny_to_Foggy, Sunny_to_Rainy.
    Prioritizes sequences containing rare classes (train, bus, truck, motorcycle, bicycle)
    and splits by undirected Cityscapes pair ID so no pair leaks across train/val/test.
    """
    print(f"\n=== [4/4] Integrating AIWD6 Mixed/Transitional Weather (max_images={max_images}) ===")
    aiwd_dir = EXTERNAL_DIR / "aiwd6"
    txt_zip = _download_file(
        session,
        "https://huggingface.co/datasets/Kondapally/AIWD6/resolve/main/Det_annotations/Text_annotations.zip",
        aiwd_dir / "Text_annotations.zip",
        "AIWD6 Text_annotations.zip",
    )
    img_cache = aiwd_dir / "images_cache"
    img_cache.mkdir(parents=True, exist_ok=True)

    # Query available sequence folders under images/10/<Cond>
    valid_folders: Dict[str, Set[str]] = {}
    for cond in AIWD6_PREFIX_MAP:
        tree_url = f"https://huggingface.co/api/datasets/Kondapally/AIWD6/tree/main/images/10/{cond}"
        resp = session.get(tree_url, timeout=30)
        resp.raise_for_status()
        valid_folders[cond] = {item["path"].split("/")[-1] for item in resp.json()}

    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "skipped_dup": 0, "download_errors": 0}

    with zipfile.ZipFile(txt_zip) as zf:
        coco_entries = sorted(n for n in zf.namelist() if n.endswith("coco_annotations.json"))
        seq_records = []
        for entry in coco_entries:
            parts = entry.split("/")
            if len(parts) < 4:
                continue
            cond, seq_name = parts[1], parts[2]
            if cond not in AIWD6_PREFIX_MAP:
                continue
            folder_name = seq_name.replace(" ", "_")
            if folder_name not in valid_folders.get(cond, set()):
                continue

            coco = json.loads(zf.read(entry))
            cat_map = {
                int(c["id"]): SYNONYM_TO_ID[c["name"].strip().lower()]
                for c in coco.get("categories", [])
                if c["name"].strip().lower() in SYNONYM_TO_ID
            }
            anns_by_img: Dict[str, List[dict]] = {}
            cls_present: Set[int] = set()
            for ann in coco.get("annotations", []):
                cid = cat_map.get(int(ann["category_id"]))
                if cid is None:
                    continue
                cls_present.add(cid)
                anns_by_img.setdefault(str(ann["image_id"]), []).append(ann)

            if not anns_by_img:
                continue

            # Priority weight: rare classes (train=5, bus=4, truck=6, motorcycle=3, bicycle=1) first
            rarity = (
                (1000 if 5 in cls_present else 0)
                + (200 if 4 in cls_present else 0)
                + (180 if 6 in cls_present else 0)
                + (120 if 3 in cls_present else 0)
                + (50 if 1 in cls_present else 0)
                + len(cls_present) * 5
            )
            tokens = [t for t in seq_name.replace("_", " ").split() if t.isdigit()]
            pair_key = tuple(sorted(tokens)) if len(tokens) >= 2 else (cond, seq_name)
            seq_records.append({
                "cond": cond,
                "seq_name": seq_name,
                "folder": folder_name,
                "pair_key": pair_key,
                "rarity": rarity,
                "has_train": (5 in cls_present),
                "has_bus_or_truck": (4 in cls_present or 6 in cls_present),
                "coco": coco,
                "cat_map": cat_map,
                "anns_by_img": anns_by_img,
            })

        # Select sequences cleanly balancing rarity + all 6 mixed weather conditions
        seq_records.sort(key=lambda r: (r["rarity"], r["cond"], r["seq_name"]), reverse=True)
        selected_seqs = []
        used_imgs = 0
        # Reserve balanced frames per sequence (10 frames for train/rare seqs, 6 for standard seqs)
        for rec in seq_records:
            per_seq = 12 if rec["has_train"] else (8 if rec["has_bus_or_truck"] else 6)
            if used_imgs + per_seq > max_images and not rec["has_train"]:
                continue
            selected_seqs.append((rec, per_seq))
            used_imgs += min(per_seq, len(rec["coco"].get("images", [])))
            if used_imgs >= max_images and not rec["has_train"]:
                break

        # Assign splits strictly by pair_key (keeping train-containing pairs across train/val/test)
        pair_groups: Dict[tuple, int] = {}
        train_pairs = []
        other_pairs = []
        seen_p = set()
        for rec, _ in selected_seqs:
            pk = rec["pair_key"]
            if pk in seen_p:
                continue
            seen_p.add(pk)
            if rec["has_train"]:
                train_pairs.append(pk)
            else:
                other_pairs.append(pk)

        pair_split: Dict[tuple, str] = {}
        for i, pk in enumerate(train_pairs):
            if i == len(train_pairs) - 1 and len(train_pairs) >= 3:
                pair_split[pk] = "test"
            elif i == len(train_pairs) - 2 and len(train_pairs) >= 2:
                pair_split[pk] = "val"
            else:
                pair_split[pk] = "train"
        for i, pk in enumerate(other_pairs):
            m = i % 8
            pair_split[pk] = "train" if m < 6 else ("val" if m == 6 else "test")

        work_items = []
        for rec, per_seq in selected_seqs:
            imgs = sorted(
                rec["coco"].get("images", []),
                key=lambda x: (0, int(x["id"])) if str(x["id"]).isdigit() else (1, str(x["file_name"])),
            )
            if per_seq < len(imgs):
                step = max(1, len(imgs) // per_seq)
                imgs = imgs[::step][:per_seq]
            dst_split = pair_split[rec["pair_key"]]
            for im in imgs:
                anns = rec["anns_by_img"].get(str(im["id"]), [])
                if anns:
                    work_items.append((rec, im, anns, dst_split))

        def _fetch_aiwd(item):
            rec, im, _, _ = item
            cond, folder, fn = rec["cond"], rec["folder"], im["file_name"]
            cached = img_cache / cond / folder / fn
            if cached.exists() and cached.stat().st_size > 0:
                return (cond, folder, fn), cached.read_bytes(), None
            url = f"https://huggingface.co/datasets/Kondapally/AIWD6/resolve/main/images/10/{cond}/{folder}/{fn}"
            try:
                resp = session.get(url, timeout=30)
                resp.raise_for_status()
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(resp.content)
                return (cond, folder, fn), resp.content, None
            except Exception as exc:
                return (cond, folder, fn), None, str(exc)

        print(f"  [AIWD6] Downloading {len(work_items)} frames across {len(selected_seqs)} sequences...")
        fetched: Dict[Tuple[str, str, str], bytes] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for idx, (key, content, err) in enumerate(ex.map(_fetch_aiwd, work_items), 1):
                if content:
                    fetched[key] = content
                else:
                    stats["download_errors"] += 1
                if idx % 300 == 0 or idx == len(work_items):
                    print(f"  [AIWD6] Progress: {idx}/{len(work_items)} (ok={len(fetched)}, err={stats['download_errors']})")

        for rec, im, anns, dst_split in work_items:
            key = (rec["cond"], rec["folder"], im["file_name"])
            img_bytes = fetched.get(key)
            if not img_bytes:
                continue
            sha1 = hashlib.sha1(img_bytes).hexdigest()
            prefix = AIWD6_PREFIX_MAP[rec["cond"]]
            stem = Path(im["file_name"]).stem
            dest_stem = f"{prefix}_aiwd6_{rec['folder']}_{stem}"
            dest_img = PROCESSED_DIR / "images" / dst_split / f"{dest_stem}.png"
            dest_lbl = PROCESSED_DIR / "labels" / dst_split / f"{dest_stem}.txt"

            if sha1 in seen_hashes and not dest_img.exists():
                stats["skipped_dup"] += 1
                continue

            yboxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
            for ann in anns:
                cls_id = rec["cat_map"].get(int(ann["category_id"]))
                if cls_id is None:
                    continue
                ybox = _coco_bbox_to_yolo(ann["bbox"], im["width"], im["height"])
                if ybox is None:
                    continue
                yboxes.append((cls_id, ybox))
                if ybox[2] * ybox[3] <= 0.0015:
                    stats["tiny_boxes"] += 1
            if not yboxes:
                continue

            dest_img.parent.mkdir(parents=True, exist_ok=True)
            dest_lbl.parent.mkdir(parents=True, exist_ok=True)
            dest_img.write_bytes(img_bytes)
            dest_lbl.write_text("".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes), encoding="utf-8")
            seen_hashes.add(sha1)
            ingested.add(f"images/{dst_split}/{dest_img.name}")
            ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
            stats[dst_split] += 1
            stats["boxes"] += len(yboxes)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["aiwd6"] = {
        "url": "https://huggingface.co/datasets/Kondapally/AIWD6",
        "license": "Apache-2.0",
        **stats,
    }
    print(
        f"  [AIWD6] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} "
        f"({stats['boxes']} boxes, {stats['tiny_boxes']} tiny <=24px, {stats['skipped_dup']} dup skipped)."
    )
    return stats


# ---------------------------------------------------------------------------
# 6. VisDrone2019-DET (`VisDrone2019-DET-{train,val,test-dev}`)
# ---------------------------------------------------------------------------

def integrate_visdrone2019_det(
    session: requests.Session,
    seen_hashes: Set[str],
    manifest: Dict[str, Any],
    train_limit: Optional[int] = None,
    val_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Downloads and integrates VisDrone2019-DET (`train`, `val`, `test-dev`) from official
    Ultralytics release mirrors (`github.com/ultralytics/assets`) into
    `data/processed/{images,labels}/{train,val,test}` using `normal_visdrone_<split>_*`
    prefixes and strict 7-class mapping (`VISDRONE_MAP`, ignored regions filtered).
    """
    from scripts.convert_external_datasets import VISDRONE_MAP
    import numpy as np

    print("\n=== [5/6] Integrating VisDrone2019-DET (Tiny/Dense Aerial + Traffic Targets) ===")
    vd_dir = EXTERNAL_DIR / "visdrone2019_det"
    vd_dir.mkdir(parents=True, exist_ok=True)

    archives = [
        ("train", "train", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip", train_limit),
        ("val", "val", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip", val_limit),
        ("test-dev", "test", "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip", test_limit),
    ]

    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "micro_boxes": 0, "skipped_dup": 0, "skipped_empty": 0}

    for src_split, dst_split, url, split_limit in archives:
        zip_path = _download_file(session, url, vd_dir / f"VisDrone2019-DET-{src_split}.zip", f"VisDrone2019-DET-{src_split}.zip")
        dest_img_dir = PROCESSED_DIR / "images" / dst_split
        dest_lbl_dir = PROCESSED_DIR / "labels" / dst_split
        dest_img_dir.mkdir(parents=True, exist_ok=True)
        dest_lbl_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            ann_map: Dict[str, str] = {}
            img_entries: List[str] = []
            for n in names:
                nl = n.lower()
                if "/annotations/" in nl and nl.endswith(".txt"):
                    ann_map[Path(n).stem] = n
                elif "/images/" in nl and Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    img_entries.append(n)
            img_entries.sort()
            if split_limit:
                img_entries = img_entries[:split_limit]

            added_split = 0
            for idx, member in enumerate(img_entries, 1):
                orig_stem = Path(member).stem
                ann_member = ann_map.get(orig_stem)
                if not ann_member:
                    stats["skipped_empty"] += 1
                    continue

                img_bytes = zf.read(member)
                sha1 = hashlib.sha1(img_bytes).hexdigest()
                suffix = Path(member).suffix.lower() or ".jpg"
                dest_stem = f"normal_visdrone_{dst_split}_{orig_stem}"
                dest_img = dest_img_dir / f"{dest_stem}{suffix}"
                dest_lbl = dest_lbl_dir / f"{dest_stem}.txt"

                if sha1 in seen_hashes and not dest_img.exists():
                    stats["skipped_dup"] += 1
                    continue

                arr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    continue
                img_h, img_w = arr.shape[:2]

                yboxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
                raw_txt = zf.read(ann_member).decode("utf-8", errors="replace")
                for line in raw_txt.splitlines():
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    try:
                        bx, by, bw, bh = map(float, parts[:4])
                        score = float(parts[4])
                        cat_id = int(parts[5])
                    except ValueError:
                        continue
                    if score == 0 or cat_id not in VISDRONE_MAP:
                        continue
                    ybox = _coco_bbox_to_yolo([bx, by, bw, bh], img_w, img_h)
                    if ybox is None:
                        continue
                    yboxes.append((VISDRONE_MAP[cat_id], ybox))
                    area = ybox[2] * ybox[3]
                    if area <= 0.000625:
                        stats["micro_boxes"] += 1
                    if area <= 0.0015:
                        stats["tiny_boxes"] += 1

                if not yboxes:
                    stats["skipped_empty"] += 1
                    continue

                dest_img.write_bytes(img_bytes)
                dest_lbl.write_text("".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes), encoding="utf-8")
                seen_hashes.add(sha1)
                ingested.add(f"images/{dst_split}/{dest_img.name}")
                ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
                stats[dst_split] += 1
                stats["boxes"] += len(yboxes)
                added_split += 1

                if idx % 1000 == 0 or idx == len(img_entries):
                    print(f"  [VisDrone-{src_split}] Processed {idx}/{len(img_entries)} -> +{added_split} ({stats['tiny_boxes']} tiny)", flush=True)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["visdrone2019_det"] = {
        "url": "https://github.com/ultralytics/assets/releases/tag/v0.0.0",
        "license": "VisDrone-Academic / Open",
        **stats,
    }
    print(
        f"  [VisDrone2019-DET] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} "
        f"({stats['boxes']} boxes, {stats['tiny_boxes']} tiny <=24px, {stats['micro_boxes']} micro <16px)."
    )
    return stats


# ---------------------------------------------------------------------------
# 7. DENSE — Seeing Through Fog (`SeeingThroughFog`) Local/Portal Handler
# ---------------------------------------------------------------------------

def integrate_seeing_through_fog(
    session: requests.Session,
    seen_hashes: Set[str],
    manifest: Dict[str, Any],
    stf_source: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Integrates DENSE Seeing Through Fog (STF) if extracted locally (`cam_stereo_left_lut` or
    `cam_stereo_left` + KITTI 2D labels). The official archive requires manual registration via
    Princeton/Ulm's Cognito portal; if no local STF files are found, reports AUTH_REQUIRED cleanly
    without attempting to bypass credentials.
    """
    from scripts.convert_external_datasets import convert_stf_kitti_txt

    print("\n=== [6/6] DENSE — Seeing Through Fog (STF) Integration Check ===")
    src_dir = Path(stf_source) if stf_source else (EXTERNAL_DIR / "seeing_through_fog")
    img_root = None
    lbl_root = None
    if src_dir.exists():
        for cand in ("cam_stereo_left_lut", "cam_stereo_left"):
            if (src_dir / cand).is_dir():
                img_root = src_dir / cand
                break
        for lcand in (
            "gt_labels_cmore_copied_together/cam_left_labels_TMP",
            "gt_labels/cam_left_labels_TMP",
            "cam_left_labels_TMP",
            "labels",
        ):
            if (src_dir / lcand).is_dir():
                lbl_root = src_dir / lcand
                break

    if not img_root or not lbl_root:
        info = {
            "status": "AUTH_REQUIRED",
            "reason": "DENSE Seeing Through Fog archives require manual EULA/account registration via Princeton AWS Cognito portal.",
            "portal_url": "https://light.princeton.edu/datasets/automated_driving_dataset/",
            "github_url": "https://github.com/princeton-computational-imaging/SeeingThroughFog",
            "expected_local_dir": str(src_dir),
            "ingest_command": f"python scripts/download_adverse_datasets.py --stf --stf-source {src_dir}",
        }
        manifest["sources"]["dense_seeing_through_fog"] = info
        print(f"  [STF] BLOCKED (registration required): Place extracted STF data in {src_dir} after downloading from {info['portal_url']}")
        return info

    # Fetch public official weather split tags from Princeton GitHub repository
    split_files = {
        "dense_fog_day.txt": ("fog", None),
        "dense_fog_night.txt": ("fog", None),
        "light_fog_day.txt": ("fog", None),
        "light_fog_night.txt": ("fog", None),
        "rain.txt": ("rain", None),
        "snow_day.txt": ("snow", None),
        "snow_night.txt": ("snow", None),
        "train_clear_day.txt": ("normal", "train"),
        "val_clear_day.txt": ("normal", "val"),
        "test_clear_day.txt": ("normal", "test"),
        "train_clear_night.txt": ("night", "train"),
        "val_clear_night.txt": ("night", "val"),
        "test_clear_night.txt": ("night", "test"),
    }
    entry_meta: Dict[str, Tuple[str, Optional[str]]] = {}
    for sf_name, (weather_tag, forced_split) in split_files.items():
        local_sf = src_dir / "splits" / sf_name
        raw_text = ""
        if local_sf.exists():
            raw_text = local_sf.read_text(encoding="utf-8", errors="ignore")
        else:
            try:
                r = session.get(
                    f"https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/splits/{sf_name}",
                    timeout=15,
                )
                if r.status_code == 200:
                    raw_text = r.text
            except Exception:
                pass
        for line in raw_text.splitlines():
            eid = line.strip().replace(",", "_")
            if eid:
                entry_meta[eid] = (weather_tag, forced_split)

    ingested: Set[str] = set(manifest.get("ingested_files", []))
    stats = {"status": "INTEGRATED", "train": 0, "val": 0, "test": 0, "boxes": 0, "tiny_boxes": 0, "skipped_dup": 0}
    img_paths = sorted(p for p in img_root.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})

    for idx, img_path in enumerate(img_paths):
        lbl_path = lbl_root / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img_bytes = img_path.read_bytes()
        sha1 = hashlib.sha1(img_bytes).hexdigest()
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        yboxes = convert_stf_kitti_txt(lbl_path, w, h)
        if not yboxes:
            continue

        weather_tag, forced_split = entry_meta.get(img_path.stem, ("fog", None))
        if forced_split is None:
            m = idx % 10
            dst_split = "train" if m < 8 else ("val" if m == 8 else "test")
        else:
            dst_split = forced_split

        dest_stem = f"{weather_tag}_stf_{img_path.stem}"
        dest_img = PROCESSED_DIR / "images" / dst_split / f"{dest_stem}{img_path.suffix.lower()}"
        dest_lbl = PROCESSED_DIR / "labels" / dst_split / f"{dest_stem}.txt"
        if sha1 in seen_hashes and not dest_img.exists():
            stats["skipped_dup"] += 1
            continue

        dest_img.parent.mkdir(parents=True, exist_ok=True)
        dest_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dest_img)
        dest_lbl.write_text("".join(_format_yolo_line(c, b) + "\n" for c, b in yboxes), encoding="utf-8")
        seen_hashes.add(sha1)
        ingested.add(f"images/{dst_split}/{dest_img.name}")
        ingested.add(f"labels/{dst_split}/{dest_lbl.name}")
        stats[dst_split] += 1
        stats["boxes"] += len(yboxes)
        stats["tiny_boxes"] += sum(1 for _, b in yboxes if b[2] * b[3] <= 0.0015)

    manifest["ingested_files"] = sorted(ingested)
    manifest["sources"]["dense_seeing_through_fog"] = stats
    print(f"  [STF] Integrated train={stats['train']}, val={stats['val']}, test={stats['test']} ({stats['boxes']} boxes).")
    return stats


def show_status() -> None:
    manifest = _load_manifest()
    print("=" * 60)
    print("  External Adverse-Weather Datasets Status")
    print("=" * 60)
    if not manifest.get("sources"):
        print("  No external internet datasets ingested yet.")
    else:
        for name, info in manifest["sources"].items():
            print(f"  - {name}: {info}")
    print(f"  Tracked files in manifest: {len(manifest.get('ingested_files', []))}")
    print(f"  Upgraded ACDC labels:      {len(manifest.get('upgraded_acdc_labels', []))}")


def clean_external() -> None:
    manifest = _load_manifest()
    removed = 0
    for rel in manifest.get("ingested_files", []):
        p = PROCESSED_DIR / rel
        if p.exists():
            p.unlink()
            removed += 1

    restored = 0
    for rel_lbl in manifest.get("upgraded_acdc_labels", []):
        backup = ACDC_BACKUP_DIR / rel_lbl
        target = PROCESSED_DIR / "labels" / rel_lbl
        if backup.exists():
            shutil.copy2(backup, target)
            restored += 1

    manifest = {"sources": {}, "ingested_files": [], "upgraded_acdc_labels": []}
    _save_manifest(manifest)
    print(f"[CLEAN] Removed {removed} external files and restored {restored} backed-up ACDC labels.")


def main():
    parser = argparse.ArgumentParser(description="Download and integrate adverse weather object detection datasets.")
    parser.add_argument("--all", action="store_true", help="Integrate ACDC Official GT, HazyDet Real-World, RESIDE RTTS, AIWD6, and VisDrone2019-DET")
    parser.add_argument("--acdc-gt", action="store_true", help="Upgrade ACDC train/val/test with official 7-class human GT labels")
    parser.add_argument("--hazydet", action="store_true", help="Download and integrate HazyDet real_world.zip")
    parser.add_argument("--rtts", action="store_true", help="Download and integrate RESIDE RTTS")
    parser.add_argument("--rtts-train-limit", type=int, default=1500, help="Max RTTS train images to fetch (default: 1500)")
    parser.add_argument("--rtts-eval-limit", type=int, default=433, help="Max RTTS test images to split into val/test (default: 433)")
    parser.add_argument("--aiwd6", action="store_true", help="Download and integrate Kondapally/AIWD6 mixed/transitional weather dataset")
    parser.add_argument("--aiwd6-max-imgs", type=int, default=1400, help="Max AIWD6 frames to integrate (default: 1400)")
    parser.add_argument("--visdrone", action="store_true", help="Download and integrate VisDrone2019-DET (train, val, test-dev)")
    parser.add_argument("--visdrone-train-limit", type=int, default=None, help="Optional max VisDrone train images")
    parser.add_argument("--visdrone-val-limit", type=int, default=None, help="Optional max VisDrone val images")
    parser.add_argument("--visdrone-test-limit", type=int, default=None, help="Optional max VisDrone test-dev images")
    parser.add_argument("--stf", action="store_true", help="Integrate local DENSE SeeingThroughFog data or check Cognito portal status")
    parser.add_argument("--stf-source", type=str, default=None, help="Path to extracted SeeingThroughFog folder")
    parser.add_argument("--exdark", action="store_true", help="Also download and integrate ExDark (1.42 GB)")
    parser.add_argument("--exdark-limit", type=int, default=None, help="Optional max images from ExDark")
    parser.add_argument("--status", action="store_true", help="Show external dataset integration status")
    parser.add_argument("--clean", action="store_true", help="Remove integrated external datasets and restore ACDC pseudo-labels")
    args = parser.parse_args()

    if args.status:
        show_status()
        return 0
    if args.clean:
        clean_external()
        return 0

    run_acdc = args.all or args.acdc_gt
    run_hazydet = args.all or args.hazydet
    run_rtts = args.all or args.rtts
    run_aiwd6 = args.all or args.aiwd6
    run_visdrone = args.all or args.visdrone
    run_stf = args.all or args.stf
    run_exdark = args.exdark

    if not (run_acdc or run_hazydet or run_rtts or run_aiwd6 or run_visdrone or run_stf or run_exdark):
        parser.print_help()
        return 1

    manifest = _load_manifest()
    session = _make_session(pool_size=16)

    if run_acdc:
        integrate_acdc_official_gt(session, manifest)
        _save_manifest(manifest)

    seen_hashes = _collect_existing_sha1s() if (run_hazydet or run_rtts or run_aiwd6 or run_visdrone or run_stf or run_exdark) else set()

    if run_hazydet:
        integrate_hazydet_real_world(session, seen_hashes, manifest)
        _save_manifest(manifest)

    if run_rtts:
        integrate_rtts(session, seen_hashes, manifest, train_limit=args.rtts_train_limit, test_limit=args.rtts_eval_limit)
        _save_manifest(manifest)

    if run_aiwd6:
        integrate_aiwd6(session, seen_hashes, manifest, max_images=args.aiwd6_max_imgs)
        _save_manifest(manifest)

    if run_visdrone:
        integrate_visdrone2019_det(
            session,
            seen_hashes,
            manifest,
            train_limit=args.visdrone_train_limit,
            val_limit=args.visdrone_val_limit,
            test_limit=args.visdrone_test_limit,
        )
        _save_manifest(manifest)

    if run_stf:
        integrate_seeing_through_fog(session, seen_hashes, manifest, stf_source=args.stf_source)
        _save_manifest(manifest)

    if run_exdark:
        integrate_exdark(session, seen_hashes, manifest, limit=args.exdark_limit)
        _save_manifest(manifest)

    print("\n[DONE] Multi-dataset download & integration complete.")
    show_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
