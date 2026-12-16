#!/usr/bin/env python3
"""
Real evaluation pipeline for the Tiny Object Detection system.

Runs actual model inference on a validation/test split, matches predictions
to ground truth, and computes real metrics. Never fabricates values.

Usage:
    python scripts/evaluate.py --experiment full_model
    python scripts/evaluate.py --model yolov8n.pt --data data/processed --split val
    python scripts/evaluate.py --help

Outputs (written to results/<experiment_name>/):
    metrics.json          — mAP50, mAP50_95, precision, recall, latency, FPS
    tiny_metrics.json     — AP_tiny, AP_small, AP_medium, AP_large
    weather_metrics.json  — per-weather AP + DeltaAP
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.config_loader import (
    TINY_AREA_THRESHOLD, SMALL_AREA_THRESHOLD, MEDIUM_AREA_THRESHOLD,
    get_root,
)
from ml.evaluation.metrics import (
    compute_iou, compute_ap, evaluate_full, evaluate_weather_breakdown,
)
from ml.data.weather_dataset import extract_domain_label, DEFAULT_DOMAIN_MAP

# 7-class mapping for mapping generic COCO models to adverse-weather ground truths
COCO_TO_ACDC_MAP = {
    "person": 0, "pedestrian": 0, "rider": 0, "people": 0, "man": 0, "woman": 0, "child": 0, "walker": 0,
    "bicycle": 1, "bike": 1, "cyclist": 1,
    "car": 2, "automobile": 2, "suv": 2, "van": 2, "pickup": 2, "pickup truck": 2, "sedan": 2,
    "motorcycle": 3, "motorbike": 3, "motor bike": 3, "moped": 3, "motor": 3, "scooter": 3,
    "bus": 4,
    "train": 5,
    "truck": 6, "lorry": 6, "semi": 6, "semi truck": 6,
}


# ─────────────────────────────────────────────────────────────────────────────
# Ground-truth loading
# ─────────────────────────────────────────────────────────────────────────────

def _filter_image_paths(
    img_paths: List[Path],
    include_prefixes: Optional[List[str]] = None,
    exclude_prefixes: Optional[List[str]] = None,
) -> List[Path]:
    out = []
    inc = [p.lower() for p in (include_prefixes or []) if p]
    exc = [p.lower() for p in (exclude_prefixes or []) if p]
    for p in img_paths:
        low = p.stem.lower()
        if inc and not any(low.startswith(pref) for pref in inc):
            continue
        if exc and any(low.startswith(pref) for pref in exc):
            continue
        out.append(p)
    return out


def load_ground_truths(
    labels_dir: Path,
    images_dir: Path,
    include_prefixes: Optional[List[str]] = None,
    exclude_prefixes: Optional[List[str]] = None,
) -> Dict[str, List[Dict]]:
    """
    Load YOLO-format ground-truth labels for all images in images_dir.

    Returns:
        {image_stem: [{"bbox": [x1,y1,x2,y2], "class_id": int, "area_ratio": float}]}

    YOLO label format: class_id cx cy w h (all normalized 0..1)
    Bboxes are converted to [x1,y1,x2,y2] in absolute pixel space
    (image dimensions assumed 1×1 if not provided — use area_ratio for size eval).
    """
    gts: Dict[str, List[Dict]] = {}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_paths = _filter_image_paths(
        sorted([p for p in images_dir.iterdir() if p.suffix.lower() in image_exts]),
        include_prefixes=include_prefixes,
        exclude_prefixes=exclude_prefixes,
    )

    for img_path in img_paths:
        lbl_path = labels_dir / (img_path.stem + ".txt")
        stem     = img_path.stem

        # Get image size for area calculation
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        dets = []
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            try:
                raw = np.loadtxt(str(lbl_path), ndmin=2, dtype=np.float32)
                for row in raw:
                    if len(row) < 5:
                        continue
                    cls_id, cx, cy, bw, bh = int(row[0]), *map(float, row[1:5])
                    # Convert to absolute [x1,y1,x2,y2]
                    x1 = (cx - bw / 2) * img_w
                    y1 = (cy - bh / 2) * img_h
                    x2 = (cx + bw / 2) * img_w
                    y2 = (cy + bh / 2) * img_h
                    area_ratio = bw * bh   # normalized area
                    dets.append({
                        "bbox":       [x1, y1, x2, y2],
                        "class_id":   cls_id,
                        "area_ratio": float(area_ratio),
                        "weather":    extract_domain_label(img_path.name, DEFAULT_DOMAIN_MAP,
                                                           default=-1),
                    })
            except Exception:
                pass
        gts[stem] = dets

    return gts


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference_on_dataset(
    model_path: str,
    images_dir: Path,
    conf_thresh: float = 0.25,
    iou_thresh:  float = 0.45,
    image_size:  int   = 640,
    device:      str   = "cpu",
    enhance_images: bool = False,
    include_prefixes: Optional[List[str]] = None,
    exclude_prefixes: Optional[List[str]] = None,
) -> Tuple[Dict[str, List[Dict]], float, float]:
    """
    Run YOLO inference on all images in images_dir.

    Returns:
        preds:      {image_stem: [{"bbox":[x1,y1,x2,y2], "confidence":f, "class_id":int, "area_ratio":f}]}
        latency_ms: mean inference latency per image (ms)
        fps:        frames per second
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise RuntimeError("ultralytics required: pip install ultralytics")

    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        is_research = isinstance(ckpt, dict) and "model_spec" in ckpt
    except Exception:
        ckpt = None
        is_research = False

    rm = None
    if is_research:
        from ml.models.research_model import ResearchDetector, apply_detect_cls_width
        model = YOLO(ckpt["model_spec"])
        target_nc = ckpt.get("nc")
        if target_nc and hasattr(model.model, "yaml") and getattr(model.model.model[-1], "nc", None) != int(target_nc):
            from ultralytics.nn.tasks import DetectionModel
            ycfg = dict(model.model.yaml)
            ycfg["nc"] = int(target_nc)
            model.model = DetectionModel(ycfg, ch=3, nc=int(target_nc), verbose=False)
        if ckpt.get("detect_c3"):
            apply_detect_cls_width(model.model, ckpt["detect_c3"])
        if ckpt.get("names"):
            model.model.names = ckpt["names"]
        fusion = ckpt.get("fusion_type", "adaptive" if ckpt.get("bifpn_enabled") else "none")
        spd_enabled = bool(ckpt.get("spd_conv_enabled", True))
        spd_stages = ckpt.get("spd_stages", [1, 3])
        rm = ResearchDetector(
            model,
            fusion_type=fusion,
            spd_conv_enabled=spd_enabled,
            spd_stages=spd_stages,
        )
        rm.load_compatible_state_dict(ckpt["state_dict"])
        rm.eval()
    else:
        model = YOLO(model_path)
        if "-world" in str(model_path).lower():
            cache_pt = Path(get_root()) / "data" / "world_classes_embeddings.pt"
            if cache_pt.exists():
                wdata = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
                model.model.txt_feats = wdata["txt_feats"]
                model.model.model[-1].nc = len(wdata["classes"])
                model.model.names = wdata["classes"]
                print(f"[EVAL] Loaded {len(wdata['classes'])} YOLO-World prompt classes from cache.")

    enhancer = None
    if enhance_images:
        from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer
        enhancer = HighlyEfficientImageEnhancer()
        
    model.to(device)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_paths = _filter_image_paths(
        sorted([p for p in images_dir.iterdir() if p.suffix.lower() in image_exts]),
        include_prefixes=include_prefixes,
        exclude_prefixes=exclude_prefixes,
    )

    if not img_paths:
        return {}, 0.0, 0.0

    preds: Dict[str, List[Dict]] = {}
    latencies: List[float] = []

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            preds[img_path.stem] = []
            continue

        img_h, img_w = img.shape[:2]
        if enhancer is not None:
            img = enhancer.enhance(img, mode="auto", weather="auto", filename_hint=img_path.name)

        t0 = time.perf_counter()
        results = model(
            img, conf=conf_thresh, iou=iou_thresh,
            imgsz=image_size, device=device, verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        dets: List[Dict] = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf    = float(box.conf[0])
                cls_id  = int(box.cls[0])

                # If evaluating a generic 80-class COCO model, map names to 7-class ground truths
                if (not is_research) and hasattr(model, "names") and len(model.names) > 7:
                    raw_name = model.names.get(cls_id, "").lower() if isinstance(model.names, dict) else (model.names[cls_id].lower() if cls_id < len(model.names) else "")
                    mapped = COCO_TO_ACDC_MAP.get(raw_name)
                    if mapped is None:
                        for k, v in COCO_TO_ACDC_MAP.items():
                            if k in raw_name:
                                mapped = v
                                break
                    if mapped is None:
                        continue
                    cls_id = mapped

                bw  = (x2 - x1) / img_w
                bh  = (y2 - y1) / img_h
                area_ratio = bw * bh
                dets.append({
                    "bbox":       [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id":   cls_id,
                    "area_ratio": area_ratio,
                    "weather":    extract_domain_label(img_path.name, DEFAULT_DOMAIN_MAP, -1),
                })
        preds[img_path.stem] = dets

    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    fps      = 1000.0 / mean_lat if mean_lat > 0 else 0.0
    return preds, mean_lat, fps


# ─────────────────────────────────────────────────────────────────────────────
# Metrics computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_precision_recall(
    all_preds: Dict[str, List[Dict]],
    all_gts:   Dict[str, List[Dict]],
    iou_thresh: float = 0.5,
) -> Tuple[float, float]:
    """Compute global precision and recall across images using per-image matching."""
    from ml.evaluation.metrics import match_dataset_predictions
    tp, fp, num_gt = match_dataset_predictions(all_preds, all_gts, iou_thresh)
    tp_sum = float(np.sum(tp))
    fp_sum = float(np.sum(fp))
    precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    recall    = tp_sum / num_gt            if num_gt > 0              else 0.0
    return round(precision, 4), round(recall, 4)


def run_evaluation(
    model_path:  str,
    images_dir:  Path,
    labels_dir:  Path,
    conf_thresh: float = 0.25,
    iou_thresh:  float = 0.45,
    image_size:  int   = 640,
    device:      str   = "cpu",
    seen_domains: Optional[List[str]] = None,
    unseen_domains: Optional[List[str]] = None,
    compound_domains: Optional[List[str]] = None,
    enhance_images: bool = False,
    include_prefixes: Optional[List[str]] = None,
    exclude_prefixes: Optional[List[str]] = None,
) -> Dict:
    """
    Full evaluation pipeline:
        model → inference → GT matching → metrics

    Returns dict with all metrics, or {"status": "NOT_EVALUATED", "reason": ...}
    if the dataset or model is unavailable.
    """
    from configs.config_loader import cfg
    weather_cfg = getattr(cfg.dataset, "weather", None)
    seen_domains     = seen_domains     or (getattr(weather_cfg, "source", None) if weather_cfg else ["normal", "rain", "fog", "snow", "night"])
    unseen_domains   = unseen_domains   or (getattr(weather_cfg, "unseen", None) if weather_cfg else ["low_light"])
    compound_domains = compound_domains or (getattr(weather_cfg, "compound", None) if weather_cfg else [])

    # Checks
    if not Path(model_path).exists():
        return {"status": "NOT_EVALUATED",
                "reason": f"Model not found: {model_path}"}
    if not images_dir.exists():
        return {"status": "NOT_EVALUATED",
                "reason": f"Images not found: {images_dir}"}
    if not labels_dir.exists():
        return {"status": "NOT_EVALUATED",
                "reason": f"Labels not found: {labels_dir}"}

    print(f"[EVAL] Model:  {model_path}")
    print(f"[EVAL] Images: {images_dir}")
    print(f"[EVAL] Labels: {labels_dir}")

    # 1. Inference
    print("[EVAL] Running inference...")
    preds, lat_ms, fps = run_inference_on_dataset(
        model_path, images_dir, conf_thresh, iou_thresh, image_size, device,
        enhance_images=enhance_images,
        include_prefixes=include_prefixes,
        exclude_prefixes=exclude_prefixes,
    )
    print(f"[EVAL] Inference: {len(preds)} images, {lat_ms:.1f} ms/img, {fps:.1f} FPS")

    # 2. Ground truths
    print("[EVAL] Loading ground truths...")
    gts = load_ground_truths(
        labels_dir,
        images_dir,
        include_prefixes=include_prefixes,
        exclude_prefixes=exclude_prefixes,
    )

    # 3. Core metrics
    print("[EVAL] Computing metrics...")
    iou_thresholds = [round(t, 2) for t in np.arange(0.50, 1.00, 0.05)]
    full = evaluate_full(preds, gts, iou_thresholds)

    precision, recall = compute_precision_recall(preds, gts, iou_thresh=0.5)

    # 4. Weather breakdown (preserve distinct haze, sand, mixed & empty-GT frames)
    weather_map = {}
    known_prefixes = ("fog", "haze", "sand", "rain", "snow", "night", "low_light", "mixed", "normal")
    domain_name_map = {v: k for k, v in DEFAULT_DOMAIN_MAP.items()}
    for stem in gts:
        low = stem.lower()
        matched_cond = next((p for p in known_prefixes if low.startswith(p + "_") or low.startswith(p + "-")), None)
        if matched_cond:
            weather_map[stem] = matched_cond
            continue
        for d in gts[stem]:
            if d.get("weather", -1) >= 0:
                weather_map[stem] = domain_name_map.get(d["weather"], "unknown")
                break
        if stem not in weather_map:
            weather_map[stem] = "unknown"

    weather_result = evaluate_weather_breakdown(preds, gts, weather_map)

    # 5. Compile results
    metrics = {
        "status":          "EVALUATED",
        "model":           str(model_path),
        "num_images":      len(preds),
        "num_predictions": sum(len(d) for d in preds.values()),
        "num_groundtruths": sum(len(d) for d in gts.values()),
        "precision":       precision,
        "recall":          recall,
        "mAP50":           round(full.get("mAP50",    0.0), 4),
        "mAP50_95":        round(full.get("mAP50_95", 0.0), 4),
        "latency_ms":      round(lat_ms, 2),
        "fps":             round(fps, 2),
        "device":          device,
        "conf_thresh":     conf_thresh,
        "iou_thresh":      iou_thresh,
        "image_size":      image_size,
    }

    # 5b. Per-class AP50 breakdown across the 7 canonical classes
    from ml.evaluation.metrics import match_dataset_predictions, compute_ap
    cls_names = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]
    per_class = {}
    for cid, cname in enumerate(cls_names):
        pf = lambda d, c=cid: int(d.get("class_id", -1)) == c
        tp_c, fp_c, n_c = match_dataset_predictions(preds, gts, 0.5, pred_filter=pf, gt_filter=pf)
        per_class[cname] = {"AP50": round(compute_ap(tp_c, fp_c, n_c), 4), "num_gt": int(n_c)}
    metrics["per_class_AP50"] = {k: v["AP50"] for k, v in per_class.items()}
    metrics["per_class_GT"] = {k: v["num_gt"] for k, v in per_class.items()}
    tiny_metrics = {
        "status":           "EVALUATED",
        "AP_micro":         round(full.get("AP_micro",  0.0), 4),
        "AP_tiny":          round(full.get("AP_tiny",   0.0), 4),
        "AP_small":         round(full.get("AP_small",  0.0), 4),
        "AP_medium":        round(full.get("AP_medium", 0.0), 4),
        "AP_large":         round(full.get("AP_large",  0.0), 4),
        "micro_threshold":  0.000625,
        "tiny_threshold":   TINY_AREA_THRESHOLD,
        "small_threshold":  SMALL_AREA_THRESHOLD,
        "medium_threshold": MEDIUM_AREA_THRESHOLD,
    }

    return {
        "metrics":         metrics,
        "tiny_metrics":    tiny_metrics,
        "weather_metrics": weather_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate trained model on a dataset split")
    p.add_argument("--experiment", default="",
                   help="Experiment name (reads results/<name>/checkpoints/best.pt)")
    p.add_argument("--model",      default="",
                   help="Path to YOLO .pt checkpoint (overrides --experiment)")
    p.add_argument("--data",       default="",
                   help="Path to dataset root (data/processed by default)")
    p.add_argument("--split",      default="val",
                   choices=["train", "val", "test"],
                   help="Dataset split to evaluate")
    p.add_argument("--conf",       type=float, default=0.25)
    p.add_argument("--iou",        type=float, default=0.45)
    p.add_argument("--imgsz",      type=int,   default=640)
    p.add_argument("--device",     default="cpu")
    p.add_argument("--enhance",    action="store_true", help="Apply adaptive weather enhancement before evaluation")
    p.add_argument("--include-prefixes", default="", help="Comma-separated filename prefixes to include")
    p.add_argument("--exclude-prefixes", default="", help="Comma-separated filename prefixes to exclude")
    p.add_argument("--out",        default="", help="Output results directory")
    return p.parse_args()


def main():
    args  = parse_args()
    root  = Path(get_root())

    # Resolve model path
    model_path = args.model
    if not model_path and args.experiment:
        ckpt = root / "results" / args.experiment / "checkpoints" / "best.pt"
        if not ckpt.exists():
            # Try Ultralytics nested best
            nested = root / "results" / args.experiment / "checkpoints" / "det_train" / "weights" / "best.pt"
            ckpt = nested if nested.exists() else ckpt
        model_path = str(ckpt)

    if not model_path:
        # Fall back to project model
        for candidate in ["yolov8n.pt", "yolov8s-world.pt"]:
            if (root / candidate).exists():
                model_path = str(root / candidate)
                break

    # Resolve data dir
    data_root = Path(args.data) if args.data else root / "data" / "processed"
    images_dir = data_root / "images" / args.split
    labels_dir = data_root / "labels" / args.split

    # Resolve output dir
    if args.out:
        out_dir = Path(args.out)
    elif args.experiment:
        out_dir = root / "results" / args.experiment
    else:
        out_dir = root / "results" / f"eval_{args.split}_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    inc = [s.strip() for s in args.include_prefixes.split(",") if s.strip()]
    exc = [s.strip() for s in args.exclude_prefixes.split(",") if s.strip()]

    # Run
    result = run_evaluation(
        model_path=model_path,
        images_dir=images_dir,
        labels_dir=labels_dir,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        image_size=args.imgsz,
        device=args.device,
        enhance_images=args.enhance,
        include_prefixes=inc or None,
        exclude_prefixes=exc or None,
    )

    # Write outputs
    metrics    = result.get("metrics",         {"status": "NOT_EVALUATED"})
    tiny       = result.get("tiny_metrics",    {"status": "NOT_EVALUATED"})
    weather    = result.get("weather_metrics", {"status": "NOT_EVALUATED"})

    with open(out_dir / "metrics.json",         "w") as f: json.dump(metrics,  f, indent=2)
    with open(out_dir / "tiny_metrics.json",    "w") as f: json.dump(tiny,     f, indent=2)
    with open(out_dir / "weather_metrics.json", "w") as f: json.dump(weather,  f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print(f"  EVALUATION RESULTS ({args.split} split)")
    print("=" * 60)
    if metrics.get("status") == "EVALUATED":
        print(f"  Images:     {metrics['num_images']}")
        print(f"  Precision:  {metrics['precision']:.4f}")
        print(f"  Recall:     {metrics['recall']:.4f}")
        print(f"  mAP50:      {metrics['mAP50']:.4f}")
        print(f"  mAP50_95:   {metrics['mAP50_95']:.4f}")
        print(f"  AP_tiny:    {tiny.get('AP_tiny', 'N/A')}")
        print(f"  AP_small:   {tiny.get('AP_small', 'N/A')}")
        if metrics.get("per_class_AP50"):
            print(f"  Per-Class:  {metrics['per_class_AP50']}")
        print(f"  Latency:    {metrics['latency_ms']:.1f} ms/img  ({metrics['fps']:.1f} FPS)")
        print(f"  DeltaAP:    {weather.get('delta_AP', 'N/A')}")
    else:
        print(f"  Status: {metrics.get('status', 'NOT_EVALUATED')}")
        print(f"  Reason: {metrics.get('reason', 'unknown')}")
    print("=" * 60)
    print(f"  Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
