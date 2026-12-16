"""
COCO-style evaluation metrics for tiny-object detection.

Computes:
  - mAP50        (mAP at IoU=0.50)
  - mAP50_95     (mAP averaged over IoU 0.50..0.95, step 0.05)
  - AP_tiny      (AP for objects with normalized area <= 0.0015)
  - AP_small     (AP for objects with normalized area <= 0.009)
  - AP_medium    (AP for objects with normalized area <= 0.035)
  - AP_large     (AP for objects with normalized area >  0.035)
  - Per-weather breakdown (if weather labels provided)
  - DeltaAP = AP_seen - AP_unseen

All inputs use normalized bounding-box coordinates [x1, y1, x2, y2]
in absolute pixel space (matching YOLO output), OR normalized area_ratio
fields for size stratification.

Detection dict schema:
  {
    "bbox":         [x1, y1, x2, y2],   # pixel coords
    "confidence":   float,               # 0..1  (predictions only)
    "class_id":     int,
    "area_ratio":   float,               # bbox_area / image_area (normalized)
    "weather":      str,                 # optional, for weather breakdown
  }
"""
import numpy as np
from typing import Dict, List, Optional, Tuple, Any


# Size thresholds (normalized area = bbox_area / image_area)
MICRO_THRESHOLD  = 0.000625  # < 16x16 px in a 640x640 image
TINY_THRESHOLD   = 0.0015    # <= 24x24 px in a 640x640 image
SMALL_THRESHOLD  = 0.009
MEDIUM_THRESHOLD = 0.035


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0.0:
        return 0.0

    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def match_predictions(
    preds: List[Dict],
    gts:   List[Dict],
    iou_thresh: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Match predictions to ground-truth boxes within a single image using vectorized IoU.

    Returns:
        tp:     binary array, 1 if detection is TP
        fp:     binary array, 1 if detection is FP
        num_gt: total number of ground-truth objects
    """
    num_gt = len(gts)
    if not preds:
        return np.array([]), np.array([]), num_gt

    preds = sorted(preds, key=lambda x: x.get("confidence", 0.0), reverse=True)
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    if num_gt == 0:
        fp[:] = 1.0
        return tp, fp, 0

    gt_boxes = np.array([g["bbox"] for g in gts], dtype=np.float32)
    gt_cls = np.array([g.get("class_id", 0) for g in gts], dtype=np.int64)
    gt_areas = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(0.0, gt_boxes[:, 3] - gt_boxes[:, 1])
    matched = np.zeros(num_gt, dtype=bool)
    min_req = iou_thresh - 1e-9

    for i, pred in enumerate(preds):
        px1, py1, px2, py2 = pred["bbox"]
        pcls = pred.get("class_id", 0)
        parea = max(0.0, px2 - px1) * max(0.0, py2 - py1)

        cand = (~matched) & (gt_cls == pcls)
        if not cand.any():
            fp[i] = 1.0
            continue

        ix1 = np.maximum(px1, gt_boxes[:, 0])
        iy1 = np.maximum(py1, gt_boxes[:, 1])
        ix2 = np.minimum(px2, gt_boxes[:, 2])
        iy2 = np.minimum(py2, gt_boxes[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = parea + gt_areas - inter
        ious = np.where(cand & (union > 0), inter / np.maximum(union, 1e-9), 0.0)

        best_j = int(np.argmax(ious))
        if ious[best_j] > min_req:
            tp[i] = 1.0
            matched[best_j] = True
        else:
            fp[i] = 1.0

    return tp, fp, num_gt


def match_dataset_predictions(
    all_preds: Dict[str, List[Dict]],
    all_gts:   Dict[str, List[Dict]],
    iou_thresh: float,
    pred_filter=None,
    gt_filter=None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Per-image prediction matching across a dataset (COCO/VOC standard),
    then globally sorted by confidence for AP / Precision-Recall calculation.
    """
    scored_records: List[Tuple[float, float, float]] = []
    total_gt = 0

    for img_id, raw_gts in all_gts.items():
        img_gts = [g for g in raw_gts if gt_filter(g)] if gt_filter else raw_gts
        raw_preds = all_preds.get(img_id, [])
        img_preds = [p for p in raw_preds if pred_filter(p)] if pred_filter else raw_preds

        total_gt += len(img_gts)
        if not img_preds:
            continue

        img_preds_sorted = sorted(img_preds, key=lambda x: x.get("confidence", 0.0), reverse=True)
        tp, fp, _ = match_predictions(img_preds_sorted, img_gts, iou_thresh)
        for p, t_val, f_val in zip(img_preds_sorted, tp, fp):
            scored_records.append((float(p.get("confidence", 0.0)), float(t_val), float(f_val)))

    if not scored_records:
        return np.array([]), np.array([]), total_gt

    scored_records.sort(key=lambda r: r[0], reverse=True)
    tp_all = np.array([r[1] for r in scored_records], dtype=np.float64)
    fp_all = np.array([r[2] for r in scored_records], dtype=np.float64)
    return tp_all, fp_all, total_gt


def compute_ap(tp: np.ndarray, fp: np.ndarray, num_gt: int) -> float:
    """
    Compute Average Precision using 101-point interpolation (VOC2010+ style).

    Args:
        tp:     binary TP array (sorted by descending confidence)
        fp:     binary FP array
        num_gt: total ground-truth count

    Returns:
        AP in [0, 1]
    """
    if len(tp) == 0 or num_gt == 0:
        return 0.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls    = tp_cum / (num_gt + 1e-9)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-9)

    ap = 0.0
    for t in np.linspace(0, 1, 101):
        mask = recalls >= t
        ap  += (np.max(precisions[mask]) if mask.any() else 0.0) / 101.0

    return float(ap)


def _size_category(area_ratio: float) -> str:
    """Map normalized area ratio to size category."""
    if area_ratio <= TINY_THRESHOLD:   return "tiny"
    if area_ratio <= SMALL_THRESHOLD:  return "small"
    if area_ratio <= MEDIUM_THRESHOLD: return "medium"
    return "large"


def evaluate_full(
    all_preds: Dict[str, List[Dict]],
    all_gts:   Dict[str, List[Dict]],
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Run full evaluation over all images.

    Args:
        all_preds: {image_id: [pred_dicts]}
        all_gts:   {image_id: [gt_dicts]}
        iou_thresholds: list of IoU thresholds (default: 0.5..0.95 step 0.05)

    Returns:
        dict with keys:
          mAP50, mAP50_95,
          AP_tiny, AP_small, AP_medium, AP_large,
          status: "EVALUATED"
    """
    if iou_thresholds is None:
        iou_thresholds = [round(t, 2) for t in np.arange(0.50, 1.00, 0.05)]

    # Flatten count stats
    num_preds_total = sum(len(all_preds.get(img_id, [])) for img_id in all_gts)
    num_gts_total   = sum(len(all_gts[img_id]) for img_id in all_gts)

    result: Dict[str, Any] = {}

    # mAP across IoU thresholds (strictly matched per image)
    aps = []
    for iou_t in iou_thresholds:
        tp, fp, num_gt = match_dataset_predictions(all_preds, all_gts, iou_t)
        aps.append(compute_ap(tp, fp, num_gt))

    result["mAP50"]    = float(aps[0]) if aps else 0.0
    result["mAP50_95"] = float(np.mean(aps)) if aps else 0.0

    # Size-stratified AP using area_ratio field
    for size in ("micro", "tiny", "small", "medium", "large"):
        if size == "micro":
            flt = lambda d: float(d.get("area_ratio", 0.01)) <= MICRO_THRESHOLD
        elif size == "tiny":
            flt = lambda d: float(d.get("area_ratio", 0.01)) <= TINY_THRESHOLD
        else:
            flt = lambda d, s=size: _size_category(float(d.get("area_ratio", 0.01))) == s
        tp, fp, n = match_dataset_predictions(all_preds, all_gts, 0.5, pred_filter=flt, gt_filter=flt)
        result[f"AP_{size}"] = compute_ap(tp, fp, n)

    result["num_predictions"]     = num_preds_total
    result["num_ground_truths"]   = num_gts_total
    result["status"] = "EVALUATED"
    return result


def evaluate_weather_breakdown(
    all_preds: Dict[str, List[Dict]],
    all_gts:   Dict[str, List[Dict]],
    weather_map: Dict[str, str],   # image_id -> weather_condition
    iou_thresh: float = 0.5,
    seen_domains: Optional[List[str]] = None,
    unseen_domains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute per-weather AP (matched per image) and DeltaAP = AP_seen - AP_unseen.
    """
    seen_domains   = seen_domains or ["normal", "rain", "fog", "haze", "sand", "snow"]
    unseen_domains = unseen_domains or ["night", "low_light"]

    per_weather: Dict[str, Any] = {}
    for condition in sorted(set(weather_map.values())):
        img_ids = [iid for iid, w in weather_map.items() if w == condition]
        cond_preds = {iid: all_preds.get(iid, []) for iid in img_ids}
        cond_gts   = {iid: all_gts.get(iid, []) for iid in img_ids}
        tp, fp, n  = match_dataset_predictions(cond_preds, cond_gts, iou_thresh)
        per_weather[condition] = compute_ap(tp, fp, n)

    # DeltaAP
    seen_aps   = [per_weather[d] for d in seen_domains   if d in per_weather]
    unseen_aps = [per_weather[d] for d in unseen_domains if d in per_weather]
    ap_seen    = float(np.mean(seen_aps))   if seen_aps   else None
    ap_unseen  = float(np.mean(unseen_aps)) if unseen_aps else None
    delta_ap   = (ap_seen - ap_unseen)      if (ap_seen is not None and ap_unseen is not None) else None

    return {
        "per_weather": per_weather,
        "AP_seen":     ap_seen,
        "AP_unseen":   ap_unseen,
        "delta_AP":    delta_ap,
        "status":      "EVALUATED",
    }
