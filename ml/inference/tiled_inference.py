"""
ml/inference/tiled_inference.py — Canonical SAHI-style Tiled Inference, Seam-Aware WBF & Semantic NMS.

Shared by MLInferenceService and offline/research evaluators to preserve <16px micro and tiny objects
under adverse weather without tile-boundary fragmentation or redundant NMS duplication.
"""
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2


# Semantic equivalence groups for cross-label deduplication
SEMANTIC_SYNONYMS = [
    {"car", "suv", "pickup truck", "van", "automobile", "sedan", "vehicle"},
    {"truck", "lorry", "semi truck", "tractor trailer"},
    {"motor bike", "motorcycle", "scooter", "moped"},
    {"bicycle", "bike", "cycle"},
    {"person", "man", "woman", "child", "pedestrian", "male", "female"},
    {"shoes", "sneakers", "boots", "sandals", "footwear"},
    {"glasses", "sunglasses", "eyewear"},
    {"watch", "wrist watch", "smart watch"},
    {"mobile phone", "smartphone", "cell phone"},
    {"backpack", "handbag", "purse", "wallet"},
    {"bottle", "water bottle"},
    {"cup", "mug"},
]


def _calc_iou(a: List[float], b: List[float]) -> float:
    """Calculates Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def calculate_ios(box1: List[float], box2: List[float]) -> float:
    """Calculates Intersection over Smaller Area (containment ratio) between two bounding boxes."""
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter_area == 0.0:
        return 0.0
    box1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    box2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    min_area = min(box1_area, box2_area)
    return inter_area / min_area if min_area > 0 else 0.0


calculate_iou = _calc_iou


def _are_synonyms(c1: str, c2: str) -> bool:
    c1, c2 = (c1 or "").lower().strip(), (c2 or "").lower().strip()
    if c1 == c2:
        return True
    for group in SEMANTIC_SYNONYMS:
        if c1 in group and c2 in group:
            return True
    return False


def global_nms(boxes: List[Dict[str, Any]], iou_thresh: float = 0.40) -> List[Dict[str, Any]]:
    """
    Semantic-aware Non-Maximum Suppression:
    1. Deduplicates synonym predictions on the same physical target (e.g. 'car' vs 'pickup truck').
    2. Preserves distinct co-occurring objects (e.g. 'car' behind a 'person', 'person' on 'bicycle').
    3. Strictly protects tiny / small sub-objects inside enclosing objects (area_ratio <= 0.35).
    """
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda b: b["confidence"], reverse=True)
    keep: List[Dict[str, Any]] = []

    while sorted_boxes:
        best = sorted_boxes.pop(0)
        keep.append(best)
        b_x1, b_y1, b_x2, b_y2 = best["bbox_xyxy"]
        b_area = max(1.0, (b_x2 - b_x1) * (b_y2 - b_y1))

        filtered = []
        for box in sorted_boxes:
            bx1, by1, bx2, by2 = box["bbox_xyxy"]
            box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            iou = _calc_iou(best["bbox_xyxy"], box["bbox_xyxy"])

            best_name = best.get("class_name") or str(best.get("class_id", ""))
            box_name = box.get("class_name") or str(box.get("class_id", ""))
            same_cat = (
                (best.get("class_id") is not None and best.get("class_id") == box.get("class_id"))
                or _are_synonyms(best_name, box_name)
            )

            if same_cat:
                if iou < iou_thresh:
                    filtered.append(box)
                continue

            area_ratio = min(b_area, box_area) / max(b_area, box_area)
            if area_ratio <= 0.35:
                filtered.append(box)
                continue

            # Suppress extreme same-box overlap (iou >= 0.85), or lower-confidence cross-class
            # ambiguity (min_conf < 0.45) on nearly identical silhouettes (e.g. blurry distant car vs truck).
            ambiguous_dup = (
                area_ratio > 0.75
                and iou >= 0.72
                and min(best["confidence"], box["confidence"]) < 0.45
            )
            if iou >= 0.85 or ambiguous_dup:
                continue

            filtered.append(box)

        sorted_boxes = filtered

    return keep


def weighted_box_fusion(dets: List[Dict[str, Any]], iou_thresh: float = 0.50, total_views: int = 1) -> List[Dict[str, Any]]:
    """
    Seam-Aware, Synonym-Aware Weighted Box Fusion (WBF) across full-image and tile passes.
    Down-weights partial boxes clipped at internal tile seams when unclipped detections corroborate
    the target, preventing tile boundaries from shrinking fused micro/tiny bounding boxes.
    When `total_views >= 2`, weakly dampens uncorroborated single-pass detections (`len(cluster) == 1`)
    so spurious noise hallucinations appearing in only one pass are suppressed naturally.
    """
    if not dets:
        return []
    sorted_dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []

    while sorted_dets:
        best = sorted_dets.pop(0)
        cluster = [best]
        remaining = []

        best_name = best.get("class_name") or str(best.get("class_id", ""))
        for other in sorted_dets:
            other_name = other.get("class_name") or str(other.get("class_id", ""))
            same_cls = (
                (best.get("class_id") is not None and best.get("class_id") == other.get("class_id"))
                or _are_synonyms(best_name, other_name)
            )
            iou = _calc_iou(best["bbox_xyxy"], other["bbox_xyxy"])
            seam_contained = (
                bool(best.get("_tile_clipped")) != bool(other.get("_tile_clipped"))
                and calculate_ios(best["bbox_xyxy"], other["bbox_xyxy"]) >= 0.70
            )
            if same_cls and (iou >= iou_thresh or seam_contained):
                cluster.append(other)
            else:
                remaining.append(other)

        sorted_dets = remaining

        if len(cluster) == 1:
            clean = cluster[0].copy()
            clean.pop("_tile_clipped", None)
            if total_views >= 2:
                # Single-view uncorroborated detections receive mild damping to curb single-pass artifacts
                clean["confidence"] = round(clean["confidence"] * 0.72, 4)
            kept.append(clean)
        else:
            has_unclipped = any(not c.get("_tile_clipped", False) for c in cluster)
            weights = [
                c["confidence"] * (0.35 if (has_unclipped and c.get("_tile_clipped", False)) else 1.0)
                for c in cluster
            ]
            total_w = max(1e-6, sum(weights))
            fused_box = [0.0, 0.0, 0.0, 0.0]
            for c, w in zip(cluster, weights):
                wn = w / total_w
                for coord_idx in range(4):
                    fused_box[coord_idx] += c["bbox_xyxy"][coord_idx] * wn

            # Prefer the highest-confidence unclipped detection as anchor if available
            unclipped = [c for c in cluster if not c.get("_tile_clipped", False)]
            anchor = max(unclipped or cluster, key=lambda c: c["confidence"])
            best_det = anchor.copy()
            best_det.pop("_tile_clipped", None)
            best_det["bbox_xyxy"] = fused_box
            max_conf = max(c["confidence"] for c in cluster)
            corroboration_boost = min(0.06, 0.025 * (len(cluster) - 1)) * min(1.0, max_conf / 0.35)
            best_det["confidence"] = round(min(0.99, max_conf + corroboration_boost), 4)
            kept.append(best_det)

    return kept


class TiledInferencer:
    """
    SAHI-style overlapping tile slicer for micro & tiny object detection.
    Features salience-protected horizon pruning, adaptive micro-zoom sub-tiling on smaller frames,
    seam-clipping tagging for WBF stitching, and batched execution.
    """

    def __init__(self, tile_size: int = 640, overlap: Optional[float] = None, overlap_ratio: float = 0.20):
        self.tile_size = tile_size
        self.overlap = float(overlap if overlap is not None else overlap_ratio)
        self.overlap_ratio = self.overlap
        self.step = max(1, int(tile_size * (1.0 - self.overlap)))

    def _slice(
        self,
        img: np.ndarray,
        tile_size: Optional[int] = None,
        overlap: Optional[float] = None,
        prune_empty: bool = False,
        adaptive_micro: bool = False,
    ) -> List[Tuple[np.ndarray, int, int]]:
        h, w = img.shape[:2]
        t_sz = int(tile_size or self.tile_size)
        ovlp = float(overlap if overlap is not None else self.overlap)

        # Adaptive micro-zoom: slice smaller frames (e.g. 640p/480p) into ~55% overlapping tiles
        # so sub-16px targets get magnified ~1.8x-2.8x when resized to the detector's 640px input.
        if adaptive_micro and min(h, w) >= 256 and (h <= t_sz and w <= t_sz or min(h, w) <= t_sz):
            t_sz = max(224, min(t_sz, int(min(h, w) * 0.55)))
            ovlp = max(ovlp, 0.28)

        step = max(1, int(t_sz * (1.0 - ovlp)))

        if h <= t_sz and w <= t_sz:
            return []

        tiles: List[Tuple[np.ndarray, int, int]] = []
        y = 0
        while y < h:
            ye = min(y + t_sz, h)
            ys = max(0, ye - t_sz)
            x = 0
            while x < w:
                xe = min(x + t_sz, w)
                xs = max(0, xe - t_sz)
                tile = img[ys:ye, xs:xe]

                if prune_empty:
                    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
                    std_val = float(np.std(gray))
                    lap_val = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                    # Salience protection: preserve foggy sky/horizon tiles containing localized
                    # point-target contrast peaks (tiny drones, birds, traffic lights, distant cars).
                    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                    max_local_diff = float(np.max(np.abs(gray.astype(np.float32) - blurred.astype(np.float32))))
                    has_point_peak = max_local_diff >= 12.0
                    is_empty_tile = (not has_point_peak) and (
                        (ys == 0 and lap_val < 22.0 and std_val < 16.0)
                        or (std_val < 6.5 and lap_val < 15.0)
                    )
                    if is_empty_tile:
                        if xe == w:
                            break
                        x += step
                        continue

                tiles.append((tile, xs, ys))
                if xe == w:
                    break
                x += step
            if ye == h:
                break
            y += step
        return tiles

    def slice_image(self, image: np.ndarray, prune_empty: bool = False) -> List[Tuple[np.ndarray, int, int]]:
        """Legacy helper: returns [(image, 0, 0)] when smaller than tile_size."""
        tiles = self._slice(image, prune_empty=prune_empty)
        return tiles if tiles else [(image, 0, 0)]

    @staticmethod
    def _map_tile_det(
        det: Dict[str, Any],
        xo: int,
        yo: int,
        tile_w: int,
        tile_h: int,
        img_w: int,
        img_h: int,
        seam_margin: float = 6.0,
    ) -> Dict[str, Any]:
        d = det.copy()
        bx = d["bbox_xyxy"]
        touches_internal_seam = (
            (xo > 0 and bx[0] <= seam_margin)
            or (yo > 0 and bx[1] <= seam_margin)
            or ((xo + tile_w) < img_w and bx[2] >= tile_w - seam_margin)
            or ((yo + tile_h) < img_h and bx[3] >= tile_h - seam_margin)
        )
        d["bbox_xyxy"] = [bx[0] + xo, bx[1] + yo, bx[2] + xo, bx[3] + yo]
        if touches_internal_seam:
            d["_tile_clipped"] = True
        return d

    def run(
        self,
        img: np.ndarray,
        model_fn,
        conf: float,
        iou: float,
        tile_size: Optional[int] = None,
        overlap: Optional[float] = None,
        adaptive_micro: bool = False,
        apply_nms: bool = True,
    ) -> List[Dict[str, Any]]:
        tiles = self._slice(img, tile_size=tile_size, overlap=overlap, prune_empty=False, adaptive_micro=adaptive_micro)
        if not tiles:
            return []
        img_h, img_w = img.shape[:2]
        merged = []
        for tile, xo, yo in tiles:
            th, tw = tile.shape[:2]
            for det in model_fn(tile, conf):
                merged.append(self._map_tile_det(det, xo, yo, tw, th, img_w, img_h))
        if not apply_nms:
            return merged
        return global_nms(weighted_box_fusion(merged, iou_thresh=0.50), iou_thresh=iou)

    def run_batched(
        self,
        img: np.ndarray,
        batch_model_fn,
        conf: float,
        iou: float,
        batch_size: int = 4,
        tile_size: Optional[int] = None,
        overlap: Optional[float] = None,
        adaptive_micro: bool = False,
        apply_nms: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Executes batched tiled inference with salience-protected pruning and seam-aware box mapping.
        """
        tiles = self._slice(img, tile_size=tile_size, overlap=overlap, prune_empty=True, adaptive_micro=adaptive_micro)
        if not tiles:
            return []

        img_h, img_w = img.shape[:2]
        merged = []
        for i in range(0, len(tiles), batch_size):
            chunk = tiles[i:i + batch_size]
            batch_imgs = [t[0] for t in chunk]
            batch_dets = batch_model_fn(batch_imgs, conf)
            for (tile_img, xo, yo), dets in zip(chunk, batch_dets):
                th, tw = tile_img.shape[:2]
                for det in dets:
                    merged.append(self._map_tile_det(det, xo, yo, tw, th, img_w, img_h))

        if not apply_nms:
            return merged
        return global_nms(weighted_box_fusion(merged, iou_thresh=0.50), iou_thresh=iou)

    run_tiled_inference = run
    run_batched_inference = run_batched
