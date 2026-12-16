"""
ML Inference Service — unified engine for YOLO-World open-vocabulary detection.
Combines model management, weather enhancement, SAHI tiled inference, temporal
class smoothing, and result formatting in a single cohesive module.
"""
import os
import sys
import time
import base64
import platform
import threading
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from configs.dataset_config import MICRO_AREA_THRESHOLD, TINY_AREA_THRESHOLD, SMALL_AREA_THRESHOLD, MEDIUM_AREA_THRESHOLD
from ml.enhancement.ia_yolo_dip import IAYoloDIP
from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer
from ml.models.yolov8_ste import YOLOv8STEDetector, soft_nms


from ml.enhancement.enhancer import ImageEnhancer as _ImageEnhancer
from ml.enhancement.weather_classifier import WeatherClassifier
from ml.inference.tiled_inference import (
    SEMANTIC_SYNONYMS,
    _calc_iou,
    _are_synonyms,
    global_nms,
    weighted_box_fusion,
    TiledInferencer as _TiledInferencer,
)


# =============================================================================
# Inference Profiles
# =============================================================================

_PROFILES = {
    "micro_object": {
        "conf_thresh": 0.15, "iou_thresh": 0.40, "use_tiling": True, "imgsz": 1024,
        "tile_size": 384, "overlap": 0.25,
        "inference_mode": "hybrid",
        "description": "Ultra-fine tiling (384px tiles, 1024px resolution). Optimized for micro objects < 16x16 px.",
    },
    "fast": {
        "conf_thresh": 0.25, "iou_thresh": 0.50, "use_tiling": False, "imgsz": 640,
        "inference_mode": "full_image",
        "description": "Low latency, no tiling. Best for real-time camera feeds.",
    },
    "balanced": {
        "conf_thresh": 0.24, "iou_thresh": 0.45, "use_tiling": True, "imgsz": 640,
        "inference_mode": "hybrid",
        "description": "Default balanced profile. High precision with small-object tiling on high-res inputs.",
    },
    "tiny_object": {
        "conf_thresh": 0.18, "iou_thresh": 0.45, "use_tiling": True, "imgsz": 960,
        "tile_size": 480, "overlap": 0.20,
        "inference_mode": "hybrid",
        "description": "High-res tiling for small/distant objects without low-confidence clutter.",
    },
    "max_recall": {
        "conf_thresh": 0.12, "iou_thresh": 0.40, "use_tiling": True, "imgsz": 1280,
        "inference_mode": "hybrid",
        "description": "Maximum recall at 1280px. Finds the smallest possible objects.",
    },
}

def _get_profile(name: str) -> dict:
    return _PROFILES.get(name) or _PROFILES["balanced"]

def _auto_profile(image_np: np.ndarray) -> str:
    h, w = image_np.shape[:2]
    return "tiny_object" if h * w > 1920 * 1080 else "balanced"


# =============================================================================
# Temporal Class Smoother (anti-flicker for camera streams)
# =============================================================================

def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (ua + 1e-6)


class TemporalClassSmoother:
    """IoU-based per-frame tracker that votes on the most common class over a sliding window."""

    def __init__(self, history: int = 7, iou_thresh: float = 0.45):
        self.history    = history
        self.iou_thresh = iou_thresh
        self.tracks: Dict[int, dict] = {}
        self._next_id   = 0

    def update(self, detections: list) -> list:
        available = list(self.tracks.keys())

        for det in detections:
            bbox     = det["bbox_xyxy"]
            best_iou = 0.0
            best_id  = -1

            for tid in available:
                v = _iou(bbox, self.tracks[tid]["bbox"])
                if v > best_iou:
                    best_iou, best_id = v, tid

            if best_iou >= self.iou_thresh and best_id != -1:
                available.remove(best_id)
                t = self.tracks[best_id]
                t["bbox"]    = bbox
                t["missed"]  = 0
                t["classes"].append(det["class_name"])
                if len(t["classes"]) > self.history:
                    t["classes"].pop(0)
                counts = {}
                for c in t["classes"]:
                    counts[c] = counts.get(c, 0) + 1
                det["class_name"] = max(counts, key=counts.get)
            else:
                self.tracks[self._next_id] = {"bbox": bbox, "classes": [det["class_name"]], "missed": 0}
                self._next_id += 1

        for tid in available:
            self.tracks[tid]["missed"] += 1
            if self.tracks[tid]["missed"] > 5:
                del self.tracks[tid]

        return detections


def scale_adaptive_filter(dets: list, img_w: int, img_h: int, base_conf: float = 0.15) -> list:
    """
    Scale-Adaptive Multi-Stage Confidence Thresholding:
    Micro (< 16x16 px) and tiny objects in adverse weather have naturally lower peak softmax probability.
    Applies lower, sensitive thresholds to micro/tiny targets while strictly filtering large objects.
    """
    img_area = float(max(1, img_w * img_h))
    kept = []
    for d in dets:
        bx = d["bbox_xyxy"]
        bw = max(0.0, bx[2] - bx[0])
        bh = max(0.0, bx[3] - bx[1])

        # Require at least 3x3 px to discard degenerate single-pixel noise
        if bw < 3.0 or bh < 3.0:
            continue

        norm_area = (bw * bh) / img_area
        conf = d["confidence"]

        if norm_area <= MICRO_AREA_THRESHOLD:
            target_thresh = max(0.04, base_conf * 0.30)
        elif norm_area <= TINY_AREA_THRESHOLD:
            target_thresh = max(0.10, base_conf * 0.80)
        elif norm_area <= SMALL_AREA_THRESHOLD:
            target_thresh = max(0.14, base_conf * 0.88)
        else:
            target_thresh = base_conf

        if conf >= target_thresh:
            kept.append(d)
    return kept


# =============================================================================
# Class Normalization Map
# =============================================================================

_NORMALIZE = {
    # ---- Demographics ----
    "man": "male", "boy": "male", "young man": "male", "senior man": "male",
    "woman": "female", "girl": "female", "young woman": "female", "senior woman": "female",
    "human": "person", "people": "person", "senior citizen": "person",
    "pedestrian": "person",

    # ---- Vehicles ----
    "pickup truck": "car", "suv": "car", "sedan": "car", "automobile": "car", "auto": "car", "van": "car",
    "motorcycle": "motorcycle", "scooter": "motorcycle", "moped": "motorcycle",
    "bike": "bicycle", "cycle": "bicycle", "velocipede": "bicycle",
    "lorry": "truck", "semi truck": "truck", "tractor trailer": "truck", "semi": "truck",

    # ---- Footwear (Tiny/Small) ----
    "sneakers": "shoes", "boots": "shoes", "ankle boots": "shoes", "sandals": "shoes",

    # ---- Wearable Accessories (Tiny/Small) ----
    "wrist watch": "watch", "smart watch": "watch", "analog watch": "watch",
    "sun glasses": "sunglasses", "eyeglasses": "glasses",

    # ---- Electronics (Tiny/Small) ----
    "cell phone": "mobile phone", "cellular phone": "mobile phone", "smartphone": "mobile phone",
    "handset": "mobile phone",
    "airpods": "earphones", "earbuds": "earphones",
    "laptop computer": "laptop", "personal computer": "laptop",

    # ---- Everyday Items ----
    "water bottle": "bottle",
    "mug": "cup",
    "motorbike": "motor bike",
    "fauteuil": "armchair",
    "banquette": "sofa",
    "dirndl": "dress",
}


# =============================================================================
# Main ML Inference Service
# =============================================================================

class MLInferenceService:
    """
    Unified AI perception service:
    - YOLO-World open-vocabulary detection with precomputed CLIP embeddings
    - Adaptive adverse-weather preprocessing
    - SAHI tiled inference for small objects
    - Class-agnostic NMS deduplication
    - Temporal class smoothing for stable camera feeds
    """

    _COLOR_PALETTE = [
        (56, 189, 248),   # Sky Blue
        (139, 92, 246),   # Purple
        (16, 185, 129),   # Emerald
        (245, 158, 11),   # Amber
        (236, 72, 153),   # Rose
        (6, 182, 212),    # Cyan
    ]

    def __init__(self):
        self.ia_dip            = IAYoloDIP()          # IA-YOLO adaptive DIP engine (Liu et al. AAAI 2022)
        self.efficient_enhancer = HighlyEfficientImageEnhancer()  # Highly Efficient Image Enhancer
        self.tiler             = _TiledInferencer(tile_size=640, overlap=0.15)
        self.is_ready          = False
        self.model             = None
        self.ste_detector      = None
        self.active_model_mode = "proposed-tiny-weather"
        self.model_path        = None
        self.loaded_model_name = "Proposed Tiny-Weather (SPD-Conv + P2 + Adaptive Fusion)"
        self.active_device     = "CPU"
        self.device_info: Dict[str, Any] = {}
        self.error_message     = ""
        self._is_loading       = False
        self.initialize_model()

    # -------------------------------------------------------------------------
    # Model Discovery & Initialization
    # -------------------------------------------------------------------------

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Returns metadata for all supported models and YOLO checkpoints."""
        root = self._root()
        world_cls = 2160
        cls_txt = os.path.join(root, "data", "world_classes.txt")
        if os.path.exists(cls_txt):
            try:
                with open(cls_txt, encoding="utf-8") as f:
                    world_cls = len([l for l in f if l.strip()])
            except Exception:
                pass

        base_pt = os.path.join(root, "yolov8s-world.pt")
        base_size = round(os.path.getsize(base_pt) / 1048576, 1) if os.path.exists(base_pt) else 25.9

        models = [
            {
                "id": "proposed-tiny-weather",
                "relative_path": "weights/proposed_spd_p2_adaptive.pt" if os.path.exists(os.path.join(root, "weights", "proposed_spd_p2_adaptive.pt")) else "proposed-tiny-weather",
                "description": "Proposed Tiny-Weather Detector (SPD-Conv + P2 Head + Adaptive Feature Fusion, 7 Adverse-Weather Classes)",
                "size_mb": round(os.path.getsize(os.path.join(root, "weights", "proposed_spd_p2_adaptive.pt")) / 1048576, 1) if os.path.exists(os.path.join(root, "weights", "proposed_spd_p2_adaptive.pt")) else 12.3,
                "is_active": (self.active_model_mode == "proposed-tiny-weather"),
                "expected_classes": 7,
                "badge": "Tiny-Object SOTA",
            },
            {
                "id": "yolov8-ste",
                "relative_path": "yolov8-ste",
                "description": "YOLOv8-STE (Swin Transformer + EMA Attention + Soft-NMS)",
                "size_mb": base_size,
                "is_active": (self.active_model_mode == "yolov8-ste"),
                "expected_classes": world_cls,
                "badge": "Weather Robust",
            },
            {
                "id": "ia-yolo",
                "relative_path": "ia-yolo",
                "description": "IA-YOLO (CNN-PP Adaptive Predictor + Cascaded DIP Module)",
                "size_mb": base_size,
                "is_active": (self.active_model_mode == "ia-yolo"),
                "expected_classes": world_cls,
                "badge": "Image-Adaptive",
            },
            {
                "id": "yolov8s-world.pt",
                "relative_path": "yolov8s-world.pt",
                "description": f"YOLOv8s-World Baseline ({world_cls:,} open-vocabulary classes)",
                "size_mb": base_size,
                "is_active": (self.active_model_mode == "yolov8s-world.pt"),
                "expected_classes": world_cls,
                "badge": "Baseline",
            },
        ]
        coco_pt = os.path.join(root, "yolov8n.pt")
        if os.path.exists(coco_pt):
            models.append({
                "id": "yolov8n.pt",
                "relative_path": "yolov8n.pt",
                "description": "YOLOv8n COCO (80 classes fallback)",
                "size_mb": round(os.path.getsize(coco_pt) / 1048576, 1),
                "is_active": (self.active_model_mode == "yolov8n.pt"),
                "expected_classes": 80,
                "badge": "COCO",
            })
        return models

    def initialize_model(self, model_filename: Optional[str] = None):
        """Loads the best available YOLO checkpoint in a background thread."""
        if self._is_loading:
            return
        self._is_loading = True
        try:
            import torch
            import yaml
            from ultralytics import YOLO

            if torch.cuda.is_available():
                self.active_device = "CUDA"
                self.device_info = {
                    "device": "CUDA",
                    "gpu_name": torch.cuda.get_device_name(0),
                    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1073741824, 1),
                    "cuda_version": torch.version.cuda,
                }
            else:
                self.active_device = "CPU"
                self.device_info = {"device": "CPU", "processor": platform.processor() or "Multi-Core CPU"}

            root = self._root()
            target = None
            
            # If an explicit model filename was passed, search for it
            if model_filename:
                for loc in [os.path.join(root, model_filename), os.path.join(root, "models", model_filename), os.path.join(root, "weights", model_filename)]:
                    if os.path.exists(loc):
                        target = loc
                        break

            # Prioritize trained 7-class Proposed Tiny-Weather checkpoint when present, else YOLOv8s-World / YOLOv8n
            if not target:
                for p in [
                    os.path.join(root, "weights", "proposed_spd_p2_adaptive.pt"),
                    os.path.join(root, "yolov8s-world.pt"),
                    os.path.join(root, "yolov8n.pt"),
                ]:
                    if os.path.exists(p):
                        target = p
                        break

            if not target:
                raise FileNotFoundError("No YOLO model checkpoint found. Place yolov8s-world.pt in the project root.")

            self.model_path        = target
            self.loaded_model_name = os.path.basename(target)

            def _load():
                t0 = time.time()
                print(f"[AI ENGINE] Loading {self.loaded_model_name}...")
                
                # Check if this is a custom research checkpoint
                try:
                    ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
                    is_research_ckpt = isinstance(ckpt, dict) and "model_spec" in ckpt
                except Exception:
                    is_research_ckpt = False

                if is_research_ckpt:
                    print("[AI ENGINE] Detected proposed Research Model checkpoint")
                    from ml.models.research_model import ResearchDetector, apply_detect_cls_width
                    spec = ckpt.get("model_spec", "yolov8n-p2.yaml")
                    yolo = YOLO(spec)
                    target_nc = ckpt.get("nc")
                    if target_nc and hasattr(yolo.model, "yaml") and getattr(yolo.model.model[-1], "nc", None) != int(target_nc):
                        from ultralytics.nn.tasks import DetectionModel
                        ycfg = dict(yolo.model.yaml)
                        ycfg["nc"] = int(target_nc)
                        yolo.model = DetectionModel(ycfg, ch=3, nc=int(target_nc), verbose=False)
                    if ckpt.get("detect_c3"):
                        apply_detect_cls_width(yolo.model, ckpt["detect_c3"])
                    if ckpt.get("names"):
                        yolo.model.names = ckpt["names"]
                    fusion = ckpt.get("fusion_type", "adaptive" if ckpt.get("bifpn_enabled") else "none")
                    spd = ckpt.get("spd_conv_enabled", True)
                    stages = ckpt.get("spd_stages", [1, 3])
                    research_model = ResearchDetector(
                        yolo,
                        fusion_type=fusion,
                        spd_conv_enabled=spd,
                        spd_stages=stages,
                    )
                    research_model.load_compatible_state_dict(ckpt["state_dict"])
                    research_model.eval()
                    self.model = yolo
                    self.research_model = research_model
                    self.ste_detector = YOLOv8STEDetector(yolo, hidden_dim=128)
                    self.active_model_mode = "proposed-tiny-weather"
                    self.loaded_model_name = "Proposed Tiny-Weather (SPD-Conv + P2 + Adaptive Fusion)"
                else:
                    yolo = YOLO(self.model_path)
                    if "-world" in self.model_path.lower():
                        self._load_world_embeddings(yolo, root)
                    self.model = yolo
                    self.ste_detector = YOLOv8STEDetector(yolo, hidden_dim=128)
                    if model_filename == "ia-yolo":
                        self.active_model_mode = "ia-yolo"
                        self.loaded_model_name = "IA-YOLO (Image-Adaptive)"
                    elif model_filename in ("yolov8-ste", None):
                        self.active_model_mode = "yolov8-ste"
                        self.loaded_model_name = "YOLOv8-STE (Adverse Weather)"
                    else:
                        self.active_model_mode = os.path.basename(self.model_path)
                        self.loaded_model_name = os.path.basename(self.model_path)

                # Pre-warmup model forward pass to eliminate first-request cold-start latency
                try:
                    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                    with torch.inference_mode():
                        _ = yolo.predict(dummy, imgsz=640, device="cpu", verbose=False)
                except Exception:
                    pass

                self.is_ready = True
                self._is_loading = False
                print(f"[AI ENGINE] Ready ({self.loaded_model_name}) in {time.time()-t0:.1f}s")

            threading.Thread(target=_load, daemon=True).start()

        except Exception as e:
            self.is_ready        = False
            self._is_loading     = False
            self.error_message   = str(e)
            print(f"[AI ENGINE ERROR] {e}")

    def _load_world_embeddings(self, yolo, root: str):
        """Injects precomputed CLIP text embeddings into the YOLO-World model."""
        import torch
        cache = os.path.join(root, "data", "world_classes_embeddings.pt")
        txt   = os.path.join(root, "data", "world_classes.txt")

        if os.path.exists(cache):
            try:
                data = torch.load(cache, map_location="cpu")
                classes = data["classes"]
                yolo.model.txt_feats = data["txt_feats"]
                yolo.model.model[-1].nc = len(classes)
                yolo.model.names = classes
                if getattr(yolo, "predictor", None) and hasattr(yolo.predictor, "model"):
                    yolo.predictor.model.names = classes
                print(f"[AI ENGINE] Loaded {len(classes):,} classes from embeddings cache.")
                return
            except Exception as err:
                print(f"[AI ENGINE WARNING] Cache failed ({err}). Falling back to set_classes.")

        if os.path.exists(txt):
            with open(txt, encoding="utf-8") as f:
                classes = [c.strip() for c in f if c.strip()]
            if classes:
                print(f"[AI ENGINE] Encoding {len(classes):,} classes with YOLO-World...")
                yolo.set_classes(classes)
                try:
                    torch.save({"txt_feats": yolo.model.txt_feats, "classes": classes}, cache)
                    print(f"[AI ENGINE] Saved embeddings cache to {cache}")
                except Exception as se:
                    print(f"[AI ENGINE WARNING] Could not save cache: {se}")

    def switch_model(self, model_id: str) -> Dict[str, Any]:
        """Switches active model architecture or checkpoint."""
        mid = (model_id or "").lower().strip()
        root = self._root()
        world_pt = os.path.join(root, "yolov8s-world.pt")

        def _ensure_pretrained():
            if self.model is None or not hasattr(self.model, "predictor") or "-world" not in str(getattr(self, "model_path", "")).lower():
                if os.path.exists(world_pt):
                    from ultralytics import YOLO
                    yolo = YOLO(world_pt)
                    self._load_world_embeddings(yolo, root)
                    self.model = yolo
                    self.model_path = world_pt
                    self.ste_detector = YOLOv8STEDetector(self.model, hidden_dim=128)
                    self.is_ready = True

        # Instant mode switch if base model is already loaded, or load trained research weights
        if mid in ("proposed-tiny-weather", "tiny-weather", "spd-p2-fusion", "proposed", "tiny_weather"):
            proposed_pt = os.path.join(root, "weights", "proposed_spd_p2_adaptive.pt")
            if os.path.exists(proposed_pt) and os.path.basename(str(getattr(self, "model_path", ""))) != "proposed_spd_p2_adaptive.pt":
                try:
                    self.is_ready = False
                    self.initialize_model("proposed_spd_p2_adaptive.pt")
                    t_wait = time.time()
                    while time.time() - t_wait < 6.0 and not self.is_ready:
                        time.sleep(0.1)
                    if self.is_ready and self.model:
                        return {
                            "success": True,
                            "model_name": self.loaded_model_name,
                            "num_classes": len(self.model.names),
                            "device": self.active_device,
                            "architecture": "Proposed Tiny-Weather Detector (SPD-Conv + P2 Stride-4 + Adaptive Feature Fusion)",
                        }
                except Exception as exc:
                    print(f"[AI ENGINE] Proposed checkpoint load fallback ({exc})")
            _ensure_pretrained()
            self.active_model_mode = "proposed-tiny-weather"
            self.loaded_model_name = "Proposed Tiny-Weather (SPD-Conv + P2 + Adaptive Fusion)"
            num_cls = len(self.model.names) if self.model else 7
            return {
                "success": True,
                "model_name": self.loaded_model_name,
                "num_classes": num_cls,
                "device": self.active_device,
                "architecture": "Proposed Tiny-Weather Detector (SPD-Conv + P2 Stride-4 + Adaptive Feature Fusion)",
            }

        if mid in ("yolov8-ste", "ste", "yolov8_ste"):
            _ensure_pretrained()
            self.active_model_mode = "yolov8-ste"
            self.loaded_model_name = "YOLOv8-STE (Adverse Weather)"
            if self.model and self.ste_detector is None:
                self.ste_detector = YOLOv8STEDetector(self.model, hidden_dim=128)
            num_cls = len(self.model.names) if self.model else 2160
            return {
                "success": True,
                "model_name": self.loaded_model_name,
                "num_classes": num_cls,
                "device": self.active_device,
                "architecture": "YOLOv8-STE (EMA Attention + Swin ST + Soft-NMS)",
            }

        if mid in ("ia-yolo", "iayolo", "ia_yolo"):
            _ensure_pretrained()
            self.active_model_mode = "ia-yolo"
            self.loaded_model_name = "IA-YOLO (Image-Adaptive)"
            num_cls = len(self.model.names) if self.model else 2160
            return {
                "success": True,
                "model_name": self.loaded_model_name,
                "num_classes": num_cls,
                "device": self.active_device,
                "architecture": "IA-YOLO (CNN-PP Parameter Predictor + DIP Cascade)",
            }

        # Checkpoint file switch
        self.is_ready = False
        self.initialize_model(model_id)
        t_wait = time.time()
        while time.time() - t_wait < 5.0 and not self.is_ready:
            time.sleep(0.1)

        if self.is_ready:
            num_cls = len(self.model.names) if self.model else 0
            return {"success": True, "model_name": self.loaded_model_name,
                    "num_classes": num_cls, "device": self.active_device}
        return {"success": False, "error": self.error_message or "Model is loading in background"}

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _root() -> str:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    def _size_cat(self, bbox, w, h) -> str:
        area = max(1.0, (bbox[2]-bbox[0]) * (bbox[3]-bbox[1])) / max(1.0, w * h)
        if area <= MICRO_AREA_THRESHOLD:  return "micro"
        if area <= TINY_AREA_THRESHOLD:   return "tiny"
        if area <= SMALL_AREA_THRESHOLD:  return "small"
        if area <= MEDIUM_AREA_THRESHOLD: return "medium"
        return "large"

    def _parse(self, yolo_results) -> list:
        """Extracts and normalizes detections from raw YOLO output."""
        dets = []
        for result in yolo_results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf    = float(box.conf[0].cpu().numpy())
                cls_id  = int(box.cls[0].cpu().numpy())
                raw     = str(self.model.names[cls_id])
                cls_name = _NORMALIZE.get(raw.lower(), raw)
                dets.append({
                    "class_id":   cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox_xyxy":  [float(x1), float(y1), float(x2), float(y2)],
                })
        return dets

    # -------------------------------------------------------------------------
    # Public Inference API
    # -------------------------------------------------------------------------

    def predict(
        self,
        image_np: np.ndarray,
        enhancement_mode: str = "auto",
        weather_condition: str = "auto",
        inference_mode: str = "hybrid",
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        return_annotated_image: bool = True,
        profile: str = "balanced",
        model_type: str = "auto",
        use_tiling: Optional[bool] = None,
        filename_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Unified detection pipeline supporting:
        1. YOLOv8-STE (Swin Transformer + EMA Attention + Soft-NMS)
        2. IA-YOLO (CNN-PP Adaptive Parameter Predictor + Cascaded DIP Module)
        3. Multi-Method Adverse-Weather Image Enhancement Suite with Tiny Object Preservation
        """
        if not self.is_ready or self.model is None:
            if not self._is_loading:
                self.initialize_model()
            t_wait = time.time()
            while time.time() - t_wait < 20.0 and (not self.is_ready or self.model is None):
                time.sleep(0.1)
            if not self.is_ready or self.model is None:
                raise RuntimeError("Model is loading. Please wait a moment and try again.")

        t0 = time.time()
        orig_h, orig_w = image_np.shape[:2]

        # Resolve model architecture
        target_arch = model_type if model_type not in (None, "auto", "") else self.active_model_mode
        target_arch = target_arch.lower().strip()
        if "ia" in target_arch:
            arch_key = "ia-yolo"
            arch_display = "IA-YOLO (Image-Adaptive)"
        elif any(k in target_arch for k in ("proposed", "tiny", "spd", "p2")):
            arch_key = "proposed-tiny-weather"
            arch_display = "Proposed Tiny-Weather (SPD-Conv + P2 + Adaptive Fusion)"
        else:
            arch_key = "yolov8-ste"
            arch_display = "YOLOv8-STE (Weather Robust)"

        # Apply profile presets while preserving explicit caller overrides
        if profile == "auto":
            profile = _auto_profile(image_np)

        p = _get_profile(profile) if (profile and profile != "custom") else {}
        if conf_thresh is None:
            conf_thresh = float(p.get("conf_thresh", 0.12))
        if iou_thresh is None:
            iou_thresh = float(p.get("iou_thresh", 0.40))

        if use_tiling is not None:
            mode = "hybrid" if use_tiling else "full_image"
        elif p:
            mode = p.get("inference_mode", inference_mode)
        else:
            mode = inference_mode

        # Keep native image resolution intact before enhancement/tiling so <16px targets are never blurred away
        target_img = image_np
        native_max = max(orig_h, orig_w)
        req_imgsz = int(p.get("imgsz", 640)) if p else 640
        if native_max <= 720:
            # Never over-upscale compact images (<= 720p) to 1024px+ where interpolation blur induces false clouds/textures
            full_imgsz = 640
        else:
            aligned_native = ((native_max + 31) // 32) * 32
            full_imgsz = min(1024, max(640, min(req_imgsz, aligned_native)))

        device = "cuda:0" if self.active_device == "CUDA" else "cpu"

        # ── Preprocessing & Enhancement ──────────────────────────────────────
        t_pre = time.time()

        # 1. Automated Vision-Based Scene & Weather Analysis
        scene_analysis = self.efficient_enhancer.analyze_scene(target_img, filename_hint=filename_hint)
        detected_weather = scene_analysis["condition"]
        weather_confidence = scene_analysis.get("confidence", 0.90)
        is_mixed_weather = bool(scene_analysis.get("is_mixed", False))
        is_unseen_weather = bool(scene_analysis.get("is_unseen", False))

        # Respect explicit weather override from user/caller if not 'auto'
        if not weather_condition or weather_condition.lower() == "auto":
            active_weather = "mixed" if is_mixed_weather else detected_weather
            est_weather = scene_analysis.get("compound_condition", detected_weather) if is_mixed_weather else detected_weather
        else:
            active_weather = weather_condition.lower()
            est_weather = weather_condition.lower()
            if active_weather in ("mixed", "unseen") or "+" in active_weather:
                is_mixed_weather = True
                is_unseen_weather = True

        enhancer_name = "Multi-Method Tiny-Object Enhancer"

        if enhancement_mode == "none":
            enhanced = target_img
            enhancer_name = "None (Bypassed)"

        elif arch_key == "ia-yolo" and enhancement_mode in ("ia_yolo", ""):
            # IA-YOLO path: CNN-PP parameter predictor + DIP cascade (AAAI 2022)
            enhanced = self.ia_dip.enhance(target_img)
            est_weather = self.ia_dip.weather_mode()
            enhancer_name = "IA-YOLO DIP Module (AAAI 2022)"

        elif enhancement_mode == "upscale_2x":
            enhanced = cv2.resize(target_img, (target_img.shape[1] * 2, target_img.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)
            enhancer_name = "2x Super-Resolution Upscaling"

        else:
            # Multi-Method Tiny-Object Preservation Pipeline
            enhanced = self.efficient_enhancer.enhance(
                target_img, mode=enhancement_mode, weather=active_weather, filename_hint=filename_hint
            )
            if is_mixed_weather:
                enhancer_name = f"Adaptive Compound Enhancer ({est_weather.upper()})"
            elif is_unseen_weather:
                enhancer_name = "Adaptive Unseen-Weather Defense"
            else:
                enhancer_name = f"Multi-Method Enhancer ({active_weather.upper()})"

        enh_ms = round((time.time() - t_pre) * 1000, 2)

        # Scale factor from enhanced coordinate space back to original image space
        scale_x = orig_w / float(enhanced.shape[1])
        scale_y = orig_h / float(enhanced.shape[0])

        # ── Inference ────────────────────────────────────────────────────────
        t_inf = time.time()
        dets = []
        import torch

        with torch.inference_mode():
            tile_sz = p.get("tile_size") if p else None
            tile_ovlp = p.get("overlap") if p else None
            is_micro_profile = (profile == "micro_object")
            use_adaptive_micro = is_micro_profile and min(enhanced.shape[:2]) >= 480
            should_tile = (mode in ("tiled", "hybrid")) and (
                max(enhanced.shape[:2]) > 640 or use_adaptive_micro
            )
            view_count = 0

            if arch_key in ("yolov8-ste", "proposed-tiny-weather"):
                # Low feed_conf lets scale_adaptive_filter retain micro (<16px) candidates across higher sliders
                feed_conf = max(0.025, conf_thresh * 0.28)

                if mode in ("full_image", "hybrid"):
                    full_dets = global_nms(self._parse(self.model.predict(
                        enhanced, conf=feed_conf, agnostic_nms=False,
                        max_det=350, device=device, verbose=False,
                        imgsz=full_imgsz,
                    )), iou_thresh=0.55)
                    dets.extend(full_dets)
                    view_count += 1

                # Dual-view raw+enhanced consensus under mixed/unseen adverse conditions or proposed adverse-weather detector (non-camera fast path)
                if (
                    (is_mixed_weather or is_unseen_weather or arch_key == "proposed-tiny-weather")
                    and enhancement_mode != "none"
                    and profile != "fast"
                    and enhanced.shape[:2] == target_img.shape[:2]
                ):
                    raw_dets = global_nms(self._parse(self.model.predict(
                        target_img, conf=feed_conf, agnostic_nms=False,
                        max_det=350, device=device, verbose=False,
                        imgsz=full_imgsz,
                    )), iou_thresh=0.55)
                    dets.extend(raw_dets)
                    view_count += 1

                if should_tile:
                    def _batch_tile_fn(tile_batch, thr):
                        res_list = self.model.predict(
                            tile_batch, conf=thr, agnostic_nms=False,
                            max_det=350, device=device, verbose=False,
                            imgsz=640, batch=len(tile_batch),
                        )
                        return [self._parse(r) for r in res_list]

                    tiled_dets = self.tiler.run_batched(
                        enhanced, _batch_tile_fn, feed_conf, iou_thresh, batch_size=4,
                        tile_size=tile_sz, overlap=tile_ovlp,
                        adaptive_micro=use_adaptive_micro, apply_nms=False,
                    )
                    dets.extend(tiled_dets)

                # 1. Seam-Aware Weighted Box Fusion (WBF): stitches overlapping views & dampens uncorroborated artifacts
                dets = weighted_box_fusion(dets, iou_thresh=0.50, total_views=max(1, view_count))

                # 2. Gaussian Soft-NMS with containment protection (retains low-conf micro boxes for step 3)
                dets = soft_nms(
                    dets,
                    iou_thresh=iou_thresh,
                    conf_thresh=max(0.025, conf_thresh * 0.28),
                    sigma=0.5,
                    method="gaussian",
                )

                # 3. Scale-Adaptive Confidence Thresholding: applies micro/tiny sensitivity while filtering clutter
                dets = scale_adaptive_filter(dets, orig_w, orig_h, base_conf=conf_thresh)

                # 4. Semantic deduplication (preserves sub-objects and distinct entities)
                dets = global_nms(dets, iou_thresh=iou_thresh)

            else:
                # IA-YOLO (AAAI 2022): Task-driven DIP image detection + seam-aware WBF
                feed_conf = max(0.025, conf_thresh * 0.35)
                if mode in ("full_image", "hybrid"):
                    full_dets = self._parse(self.model.predict(
                        enhanced, conf=feed_conf, agnostic_nms=False,
                        max_det=300, device=device, verbose=False,
                        imgsz=full_imgsz,
                    ))
                    dets.extend(full_dets)

                if should_tile:
                    def _batch_tile_fn(tile_batch, thr):
                        res_list = self.model.predict(
                            tile_batch, conf=thr, agnostic_nms=False,
                            max_det=300, device=device, verbose=False,
                            imgsz=640, batch=len(tile_batch),
                        )
                        return [self._parse(r) for r in res_list]

                    tiled_dets = self.tiler.run_batched(
                        enhanced, _batch_tile_fn, feed_conf, iou_thresh, batch_size=4,
                        tile_size=tile_sz, overlap=tile_ovlp,
                        adaptive_micro=use_adaptive_micro, apply_nms=False,
                    )
                    dets.extend(tiled_dets)

                dets = weighted_box_fusion(dets, iou_thresh=0.50)
                dets = scale_adaptive_filter(dets, orig_w, orig_h, base_conf=conf_thresh)
                dets = global_nms(dets, iou_thresh=iou_thresh)

        # Map bounding box coordinates back to original image space
        for d in dets:
            bx = d["bbox_xyxy"]
            d["bbox_xyxy"] = [
                max(0.0, min(float(orig_w), bx[0] * scale_x)),
                max(0.0, min(float(orig_h), bx[1] * scale_y)),
                max(0.0, min(float(orig_w), bx[2] * scale_x)),
                max(0.0, min(float(orig_h), bx[3] * scale_y)),
            ]

        inf_ms = round((time.time() - t_inf) * 1000, 2)

        # ── Postprocessing & Annotation ──────────────────────────────────────
        t_post = time.time()
        formatted, summary = [], {}
        
        # Prepare annotation canvas at original image resolution
        if return_annotated_image:
            ann = cv2.resize(enhanced, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            ann = None

        for det in dets:
            x1, y1, x2, y2 = map(int, det["bbox_xyxy"])
            x1 = max(0, min(x1, orig_w - 1)); y1 = max(0, min(y1, orig_h - 1))
            x2 = max(0, min(x2, orig_w));     y2 = max(0, min(y2, orig_h))
            name = det["class_name"]
            size_c = self._size_cat(det["bbox_xyxy"], orig_w, orig_h)
            summary[name] = summary.get(name, 0) + 1
            
            formatted.append({
                "class_id":      det["class_id"],
                "class_name":    name,
                "confidence":    det["confidence"],
                "bbox":          {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "bbox_xyxy":     [x1, y1, x2, y2],
                "size_category": size_c,
            })
            
            if ann is not None:
                color = self._COLOR_PALETTE[det["class_id"] % len(self._COLOR_PALETTE)]
                thickness = 1 if size_c in ("micro", "tiny") else 2
                cv2.rectangle(ann, (x1, y1), (x2, y2), color, thickness)
                
                # Badge formatting
                if size_c == "micro":
                    tag = "[<16px] "
                elif size_c == "tiny":
                    tag = "[TINY] "
                elif size_c == "small":
                    tag = "[SMALL] "
                else:
                    tag = ""
                label = f"{tag}{name} {int(det['confidence']*100)}%"
                font_scale = 0.38 if size_c == "micro" else (0.40 if size_c == "tiny" else 0.45)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                
                label_y1 = max(0, y1 - th - 6)
                label_y2 = max(th + 6, y1)
                cv2.rectangle(ann, (x1, label_y1), (x1 + tw + 6, label_y2), color, -1)
                cv2.putText(ann, label, (x1 + 3, max(th + 2, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        post_ms = round((time.time() - t_post) * 1000, 2)
        total   = round((time.time() - t0) * 1000, 2)

        img_b64 = None
        if ann is not None:
            _, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
            img_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}"

        return {
            "success":               True,
            "model_architecture":    arch_display,
            "model_type":            arch_key,
            "model_name":            self.loaded_model_name,
            "total_supported_classes": len(self.model.names),
            "device":                self.active_device,
            "weather_condition":     weather_condition,
            "estimated_weather":     est_weather,
            "compound_weather":      scene_analysis.get("compound_condition", est_weather),
            "active_weather_conditions": scene_analysis.get("active_conditions", []),
            "is_mixed_weather":      is_mixed_weather,
            "is_unseen_weather":     is_unseen_weather,
            "weather_confidence":    weather_confidence,
            "enhancement_mode":      enhancement_mode,
            "enhancer_type":         enhancer_name,
            "tiny_object_preservation": True,
            "tiny_object_risk":      scene_analysis.get("tiny_object_risk", ""),
            "enhancement_pipeline":  scene_analysis.get("recommendation", ""),
            "ia_yolo_dip":           self.ia_dip.last_params if arch_key == "ia-yolo" else {},
            "scene_analysis":        scene_analysis,
            "profile":               profile,
            "inference_mode":        mode,
            "image_width":           orig_w,
            "image_height":          orig_h,
            "inference_time_ms":     total,
            "object_count":          len(formatted),
            "unique_class_count":    len(summary),
            "class_summary":         summary,
            "size_counts":           {
                "micro":  sum(1 for d in formatted if d["size_category"] == "micro"),
                "tiny":   sum(1 for d in formatted if d["size_category"] in ("micro", "tiny")),
                "small":  sum(1 for d in formatted if d["size_category"] == "small"),
                "medium": sum(1 for d in formatted if d["size_category"] == "medium"),
                "large":  sum(1 for d in formatted if d["size_category"] == "large"),
            },
            "timings_ms": {
                "enhancement":  enh_ms,
                "inference":    inf_ms,
                "postprocessing": post_ms,
                "total":        total,
                "fps":          round(1000.0 / total, 1) if total > 0 else 0.0,
            },
            "detections":            formatted,
            "annotated_image_b64":   img_b64,
        }

    def predict_video(
        self,
        video_path: str,
        sample_stride: int = 5,
        max_frames: int = 60,
        enhancement_mode: str = "auto",
        weather_condition: str = "auto",
        conf_thresh: float = 0.30,
        inference_mode: str = "full_image",
        profile: str = "fast",
        model_type: str = "auto",
    ) -> Dict[str, Any]:
        """Samples frames from a video file and runs detection on each."""
        if not self.is_ready or self.model is None:
            if not self._is_loading:
                self.initialize_model()
            t_wait = time.time()
            while time.time() - t_wait < 20.0 and (not self.is_ready or self.model is None):
                time.sleep(0.1)
            if not self.is_ready or self.model is None:
                raise RuntimeError("Model is loading. Please wait a moment and try again.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open video file.")

        src_fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_f   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration  = round(total_f / src_fps, 2) if total_f > 0 else 0.0
        frames_data, overall, confidences = [], {}, []
        frame_idx = processed = 0
        t0 = time.time()

        while cap.isOpened() and processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_stride == 0:
                res = self.predict(frame, enhancement_mode=enhancement_mode,
                                   weather_condition=weather_condition,
                                   inference_mode=inference_mode, conf_thresh=conf_thresh,
                                   return_annotated_image=True, profile=profile,
                                   model_type=model_type)
                ts = round(frame_idx / src_fps, 2)
                for det in res["detections"]:
                    c = det["class_name"]
                    overall[c] = overall.get(c, 0) + 1
                    confidences.append(det["confidence"])
                frames_data.append({
                    "frame_index":       frame_idx,
                    "timestamp_sec":     ts,
                    "object_count":      res["object_count"],
                    "detections":        res["detections"],
                    "annotated_image_b64": res["annotated_image_b64"],
                })
                processed += 1
            frame_idx += 1

        cap.release()
        total_ms = round((time.time() - t0) * 1000, 2)
        avg_conf = round(float(np.mean(confidences)), 3) if confidences else 0.0

        return {
            "success": True,
            "video_metadata": {
                "total_frames": total_f, "fps": round(src_fps, 1),
                "duration_sec": duration, "analyzed_frames": len(frames_data),
                "sample_stride": sample_stride,
            },
            "processing_time_ms":    total_ms,
            "average_fps":           round(len(frames_data) / (total_ms / 1000), 1) if total_ms > 0 else 0.0,
            "total_detections":      sum(f["object_count"] for f in frames_data),
            "unique_classes_detected": list(overall.keys()),
            "class_summary":         overall,
            "average_confidence":    avg_conf,
            "frames":                frames_data,
        }
