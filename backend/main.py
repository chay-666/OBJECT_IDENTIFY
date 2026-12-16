"""
FastAPI backend for the Object Detection AI system.
Exposes endpoints for real-time camera, static image, and video file detection.
"""
import os
import sys
import json
import base64
import re
import tempfile
from typing import Optional, List, Dict, Any
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from configs.config_loader import get_root
from configs.dataset_config import (
    RESULTS_DIR,
    MICRO_AREA_THRESHOLD,
    TINY_AREA_THRESHOLD,
    SMALL_AREA_THRESHOLD,
    MEDIUM_AREA_THRESHOLD,
)
PROCESSED_DIR = str(Path(get_root()) / "data" / "processed")
from backend.services.ml_service import MLInferenceService, TemporalClassSmoother

# =============================================================================
# App Initialization
# =============================================================================

app = FastAPI(
    title="Object Detection AI API",
    description="Open-vocabulary real-world object detection with weather enhancement and SAHI tiling.",
    version="4.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)

ml_service = MLInferenceService()

# Per-session temporal smoothers for camera feeds (anti-flicker)
_trackers: Dict[str, TemporalClassSmoother] = {}


# =============================================================================
# Request Schemas
# =============================================================================

class FrameDetectionRequest(BaseModel):
    image_b64:            str
    enhancement_mode:     Optional[str]   = "auto"
    weather_condition:    Optional[str]   = "auto"
    use_tiling:           Optional[bool]  = False
    conf_thresh:          Optional[float] = 0.30      # fast profile uses 0.30
    iou_thresh:           Optional[float] = 0.60
    return_annotated_image: Optional[bool] = False
    profile:              Optional[str]   = "fast"    # camera always uses fast
    session_id:           Optional[str]   = "default"
    model_type:           Optional[str]   = "auto"


class ModelSwitchRequest(BaseModel):
    model_id: str


class ACDCDetectionRequest(BaseModel):
    image_path:            str
    enhancement_mode:     Optional[str]   = "auto"
    weather_condition:    Optional[str]   = "auto"
    use_tiling:           Optional[bool]  = True
    conf_thresh:          Optional[float] = 0.20
    iou_thresh:           Optional[float] = 0.50
    profile:              Optional[str]   = "balanced"
    model_type:           Optional[str]   = "auto"


class ACDCIngestRequest(BaseModel):
    archive_path:         Optional[str]   = "data/external/acdc"
    train_limit:          Optional[int]   = 50
    val_limit:            Optional[int]   = 15
    test_limit:           Optional[int]   = 15
    auto_annotate:        Optional[bool]  = True



# =============================================================================
# Taxonomy for Frontend Class Browser
# =============================================================================

COCO_CATEGORIES: Dict[str, List[str]] = {
    "People": [
        "person", "pedestrian", "male", "female", "baby",
    ],
    "Vehicles & Transport": [
        "car", "suv", "pickup truck", "motor bike", "motorcycle", "scooter", "super bike", "electric bike",
        "commuter bike", "sports bike", "naked bike", "bicycle",
        "three wheeler", "auto rickshaw", "truck", "lorry", "semi truck", "bus", "van", "train",
        "airplane", "helicopter", "drone", "boat", "ship", "tractor",
        "ambulance", "police car", "fire engine", "skateboard",
    ],
    "Electronics & Gadgets": [
        "mobile phone", "smartphone", "tablet", "laptop", "computer",
        "monitor", "keyboard", "mouse", "printer", "router", "camera",
        "television", "remote", "headphones", "earphones", "speaker",
        "smartwatch", "power bank", "charger", "stabiliser", "switchboard",
    ],
    "Home & Furniture": [
        "chair", "sofa", "table", "bed", "mattress", "pillow", "blanket",
        "wardrobe", "cupboard", "shelf", "curtains", "carpet", "mirror",
        "clock", "lamp", "ceiling fan", "air conditioner", "wall", "ceiling",
        "window", "door", "tube light",
    ],
    "Kitchen & Dining": [
        "refrigerator", "microwave", "oven", "gas stove", "kettle", "blender",
        "coffee maker", "plate", "bowl", "cup", "glass", "bottle",
        "spoon", "fork", "knife", "pot", "pan",
    ],
    "Clothing & Accessories": [
        "shirt", "t-shirt", "dress", "saree", "pants", "jeans", "shorts",
        "jacket", "coat", "sweater", "hoodie", "shoes", "boots", "sandals",
        "socks", "hat", "cap", "helmet", "glasses", "sunglasses",
        "watch", "belt", "tie", "necklace", "bracelet", "ring", "earrings",
        "backpack", "handbag", "wallet", "suitcase", "id card",
    ],
    "Animals & Wildlife": [
        "dog", "cat", "cow", "horse", "elephant", "lion", "tiger", "bear",
        "monkey", "rabbit", "sheep", "goat", "pig", "deer", "snake",
        "bird", "parrot", "eagle", "crow", "pigeon", "duck",
        "fish", "turtle", "frog",
    ],
    "Insects & Bugs": [
        "ant", "mosquito", "fly", "bee", "butterfly", "moth", "beetle",
        "cockroach", "grasshopper", "spider", "scorpion", "worm", "snail",
    ],
    "Food & Produce": [
        "apple", "banana", "orange", "mango", "tomato", "potato", "onion",
        "carrot", "broccoli", "bread", "pizza", "burger", "rice",
        "cake", "cookie", "ice cream", "egg", "milk", "cheese",
    ],
    "Office & Stationery": [
        "book", "notebook", "pen", "pencil", "eraser", "paper", "document",
        "folder", "stapler", "scissors", "calculator", "whiteboard",
        "poster", "id card",
    ],
    "Tools & Hardware": [
        "hammer", "screwdriver", "wrench", "pliers", "drill", "ladder",
        "rope", "tape", "toolbox", "shovel", "fire extinguisher",
        "plastic tube", "electric wire",
    ],
    "Nature & Outdoors": [
        "tree", "plant", "flower", "grass", "rock", "fire", "smoke",
        "water", "snow", "sun", "cloud",
    ],
    "Urban & Street": [
        "road", "traffic light", "stop sign", "street light", "billboard",
        "building", "house", "bridge", "fence", "gate", "fire hydrant",
    ],
    "Sports & Recreation": [
        "football", "basketball", "cricket bat", "tennis racket",
        "dumbbell", "yoga mat", "chess board", "bicycle", "skateboard",
    ],
}


# =============================================================================
# System & Health Endpoints
# =============================================================================

@app.get("/api/health", tags=["System"])
def health_check():
    """Engine readiness, active model, device, and class count."""
    num_cls = len(ml_service.model.names) if (ml_service.is_ready and ml_service.model) else 0
    return {
        "status":      "healthy" if ml_service.is_ready else "loading",
        "model_loaded": ml_service.is_ready,
        "model_name":   ml_service.loaded_model_name,
        "device":       ml_service.active_device,
        "classes":      num_cls,
        "error":        ml_service.error_message,
    }


@app.get("/api/system/info", tags=["System"])
def get_system_info():
    """Hardware telemetry and runtime info."""
    return {
        "device_info":   ml_service.device_info,
        "active_device": ml_service.active_device,
        "model_name":    ml_service.loaded_model_name,
        "model_path":    ml_service.model_path,
        "is_ready":      ml_service.is_ready,
        "version":       "4.0.0",
    }


# =============================================================================
# Model Management
# =============================================================================

@app.get("/api/models", tags=["Model"])
def get_models():
    """Lists available model checkpoints."""
    return {"active_model": ml_service.loaded_model_name, "models": ml_service.get_available_models()}


@app.post("/api/model/switch", tags=["Model"])
def switch_model(req: ModelSwitchRequest):
    """Hot-swaps the active YOLO checkpoint."""
    res = ml_service.switch_model(req.model_id)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error", "Failed to switch model"))
    return res


@app.get("/api/model/info", tags=["Model"])
def get_model_info():
    """Metadata for the currently active AI model."""
    if ml_service.is_ready and ml_service.model:
        names = ml_service.model.names
        cls_list = list(names.values()) if isinstance(names, dict) else list(names)
        return {
            "model_name": ml_service.loaded_model_name,
            "model_path": ml_service.model_path,
            "num_classes": len(cls_list),
            "device":      ml_service.active_device,
            "device_info": ml_service.device_info,
            "status":      "ready",
        }
    return {"model_name": "None", "num_classes": 0, "status": "unavailable",
            "error": ml_service.error_message}


# =============================================================================
# Class & Configuration Endpoints
# =============================================================================

@app.get("/api/classes", tags=["Classes"])
def get_classes():
    """All supported classes grouped by taxonomy."""
    if ml_service.is_ready and ml_service.model:
        names = ml_service.model.names
        classes = list(names.values()) if isinstance(names, dict) else list(names)
    else:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        p = os.path.join(root, "data", "world_classes.txt")
        classes = [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

    dynamic: Dict[str, List[str]] = {}
    used = set()
    for cat, items in COCO_CATEGORIES.items():
        matched = sorted({c for c in classes if any(
            re.search(r"\b" + re.escape(i.lower()) + r"\b", c.lower()) for i in items
        )})
        if matched:
            dynamic[cat] = matched
            used.update(matched)
    other = [c for c in classes if c not in used]
    if other:
        dynamic["Other"] = sorted(other)

    return {"total": len(classes), "model_name": ml_service.loaded_model_name,
            "classes": classes, "categories": dynamic}


@app.get("/api/config", tags=["Configuration"])
def get_config():
    """Application configuration — models, weather conditions, enhancement modes, defaults."""
    return {
        "models": [
            {
                "id": "proposed-tiny-weather",
                "label": "Proposed Tiny-Weather (SPD-Conv + P2)",
                "description": "SPD-Conv + P2 (160x160) High-Res Neck + Adaptive Fusion + Scale-Aware Loss",
            },
            {
                "id": "yolov8-ste",
                "label": "YOLOv8-STE (Weather Robust)",
                "description": "Swin Transformer + EMA Attention + Soft-NMS (MDPI Electronics 2024)",
            },
            {
                "id": "ia-yolo",
                "label": "IA-YOLO (Image-Adaptive)",
                "description": "CNN-PP Adaptive Predictor + Differentiable Image Processing (AAAI 2022)",
            },
        ],
        "default_model": ml_service.active_model_mode,
        "weather_conditions": [
            {"id": "auto",      "label": "Auto-Detect"},
            {"id": "normal",    "label": "Normal / Clear"},
            {"id": "rain",      "label": "Rain"},
            {"id": "fog",       "label": "Fog / Mist"},
            {"id": "haze",      "label": "Haze"},
            {"id": "snow",      "label": "Snow"},
            {"id": "sand",      "label": "Sandstorm / Dust"},
            {"id": "low_light", "label": "Low Light / Dusk"},
            {"id": "night",     "label": "Night"},
            {"id": "mixed",     "label": "Mixed / Unseen Weather (Adaptive)"},
        ],
        "enhancement_modes": [
            {"id": "auto",           "label": "⚡ Automated Multi-Method (Auto Weather)"},
            {"id": "micro_preserve", "label": "🎯 Micro Object Feature Preservation (<16px)"},
            {"id": "efficient",      "label": "⚡ Fast Guided Dehaze + Retinex + LUT"},
            {"id": "ia_yolo",        "label": "🔬 IA-YOLO Adaptive DIP"},
            {"id": "guided_dehaze",  "label": "🌫️ Guided Dehaze (Halo-Free)"},
            {"id": "msrcr",          "label": "☀️ Multi-Scale Retinex (MSRCR)"},
            {"id": "clahe",          "label": "🌓 YCrCb CLAHE Contrast"},
            {"id": "gamma",          "label": "🌙 Adaptive Gamma Boost"},
            {"id": "rain_removal",   "label": "🌧️ Directional Rain Streak Filter"},
            {"id": "snow_removal",   "label": "❄️ Snowflake Filter (Color Protected)"},
            {"id": "upscale_2x",     "label": "🔍 2x Upscale (Tiny Objects)"},
            {"id": "none",           "label": "Off (No Enhancement)"},
        ],
        "inference_profiles": [
            {"id": "fast",         "label": "Fast (Camera)"},
            {"id": "balanced",     "label": "Balanced (Default)"},
            {"id": "tiny_object",  "label": "Tiny Object (<24px)"},
            {"id": "micro_object", "label": "Micro Object (<16px)"},
            {"id": "max_recall",   "label": "Max Recall"},
        ],
        "size_categories":    ["micro", "tiny", "small", "medium", "large"],
        "default_conf_thresh": 0.12,
        "default_iou_thresh":  0.40,
        "default_profile":     "tiny_object",
    }


_DATASET_SUMMARY_CACHE: Dict[str, Any] = {"mtime": -1.0, "data": None}


def _compute_processed_dataset_summary() -> Dict[str, Any]:
    """Computes real image and scale-distribution stats from data/processed without hardcoding."""
    labels_root = Path(PROCESSED_DIR) / "labels"
    images_root = Path(PROCESSED_DIR) / "images"
    if not labels_root.exists() or not images_root.exists():
        return {}

    try:
        cur_mtime = max(labels_root.stat().st_mtime, images_root.stat().st_mtime)
    except OSError:
        cur_mtime = 0.0

    if _DATASET_SUMMARY_CACHE["data"] is not None and _DATASET_SUMMARY_CACHE["mtime"] == cur_mtime:
        return _DATASET_SUMMARY_CACHE["data"]

    total_images = sum(1 for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    dist = {"micro": 0, "tiny": 0, "small": 0, "medium": 0, "large": 0}
    total_ann = 0

    for txt in labels_root.rglob("*.txt"):
        try:
            with open(txt, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    area = float(parts[3]) * float(parts[4])
                    total_ann += 1
                    if area <= MICRO_AREA_THRESHOLD:
                        dist["micro"] += 1
                    elif area <= TINY_AREA_THRESHOLD:
                        dist["tiny"] += 1
                    elif area <= SMALL_AREA_THRESHOLD:
                        dist["small"] += 1
                    elif area <= MEDIUM_AREA_THRESHOLD:
                        dist["medium"] += 1
                    else:
                        dist["large"] += 1
        except Exception:
            continue

    summary = {
        "total_images": total_images,
        "total_annotations": total_ann,
        "object_size_distribution": dist,
    }
    _DATASET_SUMMARY_CACHE["mtime"] = cur_mtime
    _DATASET_SUMMARY_CACHE["data"] = summary
    return summary


@app.get("/api/metrics", tags=["Analytics"])
def get_metrics():
    """Returns real evaluation metrics from results/ and live processed dataset statistics."""
    def _read_json(path: Path) -> Dict[str, Any]:
        try:
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    metrics_dir = Path(RESULTS_DIR) / "metrics"
    ablation = _read_json(metrics_dir / "ablation_results.json")
    dataset_summary = _read_json(metrics_dir / "dataset_report.json") or _compute_processed_dataset_summary()
    weather_breakdown = _read_json(metrics_dir / "weather_breakdown.json")
    domain_gen = _read_json(metrics_dir / "domain_generalization.json")

    # Collect all evaluated experiment directories in results/ (eval_val_* or trained runs with metrics.json)
    eval_dirs = sorted(
        [d for d in Path(RESULTS_DIR).iterdir() if d.is_dir() and (d / "metrics.json").exists()],
        key=lambda d: (d / "metrics.json").stat().st_mtime,
        reverse=True,
    )
    if eval_dirs:
        latest = eval_dirs[0]
        eval_metrics = _read_json(latest / "metrics.json")
        tiny_metrics = _read_json(latest / "tiny_metrics.json")
        weather_metrics = _read_json(latest / "weather_metrics.json")

        if not ablation:
            rows = []
            for ed in eval_dirs:
                em = _read_json(ed / "metrics.json")
                tm = _read_json(ed / "tiny_metrics.json")
                if not em or em.get("status") != "EVALUATED":
                    continue
                model_label = Path(str(em.get("model", ed.name))).name
                label = f"{ed.name} ({model_label})" if not ed.name.startswith("eval_") else f"{model_label} ({ed.name})"
                rows.append({
                    "method": label,
                    "mAP": em.get("mAP50"),
                    "ap_tiny": tm.get("AP_tiny"),
                    "ap_small": tm.get("AP_small"),
                    "ap_medium": tm.get("AP_medium"),
                    "ap_large": tm.get("AP_large"),
                    "recall": em.get("recall"),
                    "latency_ms": em.get("latency_ms"),
                    "fps": em.get("fps"),
                })
            if rows:
                ablation = {
                    "ablation_study": rows,
                    "evaluation_metadata": {
                        "model": eval_metrics.get("model"),
                        "num_images": eval_metrics.get("num_images"),
                        "device": eval_metrics.get("device"),
                        "conf_thresh": eval_metrics.get("conf_thresh"),
                        "iou_thresh": eval_metrics.get("iou_thresh"),
                        "source": latest.name,
                    },
                }

        if not weather_breakdown and weather_metrics.get("per_weather"):
            weather_breakdown = {
                cond: {
                    "mAP": score,
                    "ap_tiny": None,
                    "recall": None,
                }
                for cond, score in weather_metrics["per_weather"].items()
                if cond != "unknown" and score is not None
            }

        if not domain_gen and (weather_metrics.get("AP_seen") is not None or weather_metrics.get("AP_unseen") is not None):
            ap_tiny_val = tiny_metrics.get("AP_tiny")
            seen_map = weather_metrics.get("AP_seen")
            unseen_map = weather_metrics.get("AP_unseen")
            domain_gen = {
                "seen": {"mAP": seen_map, "ap_tiny": ap_tiny_val} if seen_map is not None else None,
                "unseen": {"mAP": unseen_map, "ap_tiny": ap_tiny_val} if unseen_map is not None else None,
                "compound": None,
                "seen_weather_avg": {"map_50": seen_map, "ap_tiny": ap_tiny_val} if seen_map is not None else None,
                "unseen_weather_avg": {"map_50": unseen_map, "ap_tiny": ap_tiny_val} if unseen_map is not None else None,
                "compound_weather_avg": None,
            }

    return {
        "ablation_study": ablation,
        "dataset_summary": dataset_summary,
        "weather_breakdown": weather_breakdown,
        "domain_generalization": domain_gen,
    }


@app.get("/api/architecture", tags=["Architecture"])
def get_architecture_info():
    """Research pipeline stage and model architecture info."""
    num_cls = len(ml_service.model.names) if (ml_service.is_ready and ml_service.model) else 102
    return {
        "pipeline_stages": [
            "Input Image", "Vision Weather Classifier + Guided Enhancement",
            "SPD-Conv + YOLO Backbone", f"CLIP Text Embeddings ({num_cls:,} classes)",
            "P2-P5 Bi-Directional Adaptive Neck + Head",
            "Adaptive Micro-Zoom SAHI Tiled Inference",
            "Seam-Aware WBF + Soft-NMS + Scale-Adaptive Filter",
            "Temporal Class Smoothing (Camera)", "Result Formatting",
        ],
        "scale_aware": {
            "detection_heads": [
                "P2 (stride 4, 160x160 — Micro <16px)",
                "P3 (stride 8, 80x80)",
                "P4 (stride 16, 40x40)",
                "P5 (stride 32, 20x20)",
            ],
            "micro_area_threshold": 0.000625,
            "tiny_area_threshold": 0.0015,
        },
        "model_info": get_model_info(),
    }


# =============================================================================
# ACDC Dataset Explorer Endpoints (data/processed & data/external/acdc)
# =============================================================================

@app.get("/api/dataset/acdc/summary", tags=["Dataset"])
def get_acdc_summary():
    """Returns dataset summary from local processed data and archive status."""
    archive_path = Path(get_root()) / "data" / "external" / "acdc"
    rgb_anon = archive_path / "rgb_anon"
    
    stats = {
        "archive_available": rgb_anon.exists(),
        "archive_path": str(archive_path),
        "conditions": {},
        "processed_splits": {},
        "total_archive_images": 0,
        "total_processed_images": 0,
        "is_permanently_stored": True,
    }
    
    processed_dir = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "images")))
    labels_dir = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "labels")))
    
    # 1. Gather stats from local permanent processed storage
    if processed_dir.exists():
        for cond in ["fog", "night", "rain", "snow"]:
            stats["conditions"][cond] = {}
            for split in ["train", "val", "test"]:
                s_dir = processed_dir / split
                if s_dir.exists():
                    cnt = len(list(s_dir.glob(f"{cond}_*.png"))) + len(list(s_dir.glob(f"{cond}_*.jpg")))
                    stats["conditions"][cond][split] = cnt
                    
        for split in ["train", "val", "test"]:
            s_dir = processed_dir / split
            l_dir = labels_dir / split
            img_cnt = len(list(s_dir.glob("*.png"))) + len(list(s_dir.glob("*.jpg"))) if s_dir.exists() else 0
            lbl_cnt = len(list(l_dir.glob("*.txt"))) if l_dir.exists() else 0
            stats["processed_splits"][split] = {"images": img_cnt, "labels": lbl_cnt}
            stats["total_processed_images"] += img_cnt

    # 2. Check external archive if still present
    if rgb_anon.exists():
        for cond in ["fog", "night", "rain", "snow"]:
            c_dir = rgb_anon / cond
            if c_dir.exists():
                for s in ["train", "val", "test", "train_ref", "val_ref", "test_ref"]:
                    s_dir = c_dir / s
                    if s_dir.exists():
                        stats["total_archive_images"] += len(list(s_dir.glob("*/*.png")))
                
    return stats


@app.get("/api/dataset/acdc/samples", tags=["Dataset"])
def get_acdc_samples(condition: str = "fog", split: str = "val", limit: int = 24):
    """Returns sample image metadata from local processed storage (archive independent)."""
    processed_dir = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "images")))
    cond_lower = condition.lower()
    split_lower = split.lower()
    
    split_dir = processed_dir / split_lower
    samples = []
    
    if split_dir.exists():
        # Match images starting with the condition prefix (.png, .jpg, .jpeg)
        valid_exts = {".png", ".jpg", ".jpeg", ".webp"}
        all_matched = [p for p in split_dir.glob(f"{cond_lower}_*") if p.suffix.lower() in valid_exts]
        matches = sorted(all_matched)
        chosen = matches[:limit]
        for p in chosen:
            # stem example: fog_GOPR0476_frame_000761 or fog_dawn_foggy-001
            parts = p.stem.split("_")
            seq = parts[1] if len(parts) > 1 else ""
            samples.append({
                "filename": p.name,
                "relative_path": f"data/processed/images/{split_lower}/{p.name}",
                "absolute_path": str(p),
                "sequence": seq,
                "condition": cond_lower,
                "split": split_lower,
            })
        return {"samples": samples, "count": len(matches), "condition": condition, "split": split}
        
    # Fallback to archive if processed dir is missing
    archive_path = Path(get_root()) / "data" / "external" / "acdc" / "rgb_anon"
    target_dir = archive_path / cond_lower / split_lower if cond_lower != "normal" else archive_path / "fog" / f"{split_lower}_ref"
    if target_dir and target_dir.exists():
        all_pngs = sorted(list(target_dir.glob("*/*.png")))
        for p in all_pngs[:limit]:
            samples.append({
                "filename": p.name,
                "relative_path": str(p.relative_to(archive_path.parent)),
                "absolute_path": str(p),
                "sequence": p.parent.name,
                "condition": condition,
                "split": split,
            })
        return {"samples": samples, "count": len(all_pngs), "condition": condition, "split": split}
        
    return {"samples": [], "count": 0, "condition": condition, "split": split}


@app.get("/api/dataset/acdc/image-preview", tags=["Dataset"])
def get_acdc_image_preview(path: str):
    """Returns a resized web-optimized preview of an ACDC image as base64."""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found")
    img = cv2.imread(path)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot read image")
    h, w = img.shape[:2]
    if w > 960:
        nh = int(h * (960 / w))
        img = cv2.resize(img, (960, nh), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(buf).decode("utf-8")
    return {"image_b64": f"data:image/jpeg;base64,{b64}", "width": img.shape[1], "height": img.shape[0]}


@app.post("/api/dataset/acdc/detect-sample", tags=["Dataset"])
def detect_acdc_sample(req: ACDCDetectionRequest):
    """Directly detects objects on a sample from the ACDC dataset by disk path."""
    if not os.path.exists(req.image_path):
        raise HTTPException(status_code=404, detail="Image file not found on disk")
        
    img = cv2.imread(req.image_path)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
        
    inference_mode = "hybrid" if req.use_tiling else "full_image"
    weather = req.weather_condition
    if not weather or weather == "auto":
        from ml.data.weather_dataset import extract_domain_label, DEFAULT_DOMAIN_MAP
        inv_map = {v: k for k, v in DEFAULT_DOMAIN_MAP.items()}
        dom_idx = extract_domain_label(req.image_path, DEFAULT_DOMAIN_MAP, default=-1)
        weather = inv_map.get(dom_idx, "auto")

    return ml_service.predict(
        image_np=img,
        enhancement_mode=req.enhancement_mode or "auto",
        weather_condition=weather,
        inference_mode=inference_mode,
        conf_thresh=req.conf_thresh or 0.20,
        iou_thresh=req.iou_thresh or 0.50,
        return_annotated_image=True,
        profile=req.profile or "balanced",
        model_type=req.model_type or "auto",
        filename_hint=req.image_path,
    )


@app.get("/api/dataset/dawn/summary", tags=["Dataset"])
def get_dawn_summary():
    """Returns DAWN dataset ingestion status, counts, and breakdown by weather condition."""
    manifest_p = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "dawn_manifest.json")))
    if not manifest_p.exists():
        return {"ingested": False, "total_images": 0, "conditions": {}}
    try:
        with open(manifest_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "ingested": True,
            "source": data.get("source"),
            "total_images": len(data.get("images", [])),
            "total_labels": len(data.get("labels", [])),
            "by_condition": data.get("by_condition", {}),
        }
    except Exception as e:
        return {"ingested": False, "error": str(e)}


@app.get("/api/dataset/dawn/samples", tags=["Dataset"])
def get_dawn_samples(condition: str = "fog", limit: int = 12):
    """Returns sample image paths from the DAWN dataset for a given weather condition."""
    processed_dir = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "images", "val")))
    cond_lower = condition.lower()
    samples = []
    if processed_dir.exists():
        matches = sorted(list(processed_dir.glob(f"{cond_lower}_dawn_*")))
        for p in matches[:limit]:
            samples.append({
                "filename": p.name,
                "relative_path": f"data/processed/images/val/{p.name}",
                "absolute_path": str(p),
                "condition": cond_lower,
                "dataset": "DAWN",
            })
    return {"samples": samples, "count": len(samples), "condition": condition}


@app.post("/api/dataset/dawn/detect-sample", tags=["Dataset"])
def detect_dawn_sample(req: ACDCDetectionRequest):
    """Runs object detection directly on an ingested or raw DAWN sample."""
    return detect_acdc_sample(req)


# =============================================================================
# Detection Endpoints
# =============================================================================


@app.post("/api/detect/image", tags=["Inference"])
async def detect_image(
    file:              UploadFile = File(...),
    enhancement_mode:  str   = Form("auto"),
    weather_condition: str   = Form("auto"),
    use_tiling:        bool  = Form(True),
    conf_thresh:       float = Form(0.30),
    iou_thresh:        float = Form(0.50),
    profile:           str   = Form("balanced"),
    model_type:        str   = Form("auto"),
):
    """Runs full detection pipeline on an uploaded image with YOLOv8-STE or IA-YOLO."""
    try:
        img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
        inference_mode = "hybrid" if use_tiling else "full_image"
        return ml_service.predict(
            image_np=img, enhancement_mode=enhancement_mode,
            weather_condition=weather_condition, inference_mode=inference_mode,
            conf_thresh=conf_thresh, iou_thresh=iou_thresh,
            return_annotated_image=True, profile=profile,
            model_type=model_type,
            use_tiling=use_tiling,
            filename_hint=file.filename,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/weather/analyze", tags=["Analytics"])
async def analyze_weather_endpoint(file: UploadFile = File(...)):
    """Runs automated vision-based adverse weather classification and scene analysis."""
    try:
        content = await file.read()
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
        analysis = ml_service.efficient_enhancer.analyze_scene(img, filename_hint=file.filename)
        return {
            "success": True,
            "filename": file.filename,
            **analysis,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect/frame", tags=["Inference"])
def detect_frame(req: FrameDetectionRequest):
    """Real-time camera frame detection with per-session temporal anti-flicker smoothing."""
    try:
        img = cv2.imdecode(
            np.frombuffer(base64.b64decode(req.image_b64.split(",")[-1]), np.uint8),
            cv2.IMREAD_COLOR,
        )
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode frame.")

        inference_mode = "hybrid" if bool(req.use_tiling) else "full_image"
        res = ml_service.predict(
            image_np=img,
            enhancement_mode=req.enhancement_mode or "auto",
            weather_condition=req.weather_condition or "auto",
            inference_mode=inference_mode,
            conf_thresh=req.conf_thresh if req.conf_thresh is not None else 0.30,
            iou_thresh=req.iou_thresh   if req.iou_thresh  is not None else 0.50,
            return_annotated_image=bool(req.return_annotated_image),
            profile=req.profile or "fast",
            model_type=req.model_type or "auto",
        )

        sid = req.session_id or "default"
        if sid not in _trackers:
            _trackers[sid] = TemporalClassSmoother(history=7, iou_thresh=0.45)
        res["detections"] = _trackers[sid].update(res["detections"])
        return res

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/detect/video", tags=["Inference"])
async def detect_video(
    file:              UploadFile = File(...),
    enhancement_mode:  str  = Form("auto"),
    weather_condition: str  = Form("auto"),
    conf_thresh:       float = Form(0.30),
    sample_stride:     int  = Form(5),
    max_frames:        int  = Form(60),
    profile:           str  = Form("fast"),
    use_tiling:        bool = Form(False),
    model_type:        str  = Form("auto"),
):
    """Samples and analyses frames from an uploaded video file."""
    try:
        suffix = os.path.splitext(file.filename)[-1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            inference_mode = "hybrid" if use_tiling else "full_image"
            return ml_service.predict_video(
                video_path=tmp_path, sample_stride=sample_stride,
                max_frames=max_frames, enhancement_mode=enhancement_mode,
                weather_condition=weather_condition, conf_thresh=conf_thresh,
                profile=profile, inference_mode=inference_mode,
                model_type=model_type,
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Server Entrypoint
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
