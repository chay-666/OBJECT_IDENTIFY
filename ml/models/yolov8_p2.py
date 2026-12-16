"""
True YOLOv8 P2 integration via the official Ultralytics yolov8-p2.yaml.

This module provides factory functions and a domain-adversarial wrapper
around the official YOLOv8-P2 model.

Architecture (verified):
  Layer  0: Conv     -1          # Backbone P1/2
  Layer  1: Conv     -1          # Backbone P2/4
  Layer  2: C2f      -1          # Backbone P2 features (stride 4)
  Layer  3: Conv     -1          # Backbone P3/8
  Layer  4: C2f      -1          # Backbone P3 features
  Layer  5: Conv     -1          # Backbone P4/16
  Layer  6: C2f      -1          # Backbone P4 features
  Layer  7: Conv     -1          # Backbone P5/32
  Layer  8: C2f      -1          # Backbone P5 features
  Layer  9: SPPF     -1          # Backbone P5-spp
  Layer 10: Upsample -1          # Head: upsample P5
  Layer 11: Concat   [-1, 6]     # Head: cat P4
  Layer 12: C2f      -1          # Head: P4-neck
  Layer 13: Upsample -1          # Head: upsample P4-neck
  Layer 14: Concat   [-1, 4]     # Head: cat P3
  Layer 15: C2f      -1          # Head: P3-neck  ← DA feature tap point
  Layer 16: Upsample -1          # Head: upsample P3-neck
  Layer 17: Concat   [-1, 2]     # Head: cat backbone P2
  Layer 18: C2f      -1          # Head: P2-neck  ← P2 detect features (stride 4)
  Layer 19: Conv     -1          # PAN: P2→P3
  Layer 20: Concat   [-1, 15]    # PAN: cat P3-neck
  Layer 21: C2f      -1          # PAN: P3-out  (stride 8)
  Layer 22: Conv     -1          # PAN: P3→P4
  Layer 23: Concat   [-1, 12]    # PAN: cat P4-neck
  Layer 24: C2f      -1          # PAN: P4-out  (stride 16)
  Layer 25: Conv     -1          # PAN: P4→P5
  Layer 26: Concat   [-1, 9]     # PAN: cat P5-spp
  Layer 27: C2f      -1          # PAN: P5-out  (stride 32)
  Layer 28: Detect   [18,21,24,27]  ← Detect on P2/P3/P4/P5

Strides: [4, 8, 16, 32] — verified by running YOLO('yolov8-p2.yaml')
P2 is a REAL part of the Ultralytics detection graph, not a hook/auxiliary head.

DA feature tap:
  Layer 15 (P3-neck C2f output) is used for the domain classifier.
  This is before the P2 upsample branch, so it represents multi-scale
  backbone knowledge without being specific to P2 resolution.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# ─── Ultralytics availability ────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _ULYolo
    _HAS_ULTRALYTICS = True
except ImportError:
    _HAS_ULTRALYTICS = False

# ─── Layer constants (verified against yolov8-p2.yaml) ──────────────────────
# These are the layer indices for YOLOv8-P2 (any scale: n/s/m/l/x).
# They are NOT hardcoded for a single checkpoint — they match the YAML structure
# which is identical across all scales (only channel widths differ).
P2_NECK_LAYER_IDX = 18   # C2f output that feeds P2 detection head (stride 4)
P3_NECK_LAYER_IDX = 15   # C2f output at P3-neck — used as DA feature tap
DETECT_LAYER_IDX  = 28   # Detect layer index in P2 model


def build_p2_model(
    scale: str = "n",
    num_classes: int = 80,
    weights_path: Optional[str] = None,
) -> "_ULYolo":
    """
    Build a YOLOv8-P2 model using the official Ultralytics YAML.

    This creates a model with 4 detection strides: [4, 8, 16, 32].
    P2 is a genuine part of the detection graph — layer 18 feeds Detect layer 28.

    Args:
        scale:        'n', 's', 'm', 'l', or 'x'
        num_classes:  number of detection classes
        weights_path: optional .pt checkpoint to load (None = random weights)

    Returns:
        Ultralytics YOLO model (with random or loaded weights)

    Raises:
        ImportError: if ultralytics is not installed
        ValueError:  if scale is invalid
    """
    if not _HAS_ULTRALYTICS:
        raise ImportError("ultralytics package required: pip install ultralytics")

    valid_scales = ("n", "s", "m", "l", "x")
    if scale not in valid_scales:
        raise ValueError(f"scale must be one of {valid_scales}, got '{scale}'")

    if weights_path:
        model = _ULYolo(weights_path)
        # Verify it has P2 strides
        strides = model.model.stride
        if len(strides) < 4:
            warnings.warn(
                f"Loaded model has {len(strides)} strides — expected 4 for P2. "
                "Strides: " + str(strides.tolist())
            )
    else:
        model = _ULYolo(f"yolov8{scale}-p2.yaml")
        # Override nc if needed
        if num_classes != 80:
            model.model.nc = num_classes

    return model


def get_p2_layer_indices(yolo_model) -> dict:
    """
    Verify and return the key layer indices for a P2 model.

    Returns:
        dict with keys: p2_neck, p3_neck, detect, strides, num_strides
    """
    seq = yolo_model.model.model
    strides = yolo_model.model.stride.tolist()
    detect_type = type(seq[-1]).__name__

    return {
        "p2_neck_idx":    P2_NECK_LAYER_IDX,
        "p3_neck_idx":    P3_NECK_LAYER_IDX,
        "detect_idx":     DETECT_LAYER_IDX,
        "strides":        strides,
        "num_strides":    len(strides),
        "has_p2_stride":  4.0 in strides,
        "detect_type":    detect_type,
        "total_layers":   len(seq),
    }


class P2BackboneFeatureExtractor:
    """
    Registers forward hooks on a YOLOv8-P2 model to capture intermediate
    feature maps for domain-adversarial training.

    The P3-neck output (layer 15) is used as the DA feature tap because:
    1. It is produced by the backbone + FPN, capturing multi-scale context
    2. It is before the P2 upsample branch (so it influences P2 indirectly)
    3. It has reasonable spatial resolution (H/8, W/8) for domain classification

    Usage:
        extractor = P2BackboneFeatureExtractor(yolo_model)
        extractor.register()
        _ = yolo_model.model(x)  # forward pass
        p3_feats = extractor.p3_features  # (B, C, H/8, W/8)
        extractor.clear()
    """

    def __init__(self, yolo_model):
        self.model  = yolo_model
        self._hooks = []
        self.p3_features: Optional[torch.Tensor] = None
        self.p2_features: Optional[torch.Tensor] = None

    def register(self):
        """Register hooks. Call before forward passes."""
        seq = self.model.model.model

        def _p3_hook(m, inp, out):
            self.p3_features = out

        def _p2_hook(m, inp, out):
            self.p2_features = out

        if len(seq) > P3_NECK_LAYER_IDX:
            self._hooks.append(seq[P3_NECK_LAYER_IDX].register_forward_hook(_p3_hook))
        if len(seq) > P2_NECK_LAYER_IDX:
            self._hooks.append(seq[P2_NECK_LAYER_IDX].register_forward_hook(_p2_hook))

    def remove(self):
        """Unregister all hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear(self):
        """Reset captured feature tensors."""
        self.p3_features = None
        self.p2_features = None

    def has_features(self) -> bool:
        return self.p3_features is not None
