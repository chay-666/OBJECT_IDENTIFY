"""
True Research Model Architecture combining YOLOv8-P2, WeightedBiFPN, and GRL.

This module provides the final architectural integration:
    Input → YOLOv8-P2 Backbone/Neck → [P2, P3, P4, P5]
                                            ↓
                                       BiFPN Pre-Hook (fuses P2+P3)
                                            ↓
                                       Detect Head → detection loss
                                            +
                                       P3 features → GRL → DomainClassifier
"""
import sys
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple, Union

import torch
import torch.nn as nn
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.models.feature_fusion import build_fusion, AdaptiveFeatureFusion
from ml.models.spd_conv import replace_stride2_conv_with_spd, SPDConv
from ml.models.yolov8_p2 import P2BackboneFeatureExtractor, DETECT_LAYER_IDX, P3_NECK_LAYER_IDX


def apply_detect_cls_width(yolo_model_nn: nn.Module, c3_width: Optional[int]) -> None:
    """
    Sets Detect.cv3 intermediate channel width (e.g. c3_width=80 matching COCO Detect)
    so pretrained classification convs/BNs transfer without channel pruning.
    No-op if c3_width is None or already matches.
    """
    if not c3_width or int(c3_width) <= 0:
        return
    c3 = int(c3_width)
    seq = getattr(yolo_model_nn, "model", yolo_model_nn)
    det = None
    for m in reversed(list(seq)):
        if type(m).__name__ in ("Detect", "Segment", "Pose"):
            det = m
            break
    if det is None or not hasattr(det, "cv3"):
        return

    from ultralytics.nn.modules import Conv
    nc = int(det.nc)
    for h_idx in range(len(det.cv3)):
        old_seq = det.cv3[h_idx]
        cur_c3 = old_seq[0].conv.out_channels
        if cur_c3 == c3:
            continue
        in_ch = old_seq[0].conv.in_channels
        det.cv3[h_idx] = nn.Sequential(
            Conv(in_ch, c3, 3),
            Conv(c3, c3, 3),
            nn.Conv2d(c3, nc, 1),
        )


class ResearchDetector(nn.Module):
    """
    Research Model Architecture integrating:
    1. SPD-Conv (Space-to-Depth Convolution) in backbone downsampling stages
    2. P2 High-Resolution Feature Extraction (stride 4, 160x160 for 640 input)
    3. Adaptive Multi-Scale Feature Fusion with learnable non-negative normalized weights
    4. 4-Scale Detection Head [P2, P3, P4, P5]
    """
    def __init__(
        self,
        yolo_model: YOLO,
        fusion_type: str = "adaptive",
        num_fusion_features: int = 2,
        spd_conv_enabled: bool = False,
        spd_stages: List[int] = [1, 3],
    ):
        super().__init__()
        self.yolo = yolo_model
        self.yolo_nn = self.yolo.model  # The internal nn.Module
        self.fusion_type = fusion_type
        self.num_fusion_features = num_fusion_features
        self.spd_conv_enabled = spd_conv_enabled
        self.spd_stages = spd_stages

        self.replaced_spd_layers = []
        if self.spd_conv_enabled:
            self.replaced_spd_layers = replace_stride2_conv_with_spd(
                self.yolo_nn.model, layer_indices=self.spd_stages
            )

        self.fusion_module = None
        self._hook_handle = None
        self.bifpn_ran = False

        if fusion_type not in ("none", "", None, False):
            self._setup_fusion()

    def _find_detect_layer(self) -> nn.Module:
        """Dynamically locate the Detect / WorldDetect head across 3-head and 4-head YOLO models."""
        seq = self.yolo_nn.model
        for m in reversed(list(seq)):
            if type(m).__name__ in ("Detect", "WorldDetect", "Segment", "Pose"):
                return m
        if len(seq) > DETECT_LAYER_IDX:
            return seq[DETECT_LAYER_IDX]
        return seq[-1]

    def _setup_fusion(self):
        # Dynamically locate Detect head so both 3-head and 4-head specs work cleanly
        detect_layer = self._find_detect_layer()

        # Probe input shapes
        dummy = torch.zeros(1, 3, 256, 256)
        shapes = []

        # Hook the Detect layer temporarily to inspect its input feature channels
        def probe_hook(m, args):
            x = args[0]
            count = min(self.num_fusion_features, len(x)) if isinstance(x, (list, tuple)) else 0
            for i in range(count):
                shapes.append(x[i].shape[1])
            return args

        h = detect_layer.register_forward_pre_hook(probe_hook)
        self.yolo_nn.eval()
        with torch.no_grad():
            self.yolo_nn(dummy)
        h.remove()

        if len(shapes) < 2:
            raise RuntimeError("Could not probe at least 2 Detect layer inputs for fusion.")

        # Build the fusion module
        self.fusion_module = build_fusion(self.fusion_type, shapes, out_channels=shapes[0])

        # Register the permanent pre-hook
        self._hook_handle = detect_layer.register_forward_pre_hook(self._fusion_hook)

    def _fusion_hook(self, module, args):
        """
        Intercepts inputs to the Detect layer.
        args[0] is a list of tensors [P2, P3, P4, P5].
        We fuse the first `num_fusion_features` (e.g. P2 and P3) and replace P2 with the result.
        """
        if self.fusion_module is None:
            return args
            
        x = args[0]
        if isinstance(x, (list, tuple)) and len(x) >= self.num_fusion_features:
            # Fuse features
            features_to_fuse = [x[i] for i in range(self.num_fusion_features)]
            fused_p2 = self.fusion_module(features_to_fuse)
            
            # Replace the P2 feature map (index 0) with the fused version
            new_x = list(x)
            new_x[0] = fused_p2
            
            self.bifpn_ran = True
            return (new_x,)
        
        return args

    def forward(self, x):
        self.bifpn_ran = False
        return self.yolo_nn(x)
        
    def train(self, mode=True):
        self.yolo_nn.train(mode)
        if self.fusion_module:
            self.fusion_module.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def load_compatible_state_dict(
        self,
        state_dict: Dict[str, Any],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """
        Loads pretrained weights safely, mapping existing weights and reporting
        missing (e.g. new SPDConv or Fusion modules) and unexpected keys.
        """
        current_dict = self.state_dict()
        filtered_dict = {}
        missing_keys = []
        unexpected_keys = []
        mismatched_shapes = []

        for k, v in state_dict.items():
            if k in current_dict:
                if current_dict[k].shape == v.shape:
                    filtered_dict[k] = v
                else:
                    mismatched_shapes.append(f"{k} (ckpt: {v.shape} vs model: {current_dict[k].shape})")
            else:
                unexpected_keys.append(k)

        for k in current_dict:
            if k not in filtered_dict:
                missing_keys.append(k)

        current_dict.update(filtered_dict)
        self.load_state_dict(current_dict, strict=False)

        if missing_keys:
            print(f"[MODEL LOAD] Missing keys initialized from scratch ({len(missing_keys)} parameters, e.g. newly added SPD-Conv / Fusion layers)")
        if mismatched_shapes:
            print(f"[MODEL LOAD] Mismatched shapes reinitialized ({len(mismatched_shapes)} layers): {mismatched_shapes[:3]}")

        return missing_keys, unexpected_keys

    def save_checkpoint(self, path: Union[str, Path], extra_meta: Optional[Dict] = None):
        """Saves a research checkpoint with full architectural configuration."""
        ckpt = {
            "model_spec": getattr(self, "model_spec", "yolov8n-p2.yaml"),
            "spd_conv_enabled": self.spd_conv_enabled,
            "spd_stages": self.spd_stages,
            "fusion_type": self.fusion_type,
            "num_fusion_features": self.num_fusion_features,
            "state_dict": self.state_dict(),
        }
        if extra_meta:
            ckpt.update(extra_meta)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, str(path))
        print(f"[MODEL] Saved checkpoint to {path}")


def _cfg_get(ns, key: str, default=None):
    """Safely retrieves nested attributes from SimpleNamespace or dict."""
    curr = ns
    for part in key.split('.'):
        if curr is None:
            return default
        if isinstance(curr, dict):
            curr = curr.get(part, default)
        else:
            curr = getattr(curr, part, default)
    return curr if curr is not None else default


def build_research_model(cfg=None, **kwargs) -> ResearchDetector:
    """
    Factory function to build the full research model based on config or kwargs.
    Supports:
        - backbone: yolov8n | yolov8s | yolov8m
        - p2: enabled (True/False)
        - spd_conv: enabled (True/False), stages: [1, 3]
        - feature_fusion: type ('adaptive' | 'weighted_bifpn' | 'none')
    """
    model_name = "yolov8n"
    p2_enabled = True
    spd_enabled = False
    spd_stages = [1, 3]
    fusion_type = "adaptive"
    num_fusion = 2
    num_classes = 80

    if cfg is not None:
        model_name = _cfg_get(cfg, "model.backbone", "yolov8n")
        p2_enabled = _cfg_get(cfg, "model.p2.enabled", True)
        spd_enabled = _cfg_get(cfg, "model.spd_conv.enabled", False)
        spd_stages = _cfg_get(cfg, "model.spd_conv.stages", [1, 3])
        fusion_type = _cfg_get(cfg, "model.feature_fusion.type", "adaptive")
        num_fusion = _cfg_get(cfg, "model.feature_fusion.num_features", 2)
        num_classes = _cfg_get(cfg, "detection.num_classes", 80)

    # Allow kwargs overrides
    p2_enabled = kwargs.get('p2_enabled', p2_enabled)
    spd_enabled = kwargs.get('spd_enabled', spd_enabled)
    spd_stages = kwargs.get('spd_stages', spd_stages)
    fusion_type = kwargs.get('fusion_type', fusion_type)
    num_fusion = kwargs.get('num_fusion', num_fusion)
    num_classes = kwargs.get('num_classes', num_classes)
    model_spec = kwargs.get('model_spec', None)

    if not model_spec:
        clean_backbone = model_name.replace(".yaml", "").replace(".pt", "")
        if p2_enabled and "-p2" not in clean_backbone:
            model_spec = f"{clean_backbone}-p2.yaml"
        else:
            model_spec = f"{clean_backbone}.yaml"

    yolo = YOLO(model_spec)
    if num_classes and num_classes != 80:
        yolo.model.nc = num_classes

    detector = ResearchDetector(
        yolo_model=yolo,
        fusion_type=fusion_type if p2_enabled else "none",
        num_fusion_features=num_fusion,
        spd_conv_enabled=spd_enabled,
        spd_stages=spd_stages,
    )
    detector.model_spec = model_spec
    return detector
