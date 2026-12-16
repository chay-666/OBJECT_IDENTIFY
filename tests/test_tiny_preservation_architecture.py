"""
Comprehensive Unit and Integration Test Suite for Tiny-Object Feature Preservation.

Covers:
1. SPD-Conv (Space-to-Depth Convolution): dimensions, forward, backward, odd-padding
2. Adaptive Multi-Scale Feature Fusion: learnable weights, spatial alignment, gradient flow
3. P2 High-Resolution Feature Extraction: 4-scale strides [4, 8, 16, 32], anchor counts
4. Scale-Aware Bounding Box Loss: scale weights across tiny/small/med/large, loss computation
5. Complete Model Forward & Backward Pass
6. Backend ML Service & API compatibility: image inference, camera inference, empty/no-object handling
"""
import os
import sys
import base64
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.models.spd_conv import SpaceToDepth, SPDConv, replace_stride2_conv_with_spd
from ml.models.feature_fusion import AdaptiveFeatureFusion, build_fusion
from ml.models.scale_aware_loss import ScaleAwareBboxLoss, build_scale_aware_detection_loss
from ml.models.research_model import ResearchDetector, build_research_model
from ml.training.joint_trainer import JointDATrainer
from backend.services.ml_service import MLInferenceService, TemporalClassSmoother


# =============================================================================
# 1. SPD-Conv Tests
# =============================================================================

def test_space_to_depth_dimensions():
    """Verify SpaceToDepth transforms [B, C, H, W] -> [B, 4C, H/2, W/2]."""
    s2d = SpaceToDepth(block_size=2)
    x = torch.randn(2, 8, 32, 32)
    out = s2d(x)
    assert out.shape == (2, 32, 16, 16), f"Expected (2, 32, 16, 16), got {out.shape}"


def test_space_to_depth_odd_dimensions():
    """Verify SpaceToDepth gracefully handles odd height and width via padding."""
    s2d = SpaceToDepth(block_size=2)
    x = torch.randn(1, 4, 33, 47)
    out = s2d(x)
    # 33 -> padded to 34 -> /2 = 17; 47 -> padded to 48 -> /2 = 24
    assert out.shape == (1, 16, 17, 24), f"Odd dimension padding failed: {out.shape}"


def test_spd_conv_forward_backward():
    """Verify SPDConv forward transformation and gradient backpropagation."""
    spd = SPDConv(c1=16, c2=32, k=3, s=1)
    x = torch.randn(2, 16, 64, 64, requires_grad=True)
    out = spd(x)
    assert out.shape == (2, 32, 32, 32)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()
    assert not torch.isinf(x.grad).any()


def test_spd_conv_backbone_replacement():
    """Verify that replace_stride2_conv_with_spd replaces specified stride-2 layers."""
    from ultralytics import YOLO
    model = YOLO("yolov8n-p2.yaml")
    replaced = replace_stride2_conv_with_spd(model.model.model, layer_indices=[1, 3])
    assert 1 in replaced
    assert 3 in replaced
    assert isinstance(model.model.model[1], SPDConv)
    assert isinstance(model.model.model[3], SPDConv)


# =============================================================================
# 2. Adaptive Multi-Scale Feature Fusion Tests
# =============================================================================

def test_adaptive_feature_fusion_forward():
    """Verify AdaptiveFeatureFusion fuses P2 and upsampled P3 to P2 spatial resolution."""
    fusion = AdaptiveFeatureFusion(in_channels_list=[64, 128], out_channels=64, eps=1e-4)
    p2 = torch.randn(2, 64, 160, 160, requires_grad=True)
    p3 = torch.randn(2, 128, 80, 80, requires_grad=True)

    out = fusion([p2, p3])
    assert out.shape == (2, 64, 160, 160), f"Expected (2, 64, 160, 160), got {out.shape}"

    # Weights must be strictly positive and sum to ~1.0
    weights = fusion.fusion_weights.tolist()
    assert len(weights) == 2
    assert all(w > 0 for w in weights)
    assert abs(sum(weights) - 1.0) < 1e-3


def test_adaptive_feature_fusion_gradients():
    """Verify that gradients propagate back through both input branches and learnable alphas."""
    fusion = AdaptiveFeatureFusion(in_channels_list=[32, 64], out_channels=32)
    p2 = torch.randn(1, 32, 40, 40, requires_grad=True)
    p3 = torch.randn(1, 64, 20, 20, requires_grad=True)

    out = fusion([p2, p3])
    loss = (out ** 2).sum()
    loss.backward()

    assert p2.grad is not None and not torch.isnan(p2.grad).any()
    assert p3.grad is not None and not torch.isnan(p3.grad).any()
    assert fusion.alphas.grad is not None and not torch.isnan(fusion.alphas.grad).any()


# =============================================================================
# 3. Scale-Aware Tiny-Object Detection Loss Tests
# =============================================================================

def test_scale_aware_weights_monotonic():
    """Verify that smaller boxes receive strictly larger regression weights than larger boxes."""
    loss_module = ScaleAwareBboxLoss(alpha=0.15, max_weight=10.0, normalize_weights=False)
    imgsz = torch.tensor([640.0, 640.0])

    boxes = torch.tensor([
        [10.0, 10.0, 22.0, 22.0],       # Tiny: 12x12
        [50.0, 50.0, 80.0, 80.0],       # Small: 30x30
        [100.0, 100.0, 200.0, 200.0],   # Medium: 100x100
        [0.0, 0.0, 300.0, 300.0],       # Large: 300x300
    ])

    w = loss_module.compute_scale_weights(boxes, imgsz)
    assert w[0] > w[1] > w[2] > w[3], f"Expected descending weights, got {w.tolist()}"
    assert w[0].item() > 4.0, "Tiny object must receive significant weight emphasis"


def test_scale_aware_loss_execution():
    """Verify complete loss calculation and gradient backward pass."""
    from ultralytics import YOLO
    model = YOLO("yolov8n-p2.yaml")
    loss_fn = build_scale_aware_detection_loss(model.model, alpha=0.15)

    imgs = torch.randn(2, 3, 640, 640)
    batch = {
        "img": imgs,
        "bboxes": torch.tensor([[0.5, 0.5, 0.02, 0.02], [0.3, 0.3, 0.2, 0.2]]),
        "cls": torch.tensor([[0], [1]]),
        "batch_idx": torch.tensor([0, 1]),
    }

    preds = model.model(imgs)
    det_loss, loss_items = loss_fn(preds, batch)
    total_loss = det_loss.sum()
    assert not torch.isnan(total_loss)
    assert total_loss.item() > 0.0

    total_loss.backward()
    # Check that model parameters received gradients
    has_grads = any(p.grad is not None and not torch.isnan(p.grad).any() for p in model.model.parameters())
    assert has_grads, "Model parameters must receive valid gradients"


# =============================================================================
# 4. Research Model Architecture & 4-Head Strides
# =============================================================================

def test_research_model_architecture():
    """Verify ResearchDetector integrates P2, SPD-Conv, and Adaptive Fusion into 4 detection heads."""
    model = build_research_model(
        model_spec="yolov8n-p2.yaml",
        spd_enabled=True,
        spd_stages=[1, 3],
        fusion_type="adaptive",
    )
    assert model.spd_conv_enabled is True
    assert len(model.replaced_spd_layers) == 2
    assert isinstance(model.fusion_module, AdaptiveFeatureFusion)

    strides = model.yolo_nn.stride.tolist()
    assert len(strides) == 4, f"Expected 4 detection strides, got {strides}"
    assert strides == [4.0, 8.0, 16.0, 32.0], f"Expected strides [4, 8, 16, 32], got {strides}"


def test_research_model_eval_and_train_forward():
    """Verify forward execution in both training and evaluation modes."""
    model = build_research_model(
        model_spec="yolov8n-p2.yaml",
        spd_enabled=True,
        spd_stages=[1, 3],
        fusion_type="adaptive",
    )

    # Eval mode forward
    model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        eval_preds = model(x)
    assert model.bifpn_ran is True, "Fusion hook must execute during evaluation"

    # Train mode forward
    model.train()
    x_train = torch.randn(2, 3, 640, 640, requires_grad=True)
    train_preds = model(x_train)
    assert model.bifpn_ran is True, "Fusion hook must execute during training"


# =============================================================================
# 5. JointDATrainer Smoke Test
# =============================================================================

def test_joint_trainer_smoke_test():
    """Verify JointDATrainer passes end-to-end 3-step synthetic gradient verification."""
    result = JointDATrainer.run_smoke_test()
    assert result["smoke_pass"] is True
    assert result["bb_changed"] is True
    assert result["bf_changed"] is True
    assert result["spd_conv_enabled"] is True


# =============================================================================
# 6. Backend Inference Service & Application Compatibility
# =============================================================================

def test_ml_service_image_inference():
    """Verify image inference works with proposed architecture and returns valid detections."""
    svc = MLInferenceService()
    # Wait up to 5s if loading
    import time
    for _ in range(25):
        if svc.is_ready and svc.model is not None:
            break
        time.sleep(0.2)

    # Test dummy 640x640 traffic scene image
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (140, 140), (255, 255, 255), -1)  # tiny object
    cv2.circle(img, (300, 300), 10, (0, 0, 255), -1)

    res = svc.predict(
        image_np=img,
        enhancement_mode="auto",
        profile="fast",
        model_type="proposed-tiny-weather",
    )
    assert "detections" in res
    assert "object_count" in res
    assert "timings_ms" in res
    assert "estimated_weather" in res


def test_ml_service_camera_inference_empty_and_no_object():
    """Verify camera inference handles empty images, no-object images, and temporal smoothing."""
    svc = MLInferenceService()
    import time
    for _ in range(25):
        if svc.is_ready and svc.model is not None:
            break
        time.sleep(0.2)

    smoother = TemporalClassSmoother(history=5)

    # 1. Empty all-black image
    empty_img = np.zeros((480, 640, 3), dtype=np.uint8)
    res_empty = svc.predict(
        image_np=empty_img,
        enhancement_mode="none",
        profile="fast",
    )
    assert res_empty["object_count"] == 0
    assert len(res_empty["detections"]) == 0

    # Smooth empty detections
    smoothed = smoother.update(res_empty["detections"])
    assert len(smoothed) == 0

    # 2. Camera frame temporal smoothing with dummy detections
    dummy_dets = [
        {"class_id": 0, "class_name": "car", "confidence": 0.85, "bbox_xyxy": [50, 50, 150, 150]},
    ]
    smoothed_dets = smoother.update(dummy_dets)
    assert len(smoothed_dets) == 1
    assert smoothed_dets[0]["class_name"] == "car"
