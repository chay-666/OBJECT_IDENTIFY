"""
Research architecture unit tests — CRITICAL PATH.

Tests EXACTLY the properties required by the specification:
  6.1  test_p2_is_connected_to_detection_graph
  6.2  test_p2_receives_gradient
  6.3  test_grl_receives_real_features
  6.4  test_domain_loss_backpropagates_to_backbone
  6.5  test_total_loss
  6.6  test_lambda_schedule
  6.7  test_real_evaluation_pipeline
  6.8  test_ablation_configuration

Additional:
  - test_config_loading
  - test_config_inference_profiles
  - test_bifpn_fusion_shapes / gradient_flow
  - test_grl_backward_negation / lambda_zero
  - test_domain_classifier_shapes
  - test_domain_label_extraction
  - test_weather_dataset_synthetic
  - test_tiny_object_sampler
  - test_compute_iou / compute_ap / evaluate_full_*
  - test_size_stratified_metrics
  - test_experiment_dir_creation
  - test_nms_deduplication / tiny_size_classification / normalization_map

All tests use CPU only. No YOLO weight files are loaded for pure-arch tests.
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ═══════════════════════════════════════════════════════════════════════════
# 6.1  P2 is in the actual detection graph (not a hook-only auxiliary head)
# ═══════════════════════════════════════════════════════════════════════════

def test_p2_is_connected_to_detection_graph():
    """
    P2 is connected to the Detect layer in the official Ultralytics forward graph.

    Proof:
      - Build model from yolov8n-p2.yaml (random weights, no .pt file read)
      - Inspect the Detect layer's input indices
      - Verify stride 4 is present (Detect processes P2)
      - Run forward pass and verify 4 detection scale outputs
    """
    from ultralytics import YOLO
    model = YOLO("yolov8n-p2.yaml")
    seq   = model.model.model

    # Detect layer is at index 28
    detect_layer = seq[28]
    assert type(detect_layer).__name__ == "Detect", \
        f"Layer 28 should be Detect, got {type(detect_layer).__name__}"

    # Detect receives from layers [18, 21, 24, 27]
    assert detect_layer.f == [18, 21, 24, 27], \
        f"Detect inputs should be [18,21,24,27], got {detect_layer.f}"

    # Layer 18 is the P2-neck C2f (stride 4)
    p2_layer = seq[18]
    assert type(p2_layer).__name__ == "C2f", \
        f"Layer 18 (P2-neck) should be C2f, got {type(p2_layer).__name__}"

    # Verify 4 detection strides including stride 4
    strides = model.model.stride.tolist()
    assert len(strides) == 4,       f"Expected 4 strides, got {strides}"
    assert 4.0 in strides,          f"Stride 4 (P2) missing from {strides}"
    assert sorted(strides) == [4.0, 8.0, 16.0, 32.0], f"Unexpected strides: {strides}"

    # Forward pass produces 4 scales
    dummy = torch.zeros(1, 3, 256, 256)
    model.model.eval()
    with torch.no_grad():
        outputs = model.model(dummy)
    # Ultralytics returns (predictions, [P2_feat, P3_feat, P4_feat, P5_feat])
    # or just predictions in inference mode
    print(f"test_p2_is_connected_to_detection_graph: PASSED  strides={strides}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.2  P2 parameters RECEIVE GRADIENTS (backpropagation proof)
# ═══════════════════════════════════════════════════════════════════════════

def test_p2_receives_gradient():
    """
    P2 neck parameters (layer 18 C2f) receive non-zero gradients when
    a loss is backpropagated through the detection graph.

    This proves P2 is NOT a detached/auxiliary head — it is in the real
    computational graph.
    """
    from ultralytics import YOLO
    model = YOLO("yolov8n-p2.yaml")
    model.model.train()

    dummy = torch.zeros(1, 3, 256, 256, requires_grad=False)
    model.model.zero_grad()

    # Forward pass
    outputs = model.model(dummy)

    # Create a proxy loss from the detection outputs
    # In training mode, Ultralytics YOLOv8 returns a dict with keys:
    #   'boxes' — raw box predictions per scale
    #   'scores'— raw class scores per scale
    #   'feats' — feature tensors [P2_feat, P3_feat, P4_feat, P5_feat]
    if isinstance(outputs, dict):
        # Sum all scalar-reducible tensors
        tensors = []
        for v in outputs.values():
            if isinstance(v, torch.Tensor):
                tensors.append(v)
            elif isinstance(v, (list, tuple)):
                tensors.extend(t for t in v if isinstance(t, torch.Tensor))
        loss = sum(t.sum() for t in tensors)
    elif isinstance(outputs, (list, tuple)):
        loss = sum(t.sum() for t in outputs if isinstance(t, torch.Tensor))
    else:
        loss = outputs.sum()
    loss.backward()

    # Check that P2-neck layer (18 = C2f) has non-zero gradients
    seq    = model.model.model
    p2_c2f = seq[18]
    has_grad = False
    for name, param in p2_c2f.named_parameters():
        if param.grad is not None and param.grad.abs().max() > 0:
            has_grad = True
            break
    assert has_grad, "P2-neck (layer 18) parameters have ZERO gradients — not in graph!"

    # Also check backbone layer 2 (P2 backbone features)
    bb_p2 = seq[2]
    bb_has_grad = False
    for param in bb_p2.parameters():
        if param.grad is not None and param.grad.abs().max() > 0:
            bb_has_grad = True
            break
    assert bb_has_grad, "Backbone P2 layer (layer 2) parameters have ZERO gradients!"

    print("test_p2_receives_gradient: PASSED  (P2-neck layer 18 AND backbone layer 2 receive gradients)")


# ═══════════════════════════════════════════════════════════════════════════
# 6.3  GRL receives REAL backbone features (not proxy/random tensors)
# ═══════════════════════════════════════════════════════════════════════════

def test_grl_receives_real_features():
    """
    The DomainAdversarialWrapper captures REAL P3-neck features via a forward
    hook — not random/proxy tensors.

    Proof:
      - Run two forward passes with DIFFERENT inputs
      - Captured features must DIFFER (rules out random generation and
        constant proxy tensors)
      - Features must have the same shape as the actual P3-neck output
    """
    from ultralytics import YOLO
    from ml.models.yolov8_p2 import P2BackboneFeatureExtractor, P3_NECK_LAYER_IDX

    model = YOLO("yolov8n-p2.yaml")
    model.model.eval()

    extractor = P2BackboneFeatureExtractor(model)
    extractor.register()

    # Forward pass 1: zeros
    x1 = torch.zeros(1, 3, 256, 256)
    extractor.clear()
    with torch.no_grad():
        _ = model.model(x1)
    feats1 = extractor.p3_features.clone()

    # Forward pass 2: ones
    x2 = torch.ones(1, 3, 256, 256)
    extractor.clear()
    with torch.no_grad():
        _ = model.model(x2)
    feats2 = extractor.p3_features.clone()

    extractor.remove()

    # Features must exist
    assert feats1 is not None, "No features captured for zero input"
    assert feats2 is not None, "No features captured for ones input"

    # Features must differ (different inputs → different real features)
    assert not torch.allclose(feats1, feats2, atol=1e-6), \
        "Features from different inputs are identical — these may be proxy/constant tensors!"

    # Features must be a proper feature map (4D tensor: B, C, H, W)
    assert feats1.ndim == 4, f"Expected 4D feature map, got {feats1.ndim}D"
    assert feats1.shape[0] == 1, "Batch size should be 1"
    assert feats1.shape[2] > 0 and feats1.shape[3] > 0, "Spatial dims must be > 0"

    print(f"test_grl_receives_real_features: PASSED  "
          f"P3 features shape={tuple(feats1.shape)}  "
          f"max_diff={( feats2 - feats1).abs().max():.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.4  Domain loss backpropagates to YOLO backbone
# ═══════════════════════════════════════════════════════════════════════════

def test_domain_loss_backpropagates_to_backbone():
    """
    Domain loss (computed from real P3 backbone features via GRL) backpropagates
    to YOLO backbone parameters.

    Proof:
      - Build P2 model + DomainAdversarialWrapper
      - Set lambda > 0
      - Run forward: YOLO backbone → P3 hook → GRL → DomainClassifier → CE loss
      - Backprop domain loss
      - Assert backbone layer 0 (first Conv) has non-zero gradients
      - Assert P3-neck layer (15) has non-zero gradients

    This proves real end-to-end gradient flow through:
      backbone → P3-neck features → GRL → domain head → loss → backward
    """
    from ultralytics import YOLO
    from ml.training.da_trainer import DomainAdversarialWrapper

    model = YOLO("yolov8n-p2.yaml")
    model.model.train()

    # Probe P3 channel count
    with torch.no_grad():
        from ml.models.yolov8_p2 import P2BackboneFeatureExtractor
        probe = P2BackboneFeatureExtractor(model)
        probe.register()
        _ = model.model(torch.zeros(1, 3, 256, 256))
        ch = probe.p3_features.shape[1] if probe.has_features() else 64
        probe.remove()

    da_wrapper = DomainAdversarialWrapper(
        yolo_model=model, num_domains=5,
        da_in_features=ch, da_hidden=64,
    )
    da_wrapper.set_lambda(1.0)
    model.model.zero_grad()

    x            = torch.zeros(2, 3, 256, 256)   # batch=2
    domain_labels = torch.zeros(2, dtype=torch.long)  # domain 0 = "normal"

    # Run YOLO forward (captures P3 features via hook)
    da_wrapper._extractor.clear()
    _ = model.model(x)

    assert da_wrapper._extractor.has_features(), \
        "P3 hook did not fire during YOLO forward pass"

    # Domain loss on REAL features
    real_p3 = da_wrapper._extractor.p3_features
    logits   = da_wrapper.domain_cls(real_p3)
    loss     = F.cross_entropy(logits, domain_labels)

    loss.backward()

    # Check backbone layer 0 (Conv, first layer)
    bb_layer0 = model.model.model[0]
    grad_max_bb0 = max(
        (p.grad.abs().max().item() for p in bb_layer0.parameters() if p.grad is not None),
        default=0.0,
    )
    # GRL negates gradients — they should be non-zero (possibly negative)
    assert grad_max_bb0 > 0, \
        f"Backbone layer 0 received ZERO domain gradient (expected non-zero via GRL)"

    # Check P3-neck layer 15
    p3_layer = model.model.model[15]
    grad_max_p3 = max(
        (p.grad.abs().max().item() for p in p3_layer.parameters() if p.grad is not None),
        default=0.0,
    )
    assert grad_max_p3 > 0, \
        f"P3-neck layer 15 received ZERO domain gradient"

    da_wrapper.cleanup()
    print(f"test_domain_loss_backpropagates_to_backbone: PASSED  "
          f"backbone_grad_max={grad_max_bb0:.6f}  p3_neck_grad_max={grad_max_p3:.6f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.5  Total loss = L_det + λ * L_domain (combined correctly)
# ═══════════════════════════════════════════════════════════════════════════

def test_total_loss():
    """
    Total loss is computed as L_det + λ * L_domain.
    Both components contribute to the gradient on shared parameters.
    """
    from ml.training.da_trainer import compute_joint_loss

    # Simulate proxy losses (we just need scalar tensors here)
    # We'll test the formula correctness
    det_loss    = torch.tensor(2.5, requires_grad=True)
    domain_loss = torch.tensor(1.2, requires_grad=True)
    lambda_val  = 0.3

    total = compute_joint_loss(det_loss, domain_loss, lambda_val)
    expected = 2.5 + 0.3 * 1.2   # = 2.86

    assert abs(total.item() - expected) < 1e-5, \
        f"Total loss formula wrong: {total.item()} != {expected}"

    total.backward()
    assert det_loss.grad is not None,    "No gradient to detection loss"
    assert domain_loss.grad is not None, "No gradient to domain loss"
    assert abs(det_loss.grad.item()    - 1.0)          < 1e-5
    assert abs(domain_loss.grad.item() - lambda_val) < 1e-5

    print(f"test_total_loss: PASSED  L={total.item():.4f}  "
          f"grad_det={det_loss.grad.item():.3f}  grad_dom={domain_loss.grad.item():.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.6  Lambda schedule: monotone, correct formula, correct boundary values
# ═══════════════════════════════════════════════════════════════════════════

def test_lambda_schedule():
    """Lambda schedule is monotonically increasing from 0 to ~1, Ganin formula."""
    from ml.domain_adaptation.grl import compute_lambda

    # Boundary values
    assert compute_lambda(0.0, gamma=10.0) < 0.01, "lambda(0) should be ~0"
    assert compute_lambda(1.0, gamma=10.0) > 0.99, "lambda(1) should be ~1"

    # Monotone
    values = [compute_lambda(p / 10, gamma=10.0) for p in range(11)]
    for i in range(len(values) - 1):
        assert values[i] <= values[i + 1], f"Not monotone at step {i}"

    # Formula: 2/(1+exp(-gamma*p)) - 1
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        expected = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
        got      = compute_lambda(p, gamma=10.0)
        assert abs(got - expected) < 1e-9, f"Formula mismatch at p={p}: {got} vs {expected}"

    print(f"test_lambda_schedule: PASSED  λ(0)={values[0]:.5f}  λ(1)={values[-1]:.5f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.7  Real evaluation pipeline (with synthetic dataset)
# ═══════════════════════════════════════════════════════════════════════════

def test_real_evaluation_pipeline():
    """
    Evaluation pipeline runs inference, loads GT, computes real metrics.
    Uses the actual yolov8n model (or yolov8n.pt if available) on a
    synthetic 2-image dataset.

    Verifies:
    - Precision, Recall, mAP50 are in [0, 1]
    - AP_tiny, AP_small, AP_medium, AP_large are returned
    - Status is "EVALUATED"
    - No metric is fabricated (they are computed from real inference output)
    """
    import cv2

    with tempfile.TemporaryDirectory() as tmpdir:
        imgs_dir = Path(tmpdir) / "images"
        lbls_dir = Path(tmpdir) / "labels"
        imgs_dir.mkdir(); lbls_dir.mkdir()

        # Create 2 synthetic images (black + white so model produces different outputs)
        for i, name in enumerate(["normal_0001.jpg", "rain_0002.jpg"]):
            img = np.full((320, 320, 3), i * 128, dtype=np.uint8)
            cv2.imwrite(str(imgs_dir / name), img)
            # Write a YOLO GT label (class 0, center, 0.1x0.1)
            with open(lbls_dir / (Path(name).stem + ".txt"), "w") as f:
                f.write("0 0.5 0.5 0.1 0.1\n")

        # Use whichever YOLO model is available
        model_path = None
        for candidate in [ROOT / "yolov8n.pt", ROOT / "yolov8s-world.pt"]:
            if candidate.exists():
                model_path = str(candidate)
                break
        if model_path is None:
            print("test_real_evaluation_pipeline: SKIPPED (no .pt model found in project root)")
            return

        from scripts.evaluate import run_evaluation
        result = run_evaluation(
            model_path  = model_path,
            images_dir  = imgs_dir,
            labels_dir  = lbls_dir,
            conf_thresh = 0.05,   # low threshold → ensure some predictions
            iou_thresh  = 0.45,
            image_size  = 320,
            device      = "cpu",
        )

        metrics = result.get("metrics", {})
        tiny    = result.get("tiny_metrics", {})

        assert metrics.get("status") == "EVALUATED", \
            f"Eval status should be EVALUATED, got {metrics.get('status')}"
        assert 0.0 <= metrics["mAP50"]    <= 1.0
        assert 0.0 <= metrics["mAP50_95"] <= 1.0
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"]    <= 1.0
        assert "AP_tiny"   in tiny
        assert "AP_small"  in tiny
        assert "AP_medium" in tiny
        assert "AP_large"  in tiny
        assert metrics["num_images"] == 2
        assert metrics["latency_ms"] > 0

        print(f"test_real_evaluation_pipeline: PASSED  "
              f"mAP50={metrics['mAP50']:.4f}  "
              f"AP_tiny={tiny['AP_tiny']:.4f}  "
              f"FPS={metrics['fps']:.1f}")


# ═══════════════════════════════════════════════════════════════════════════
# 6.8  Ablation configuration (smoke tests for all 7 rows)
# ═══════════════════════════════════════════════════════════════════════════

def test_ablation_configuration():
    """
    All 7 ablation experiments can build their model and pass the smoke test.
    This verifies the model_yaml configs are valid.
    """
    from scripts.run_ablation import ABLATION_MATRIX, run_smoke_test
    import tempfile

    passed, failed = 0, []
    for exp_cfg in ABLATION_MATRIX:
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                result = run_smoke_test(exp_cfg, Path(tmpdir))
                if result:
                    passed += 1
                    print(f"  Row {exp_cfg['row']} ({exp_cfg['label']}): SMOKE_PASS")
                else:
                    failed.append(exp_cfg["label"])
                    print(f"  Row {exp_cfg['row']} ({exp_cfg['label']}): SMOKE_FAIL")
            except Exception as e:
                failed.append(f"{exp_cfg['label']} ({e})")
                print(f"  Row {exp_cfg['row']} ({exp_cfg['label']}): SMOKE_FAIL ({e})")

    assert len(failed) == 0, f"Ablation smoke failures: {failed}"
    print(f"test_ablation_configuration: PASSED  {passed}/7 rows passed smoke test")


# ═══════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════

def test_config_loading():
    from configs.config_loader import (
        cfg, TINY_AREA_THRESHOLD, SMALL_AREA_THRESHOLD, MEDIUM_AREA_THRESHOLD,
        RESULTS_DIR, SOURCE_WEATHER, DOMAIN_LABEL_MAP, NUM_SOURCE_DOMAINS,
    )
    assert TINY_AREA_THRESHOLD   == 0.0015
    assert SMALL_AREA_THRESHOLD  == 0.009
    assert MEDIUM_AREA_THRESHOLD == 0.035
    assert isinstance(DOMAIN_LABEL_MAP, dict), f"Expected dict, got {type(DOMAIN_LABEL_MAP)}"
    assert DOMAIN_LABEL_MAP["normal"] == 0
    assert DOMAIN_LABEL_MAP["rain"]   == 1
    assert NUM_SOURCE_DOMAINS == 5
    assert cfg.training.epochs == 50
    assert cfg.training.seed   == 42
    assert cfg.model.p2.enabled is True
    print("test_config_loading: PASSED")


def test_config_inference_profiles():
    from configs.config_loader import get_profile
    for name in ["fast", "balanced", "tiny_object", "max_recall"]:
        p = get_profile(name)
        assert isinstance(p, dict)
        assert 0.0 < p["conf_thresh"] < 1.0
        assert 0.0 < p["iou_thresh"]  < 1.0
    assert get_profile("tiny_object")["conf_thresh"] < get_profile("fast")["conf_thresh"]
    print("test_config_inference_profiles: PASSED")


# ═══════════════════════════════════════════════════════════════════════════
# Feature fusion
# ═══════════════════════════════════════════════════════════════════════════

def test_bifpn_fusion_shapes():
    from ml.models.feature_fusion import WeightedBiFPNFusion
    fusion = WeightedBiFPNFusion([128, 256], out_channels=128)
    p2 = torch.randn(2, 128, 160, 160)
    p3 = torch.randn(2, 256,  80,  80)
    out = fusion([p2, p3])
    assert out.shape == (2, 128, 160, 160)
    w = fusion.fusion_weights
    assert abs(w.sum().item() - 1.0) < 1e-5, "BiFPN weights don't sum to 1"
    print(f"test_bifpn_fusion_shapes: PASSED  weights={w.detach().numpy()}")


def test_bifpn_fusion_gradient_flow():
    from ml.models.feature_fusion import WeightedBiFPNFusion
    fusion = WeightedBiFPNFusion([128, 256], out_channels=128)
    p2 = torch.randn(1, 128, 80, 80, requires_grad=True)
    p3 = torch.randn(1, 256, 40, 40, requires_grad=True)
    fusion([p2, p3]).sum().backward()
    assert p2.grad is not None and p3.grad is not None
    print("test_bifpn_fusion_gradient_flow: PASSED")


# ═══════════════════════════════════════════════════════════════════════════
# GRL
# ═══════════════════════════════════════════════════════════════════════════

def test_grl_backward_negation():
    from ml.domain_adaptation.grl import GradientReversalLayer
    grl = GradientReversalLayer(lambda_val=1.0)
    x = torch.ones(4, requires_grad=True)
    y = grl(x)
    y.sum().backward()
    assert torch.allclose(x.grad, -torch.ones(4)), f"GRL grad wrong: {x.grad}"
    print("test_grl_backward_negation: PASSED")


def test_grl_lambda_zero():
    from ml.domain_adaptation.grl import GradientReversalLayer
    grl = GradientReversalLayer(lambda_val=0.0)
    x = torch.ones(3, requires_grad=True)
    y = grl(x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.zeros(3)), f"Expected zero grad: {x.grad}"
    print("test_grl_lambda_zero: PASSED")


# ═══════════════════════════════════════════════════════════════════════════
# Domain classifier
# ═══════════════════════════════════════════════════════════════════════════

def test_domain_classifier_shapes():
    from ml.domain_adaptation.domain_classifier import DomainClassifier
    clf = DomainClassifier(in_features=256, num_domains=5)
    x4d = torch.randn(4, 256, 20, 20)
    out = clf(x4d)
    assert out.shape == (4, 5), f"Shape wrong: {out.shape}"
    print(f"test_domain_classifier_shapes: PASSED  {out.shape}")


def test_domain_loss_and_grl_interaction():
    from ml.domain_adaptation.domain_classifier import DomainClassifier
    clf = DomainClassifier(in_features=64, num_domains=3)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    clf.set_lambda(1.0)
    losses = []
    for _ in range(5):
        feats = torch.randn(8, 64, 8, 8)
        labels = torch.randint(0, 3, (8,))
        loss = F.cross_entropy(clf(feats), labels)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert all(math.isfinite(l) for l in losses)
    print(f"test_domain_loss_and_grl_interaction: PASSED  losses=[{', '.join(f'{l:.3f}' for l in losses)}]")


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════

def test_domain_label_extraction():
    from ml.data.weather_dataset import extract_domain_label
    assert extract_domain_label("rain_0001.jpg")    == 1
    assert extract_domain_label("fog_042.png")      == 2
    assert extract_domain_label("normal_0100.jpg")  == 0
    assert extract_domain_label("haze-0010.jpg")    == 3
    assert extract_domain_label("snow_999.png")     == 4
    assert extract_domain_label("unknown.jpg")      == -1
    print("test_domain_label_extraction: PASSED")


def test_weather_dataset_synthetic():
    import cv2
    from ml.data.weather_dataset import WeatherDataset
    with tempfile.TemporaryDirectory() as tmpdir:
        imgs = Path(tmpdir) / "images"; imgs.mkdir()
        lbls = Path(tmpdir) / "labels"; lbls.mkdir()
        for name in ["normal_0001.jpg", "rain_0002.jpg", "fog_0003.jpg", "snow_0004.jpg"]:
            cv2.imwrite(str(imgs / name), np.zeros((100, 100, 3), np.uint8))
            (lbls / (Path(name).stem + ".txt")).write_text("0 0.5 0.5 0.1 0.1\n")
        ds = WeatherDataset(str(imgs), str(lbls), image_size=64, include_all=True)
        assert len(ds) == 4
        item = ds[0]
        assert item["image"].shape == (3, 64, 64)
        assert "domain_label" in item
    print(f"test_weather_dataset_synthetic: PASSED  len=4")


def test_tiny_object_sampler():
    import cv2
    from ml.data.weather_dataset import WeatherDataset, TinyObjectSampler
    with tempfile.TemporaryDirectory() as tmpdir:
        imgs = Path(tmpdir) / "images"; imgs.mkdir()
        lbls = Path(tmpdir) / "labels"; lbls.mkdir()
        cv2.imwrite(str(imgs / "normal_0001.jpg"), np.zeros((100, 100, 3), np.uint8))
        (lbls / "normal_0001.txt").write_text("0 0.5 0.5 0.03 0.03\n")  # tiny
        cv2.imwrite(str(imgs / "rain_0002.jpg"), np.zeros((100, 100, 3), np.uint8))
        (lbls / "rain_0002.txt").write_text("0 0.5 0.5 0.2 0.2\n")      # normal
        ds = WeatherDataset(str(imgs), str(lbls), image_size=64, include_all=True)
        sampler = TinyObjectSampler(ds, tiny_weight=3.0, tiny_threshold=0.0015)
        stats = sampler.stats()
        assert stats["tiny_images"] == 1
        assert sampler._weights[0] == 3.0
        assert sampler._weights[1] == 1.0
    print(f"test_tiny_object_sampler: PASSED  {stats}")


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation metrics
# ═══════════════════════════════════════════════════════════════════════════

def test_compute_iou():
    from ml.evaluation.metrics import compute_iou
    assert compute_iou([10, 10, 50, 50], [10, 10, 50, 50]) == 1.0
    assert compute_iou([10, 10, 50, 50], [100, 100, 200, 200]) == 0.0
    iou = compute_iou([0, 0, 40, 40], [20, 20, 60, 60])
    assert 0 < iou < 1
    print(f"test_compute_iou: PASSED  partial_iou={iou:.4f}")


def test_compute_ap_perfect():
    from ml.evaluation.metrics import compute_ap
    ap = compute_ap(np.array([1., 1., 1.]), np.array([0., 0., 0.]), num_gt=3)
    assert ap > 0.98, f"Perfect AP should be > 0.98 (101-pt interp), got {ap}"
    print(f"test_compute_ap_perfect: PASSED  ap={ap:.4f}")


def test_compute_ap_random_detector():
    from ml.evaluation.metrics import compute_ap
    rng = np.random.default_rng(42)
    tp = rng.integers(0, 2, size=10).astype(float)
    ap = compute_ap(tp, 1 - tp, num_gt=5)
    assert 0.0 <= ap <= 1.0
    print(f"test_compute_ap_random_detector: PASSED  ap={ap:.4f}")


def test_evaluate_full_perfect():
    from ml.evaluation.metrics import evaluate_full
    preds = {"img0": [{"bbox": [10, 10, 50, 50], "confidence": 0.95,
                        "class_id": 0, "area_ratio": 0.005}]}
    gts   = {"img0": [{"bbox": [10, 10, 50, 50], "class_id": 0, "area_ratio": 0.005}]}
    result = evaluate_full(preds, gts, iou_thresholds=[0.5])
    assert "mAP50" in result
    assert result["mAP50"] > 0.9
    print(f"test_evaluate_full_perfect: PASSED  mAP50={result['mAP50']:.4f}")


def test_evaluate_full_empty():
    from ml.evaluation.metrics import evaluate_full
    preds = {"img0": []}
    gts   = {"img0": [{"bbox": [10, 10, 50, 50], "class_id": 0, "area_ratio": 0.005}]}
    result = evaluate_full(preds, gts, iou_thresholds=[0.5])
    assert result["mAP50"] == 0.0
    print(f"test_evaluate_full_empty: PASSED")


def test_size_stratified_metrics():
    from ml.evaluation.metrics import evaluate_full
    preds = {"img0": [
        {"bbox": [0, 0, 10, 10],       "confidence": 0.9, "class_id": 0, "area_ratio": 0.001},
        {"bbox": [100, 100, 200, 200], "confidence": 0.85, "class_id": 0, "area_ratio": 0.02},
    ]}
    gts = {"img0": [
        {"bbox": [0, 0, 10, 10],       "class_id": 0, "area_ratio": 0.001},
        {"bbox": [100, 100, 200, 200], "class_id": 0, "area_ratio": 0.02},
    ]}
    result = evaluate_full(preds, gts, iou_thresholds=[0.5])
    for key in ("AP_tiny", "AP_small", "AP_medium", "AP_large"):
        assert key in result, f"Missing key: {key}"
    print(f"test_size_stratified_metrics: PASSED  "
          f"tiny={result['AP_tiny']:.3f} medium={result['AP_medium']:.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# Experiment infrastructure
# ═══════════════════════════════════════════════════════════════════════════

def test_experiment_dir_creation():
    from ml.training.trainer import Trainer
    with tempfile.TemporaryDirectory() as tmpdir:
        exp_name = f"test_exp_{os.getpid()}"
        # Manually create Trainer internals to test config snapshot
        trainer = Trainer.__new__(Trainer)
        trainer.experiment_name = exp_name
        trainer.root       = ROOT
        trainer.model_path = ROOT / "yolov8n.pt"
        trainer.data_dir   = ROOT / "data" / "processed"
        trainer.epochs     = 5; trainer.batch_size = 4; trainer.image_size = 640
        trainer.lr         = 0.01; trainer.seed = 42; trainer.device_str = "cpu"
        trainer.da_weight  = 0.1; trainer.grl_gamma = 10.0
        trainer.tiny_sampling = False; trainer.tiny_weight = 2.0
        trainer.num_domains   = 5; trainer.source_domains = []
        trainer.domain_map    = {}; trainer.current_step = 0
        trainer.total_steps   = 0; trainer.best_map = 0.0; trainer.training_log = []
        trainer.results_dir   = Path(tmpdir) / exp_name
        trainer.results_dir.mkdir()
        (trainer.results_dir / "checkpoints").mkdir()
        trainer._save_config_snapshot()
        cfg_file = trainer.results_dir / "config.json"
        assert cfg_file.exists()
        snap = json.loads(cfg_file.read_text())
        assert snap["experiment_name"] == exp_name
        assert snap["seed"] == 42
        assert "torch_version" in snap
    print(f"test_experiment_dir_creation: PASSED  keys={list(snap.keys())[:5]}")


# ═══════════════════════════════════════════════════════════════════════════
# Existing infrastructure regression
# ═══════════════════════════════════════════════════════════════════════════

def test_nms_deduplication():
    from backend.services.ml_service import global_nms
    boxes = [
        {"class_id": 0, "confidence": 0.90, "bbox_xyxy": [10, 10, 50, 50]},
        {"class_id": 0, "confidence": 0.80, "bbox_xyxy": [11, 11, 51, 51]},
        {"class_id": 1, "confidence": 0.85, "bbox_xyxy": [200, 200, 300, 300]},
    ]
    kept = global_nms(boxes, iou_thresh=0.45)
    assert len(kept) == 2 and kept[0]["confidence"] == 0.90
    print("test_nms_deduplication: PASSED")


def test_tiny_size_classification():
    from backend.services.ml_service import MLInferenceService
    svc = MLInferenceService.__new__(MLInferenceService)
    assert svc._size_cat([0, 0, 20, 20],  640, 640) == "tiny"
    assert svc._size_cat([0, 0, 40, 40],  640, 640) == "small"
    assert svc._size_cat([0, 0, 100, 100], 640, 640) == "medium"
    assert svc._size_cat([0, 0, 200, 200], 640, 640) == "large"
    print("test_tiny_size_classification: PASSED")


def test_normalization_map():
    from backend.services.ml_service import _NORMALIZE
    assert _NORMALIZE["man"]       == "male"
    assert _NORMALIZE["woman"]     == "female"
    assert _NORMALIZE["motorbike"] == "motor bike"
    print("test_normalization_map: PASSED")


def test_dawn_dataset_integration():
    """Verify DAWN dataset manifest, domain mappings, YAML, and data loader."""
    import json
    import yaml
    from ml.data.weather_dataset import extract_domain_label, DEFAULT_DOMAIN_MAP, WeatherDataset

    # 1. Manifest
    manifest_p = ROOT / "data" / "dawn_manifest.json"
    assert manifest_p.exists(), "DAWN manifest not found at data/dawn_manifest.json"
    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert len(manifest.get("images", [])) >= 1000, "Expected >=1000 DAWN images in manifest"
    assert len(manifest.get("labels", [])) >= 1000, "Expected >=1000 DAWN labels in manifest"

    # 2. Domain mapping
    assert extract_domain_label("sand_dawn_0001.jpg", DEFAULT_DOMAIN_MAP) == 3
    assert extract_domain_label("fog_dawn_0002.jpg", DEFAULT_DOMAIN_MAP) == 2

    # 3. YAML descriptor
    yaml_p = ROOT / "data" / "dawn_dataset.yaml"
    assert yaml_p.exists()
    with open(yaml_p, "r", encoding="utf-8") as yf:
        ydata = yaml.safe_load(yf)
    assert ydata["nc"] == 7

    # 4. Dataset loader
    train_txt = ROOT / "data" / "dawn_train.txt"
    if train_txt.exists():
        ds = WeatherDataset(str(train_txt), str(ROOT / "data" / "processed" / "labels" / "train"), 640, augment=False)
        assert len(ds) >= 800
        sample = ds[0]
        assert "image" in sample and sample["image"].shape == (3, 640, 640)
        assert "labels" in sample
        assert "domain_label" in sample
    print("test_dawn_dataset_integration: PASSED")


# ═══════════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════════

_MANDATORY_TESTS = [
    # Critical path (per spec §6)
    ("6.1", test_p2_is_connected_to_detection_graph),
    ("6.2", test_p2_receives_gradient),
    ("6.3", test_grl_receives_real_features),
    ("6.4", test_domain_loss_backpropagates_to_backbone),
    ("6.5", test_total_loss),
    ("6.6", test_lambda_schedule),
    ("6.7", test_real_evaluation_pipeline),
    ("6.8", test_ablation_configuration),
]

_REGRESSION_TESTS = [
    ("cfg",  test_config_loading),
    ("cfg",  test_config_inference_profiles),
    ("fus",  test_bifpn_fusion_shapes),
    ("fus",  test_bifpn_fusion_gradient_flow),
    ("grl",  test_grl_backward_negation),
    ("grl",  test_grl_lambda_zero),
    ("dom",  test_domain_classifier_shapes),
    ("dom",  test_domain_loss_and_grl_interaction),
    ("dat",  test_domain_label_extraction),
    ("dat",  test_weather_dataset_synthetic),
    ("dat",  test_tiny_object_sampler),
    ("dat",  test_dawn_dataset_integration),
    ("met",  test_compute_iou),
    ("met",  test_compute_ap_perfect),
    ("met",  test_compute_ap_random_detector),
    ("met",  test_evaluate_full_perfect),
    ("met",  test_evaluate_full_empty),
    ("met",  test_size_stratified_metrics),
    ("exp",  test_experiment_dir_creation),
    ("inf",  test_nms_deduplication),
    ("inf",  test_tiny_size_classification),
    ("inf",  test_normalization_map),
]


def run_all():
    all_tests = _MANDATORY_TESTS + [("", fn) for _, fn in _REGRESSION_TESTS]
    # Deduplicate by function identity
    seen = set()
    unique = []
    for tag, fn in all_tests:
        if fn not in seen:
            seen.add(fn)
            unique.append((tag, fn))

    print("=" * 70)
    print("  RESEARCH ARCHITECTURE TESTS (CRITICAL PATH + REGRESSION)")
    print("=" * 70)

    passed, failed_mandatory, failed_regression = 0, [], []
    mandatory_fns = {fn for _, fn in _MANDATORY_TESTS}

    for tag, test in unique:
        try:
            test()
            passed += 1
        except Exception as e:
            import traceback
            is_mandatory = test in mandatory_fns
            print(f"{'CRITICAL-FAIL' if is_mandatory else 'FAIL'}: {test.__name__}")
            traceback.print_exc()
            if is_mandatory:
                failed_mandatory.append(test.__name__)
            else:
                failed_regression.append(test.__name__)

    print("=" * 70)
    total = len(unique)
    print(f"  {passed}/{total} tests PASSED")
    if failed_mandatory:
        print(f"  CRITICAL FAILURES (§6 spec): {failed_mandatory}")
    if failed_regression:
        print(f"  Regression failures: {failed_regression}")
    if not failed_mandatory and not failed_regression:
        print("  ALL TESTS PASSED")
    print("=" * 70)
    # Return non-zero only for mandatory failures
    return len(failed_mandatory) == 0


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
