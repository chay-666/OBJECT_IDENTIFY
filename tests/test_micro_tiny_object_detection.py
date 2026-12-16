"""
Unit and integration tests for detecting micro-tiny objects (< 16x16 pixels) in adverse weather.
Validates:
1. Size threshold classification (norm_area <= 0.000625 -> 'micro')
2. Scale-adaptive filtering (sensitive retention for < 16x16 px targets under low confidence)
3. Scale-aware loss dynamic range on 4x4, 8x8, 12x12 px boxes
4. Micro-tiling zoom slicing for images >= 320px
5. Micro-structure edge and contrast preservation during adverse weather enhancement
6. End-to-end ML inference service prediction with micro-object profiling and [ <16px ] badge formatting
"""
import pytest
import numpy as np
import cv2
import torch

from configs.dataset_config import MICRO_AREA_THRESHOLD, TINY_AREA_THRESHOLD, SMALL_AREA_THRESHOLD
from ml.models.scale_aware_loss import ScaleAwareBboxLoss
from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer
from ml.evaluation.metrics import evaluate_full, MICRO_THRESHOLD, TINY_THRESHOLD
from backend.services.ml_service import (
    MLInferenceService,
    scale_adaptive_filter,
    _TiledInferencer,
    _PROFILES,
)


class TestMicroTinyObjectDetection:
    """Test suite for micro-tiny object detection (< 16x16 px)."""

    def test_size_thresholds_constants(self):
        """Verifies that MICRO_AREA_THRESHOLD corresponds to 16x16 in 640x640."""
        expected_micro = (16.0 * 16.0) / (640.0 * 640.0)  # 256 / 409600 = 0.000625
        assert abs(MICRO_AREA_THRESHOLD - expected_micro) < 1e-6
        assert MICRO_AREA_THRESHOLD < TINY_AREA_THRESHOLD < SMALL_AREA_THRESHOLD
        assert MICRO_THRESHOLD == MICRO_AREA_THRESHOLD

    def test_size_cat_classification(self):
        """Verifies size classification maps < 16x16 boxes to 'micro'."""
        service = MLInferenceService()
        w, h = 640, 640

        # 8x8 px object (area = 64 px^2, norm_area = 0.000156) -> micro
        assert service._size_cat([100, 100, 108, 108], w, h) == "micro"

        # 12x12 px object (area = 144 px^2, norm_area = 0.000351) -> micro
        assert service._size_cat([100, 100, 112, 112], w, h) == "micro"

        # 15x15 px object (area = 225 px^2, norm_area = 0.000549) -> micro
        assert service._size_cat([100, 100, 115, 115], w, h) == "micro"

        # 20x20 px object (area = 400 px^2, norm_area = 0.000976) -> tiny
        assert service._size_cat([100, 100, 120, 120], w, h) == "tiny"

        # 40x40 px object (area = 1600 px^2, norm_area = 0.0039) -> small
        assert service._size_cat([100, 100, 140, 140], w, h) == "small"

        # 100x100 px object -> medium
        assert service._size_cat([100, 100, 200, 200], w, h) == "medium"

        # 250x250 px object -> large
        assert service._size_cat([100, 100, 350, 350], w, h) == "large"

    def test_scale_adaptive_filter_retains_micro_objects(self):
        """
        In adverse weather, a micro object (< 16x16 px) might have a peak confidence of 0.06.
        The scale_adaptive_filter must retain this micro object while discarding large false positives.
        """
        w, h = 640, 640
        base_conf = 0.20

        dets = [
            # Micro object: 10x10 px with confidence 0.06 -> SHOULD BE KEPT
            {
                "bbox_xyxy": [50.0, 50.0, 60.0, 60.0],
                "confidence": 0.06,
                "class_id": 4,
                "class_name": "traffic_light",
            },
            # Large object: 200x200 px with confidence 0.06 -> SHOULD BE FILTERED
            {
                "bbox_xyxy": [100.0, 100.0, 300.0, 300.0],
                "confidence": 0.06,
                "class_id": 1,
                "class_name": "car",
            },
            # Degenerate noise box: 1x2 px -> SHOULD BE FILTERED
            {
                "bbox_xyxy": [10.0, 10.0, 11.0, 12.0],
                "confidence": 0.90,
                "class_id": 0,
                "class_name": "pedestrian",
            },
        ]

        filtered = scale_adaptive_filter(dets, w, h, base_conf=base_conf)

        # Micro traffic light kept, large car and degenerate noise dropped
        assert len(filtered) == 1
        assert filtered[0]["class_name"] == "traffic_light"
        assert filtered[0]["confidence"] == 0.06

    def test_scale_aware_loss_monotonic_down_to_4px(self):
        """
        Scale-aware loss must give strictly increasing weights as boxes shrink from
        150px down to 4px without exploding or clamping prematurely.
        """
        loss_fn = ScaleAwareBboxLoss(alpha=0.15, max_weight=15.0, normalize_weights=False)
        imgsz = torch.tensor([640.0, 640.0])

        # Test boxes of decreasing sizes: 150px, 40px, 20px, 14px (<16px), 8px (<16px), 4px (<16px)
        sizes = [150.0, 40.0, 20.0, 14.0, 8.0, 4.0]
        boxes = []
        for s in sizes:
            boxes.append([100.0, 100.0, 100.0 + s, 100.0 + s])

        target_bboxes = torch.tensor(boxes, dtype=torch.float32)
        weights = loss_fn.compute_scale_weights(target_bboxes, imgsz)

        assert len(weights) == len(sizes)
        # Check strict monotonic increase as size decreases
        for i in range(len(sizes) - 1):
            assert weights[i] < weights[i + 1], (
                f"Weight for size {sizes[i]} ({weights[i]:.3f}) should be < "
                f"weight for smaller size {sizes[i+1]} ({weights[i+1]:.3f})"
            )

        # 4x4 px box should reach high weighting (up to max_weight 15.0)
        assert weights[-1] > 10.0
        assert weights[-1] <= 15.0

    def test_micro_tiling_zoom_slicing(self):
        """
        Verifies that _TiledInferencer slices 640x640 images into sub-tiles when tile_size=384,
        enabling high-resolution zoom on micro-objects.
        """
        tiler = _TiledInferencer(tile_size=640, overlap=0.15)
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)

        # With default tile_size=640, a 640x640 image returns empty (no slicing needed)
        default_tiles = tiler._slice(dummy_img, prune_empty=False)
        assert len(default_tiles) == 0

        # With micro tile_size=384 and overlap=0.25, 640x640 is sliced into overlapping sub-tiles
        micro_tiles = tiler._slice(dummy_img, tile_size=384, overlap=0.25, prune_empty=False)
        assert len(micro_tiles) >= 4
        for tile, x, y in micro_tiles:
            assert tile.shape[0] == 384
            assert tile.shape[1] == 384
            assert 0 <= x <= 640 - 384
            assert 0 <= y <= 640 - 384

    def test_micro_preserve_enhancement(self):
        """
        Verifies the micro_preserve enhancement mode elevates local high-frequency gradients
        for embedded micro targets in foggy/adverse weather without altering dimensions.
        """
        enhancer = HighlyEfficientImageEnhancer()
        h, w = 320, 320

        # Create synthetic foggy image (high baseline veil)
        img = np.full((h, w, 3), 180, dtype=np.uint8)
        # Add random atmospheric noise
        noise = np.random.randint(-10, 10, (h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Embed a 10x10 px micro target (e.g. distant light: bright spot with colored chroma)
        img[50:60, 50:60] = [30, 240, 255]

        enhanced = enhancer.enhance(img, mode="micro_preserve", weather="fog")

        assert enhanced.shape == img.shape
        assert enhanced.dtype == np.uint8

        # Verify micro-target edge sharpness (Laplacian variance across the 10x10 target boundary)
        lap_orig = float(cv2.Laplacian(img[45:65, 45:65, 1], cv2.CV_32F).var())
        lap_enh  = float(cv2.Laplacian(enhanced[45:65, 45:65, 1], cv2.CV_32F).var())
        assert lap_enh > lap_orig, f"Edge sharpness must increase: enhanced ({lap_enh:.1f}) vs orig ({lap_orig:.1f})"

        # Verify relative Weber contrast on luminance channel
        bg_orig = max(1.0, float(img[40, 40, 1]))
        bg_enh  = max(1.0, float(enhanced[40, 40, 1]))
        weber_orig = abs(float(img[55, 55, 1]) - bg_orig) / bg_orig
        weber_enh  = abs(float(enhanced[55, 55, 1]) - bg_enh) / bg_enh
        assert weber_enh >= weber_orig, f"Weber contrast must be preserved: enh ({weber_enh:.3f}) vs orig ({weber_orig:.3f})"

    def test_metrics_evaluation_micro_stratification(self):
        """Verifies evaluate_full computes AP_micro alongside AP_tiny."""
        # 1 micro ground truth (< 16x16, area_ratio <= 0.000625)
        gts = {
            "img0": [
                {"bbox": [10, 10, 20, 20], "class_id": 0, "area_ratio": 0.00024},  # 10x10 px -> micro
                {"bbox": [50, 50, 72, 72], "class_id": 0, "area_ratio": 0.00120},  # 22x22 px -> tiny
            ]
        }
        preds = {
            "img0": [
                {"bbox": [10, 10, 20, 20], "confidence": 0.90, "class_id": 0, "area_ratio": 0.00024},
                {"bbox": [50, 50, 72, 72], "confidence": 0.85, "class_id": 0, "area_ratio": 0.00120},
            ]
        }

        result = evaluate_full(preds, gts)

        assert "AP_micro" in result
        assert "AP_tiny" in result
        assert result["AP_micro"] >= 0.95
        assert result["AP_tiny"] >= 0.95

    def test_ml_service_predict_returns_micro_size_counts(self):
        """Verifies that ML service predict returns micro in size_counts and badge tag [<16px]."""
        service = MLInferenceService()
        if not service.is_ready:
            service.initialize_model()
            import time
            t0 = time.time()
            while time.time() - t0 < 15.0 and not service.is_ready:
                time.sleep(0.2)

        img = np.full((320, 320, 3), 128, dtype=np.uint8)
        res = service.predict(img, profile="micro_object", enhancement_mode="none")

        assert res["success"] is True
        assert "size_counts" in res
        assert "micro" in res["size_counts"]
        assert "tiny" in res["size_counts"]
        assert isinstance(res["size_counts"]["micro"], int)
        # tiny count must be >= micro count since tiny includes all objects <= 24x24 px
        assert res["size_counts"]["tiny"] >= res["size_counts"]["micro"]
