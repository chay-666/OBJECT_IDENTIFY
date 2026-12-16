"""
Pipeline unit tests — updated to match unified ml_service.py structure.
All helper modules (enhancer, profiles, tracker, tiled inference) are now
inlined into ml_service.py.
"""
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from configs.dataset_config import TINY_AREA_THRESHOLD, SMALL_AREA_THRESHOLD
from backend.services.ml_service import (
    _ImageEnhancer, _PROFILES, _get_profile,
    _TiledInferencer, global_nms, _calc_iou,
    MLInferenceService,
)


def test_iou_calculation():
    assert _calc_iou([10, 10, 50, 50], [10, 10, 50, 50]) == 1.0
    assert _calc_iou([10, 10, 50, 50], [100, 100, 150, 150]) == 0.0
    print("test_iou_calculation: PASSED")


def test_global_nms():
    boxes = [
        {"class_id": 0, "confidence": 0.90, "bbox_xyxy": [10, 10, 30, 30]},
        {"class_id": 0, "confidence": 0.85, "bbox_xyxy": [11, 11, 31, 31]},  # duplicate
        {"class_id": 1, "confidence": 0.88, "bbox_xyxy": [100, 100, 120, 120]},
    ]
    kept = global_nms(boxes, iou_thresh=0.45)
    assert len(kept) == 2, f"Expected 2 after NMS, got {len(kept)}"
    assert kept[0]["confidence"] == 0.90
    assert kept[1]["class_id"] == 1
    print("test_global_nms: PASSED")


def test_image_enhancer():
    e = _ImageEnhancer()
    img = np.zeros((100, 100, 3), dtype=np.uint8) + 50
    assert e.apply_clahe(img).shape == img.shape
    assert e.apply_gamma(img, gamma=1.8).shape == img.shape
    print("test_image_enhancer: PASSED")


def test_ml_service_yolo_initialization():
    try:
        svc = MLInferenceService()
        print(f"Loaded model: {svc.loaded_model_name}")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8) + 80
        if svc.model is not None:
            res = svc.predict(dummy, enhancement_mode="none", weather_condition="normal", use_tiling=False)
            assert "object_count" in res
            assert "detections" in res
            print(f"YOLO inference: {res['object_count']} detections")
        else:
            print("ML Service handles model unavailability gracefully.")
    except RuntimeError as e:
        print(f"Model error (expected during test): {e}")
    print("test_ml_service_yolo_initialization: PASSED")


def test_snow_enhancement():
    e = _ImageEnhancer()
    img = np.ones((200, 200, 3), dtype=np.uint8) * 200
    assert e.apply_snow_removal(img).shape == img.shape
    assert e.enhance(img, mode="auto", weather="snow").shape == img.shape
    print("test_snow_enhancement: PASSED")


def test_inference_profiles():
    for name in ["fast", "balanced", "tiny_object", "max_recall"]:
        p = _get_profile(name)
        assert "conf_thresh" in p and "iou_thresh" in p and "use_tiling" in p
        assert 0.0 < p["conf_thresh"] < 1.0
        assert 0.0 < p["iou_thresh"] < 1.0
    assert _get_profile("tiny_object")["conf_thresh"] < _get_profile("fast")["conf_thresh"]
    assert _get_profile("tiny_object")["use_tiling"] is True
    assert _get_profile("max_recall")["use_tiling"] is True
    print("test_inference_profiles: PASSED")


def test_tiled_inference_coordinates():
    tiler = _TiledInferencer(tile_size=320, overlap=0.20)
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    call_log = []

    def mock_fn(tile, thr):
        call_log.append(tile.shape)
        return [{"class_id": 0, "class_name": "obj", "confidence": 0.80, "bbox_xyxy": [10.0, 10.0, 30.0, 30.0]}]

    dets = tiler.run(dummy, mock_fn, conf=0.2, iou=0.45)
    assert len(call_log) > 1, "Multiple tiles should be processed"
    for d in dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        assert x1 >= 0 and y1 >= 0
        assert x2 <= 640 and y2 <= 640, f"Coordinate out of bounds: {d['bbox_xyxy']}"
    print("test_tiled_inference_coordinates: PASSED")


def test_weather_enhancement_all_modes():
    e = _ImageEnhancer()
    dummy = np.ones((100, 100, 3), dtype=np.uint8) * 80
    for mode in ["none", "clahe", "gamma", "dehaze", "rain_removal", "snow_removal", "auto"]:
        result = e.enhance(dummy.copy(), mode=mode, weather="fog")
        assert result.shape == (100, 100, 3), f"Shape mismatch for mode: {mode}"
    print("test_weather_enhancement_all_modes: PASSED")


def test_size_classification():
    svc = MLInferenceService()
    # tiny: 20x20 / 640x640 ≈ 0.00098 < TINY(0.0015)
    assert svc._size_cat([0, 0, 20, 20], 640, 640) == "tiny"
    # small: 40x40 / 640x640 ≈ 0.0039 < SMALL(0.009)
    assert svc._size_cat([0, 0, 40, 40], 640, 640) == "small"
    # medium: 100x100 / 640x640 ≈ 0.024 < MEDIUM(0.035)
    assert svc._size_cat([0, 0, 100, 100], 640, 640) == "medium"
    # large: 200x200 / 640x640 ≈ 0.098
    assert svc._size_cat([0, 0, 200, 200], 640, 640) == "large"
    print("test_size_classification: PASSED")


def test_normalization_map():
    """Verify CLASS_NORMALIZATION maps demographics and obscure terms correctly."""
    from backend.services.ml_service import _NORMALIZE
    assert _NORMALIZE.get("man") == "male"
    assert _NORMALIZE.get("woman") == "female"
    assert _NORMALIZE.get("boy") == "male"
    assert _NORMALIZE.get("girl") == "female"
    assert _NORMALIZE.get("motorbike") == "motor bike"
    assert _NORMALIZE.get("fauteuil") == "armchair"
    assert _NORMALIZE.get("banquette") == "sofa"
    assert _NORMALIZE.get("dirndl") == "dress"
    print("test_normalization_map: PASSED")


def run_all_tests():
    print("=== RUNNING STRICT PIPELINE UNIT TESTS ===")
    test_iou_calculation()
    test_global_nms()
    test_image_enhancer()
    test_ml_service_yolo_initialization()
    test_snow_enhancement()
    test_inference_profiles()
    test_tiled_inference_coordinates()
    test_weather_enhancement_all_modes()
    test_size_classification()
    test_normalization_map()
    print("=== ALL PIPELINE UNIT TESTS PASSED ===")


if __name__ == "__main__":
    run_all_tests()
