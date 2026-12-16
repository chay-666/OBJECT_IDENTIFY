"""
Comprehensive tests for upgraded tiny-object detection, enhancement routing,
training robustness, and FastAPI backend contracts.
"""
import io
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_adaptive_micro_tiling_and_salience_protection():
    from ml.inference.tiled_inference import TiledInferencer

    tiler = TiledInferencer(tile_size=640, overlap=0.15)

    # 1. Adaptive micro-zoom slices a 640x480 image when adaptive_micro=True
    small_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    assert tiler._slice(small_frame, tile_size=640, adaptive_micro=False) == []
    micro_tiles = tiler._slice(small_frame, tile_size=640, adaptive_micro=True)
    assert len(micro_tiles) >= 4
    assert all(t[0].shape[0] <= 384 and t[0].shape[1] <= 384 for t in micro_tiles)

    # 2. Salience-protected pruning preserves foggy top-row sky tile containing a tiny 8x8 target
    foggy = np.full((720, 1280, 3), 205, dtype=np.uint8)
    cv2.rectangle(foggy, (80, 60), (88, 68), (40, 40, 40), -1)  # 8x8 high-contrast point target in y=0 tile
    kept_tiles = tiler._slice(foggy, tile_size=384, overlap=0.20, prune_empty=True)
    # Top-left tile (xs=0, ys=0) contains the 8x8 target and must NOT be pruned
    assert any(xs == 0 and ys == 0 for _, xs, ys in kept_tiles)
    # Completely blank top-right sky tile (xs > 384, ys == 0) should still be pruned
    assert not any(xs > 500 and ys == 0 for _, xs, ys in kept_tiles)


def test_seam_aware_and_synonym_weighted_box_fusion():
    from ml.inference.tiled_inference import TiledInferencer, weighted_box_fusion

    tiler = TiledInferencer(tile_size=384, overlap=0.25)
    # 1. Box clipped at internal tile seam (x2=384) gets _tile_clipped=True and stitches with containing full box
    det_clipped = tiler._map_tile_det(
        {"class_id": 2, "class_name": "car", "confidence": 0.65, "bbox_xyxy": [376.0, 100.0, 384.0, 140.0]},
        xo=0, yo=0, tile_w=384, tile_h=384, img_w=800, img_h=800,
    )
    assert det_clipped.get("_tile_clipped") is True
    det_full = {"class_id": 9, "class_name": "pickup truck", "confidence": 0.68, "bbox_xyxy": [375.0, 100.0, 430.0, 140.0]}
    stitched = weighted_box_fusion([det_clipped, det_full], iou_thresh=0.50)
    assert len(stitched) == 1
    assert stitched[0]["bbox_xyxy"][2] > 410.0

    # 2. Overlapping clipped vs unclipped detections down-weight the clipped box
    partial_strong = {
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.70,
        "bbox_xyxy": [355.0, 100.0, 384.0, 140.0],
        "_tile_clipped": True,
    }
    det_unclipped = {
        "class_id": 9,
        "class_name": "pickup truck",
        "confidence": 0.68,
        "bbox_xyxy": [358.0, 100.0, 415.0, 140.0],
    }
    fused = weighted_box_fusion([partial_strong, det_unclipped], iou_thresh=0.40)
    assert len(fused) == 1
    assert "_tile_clipped" not in fused[0]
    # Unclipped weight (~0.68) dominates clipped weight (~0.245), keeping x2 near 415
    assert fused[0]["bbox_xyxy"][2] > 403.0


def test_predict_respects_tiling_override_and_micro_feed_conf():
    from backend.services.ml_service import MLInferenceService

    svc = MLInferenceService.__new__(MLInferenceService)
    svc.ia_dip = MagicMock()
    svc.efficient_enhancer = MagicMock()
    svc.efficient_enhancer.analyze_scene.return_value = {"condition": "fog", "confidence": 0.9}
    svc.efficient_enhancer.enhance.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
    svc.tiler = MagicMock()
    svc.is_ready = True
    svc.active_device = "CPU"
    svc.active_model_mode = "yolov8-ste"
    svc.loaded_model_name = "YOLOv8-STE Test"

    # Mock model + _parse so we observe exact arguments without needing GPU or real objects
    captured_confs = []
    captured_imgs = []

    def fake_predict(inp, conf=0.25, **kwargs):
        captured_confs.append(conf)
        captured_imgs.append(inp.shape if isinstance(inp, np.ndarray) else len(inp))
        return MagicMock()

    svc.model = MagicMock()
    svc.model.predict.side_effect = fake_predict
    svc._parse = MagicMock(return_value=[
        {"class_id": 0, "class_name": "car", "confidence": 0.11, "bbox_xyxy": [100.0, 100.0, 110.0, 110.0]}
    ])

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res = svc.predict(
        img,
        enhancement_mode="none",
        profile="tiny_object",
        conf_thresh=0.30,
        use_tiling=False,
        return_annotated_image=False,
    )

    # 1. Explicit use_tiling=False must NOT invoke tiler even under tiny_object profile
    svc.tiler.run_batched.assert_not_called()
    # 2. Native resolution image must not be downscaled prior to predict/tiling
    assert captured_imgs[0][:2] == (1080, 1920)
    # 3. feed_conf must be low enough (max(0.025, 0.30*0.28) = 0.084) so 10x10 micro object at 0.11 survives scale_adaptive_filter (0.09)
    assert captured_confs[0] < 0.09
    assert len(res["detections"]) == 1
    assert res["detections"][0]["size_category"] == "micro"


def test_weather_classifier_and_enhancer_sand_and_explicit_modes():
    from ml.enhancement.weather_classifier import WeatherClassifier
    from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer

    # Synthetic warm amber sandstorm scene (R > G > B, reduced dynamic range)
    sand_img = np.zeros((256, 256, 3), dtype=np.uint8)
    sand_img[:, :, 0] = 95   # B
    sand_img[:, :, 1] = 145  # G
    sand_img[:, :, 2] = 195  # R
    cv2.rectangle(sand_img, (100, 100), (112, 112), (80, 115, 150), -1)

    analysis = WeatherClassifier.analyze(sand_img, filename_hint="sand_001.jpg")
    assert "sand" in WeatherClassifier.KNOWN_CONDITIONS
    assert analysis["condition"] == "sand"
    assert WeatherClassifier.extract_filename_hint("dustStorm_012.jpg") == "sand"

    enhancer = HighlyEfficientImageEnhancer()
    for mode in ("micro_preserve", "guided_dehaze", "msrcr", "clahe", "gamma", "efficient", "auto"):
        out = enhancer.enhance(sand_img, mode=mode, weather="sand")
        assert out.shape == sand_img.shape
        assert out.dtype == np.uint8

    # Ensure explicit 'msrcr' mode produces identical output regardless of weather hint override behavior
    out_msrcr_fog = enhancer.enhance(sand_img, mode="msrcr", weather="fog")
    out_msrcr_rain = enhancer.enhance(sand_img, mode="msrcr", weather="rain")
    assert np.array_equal(out_msrcr_fog, out_msrcr_rain)


def test_joint_da_trainer_handles_night_domain_and_clean_smoke_test(tmp_path):
    from ml.training.joint_trainer import JointDATrainer
    from ml.data.weather_dataset import extract_domain_label

    # night returns domain label 5 -> previously caused CUDA/CrossEntropy IndexError when num_domains=5
    assert extract_domain_label("night_001.jpg") == 5

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for stem in ("fog_001", "night_001"):
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), np.full((128, 128, 3), 110, dtype=np.uint8))
        (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        f"path: {tmp_path.as_posix()}\ntrain: images/train\nval: images/train\nnc: 6\nnames: ['car','truck','bus','van','person','motorcycle']\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_results"

    trainer = JointDATrainer(
        experiment_name="test_night_da",
        model_spec="yolov8n-p2.yaml",
        data_yaml=str(data_yaml),
        config_overrides={
            "epochs": 1,
            "batch_size": 2,
            "image_size": 128,
            "num_domains": 5,
            "pretrained": False,
            "results_dir_override": str(out_dir),
        },
    )
    summary = trainer.train()
    assert summary.get("status") == "COMPLETED"
    assert len(summary.get("epoch_history", [])) == 1
    ckpt = torch.load(out_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt.get("nc") == 6
    assert len(ckpt.get("names", {})) == 6

    # Smoke test must clean up its own temporary artifacts without leaving results/smoke_test_* clutter
    before = set(os.listdir("results")) if os.path.exists("results") else set()
    smoke_res = JointDATrainer.run_smoke_test()
    after = set(os.listdir("results")) if os.path.exists("results") else set()
    assert smoke_res.get("smoke_pass") is True
    assert not any(name.startswith("smoke_test") for name in (after - before))


def test_backend_api_config_metrics_and_detect_image():
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json().get("status") in ("ok", "healthy", "loading")

    cfg = client.get("/api/config").json()
    model_ids = {m["id"] for m in cfg["models"]}
    weather_ids = {w["id"] for w in cfg["weather_conditions"]}
    enh_ids = {e["id"] for e in cfg["enhancement_modes"]}
    prof_ids = {p["id"] for p in cfg["inference_profiles"]}
    assert "proposed-tiny-weather" in model_ids
    assert "sand" in weather_ids
    assert "micro_preserve" in enh_ids
    assert "micro_object" in prof_ids

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    m_data = metrics.json()
    assert "dataset_summary" in m_data
    assert m_data["dataset_summary"].get("total_images", 0) > 0
    assert "ablation_study" in m_data

    # Test real /api/detect/image endpoint with encoded JPEG image
    canvas = np.full((480, 640, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas)
    assert ok
    resp = client.post(
        "/api/detect/image",
        files={"file": ("fog_sample.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        data={"profile": "micro_object", "weather_condition": "fog", "use_tiling": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "detections" in body
    assert "size_counts" in body
    assert "micro" in body["size_counts"]
    # By now model initialization has completed synchronously via predict()
    assert client.get("/api/health").json().get("model_loaded") is True

    # Test real DAWN sample detection if available on disk
    dawn_samples = client.get("/api/dataset/dawn/samples?condition=fog&limit=1")
    if dawn_samples.status_code == 200 and dawn_samples.json().get("samples"):
        sample_path = dawn_samples.json()["samples"][0]["absolute_path"]
        dawn_resp = client.post(
            "/api/dataset/dawn/detect-sample",
            json={"image_path": sample_path, "profile": "tiny_object", "weather_condition": "fog", "use_tiling": True},
        )
        assert dawn_resp.status_code == 200
        dawn_body = dawn_resp.json()
        assert "detections" in dawn_body
        assert "object_count" in dawn_body


def test_external_dataset_converter_and_empty_label_reader(tmp_path):
    from scripts.download_adverse_datasets import _coco_bbox_to_yolo, SYNONYM_TO_ID
    from ml.data.weather_dataset import read_yolo_labels, extract_domain_label

    # 1. Tiny 10x10 object inside 1280x720 image must be preserved accurately
    tiny_yolo = _coco_bbox_to_yolo([100.0, 200.0, 10.0, 10.0], 1280, 720)
    assert tiny_yolo is not None
    assert tiny_yolo[2] * tiny_yolo[3] < 0.000625
    # Degenerate <3px box must be filtered
    assert _coco_bbox_to_yolo([10.0, 10.0, 2.0, 2.0], 640, 640) is None
    assert (
        SYNONYM_TO_ID["person"] == 0
        and SYNONYM_TO_ID["bicycle"] == 1
        and SYNONYM_TO_ID["car"] == 2
        and SYNONYM_TO_ID["motorcycle"] == 3
        and SYNONYM_TO_ID["bus"] == 4
        and SYNONYM_TO_ID["train"] == 5
        and SYNONYM_TO_ID["truck"] == 6
    )
    assert extract_domain_label("haze_rtts_AM_Google_494.png") == 3

    # 2. Empty label file returns (0, 5) cleanly
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    arr = read_yolo_labels(str(empty_txt))
    assert arr.shape == (0, 5)


def test_evaluate_full_strictly_matches_per_image():
    from ml.evaluation.metrics import evaluate_full

    gts = {
        "img0": [{"bbox": [10, 10, 50, 50], "class_id": 1, "area_ratio": 0.005}],
        "img1": [],
    }
    # Same bbox appears on wrong image img1 -> must NOT falsely match img0 GT!
    preds = {
        "img0": [],
        "img1": [{"bbox": [10, 10, 50, 50], "confidence": 0.95, "class_id": 1, "area_ratio": 0.005}],
    }
    res = evaluate_full(preds, gts, iou_thresholds=[0.5])
    assert res["mAP50"] == 0.0
