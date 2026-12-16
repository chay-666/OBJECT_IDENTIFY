"""
tests/test_seven_class_and_mixed_weather.py — Verification of 7-class adverse-weather
taxonomy, COCO weight surgery, compound/unseen weather restoration, and API integration.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_seven_class_yaml_configs():
    expected = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]

    with open(ROOT / "data" / "dataset.yaml", "r", encoding="utf-8") as f:
        dy = yaml.safe_load(f)
    assert dy["nc"] == 7
    assert dy["names"] == expected

    with open(ROOT / "configs" / "dataset.yaml", "r", encoding="utf-8") as f:
        cd = yaml.safe_load(f)
    names_dict = cd["names"]
    assert [names_dict[i] for i in range(7)] == expected

    with open(ROOT / "configs" / "model.yaml", "r", encoding="utf-8") as f:
        cm = yaml.safe_load(f)
    assert cm["detection"]["num_classes"] == 7


def test_car_and_truck_stay_distinct_classes():
    from ml.inference.tiled_inference import _are_synonyms, global_nms

    assert not _are_synonyms("car", "truck")
    assert not _are_synonyms("bus", "train")
    assert not _are_synonyms("bicycle", "motorcycle")

    # Overlapping car and truck detections with distinct labels must both survive class-aware global_nms
    boxes = [
        {"class_id": 2, "class_name": "car", "confidence": 0.85, "bbox_xyxy": [10.0, 10.0, 80.0, 80.0]},
        {"class_id": 6, "class_name": "truck", "confidence": 0.78, "bbox_xyxy": [12.0, 12.0, 85.0, 85.0]},
    ]
    kept = global_nms(boxes, iou_thresh=0.45)
    names = {b["class_name"] for b in kept}
    assert names == {"car", "truck"}


def test_coco_weight_surgery_into_p2_7class():
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ml.training.joint_trainer import JointDATrainer
    from ml.models.research_model import ResearchDetector

    pt_path = ROOT / "yolov8n.pt"
    if not pt_path.exists():
        return

    yolo = YOLO("yolov8n-p2.yaml")
    ycfg = dict(yolo.model.yaml)
    ycfg["nc"] = 7
    yolo.model = DetectionModel(ycfg, ch=3, nc=7, verbose=False)
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "train", 6: "truck"}
    yolo.model.names = names

    JointDATrainer._transfer_coco_pretrained(yolo, str(pt_path), names)
    det = yolo.model.model[-1]
    assert int(det.nc) == 7
    assert len(det.cv3) == 4

    rm = ResearchDetector(yolo, fusion_type="adaptive", spd_conv_enabled=True, spd_stages=[1, 3])
    rm.eval()
    with torch.no_grad():
        preds = rm(torch.randn(1, 3, 256, 256))
    pred_tensor = preds[0] if isinstance(preds, tuple) else preds
    assert pred_tensor.shape[1] == 4 + 7
    assert not torch.isnan(pred_tensor).any()
    assert rm.bifpn_ran is True


def test_mixed_and_unseen_weather_classifier_and_enhancer():
    from ml.enhancement.weather_classifier import WeatherClassifier
    from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer
    from ml.augmentation.weather_aug import apply_compound, apply_compound_preset

    # Create clean street-like test scene with tiny 8x8 high-contrast target
    base = np.full((256, 256, 3), 128, dtype=np.uint8)
    base[128:, :] = 70  # road half
    base[60:110, 40:100] = (90, 140, 170)  # building/vehicle region
    base[90:98, 124:132] = (230, 230, 240)  # tiny 8x8 object

    # 1. Mixed Weather: Night + Rain
    night_rain, _ = apply_compound_preset(base, "night_rain", severity=0.65, seed=7)
    res_nr = WeatherClassifier.analyze(night_rain)
    assert res_nr["is_mixed"] is True or res_nr["is_unseen"] is True
    assert "degradation_vector" in res_nr
    assert res_nr["degradation_vector"]["darkness"] > 0.3

    enh = HighlyEfficientImageEnhancer()
    restored_nr = enh.enhance(night_rain, mode="auto", weather="auto")
    assert restored_nr.shape == night_rain.shape
    assert float(restored_nr.mean()) > float(night_rain.mean())

    # 2. Unseen Severe Compound: low_light + glare_haze + motion_blur
    unseen_img, _ = apply_compound(base, ["low_light", "glare_haze", "motion_blur"], severity=0.7, seed=13)
    res_unseen = WeatherClassifier.analyze(unseen_img)
    assert res_unseen["is_unseen"] is True
    restored_unseen = enh.enhance(unseen_img, mode="auto", weather="auto")
    assert restored_unseen.shape == unseen_img.shape
    assert not np.isnan(restored_unseen).any()


def test_weather_dataset_compound_aug_preserves_boxes(tmp_path):
    import cv2
    from ml.data.weather_dataset import WeatherDataset, extract_domain_label

    assert extract_domain_label("mixed_sunny_foggy_aiwd6_37_to_330_0.png") == 2
    assert extract_domain_label("mixed_cloudy_rainy_aiwd6_298_to_5_0.png") == 1

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    dummy = np.full((128, 128, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "rain_sample.png"), dummy)
    (lbl_dir / "rain_sample.txt").write_text("5 0.500000 0.500000 0.100000 0.100000\n", encoding="utf-8")

    ds = WeatherDataset(str(img_dir), str(lbl_dir), image_size=128, augment=True)
    item = ds[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["labels"].shape == (1, 5)
    assert int(item["labels"][0, 0]) == 5
    # Verify coordinates stayed strictly in valid normalized bounds after any flip/weather aug
    cx, cy, w, h = item["labels"][0, 1:].tolist()
    assert abs(cx - 0.5) < 1e-4 and abs(cy - 0.5) < 1e-4
    assert abs(w - 0.1) < 1e-4 and abs(h - 0.1) < 1e-4


def test_ml_service_7class_mixed_weather_api_end_to_end():
    import io
    import time
    import cv2
    from fastapi.testclient import TestClient
    from backend.main import app, ml_service
    from ml.augmentation.weather_aug import apply_compound_preset

    t0 = time.time()
    while time.time() - t0 < 20.0 and not ml_service.is_ready:
        time.sleep(0.1)
    assert ml_service.is_ready and ml_service.model is not None

    # Default loaded model prioritizes our trained 7-class ResearchDetector
    assert ml_service.total_supported_classes == 7 if hasattr(ml_service, "total_supported_classes") else len(ml_service.model.names) == 7
    expected_names = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]
    model_names = list(ml_service.model.names.values()) if isinstance(ml_service.model.names, dict) else list(ml_service.model.names)
    assert model_names == expected_names

    # Synthetic mixed night+rain scene tested via live /api/detect/image
    scene = np.full((320, 480, 3), 125, dtype=np.uint8)
    scene[160:, :] = 70
    mixed_img, _ = apply_compound_preset(scene, "night_rain", severity=0.65, seed=99)
    ok, buf = cv2.imencode(".jpg", mixed_img)
    assert ok

    client = TestClient(app)
    resp = client.post(
        "/api/detect/image",
        files={"file": ("mixed_unseen_test.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        data={"profile": "balanced", "weather_condition": "auto", "enhancement_mode": "auto"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["success"] is True
    assert payload["total_supported_classes"] == 7
    assert "is_mixed_weather" in payload and "is_unseen_weather" in payload
    assert payload["is_mixed_weather"] is True or payload["is_unseen_weather"] is True


def test_visdrone_and_stf_converters_and_eval_prefix_filter(tmp_path):
    from scripts.convert_external_datasets import convert_visdrone_txt, convert_stf_kitti_txt
    from scripts.evaluate import _filter_image_paths

    vd_txt = tmp_path / "vd.txt"
    vd_txt.write_text(
        "10,20,30,40,1,4,0,0\n"   # car -> 2
        "50,60,12,14,1,1,0,0\n"   # pedestrian -> 0 (tiny)
        "100,100,20,20,0,4,0,0\n" # ignored score=0
        "120,120,25,25,1,7,0,0\n", # tricycle unmapped
        encoding="utf-8",
    )
    vd_boxes = convert_visdrone_txt(vd_txt, 640, 480)
    assert [b[0] for b in vd_boxes] == [2, 0]

    stf_txt = tmp_path / "stf.txt"
    stf_txt.write_text(
        "PassengerCar 0 0 0 100 100 180 150 1.5 1.8 4.2 1 2 10 0 0 0 0 1 0 0 0 1 True False True False\n"
        "Pedestrian 0 0 0 300 200 315 240 1.7 0.6 0.6 1 2 12 0 0 0 0 1 0 0 0 1 True False False False\n"
        "DontCare -1 -1 -10 10 10 50 50 -1 -1 -1 -1000 -1000 -1000 -10\n",
        encoding="utf-8",
    )
    stf_boxes = convert_stf_kitti_txt(stf_txt, 1920, 1024)
    assert [b[0] for b in stf_boxes] == [2, 0]

    paths = [Path("fog_001.png"), Path("normal_visdrone_val_001.jpg"), Path("rain_002.png")]
    assert [p.name for p in _filter_image_paths(paths, exclude_prefixes=["normal_visdrone"])] == ["fog_001.png", "rain_002.png"]
    assert [p.name for p in _filter_image_paths(paths, include_prefixes=["normal_visdrone"])] == ["normal_visdrone_val_001.jpg"]


def test_precision_regression_fixes_haze_nms_wbf_and_tiling_flag():
    from ml.enhancement.weather_classifier import WeatherClassifier
    from ml.inference.tiled_inference import global_nms, weighted_box_fusion
    import cv2

    # 1. Smooth uniform grey haze must classify as fog/haze, never snow
    haze = np.full((256, 256, 3), 175, dtype=np.uint8)
    res_h = WeatherClassifier.analyze(haze)
    assert res_h["condition"] in ("fog", "haze")

    # 2. Vivid blue/sky highway with bright lower-half reflections must not classify as snow
    highway = np.zeros((256, 256, 3), dtype=np.uint8)
    highway[:128, :] = (200, 140, 80)   # rich blue sky (BGR)
    highway[128:, :] = (165, 160, 155)  # bright reflective wet road
    highway[160:220, 40:120] = (235, 235, 235)
    res_hw = WeatherClassifier.analyze(highway)
    assert res_hw["condition"] != "snow"

    # 3. Cross-class NMS must suppress same-silhouette duplicate labels (car vs truck at IoU >= 0.60)
    dups = [
        {"class_id": 6, "class_name": "truck", "confidence": 0.44, "bbox_xyxy": [319.0, 236.0, 337.0, 258.0]},
        {"class_id": 2, "class_name": "car", "confidence": 0.39, "bbox_xyxy": [320.0, 238.0, 337.0, 257.0]},
    ]
    kept = global_nms(dups, iou_thresh=0.45)
    assert len(kept) == 1 and kept[0]["class_name"] == "truck"

    # 4. Weak WBF clusters (<0.15) must not be inflated above 0.16
    weak_cluster = [
        {"class_id": 2, "class_name": "car", "confidence": 0.13, "bbox_xyxy": [100.0, 100.0, 124.0, 124.0]},
        {"class_id": 2, "class_name": "car", "confidence": 0.12, "bbox_xyxy": [101.0, 100.0, 125.0, 124.0]},
    ]
    fused = weighted_box_fusion(weak_cluster, iou_thresh=0.50, total_views=2)
    assert len(fused) == 1
    assert fused[0]["confidence"] <= 0.155



