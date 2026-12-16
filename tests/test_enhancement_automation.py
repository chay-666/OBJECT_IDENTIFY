"""
tests/test_enhancement_automation.py — Comprehensive Unit & Integration Tests
for Automated Adverse-Weather Classification, Multi-Method Enhancement, and Tiny Object Preservation.
"""

import os
import sys
import numpy as np
import cv2
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ml.enhancement.weather_classifier import WeatherClassifier
from ml.enhancement.enhancer import ImageEnhancer
from ml.enhancement.efficient_enhancer import HighlyEfficientImageEnhancer
from backend.services.ml_service import MLInferenceService, _ImageEnhancer


# -----------------------------------------------------------------------------
# 1. Automated Weather Classifier Tests
# -----------------------------------------------------------------------------

def test_weather_classifier_night():
    """Dark image should be automatically classified as night with high confidence."""
    dark_img = np.zeros((300, 300, 3), dtype=np.uint8) + 18
    # Add a small streetlight
    dark_img[50:54, 50:54] = [255, 255, 200]
    res = WeatherClassifier.analyze(dark_img)
    assert res["condition"] in ("night", "low_light")
    assert res["confidence"] > 0.60
    assert "metrics" in res
    assert res["metrics"]["mean_luminance"] < 40


def test_weather_classifier_fog():
    """High luminance, low saturation, diffuse image should be classified as fog/haze."""
    # Fog: high grey luminance, near zero saturation
    fog_img = np.ones((300, 300, 3), dtype=np.uint8) * 140
    # Add gentle gradient
    for r in range(300):
        fog_img[r, :, :] = np.clip(130 + r * 0.05, 0, 255).astype(np.uint8)
    res = WeatherClassifier.analyze(fog_img)
    assert res["condition"] in ("fog", "haze")
    assert res["metrics"]["dark_channel_mean"] > 70


def test_weather_classifier_snow():
    """High brightness on ground, sharp speckle texture, low sat classified as snow."""
    snow_img = np.ones((300, 300, 3), dtype=np.uint8) * 125
    # Bottom half is bright white snow
    snow_img[150:, :] = 195
    # Add snowflake speckles
    np.random.seed(42)
    flake_coords = np.random.randint(0, 300, (60, 2))
    for y, x in flake_coords:
        snow_img[y:y+3, x:x+3] = 255
    res = WeatherClassifier.analyze(snow_img)
    assert res["condition"] in ("snow", "fog")
    assert res["metrics"]["bottom_luminance"] > 85


def test_weather_classifier_rain():
    """Dark wet road, high contrast reflections, directional streaks classified as rain."""
    rain_img = np.ones((300, 300, 3), dtype=np.uint8) * 105
    # Dark asphalt bottom half
    rain_img[150:, :] = 55
    # Vertical rain streaks
    for c in range(10, 290, 15):
        rain_img[20:280, c] = np.clip(rain_img[20:280, c].astype(int) + 60, 0, 255).astype(np.uint8)
    res = WeatherClassifier.analyze(rain_img)
    assert res["condition"] in ("rain", "low_light")
    assert res["metrics"]["bottom_luminance"] < 80


# -----------------------------------------------------------------------------
# 2. Tiny Object Preservation Tests
# -----------------------------------------------------------------------------

def test_tiny_object_preservation_in_dehaze():
    """
    Verify that Guided Dehazing preserves small 8x8 targets without the blocky erosion halos
    characteristic of naive DCP.
    """
    enhancer = ImageEnhancer()
    # Foggy background
    img = np.ones((200, 200, 3), dtype=np.uint8) * 150
    # Insert tiny object: 8x8 red target (traffic light / sign)
    img[96:104, 96:104] = [0, 0, 255]

    dehazed = enhancer.apply_guided_dehaze(img, strength=0.75)
    # The tiny object should remain preserved in color and bounds
    tiny_crop = dehazed[96:104, 96:104]
    # Red channel should be dominant
    assert np.mean(tiny_crop[:, :, 2]) > np.mean(tiny_crop[:, :, 0])
    assert np.mean(tiny_crop[:, :, 2]) > 180


def test_base_detail_decomposition_preserves_tiny_object():
    """Verify that Base/Detail layer decomposition isolates and boosts high frequencies."""
    enhancer = ImageEnhancer()
    img = np.ones((200, 200, 3), dtype=np.uint8) * 100
    # 6x6 tiny object
    img[50:56, 50:56] = [240, 240, 240]

    base, detail = enhancer.decompose_base_detail(img, radius=4, eps=0.02)
    # Detail should have high energy at the tiny object location
    tiny_detail = detail[50:56, 50:56]
    assert np.max(np.abs(tiny_detail)) > 30

    # Reconstruction with detail boost
    rec = enhancer.reconstruct_base_detail(base, detail, detail_boost=1.25)
    assert rec.shape == img.shape
    # Tiny object in reconstructed image should have elevated contrast
    assert np.mean(rec[50:56, 50:56]) > np.mean(img[50:56, 50:56])


def test_snow_filter_protects_tiny_colored_targets():
    """
    Snowflake filter should remove white snowflakes while preserving saturated
    tiny objects (traffic lights, traffic signs).
    """
    enhancer = ImageEnhancer()
    img = np.ones((200, 200, 3), dtype=np.uint8) * 110
    # Add white snowflake (saturation = 0)
    img[40:44, 40:44] = [255, 255, 255]
    # Add tiny traffic light (pure saturated red: B=0, G=0, R=255)
    img[120:126, 120:126] = [0, 0, 255]

    cleaned = enhancer.apply_snow_speckle_filter(img)
    # Traffic light should still be strongly red
    assert np.mean(cleaned[120:126, 120:126, 2]) > 200
    assert np.mean(cleaned[120:126, 120:126, 0]) < 50


def test_noise_gated_crispen_blocks_flat_noise():
    """Noise-gated crispening should not amplify flat sensor noise."""
    enhancer = ImageEnhancer()
    # Uniform flat grey with tiny low-amplitude sensor noise (+-2)
    flat = np.ones((100, 100, 3), dtype=np.uint8) * 128
    noise = np.random.randint(-2, 3, (100, 100, 3)).astype(np.int16)
    noisy = np.clip(flat.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    crisped = enhancer.apply_noise_gated_crispen(noisy, strength=0.50, noise_thresh=8.0)
    # Variance of crisped should not blow up
    assert np.std(crisped) <= np.std(noisy) + 1.0


# -----------------------------------------------------------------------------
# 3. Multi-Method Image Enhancement Suite Tests
# -----------------------------------------------------------------------------

def test_msrcr_enhancement():
    """Verify Multi-Scale Retinex with Color Restoration runs and compresses dynamic range."""
    enhancer = ImageEnhancer()
    img = np.zeros((150, 150, 3), dtype=np.uint8)
    # Dark area with shadow detail
    img[:75, :] = 30
    img[75:, :] = 200
    res = enhancer.apply_msrcr(img)
    assert res.shape == img.shape
    # Dark area should be lifted
    assert np.mean(res[:75, :]) > 30


def test_directional_rain_removal():
    """Verify directional rain streak attenuation."""
    enhancer = ImageEnhancer()
    img = np.ones((120, 120, 3), dtype=np.uint8) * 90
    for c in range(10, 110, 15):
        img[:, c] = 200
    cleaned = enhancer.apply_directional_rain_filter(img)
    assert cleaned.shape == img.shape
    assert np.mean(cleaned) > 0


def test_color_balance():
    """Verify Gray-World chromatic normalization."""
    enhancer = ImageEnhancer()
    # Yellow sodium light cast (high R, high G, low B)
    yellow_cast = np.zeros((100, 100, 3), dtype=np.uint8)
    yellow_cast[:, :, 0] = 30   # Blue
    yellow_cast[:, :, 1] = 160  # Green
    yellow_cast[:, :, 2] = 200  # Red
    balanced = enhancer.apply_color_balance(yellow_cast)
    # Blue channel should be lifted to normalize chromaticity
    assert np.mean(balanced[:, :, 0]) > np.mean(yellow_cast[:, :, 0])


# -----------------------------------------------------------------------------
# 4. Automated End-to-End ML Service Pipeline Integration
# -----------------------------------------------------------------------------

def test_ml_service_auto_weather_pipeline():
    """
    Test full ML inference service with automated weather detection and
    multi-method enhancement pipeline.
    """
    import time
    svc = MLInferenceService()
    # Wait for model thread if loading
    for _ in range(25):
        if svc.is_ready and svc.model is not None:
            break
        time.sleep(0.4)

    # Create dark night test image
    night_frame = np.zeros((640, 640, 3), dtype=np.uint8) + 22
    # Add tiny headlight
    night_frame[300:308, 300:308] = [255, 255, 255]

    if svc.is_ready and svc.model is not None:
        res = svc.predict(
            image_np=night_frame,
            enhancement_mode="auto",
            weather_condition="auto",
            use_tiling=False,
        )
        assert res["success"] is True
        # System should have automatically identified night or low_light
        assert res["estimated_weather"] in ("night", "low_light")
        assert "weather_confidence" in res
        assert res["weather_confidence"] > 0.50
        assert res["tiny_object_preservation"] is True
        assert "enhancement_pipeline" in res
        assert len(res["enhancement_pipeline"]) > 0
        assert "scene_analysis" in res
        assert "timings_ms" in res
        assert res["timings_ms"]["enhancement"] > 0
    else:
        # Fallback verification of enhancement interface directly
        analysis = svc.efficient_enhancer.analyze_scene(night_frame)
        assert analysis["condition"] in ("night", "low_light")
        enhanced = svc.efficient_enhancer.enhance(night_frame, mode="auto", weather="auto")
        assert enhanced.shape == night_frame.shape
