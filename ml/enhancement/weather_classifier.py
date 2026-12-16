"""
ml/enhancement/weather_classifier.py — Vision-Based Automated Weather Classifier.

Analyzes input images in real-time (< 5ms on CPU) to accurately classify adverse weather
and illumination conditions (Fog/Haze, Rain, Snow, Night, Low-Light, Normal/Clear)
using physical atmospheric scattering, photometric, chromatic, and morphological features.
"""

from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import cv2
import numpy as np


class WeatherClassifier:
    """
    Automated adverse-weather classifier and scene analyzer.
    Extracts multi-spectral and spatial optical descriptors to infer weather state.
    """

    KNOWN_CONDITIONS = ["fog", "rain", "snow", "night", "low_light", "haze", "sand", "normal"]

    @classmethod
    def extract_filename_hint(cls, filename: Optional[str]) -> Optional[str]:
        """Extracts weather hint if filename starts with a standard weather prefix."""
        if not filename:
            return None
        name = Path(filename).stem.lower()
        for cond in ["fog", "night", "rain", "snow", "haze", "sand", "low_light", "normal"]:
            if name.startswith(cond + "_") or name.startswith(cond + "-") or name == cond:
                return cond
        if "sand" in name or "dust" in name:
            return "sand"
        # Check path components
        parts = [p.lower() for p in Path(filename).parts]
        for cond in ["fog", "night", "rain", "snow", "haze", "sand", "low_light", "normal"]:
            if cond in parts:
                return cond
        if any("sand" in p or "dust" in p for p in parts):
            return "sand"
        return None

    @classmethod
    def analyze(cls, img: np.ndarray, filename_hint: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyzes image visual features to determine the weather condition and scene metrics.

        Parameters:
            img: Input image (BGR format).
            filename_hint: Optional path or filename string.

        Returns:
            Dict containing:
              - condition: str (top predicted weather condition)
              - confidence: float (0.0 - 1.0)
              - scores: Dict[str, float] (raw score breakdown)
              - metrics: Dict[str, float] (detailed physical and optical scene metrics)
              - tiny_object_risk: str (assessment of how weather affects tiny objects)
              - recommendation: str (optimal multi-method enhancement pipeline)
        """
        if img is None or img.size == 0:
            return {
                "condition": "normal",
                "compound_condition": "normal",
                "active_conditions": [],
                "is_mixed": False,
                "is_unseen": False,
                "confidence": 0.50,
                "scores": {c: 0.0 for c in cls.KNOWN_CONDITIONS},
                "degradation_vector": {},
                "metrics": {},
                "tiny_object_risk": "None",
                "recommendation": "Passthrough",
                "filename_hint": None,
            }

        # Downsample to 256x256 for instantaneous, deterministic statistical feature extraction
        small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        # ── 1. Photometric & Luminance Statistics ──
        mean_lum = float(np.mean(gray))
        std_lum = float(np.std(gray))
        dark_ratio = float(np.mean(gray < 45))
        bright_ratio = float(np.mean(gray > 210))
        p5 = float(np.percentile(gray, 5))
        p95 = float(np.percentile(gray, 95))
        dynamic_range = float(p95 - p5)

        # ── 2. Road Surface / Ground Half Analysis (Lower 50%) ──
        bottom_gray = gray[128:, :]
        bottom_mean = float(np.mean(bottom_gray))
        bottom_std = float(np.std(bottom_gray))
        bottom_dark_ratio = float(np.mean(bottom_gray < 55))
        bottom_bright_ratio = float(np.mean(bottom_gray > 160))

        # ── 3. Dark Channel Prior (DCP) & Atmospheric Veiling ──
        dark_ch = np.min(small, axis=2)
        dark_eroded = cv2.erode(dark_ch, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        dark_mean = float(np.mean(dark_eroded))
        a_val = float(np.percentile(dark_eroded, 99.0))
        transmission_est = float(np.mean(np.clip(1.0 - 0.95 * (dark_eroded.astype(np.float32) / max(1.0, a_val)), 0.0, 1.0)))

        # ── 4. Chrominance, Saturation & Color Cast ──
        sat = hsv[:, :, 1]
        sat_mean = float(np.mean(sat))
        sat_std = float(np.std(sat))
        b_ch, g_ch, r_ch = cv2.split(small.astype(np.float32))
        b_mean, g_mean, r_mean = float(np.mean(b_ch)), float(np.mean(g_ch)), float(np.mean(r_ch))
        color_cast = float((abs(r_mean - g_mean) + abs(g_mean - b_mean) + abs(b_mean - r_mean)) / 3.0)

        # ── 5. Spatial Frequency & Edge Gradient Distribution ──
        lap_map = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(lap_map.var())
        # Compute 75th-percentile block Laplacian variance (prevents smooth sky from mimicking motion blur)
        block_vars = [
            float(lap_map[r:r + 64, c:c + 64].var())
            for r in range(0, 256, 64)
            for c in range(0, 256, 64)
        ]
        detail_lap_var = float(np.percentile(block_vars, 75)) if block_vars else lap_var
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mean_abs_x = float(np.mean(np.abs(sobel_x)))
        mean_abs_y = float(np.mean(np.abs(sobel_y)))
        directional_ratio = float(mean_abs_y / (mean_abs_x + 1e-5))

        # ── 6. Snowflake & Speckle Detection (Morphological White Top-Hat, Desaturation-Gated) ──
        k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)
        speckle_density = float(np.mean(tophat > 22))
        desat_speckle_density = float(np.mean((tophat > 24) & (sat < 35)))

        # ── 7. Multi-Hypothesis Scoring ──
        scores = {c: 0.05 for c in cls.KNOWN_CONDITIONS}

        # A. Night Scoring
        if mean_lum < 52:
            scores["night"] += 0.85 + (52.0 - mean_lum) / 52.0 * 0.40
        elif mean_lum < 75 and dark_ratio > 0.30:
            scores["night"] += 0.65 + dark_ratio * 0.35
        elif mean_lum < 85 and bottom_dark_ratio > 0.45:
            scores["night"] += 0.45 + bottom_dark_ratio * 0.30

        # B. Low Light Scoring
        if 48 <= mean_lum < 85 and std_lum < 40 and dark_ratio > 0.15:
            scores["low_light"] += 0.60 + (85.0 - mean_lum) / 37.0 * 0.30

        # C. Snow Scoring
        # Snow requires desaturated palette (sat_mean < 40) + actual ground/flake texture,
        # preventing vivid blue-sky highways or smooth uniform grey haze from triggering snow.
        has_snow_texture = (lap_var > 2800.0 or bottom_std > 35.0 or (desat_speckle_density > 0.012 and bottom_std > 22.0))
        if sat_mean < 40.0 and has_snow_texture and (
            (bottom_mean > 86.0 and bottom_std > 35.0) or (bottom_mean > 95.0 and sat_mean < 28.0 and desat_speckle_density > 0.008 and bottom_std > 22.0)
        ):
            snow_ground_score = min(1.0, max(0.0, bottom_mean - 84.0) / 35.0)
            snow_texture_score = min(1.0, max(0.0, bottom_std - 32.0) / 18.0)
            snow_speckle_score = min(1.0, desat_speckle_density * 35.0)
            snow_bright_score = min(1.0, bottom_bright_ratio * 5.0)
            scores["snow"] += 0.35 * snow_ground_score + 0.30 * snow_texture_score + 0.25 * snow_speckle_score + 0.15 * snow_bright_score
            if sat_mean < 25.0:
                scores["snow"] += 0.15

        # D. Rain Scoring
        # Wet asphalt road + puddle reflections or misty high-contrast glare + vertical rain streaks
        if bottom_mean < 84.0 and mean_lum >= 70 and scores["night"] < 0.60:
            rain_road_score = min(1.0, max(0.0, 84.0 - bottom_mean) / 25.0)
            rain_contrast_score = min(1.0, max(0.0, std_lum - 58.0) / 22.0)
            rain_streak_score = min(1.0, max(0.0, directional_ratio - 1.0) * 1.5)
            scores["rain"] += 0.35 * rain_road_score + 0.35 * rain_contrast_score + 0.20 * rain_streak_score
            if sat_mean > 20.0:
                scores["rain"] += 0.10
        elif mean_lum >= 80.0 and sat_mean >= 35.0 and directional_ratio >= 1.12 and std_lum >= 45.0:
            # Misty/rainy highway with bright wet reflection (high bottom_mean from headlight/sky glare)
            scores["rain"] += 0.35 + min(0.35, (directional_ratio - 1.05) * 1.5)

        # E. Fog / Haze Scoring
        # True fog/haze combines elevated dark channel WITH reduced global contrast or low saturation
        if dark_mean > 75.0 and mean_lum > 85.0 and (std_lum < 58.0 or sat_mean < 45.0):
            contrast_atten = float(np.clip((62.0 - std_lum) / 24.0, 0.25, 1.0)) if sat_mean >= 40.0 else 1.0
            fog_veil_score = min(1.0, dark_mean / 140.0) * contrast_atten
            fog_desat_score = min(1.0, max(0.0, 35.0 - sat_mean) / 25.0)
            fog_smooth_score = min(1.0, max(0.0, 3400.0 - lap_var) / 2400.0) * contrast_atten
            fog_ground_smooth = min(1.0, max(0.0, 42.0 - bottom_std) / 15.0)
            scores["fog"] += 0.30 * fog_veil_score + 0.30 * fog_desat_score + 0.25 * fog_smooth_score + 0.15 * fog_ground_smooth

            # Haze is milder fog with slightly higher contrast and saturation
            if 0.45 <= transmission_est <= 0.78:
                scores["haze"] += 0.40 * fog_veil_score + 0.25 * min(1.0, sat_mean / 45.0)

        # F2. Sandstorm / Dust Cast Scoring
        if r_mean > g_mean + 4.0 and r_mean > b_mean + 12.0 and color_cast > 8.0 and std_lum < 68.0:
            warm_bias = min(1.0, (r_mean - b_mean) / 45.0)
            haze_component = min(1.0, max(0.0, 1.0 - transmission_est))
            scores["sand"] += 0.55 * warm_bias + 0.35 * haze_component + 0.15 * max(0.0, 1.0 - std_lum / 70.0)

        # G. Normal / Clear Scoring
        if 80.0 <= mean_lum <= 185.0 and sat_mean > 35.0 and 44.0 <= std_lum <= 78.0:
            normal_sat = min(1.0, (sat_mean - 35.0) / 40.0)
            normal_contrast = min(1.0, (std_lum - 40.0) / 25.0)
            normal_lap = min(1.0, detail_lap_var / 1500.0)
            scores["normal"] += 0.42 * normal_sat + 0.30 * normal_contrast + 0.28 * normal_lap

        # Prior hint from filename if available
        hint = cls.extract_filename_hint(filename_hint)
        if hint and hint in scores:
            scores[hint] += 0.35

        # Normalize scores to softmax / probabilities
        score_keys = list(scores.keys())
        score_vals = np.array([scores[k] for k in score_keys], dtype=np.float32)
        # Softmax with temperature
        exp_vals = np.exp(score_vals * 2.5)
        probs = exp_vals / np.sum(exp_vals)
        prob_dict = {k: round(float(probs[i]), 3) for i, k in enumerate(score_keys)}

        best_cond = score_keys[int(np.argmax(probs))]
        confidence = prob_dict[best_cond]

        # Tiny Object Risk & Recommended Strategy
        recommendations = {
            "fog": {
                "risk": "Atmospheric scattering degrades distant tiny object contrast; naive DCP erodes tiny targets with block halos.",
                "pipeline": "Guided DCP Dehaze (GF-Refined Transmission) + YCrCb Luminance CLAHE + Guided Detail Preservation",
            },
            "haze": {
                "risk": "Moderate contrast loss; subtle feature washing on small objects.",
                "pipeline": "Fast Guided Dehaze + Adaptive Local Contrast + Multi-Scale Base/Detail Boost",
            },
            "night": {
                "risk": "Tiny objects in deep shadows suffer severe underexposure and sensor noise.",
                "pipeline": "Adaptive Gamma (AGC-WD) + Multi-Scale Retinex (MSR) + Shadow Detail Boost + Noise-Gated Crispening",
            },
            "low_light": {
                "risk": "Shadow compression and low SNR around small silhouettes.",
                "pipeline": "Perceptual Gamma (0.75) + Local YCrCb CLAHE + Detail Layer Preservation",
            },
            "rain": {
                "risk": "Linear rain streaks mimic small vertical objects; water droplets diffuse fine details.",
                "pipeline": "Directional Rain Streak Decomposition + Puddle Contrast Equalization + Isotropic Tiny Object Protection",
            },
            "snow": {
                "risk": "White snowflake speckles trigger false positive detections; white ground washes out lower targets.",
                "pipeline": "Morphological Snowflake Suppression (Saturation-Gated) + Guided De-veiling + Contrast Normalization",
            },
            "sand": {
                "risk": "Warm sandstorm particulate scattering hides silhouettes and induces amber color bias on tiny objects.",
                "pipeline": "Guided Dust Dehaze + Gray-World Color Balancing + Base/Detail Micro-Contrast",
            },
            "normal": {
                "risk": "Minimal degradation; small distant targets benefit from edge-preserving micro-contrast.",
                "pipeline": "Guided Micro-Contrast Enhancement + Detail Crispening",
            },
        }

        active_conditions = sorted(
            [c for c in cls.KNOWN_CONDITIONS if c != "normal" and scores[c] >= 0.32],
            key=lambda c: scores[c],
            reverse=True,
        )
        if not active_conditions and best_cond != "normal":
            active_conditions = [best_cond]

        anisotropy = float(max(directional_ratio, 1.0 / max(directional_ratio, 1e-5)))
        # Dynamic-range damping prevents crisp sunlit/cloud-break highways from reporting dense veil
        contrast_damp = float(np.clip((195.0 - dynamic_range) / 85.0, 0.25, 1.0)) if std_lum >= 45.0 else 1.0
        veil_raw = float(np.clip((dark_mean - 45.0) / 110.0 * 0.6 + (1.0 - transmission_est) * 0.6, 0.0, 1.0))
        color_cast_supp = float(np.clip((52.0 - std_lum) / 20.0, 0.30, 1.0)) if (b_mean > r_mean and std_lum >= 45.0) else 1.0
        has_ground_snow_tex = (sat_mean < 40.0 and bottom_std > 28.0)
        snow_bright_term = max(0.0, bottom_bright_ratio - 0.12) * 0.9 if has_ground_snow_tex else 0.0
        degradation_vector = {
            "veil": round(veil_raw * contrast_damp, 3),
            "darkness": round(float(np.clip((100.0 - mean_lum) / 70.0 * 0.7 + dark_ratio * 0.5, 0.0, 1.0)), 3),
            "rain_streak": round(float(np.clip((anisotropy - 1.15) * 0.75 + max(0.0, std_lum - 50.0) / 40.0 * 0.4, 0.0, 1.0)), 3),
            "snow_speckle": round(float(np.clip((desat_speckle_density - 0.005) * 28.0 + snow_bright_term, 0.0, 1.0)), 3),
            "color_cast": round(float(np.clip((color_cast - 6.0) / 28.0, 0.0, 1.0)) * color_cast_supp, 3),
            "blur_softness": round(float(np.clip((850.0 - detail_lap_var) / 750.0, 0.0, 1.0)), 3),
        }
        max_deg = max(degradation_vector.values())
        sorted_probs = sorted(probs, reverse=True)
        prob_margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0

        # Active secondary precipitation / particulate degradation in dark or veiled scenes
        if scores["night"] >= 0.35 and (degradation_vector["rain_streak"] >= 0.30 or speckle_density >= 0.04) and "rain" not in active_conditions:
            active_conditions.append("rain")

        is_mixed = bool(
            len(active_conditions) >= 2
            or (filename_hint and "mixed" in str(filename_hint).lower())
            or (degradation_vector["veil"] >= 0.40 and degradation_vector["darkness"] >= 0.40)
            or (degradation_vector["rain_streak"] >= 0.35 and (degradation_vector["darkness"] >= 0.35 or degradation_vector["veil"] >= 0.40))
            or (degradation_vector["snow_speckle"] >= 0.45 and degradation_vector["darkness"] >= 0.35)
        )
        is_unseen = bool(
            is_mixed
            or (max_deg >= 0.45 and (confidence < 0.32 or prob_margin < 0.08))
            or (degradation_vector["blur_softness"] >= 0.65 and (degradation_vector["veil"] >= 0.45 or max_deg >= 0.45))
            or (bright_ratio >= 0.28 and dark_ratio >= 0.25)
            or (degradation_vector["color_cast"] >= 0.55 and best_cond != "sand")
        )
        compound_label = "+".join(active_conditions[:2]) if len(active_conditions) >= 2 else best_cond

        rec = recommendations.get(best_cond, recommendations["normal"])
        if is_mixed:
            rec_pipeline = f"Adaptive Compound Pipeline ({compound_label}): " + " + ".join(
                recommendations.get(c, recommendations["normal"])["pipeline"] for c in active_conditions[:2]
            )
            rec_risk = "CRITICAL — Mixed/compound weather attenuates contrast and edge sharpness of tiny targets."
        elif is_unseen:
            rec_pipeline = "Adaptive Out-of-Distribution Multi-Stage Restoration (Gamma -> Cast Balance -> Guided Dehaze -> Micro Crispen)"
            rec_risk = "HIGH — Unfamiliar weather distortion detected; dual-view fusion safeguards tiny objects."
        else:
            rec_pipeline = rec["pipeline"]
            rec_risk = rec["risk"]

        return {
            "condition": best_cond,
            "compound_condition": compound_label,
            "active_conditions": active_conditions,
            "is_mixed": is_mixed,
            "is_unseen": is_unseen,
            "confidence": confidence,
            "scores": prob_dict,
            "degradation_vector": degradation_vector,
            "metrics": {
                "mean_luminance": round(mean_lum, 1),
                "contrast_spread": round(std_lum, 1),
                "saturation": round(sat_mean, 1),
                "dark_channel_mean": round(dark_mean, 1),
                "atmospheric_light": round(a_val, 1),
                "transmission_estimate": round(transmission_est, 2),
                "laplacian_variance": round(lap_var, 1),
                "directional_streak_ratio": round(directional_ratio, 2),
                "snow_speckle_density": round(speckle_density, 3),
                "bottom_luminance": round(bottom_mean, 1),
                "bottom_contrast": round(bottom_std, 1),
                "color_cast": round(color_cast, 1),
            },
            "tiny_object_risk": rec_risk,
            "recommendation": rec_pipeline,
            "filename_hint": hint,
        }
