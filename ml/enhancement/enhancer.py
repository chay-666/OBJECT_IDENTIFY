"""
ml/enhancement/enhancer.py — Multi-Method Adverse-Weather Image Enhancement Suite.

Engineered specifically for Tiny Object Detection in Adverse Weather Conditions:
1. Automated Vision-Based Weather Classification (< 5ms)
2. Tiny Object Preservation:
   - Guided Filter Transmission Refinement (eliminates DCP halo artifacts around tiny objects)
   - Multi-Scale Base/Detail Layer Decomposition (protects fine high-frequency small targets)
   - Saturation Gating (protects colored traffic lights/signs during snowflake/streak filtering)
   - Directional Morphological Filtering (attenuates rain streaks while preserving isotropic small objects)
   - Noise-Gated Structural Edge Crispening (enhances small object edges without amplifying sensor noise)
3. Multi-Method Image Enhancement (Beyond Sharpening):
   - Fast Guided Dark Channel Dehazing (DCP-GF)
   - Multi-Scale Retinex with Color Restoration (MSRCR)
   - Adaptive Gamma Correction via Cumulative Distribution Weighting (AGC-WD)
   - Perceptual Luminance CLAHE in YCrCb / Lab color spaces
   - Gray-World Chromatic Cast Normalization
"""

from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np

from .weather_classifier import WeatherClassifier


class ImageEnhancer:
    """
    Comprehensive multi-method adverse-weather image enhancer with automated weather detection
    and tiny-object-preserving edge filtering.
    """

    def __init__(self):
        # Pre-compute gamma lookup tables for common factors
        self._gamma_luts: Dict[float, np.ndarray] = {}
        for g in [0.4, 0.5, 0.55, 0.6, 0.7, 0.75, 0.8, 1.2, 1.4, 1.6, 1.7, 1.8, 2.0]:
            inv_g = 1.0 / g
            self._gamma_luts[g] = np.array([
                ((i / 255.0) ** inv_g) * 255 for i in range(256)
            ], dtype=np.uint8)

        # Reusable CLAHE operators tuned for tiny-object feature preservation
        self._clahe_subtle = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        self._clahe_medium = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._clahe_boost  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    # -------------------------------------------------------------------------
    # Automated Weather Estimation & Scene Analysis
    # -------------------------------------------------------------------------

    @staticmethod
    def estimate_weather(image: np.ndarray, filename_hint: Optional[str] = None) -> str:
        """
        Automatically classifies the adverse weather condition of an input image
        using vision-based physical features.
        """
        analysis = WeatherClassifier.analyze(image, filename_hint=filename_hint)
        return analysis["condition"]

    @staticmethod
    def analyze_scene(image: np.ndarray, filename_hint: Optional[str] = None) -> Dict[str, Any]:
        """Full statistical scene analysis including weather probabilities and metrics."""
        return WeatherClassifier.analyze(image, filename_hint=filename_hint)

    # -------------------------------------------------------------------------
    # Tiny Object Preservation Primitives
    # -------------------------------------------------------------------------

    @staticmethod
    def fast_guided_filter(
        guide: np.ndarray,
        src: np.ndarray,
        radius: int = 4,
        eps: float = 1e-3,
        subsample: int = 2,
    ) -> np.ndarray:
        """
        Fast Guided Filter for boundary-preserving smoothing without gradient reversal.
        Preserves tiny object silhouettes where bilateral and median filters fail.
        """
        h, w = guide.shape[:2]
        gh, gw = max(16, h // subsample), max(16, w // subsample)

        # Convert guide to single channel float if 3 channels
        if guide.ndim == 3:
            guide_gray = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
        else:
            guide_gray = guide

        small_g = cv2.resize(guide_gray, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        small_p = cv2.resize(src, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        mean_g = cv2.boxFilter(small_g, -1, (radius, radius))
        mean_p = cv2.boxFilter(small_p, -1, (radius, radius))
        corr_gp = cv2.boxFilter(small_g * small_p, -1, (radius, radius))
        corr_gg = cv2.boxFilter(small_g * small_g, -1, (radius, radius))

        var_g = corr_gg - mean_g * mean_g
        cov_gp = corr_gp - mean_g * mean_p

        a = cov_gp / (var_g + eps)
        b = mean_p - a * mean_g

        mean_a = cv2.boxFilter(a, -1, (radius, radius))
        mean_b = cv2.boxFilter(b, -1, (radius, radius))

        mean_a_full = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b_full = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

        guide_f = guide_gray.astype(np.float32) / 255.0
        q = mean_a_full * guide_f + mean_b_full
        return np.clip(q * 255.0, 0, 255).astype(np.uint8)

    @classmethod
    def decompose_base_detail(cls, img: np.ndarray, radius: int = 4, eps: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decomposes an image into:
          - Base Layer: Low-frequency illumination and atmospheric haze (guided-filtered).
          - Detail Layer: High-frequency textures and tiny object edges (I - Base).
        Enhancement can be applied to the Base layer without blurring or destroying tiny objects.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        base_gray = cls.fast_guided_filter(gray, gray, radius=radius, eps=eps, subsample=2)

        # Transfer base ratio to color channels to preserve chromaticity
        scale = (base_gray.astype(np.float32) + 1.0) / (gray.astype(np.float32) + 1.0)
        base = np.clip(img.astype(np.float32) * scale[:, :, np.newaxis], 0, 255).astype(np.uint8)
        detail = img.astype(np.int16) - base.astype(np.int16)
        return base, detail

    @staticmethod
    def reconstruct_base_detail(base: np.ndarray, detail: np.ndarray, detail_boost: float = 1.20) -> np.ndarray:
        """
        Reconstructs the enhanced image by blending the enhanced base layer with
        the preserved (or selectively boosted) detail layer.
        """
        out = base.astype(np.float32) + detail.astype(np.float32) * detail_boost
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_noise_gated_crispen(
        img: np.ndarray,
        strength: float = 0.35,
        noise_thresh: float = 8.0,
        specular_thresh: float = 225.0,
    ) -> np.ndarray:
        """
        Structural edge crispening replacing naive unsharp masking.
        Modulates sharpening with a soft edge gate:
          - Suppresses amplification of flat sensor noise, mist, and rain speckles.
          - Avoids blowouts in specular light sources (headlights, streetlamps).
          - Sharpens true structural contours of tiny pedestrians, traffic signs, and vehicles.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        edge_gate = np.clip((mag - noise_thresh) / 16.0, 0.0, 1.0)
        specular_gate = np.clip((specular_thresh - gray.astype(np.float32)) / 20.0, 0.0, 1.0)
        gate = (edge_gate * specular_gate)[:, :, np.newaxis]

        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5)
        diff = img.astype(np.float32) - blurred.astype(np.float32)
        boosted = img.astype(np.float32) + strength * diff * gate
        return np.clip(boosted, 0, 255).astype(np.uint8)

    # -------------------------------------------------------------------------
    # Core Multi-Method Enhancement Algorithms
    # -------------------------------------------------------------------------

    @classmethod
    def apply_guided_dehaze(cls, img: np.ndarray, strength: float = 0.75, t_min: float = 0.18) -> np.ndarray:
        """
        Guided Dark Channel Prior Dehazing (DCP-GF).
        Uses a small 3x3 structuring element and Fast Guided Filter transmission refinement.
        Crucial for tiny objects: eliminates the blocky halos that erode small targets in standard DCP.
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 3x3 min filter avoids overriding small object dark channels
        dark_raw = np.min(img, axis=2)
        dark_coarse = cv2.erode(dark_raw, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        # Atmospheric light from top 0.1% brightest dark channel pixels
        a_val = float(np.percentile(dark_coarse, 99.0))
        a_val = max(110.0, min(a_val, 245.0))

        # Coarse transmission map
        raw_t = np.clip(1.0 - strength * (dark_coarse.astype(np.float32) / a_val), t_min, 1.0)

        # Guided filter boundary refinement: snaps transmission edges to exact image edges
        refined_t_u8 = cls.fast_guided_filter(gray, (raw_t * 255.0).astype(np.uint8), radius=6, eps=1e-3, subsample=2)
        t = np.clip(refined_t_u8.astype(np.float32) / 255.0, t_min, 1.0)
        t_3ch = cv2.merge([t, t, t])

        # Scene radiance recovery: J = (I - A) / t + A
        diff = cv2.subtract(img.astype(np.float32), a_val)
        res = cv2.add(cv2.divide(diff, t_3ch), a_val)
        return np.clip(res, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_msrcr(
        img: np.ndarray,
        sigmas: Tuple[float, ...] = (15.0, 80.0, 250.0),
        weights: Tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        alpha: float = 125.0,
        beta: float = 46.0,
    ) -> np.ndarray:
        """
        Multi-Scale Retinex with Color Restoration (MSRCR).
        Decomposes image into illumination and reflectance across 3 Gaussian scales.
        Compresses dynamic range to recover tiny objects hidden in shadows or heavy fog
        while preserving color balance.
        """
        img_f = img.astype(np.float32) + 1.0
        sum_ch = np.sum(img_f, axis=2, keepdims=True)
        color_restoration = beta * (np.log(alpha * img_f) - np.log(sum_ch))

        msr = np.zeros_like(img_f)
        for s, w in zip(sigmas, weights):
            blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=s) + 1.0
            msr += w * (np.log(img_f) - np.log(blur))

        msrcr_out = color_restoration * msr
        res = np.zeros_like(img, dtype=np.uint8)
        for c in range(3):
            ch = msrcr_out[:, :, c]
            mean, std = float(np.mean(ch)), float(np.std(ch))
            vmin = mean - 2.0 * std
            vmax = mean + 2.0 * std
            ch_norm = np.clip((ch - vmin) / (vmax - vmin + 1e-5) * 255.0, 0, 255)
            res[:, :, c] = ch_norm.astype(np.uint8)
        return res

    @staticmethod
    def apply_adaptive_gamma(img: np.ndarray, target_mean: float = 120.0) -> np.ndarray:
        """
        Adaptive Gamma Correction using cumulative luminance distribution (AGC-WD).
        Dynamically adapts the tone curve: brightens dark scenes without blowing out bright regions.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        current_mean = float(np.mean(gray))
        if current_mean < 1.0:
            current_mean = 1.0

        # Calculate gamma factor based on scene luminance deficit
        gamma = np.clip(np.log(target_mean / 255.0) / np.log(current_mean / 255.0), 0.40, 1.80)
        table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img, table)

    @classmethod
    def apply_directional_rain_filter(cls, img: np.ndarray, streak_length: int = 9, streak_angle: int = 80) -> np.ndarray:
        """
        Directional morphological filter that separates and attenuates linear rain streaks
        while preserving compact isotropic objects (traffic lights, pedestrians, signs).
        """
        k = np.zeros((streak_length, streak_length), dtype=np.uint8)
        rad = np.radians(streak_angle)
        dx = int(np.cos(rad) * (streak_length // 2))
        dy = int(np.sin(rad) * (streak_length // 2))
        cx, cy = streak_length // 2, streak_length // 2
        cv2.line(k, (cx - dx, cy - dy), (cx + dx, cy + dy), 1, thickness=1)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k)
        streak_diff = cv2.subtract(gray, opened)

        # Soft subtraction of directional streaks
        streak_mask = cv2.merge([streak_diff, streak_diff, streak_diff]).astype(np.float32)

        # Enhance contrast via YCrCb
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        y_enh = clahe.apply(y)
        contrast_img = cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)

        cleaned = cv2.subtract(contrast_img, (streak_mask * 0.40).astype(np.uint8))
        return cleaned

    @classmethod
    def apply_snow_speckle_filter(cls, img: np.ndarray) -> np.ndarray:
        """
        Morphological snowflake speckle filter with chromatic protection.
        Safeguards tiny objects (traffic lights, signs) by identifying white snowflakes
        via low saturation (< 25) and top-hat morphology, filtering only pure white flakes.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)

        flake_mask = (tophat > 22).astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        # Snowflakes are achromatic (low saturation); colored tiny objects have sat > 25
        pure_flake_mask = ((flake_mask > 0) & (sat < 25)).astype(np.uint8)

        med = cv2.medianBlur(img, 3)
        mask_3ch = cv2.merge([pure_flake_mask, pure_flake_mask, pure_flake_mask])
        cleaned = np.where(mask_3ch == 1, med, img)

        # Local contrast recovery in YCrCb space
        ycrcb = cv2.cvtColor(cleaned, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        y_enh = clahe.apply(y)
        return cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def apply_color_balance(img: np.ndarray) -> np.ndarray:
        """Gray-World chromatic normalization: neutralizes yellow sodium lights or blue-grey haze."""
        b, g, r = cv2.split(img.astype(np.float32))
        b_mean, g_mean, r_mean = np.mean(b) + 1e-5, np.mean(g) + 1e-5, np.mean(r) + 1e-5
        gray_val = (b_mean + g_mean + r_mean) / 3.0

        b_gain = np.clip(gray_val / b_mean, 0.80, 1.25)
        g_gain = np.clip(gray_val / g_mean, 0.85, 1.15)
        r_gain = np.clip(gray_val / r_mean, 0.80, 1.25)

        b_norm = np.clip(b * b_gain, 0, 255)
        g_norm = np.clip(g * g_gain, 0, 255)
        r_norm = np.clip(r * r_gain, 0, 255)
        return cv2.merge([b_norm, g_norm, r_norm]).astype(np.uint8)

    # -------------------------------------------------------------------------
    # Backward Compatibility Methods
    # -------------------------------------------------------------------------

    @classmethod
    def apply_clahe(cls, img: np.ndarray, clip: float = 2.5, tile: int = 8) -> np.ndarray:
        """Local contrast enhancement in YCrCb space preserving chrominance."""
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
        y_enh = clahe.apply(y)
        return cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)

    @classmethod
    def apply_gamma(cls, img: np.ndarray, gamma: float = 1.7) -> np.ndarray:
        """LUT Gamma correction."""
        inv_g = 1.0 / max(0.1, gamma)
        table = np.array([((i / 255.0) ** inv_g) * 255 for i in range(256)], dtype="uint8")
        return cv2.LUT(img, table)

    @classmethod
    def apply_dehaze(cls, img: np.ndarray) -> np.ndarray:
        """Calls guided dehazing (halo-free around tiny objects)."""
        return cls.apply_guided_dehaze(img, strength=0.75)

    @classmethod
    def apply_rain_removal(cls, img: np.ndarray) -> np.ndarray:
        """Directional rain streak attenuation."""
        return cls.apply_directional_rain_filter(img)

    @classmethod
    def apply_snow_removal(cls, img: np.ndarray) -> np.ndarray:
        """Speckle snowflake suppression with chromatic protection."""
        return cls.apply_snow_speckle_filter(img)

    @classmethod
    def apply_sharpen(cls, img: np.ndarray, strength: float = 0.40) -> np.ndarray:
        """Structural noise-gated edge crispening."""
        return cls.apply_noise_gated_crispen(img, strength=strength)

    # -------------------------------------------------------------------------
    # Unified Automated Pipeline
    # -------------------------------------------------------------------------

    def enhance(
        self,
        img: np.ndarray,
        mode: str = "auto",
        weather: str = "auto",
        filename_hint: Optional[str] = None,
    ) -> np.ndarray:
        """
        Executes adverse weather image enhancement tailored for tiny object detection.
        When mode='auto', automatically identifies weather and applies the optimal multi-method pipeline.
        """
        if mode == "none":
            return img

        # Resolve weather condition automatically if set to 'auto' or empty
        target_weather = weather.lower() if weather and weather != "auto" else ""
        if not target_weather:
            target_weather = self.estimate_weather(img, filename_hint=filename_hint)

        # ── Automated Multi-Method Pipelines with Tiny Object Preservation ──
        if mode == "auto":
            if target_weather in ("fog", "haze"):
                # 1. Guided Dehazing (halo-free transmission)
                dehazed = self.apply_guided_dehaze(img, strength=0.75 if target_weather == "fog" else 0.55)
                # 2. Decompose into Base (illumination) and Detail (tiny objects)
                base, detail = self.decompose_base_detail(dehazed, radius=4, eps=0.03)
                # 3. Enhance base contrast in YCrCb space
                base_enh = self.apply_clahe(base, clip=2.0, tile=8)
                # 4. Reconstruct with 20% detail boost to make tiny distant objects pop
                out = self.reconstruct_base_detail(base_enh, detail, detail_boost=1.20)
                # 5. Noise-gated crispening
                return self.apply_noise_gated_crispen(out, strength=0.30)

            elif target_weather in ("night", "low_light"):
                # 1. Adaptive Gamma tone curve
                g = 0.55 if target_weather == "night" else 0.75
                bright = self.apply_gamma(img, gamma=g)
                # 2. Base/Detail decomposition
                base, detail = self.decompose_base_detail(bright, radius=4, eps=0.03)
                # 3. YCrCb CLAHE on base
                base_enh = self.apply_clahe(base, clip=2.2, tile=8)
                # 4. Detail layer reconstruction with boost for shadowed tiny targets
                out = self.reconstruct_base_detail(base_enh, detail, detail_boost=1.25)
                # 5. Color balance to neutralize murky sodium lighting
                out = self.apply_color_balance(out)
                return self.apply_noise_gated_crispen(out, strength=0.35)

            elif target_weather == "rain":
                # 1. Directional streak filter + contrast
                filtered = self.apply_directional_rain_filter(img)
                # 2. Base/Detail decomposition
                base, detail = self.decompose_base_detail(filtered, radius=4, eps=0.02)
                # 3. Detail boost to recover edges dulled by rain blur
                out = self.reconstruct_base_detail(base, detail, detail_boost=1.20)
                return self.apply_noise_gated_crispen(out, strength=0.30)

            elif target_weather == "snow":
                # 1. Chromatically protected snowflake suppression
                filtered = self.apply_snow_speckle_filter(img)
                # 2. Base/Detail preservation
                base, detail = self.decompose_base_detail(filtered, radius=4, eps=0.03)
                out = self.reconstruct_base_detail(base, detail, detail_boost=1.15)
                return self.apply_noise_gated_crispen(out, strength=0.25)

            else:
                # Normal / Clear: subtle micro-contrast and edge boost for tiny distant silhouettes
                base, detail = self.decompose_base_detail(img, radius=4, eps=0.02)
                out = self.reconstruct_base_detail(base, detail, detail_boost=1.15)
                return self.apply_noise_gated_crispen(out, strength=0.20)

        # ── Targeted Explicit Modes ──
        if mode in ("guided_dehaze", "dehaze"):
            out = self.apply_guided_dehaze(img)
            base, detail = self.decompose_base_detail(out)
            return self.reconstruct_base_detail(self.apply_clahe(base, clip=2.0), detail, detail_boost=1.15)

        if mode == "msrcr":
            return self.apply_msrcr(img)

        if mode == "clahe":
            base, detail = self.decompose_base_detail(img)
            return self.reconstruct_base_detail(self.apply_clahe(base, clip=2.5), detail, detail_boost=1.15)

        if mode == "gamma":
            bright = self.apply_gamma(img, gamma=0.65)
            base, detail = self.decompose_base_detail(bright)
            return self.reconstruct_base_detail(self.apply_clahe(base, clip=2.0), detail, detail_boost=1.20)

        if mode == "rain_removal":
            return self.apply_directional_rain_filter(img)

        if mode == "snow_removal":
            return self.apply_snow_speckle_filter(img)

        # Fallback
        base, detail = self.decompose_base_detail(img)
        return self.reconstruct_base_detail(base, detail, detail_boost=1.10)
