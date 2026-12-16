"""
ml/enhancement/efficient_enhancer.py — Highly Efficient Image Enhancer for Adverse Weather & Tiny Object Detection.

Performance-Optimized Real-Time Computer Vision Pipeline (< 35ms total latency):
1. Automated Vision-Based Weather Classifier:
   - Detects fog, rain, snow, night, low-light, haze, or normal in < 3ms using physical descriptors.
2. Tiny Object Preservation:
   - Fast Guided Filter transmission map refinement: eliminates Dark Channel halos around small objects.
   - Fast YCrCb Base/Detail layer decomposition: safeguards high-frequency tiny object silhouettes.
   - Chromatic gating for snow: protects saturated traffic lights and traffic signs from snowflake smoothing.
   - Directional rain streak separation: preserves isotropic pedestrian/sign shapes.
   - Noise-gated structural edge crispening: sharpens true small object borders without noise blow-up.
3. Multi-Method Image Enhancement (Beyond Sharpening):
   - Fast Guided Atmospheric Dehazing (DCP-GF)
   - Fast Multi-Scale Retinex (MSR) with dynamic range compression
   - Pre-computed 256-byte O(1) vectorized LUT Gamma
   - Fast Local Luminance CLAHE in YCrCb color space
   - Gray-World Chromatic Cast Normalization
"""

from typing import Dict, Any, Optional, Tuple
import cv2
import numpy as np

from .weather_classifier import WeatherClassifier


class HighlyEfficientImageEnhancer:
    """
    Highly efficient image preprocessor optimized for real-time tiny object detection
    under adverse weather and low-visibility conditions (< 35ms total latency).
    """

    def __init__(self):
        # Pre-compute gamma lookup tables for common gamma factors (O(1) runtime)
        self._gamma_luts: Dict[float, np.ndarray] = {}
        for g in [0.4, 0.5, 0.55, 0.6, 0.7, 0.75, 0.8, 1.2, 1.4, 1.6, 1.8, 2.0]:
            inv_g = 1.0 / g
            self._gamma_luts[g] = np.array([
                ((i / 255.0) ** inv_g) * 255 for i in range(256)
            ], dtype=np.uint8)

        # Pre-instantiate fast CLAHE operators
        self._clahe_subtle = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
        self._clahe_fast   = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
        self._clahe_boost  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))

    # -------------------------------------------------------------------------
    # Scene Analyzer (Vision-Based Weather Classifier)
    # -------------------------------------------------------------------------

    @staticmethod
    def analyze_scene(img: np.ndarray, filename_hint: Optional[str] = None) -> Dict[str, Any]:
        """
        Ultra-fast vision-based statistical analysis of image weather and illumination conditions.
        Returns condition, confidence, scores, and physical metrics.
        """
        return WeatherClassifier.analyze(img, filename_hint=filename_hint)

    # -------------------------------------------------------------------------
    # Fast Tiny Object Preservation Primitives
    # -------------------------------------------------------------------------

    @staticmethod
    def fast_guided_filter(
        guide_gray: np.ndarray,
        src_gray: np.ndarray,
        radius: int = 3,
        eps: float = 1e-3,
        subsample: int = 4,
    ) -> np.ndarray:
        """
        Ultra-Fast Subsampled Guided Filter (< 15ms on 1080p, < 3ms on 640p).
        Uses 4x downscaling to compute boundary transfer coefficients without haloing.
        """
        h, w = guide_gray.shape[:2]
        gh, gw = max(16, h // subsample), max(16, w // subsample)

        small_g = cv2.resize(guide_gray, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        small_p = cv2.resize(src_gray, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)

        ksize = (radius * 2 + 1, radius * 2 + 1)
        mean_g = cv2.boxFilter(small_g, -1, ksize)
        mean_p = cv2.boxFilter(small_p, -1, ksize)
        corr_gp = cv2.boxFilter(small_g * small_p, -1, ksize)
        corr_gg = cv2.boxFilter(small_g * small_g, -1, ksize)

        var_g = corr_gg - mean_g * mean_g
        cov_gp = corr_gp - mean_g * mean_p

        a = cov_gp / (var_g + eps)
        b = mean_p - a * mean_g

        mean_a = cv2.boxFilter(a, -1, ksize)
        mean_b = cv2.boxFilter(b, -1, ksize)

        mean_a_full = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b_full = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

        guide_f = guide_gray.astype(np.float32) * (1.0 / 255.0)
        q = mean_a_full * guide_f + mean_b_full
        return np.clip(q * 255.0, 0, 255).astype(np.uint8)

    @classmethod
    def fast_base_detail(cls, img: np.ndarray, radius: int = 3, eps: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decomposes image into Base (illumination/haze) and Detail (tiny objects/edges)
        using ultra-fast guided filtering in YCrCb space (< 15ms).
        """
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_base = cls.fast_guided_filter(y, y, radius=radius, eps=eps, subsample=4)
        y_detail = y.astype(np.int16) - y_base.astype(np.int16)
        base = cv2.cvtColor(cv2.merge([y_base, cr, cb]), cv2.COLOR_YCrCb2BGR)
        return base, y_detail

    @staticmethod
    def fast_reconstruct_detail(base: np.ndarray, y_detail: np.ndarray, boost: float = 1.20) -> np.ndarray:
        """Reconstructs YCrCb image with boosted luminance detail layer (< 4ms)."""
        ycrcb = cv2.cvtColor(base, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_boosted = np.clip(y.astype(np.float32) + y_detail.astype(np.float32) * boost, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge([y_boosted, cr, cb]), cv2.COLOR_YCrCb2BGR)

    @staticmethod
    def fast_noise_gated_crispen(
        img: np.ndarray,
        strength: float = 0.35,
        noise_thresh: float = 8.0,
    ) -> np.ndarray:
        """
        Noise-gated structural edge crispening (< 8ms on 1080p).
        Replaces naive unsharp masking: only sharpens true edges while blocking noise in flat areas.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        gate = np.clip((mag - noise_thresh) / 14.0, 0.0, 1.0)[:, :, np.newaxis]
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.5)
        diff = img.astype(np.float32) - blurred.astype(np.float32)
        boosted = img.astype(np.float32) + strength * diff * gate
        return np.clip(boosted, 0, 255).astype(np.uint8)

    # -------------------------------------------------------------------------
    # Fast Core Operations
    # -------------------------------------------------------------------------

    def fast_gamma(self, img: np.ndarray, gamma: float = 1.6) -> np.ndarray:
        """Vectorized LUT gamma correction (< 2ms)."""
        key = round(gamma, 2)
        if key not in self._gamma_luts:
            inv_g = 1.0 / max(0.1, gamma)
            self._gamma_luts[key] = np.array([
                ((i / 255.0) ** inv_g) * 255 for i in range(256)
            ], dtype=np.uint8)
        return cv2.LUT(img, self._gamma_luts[key])

    def fast_contrast(self, img: np.ndarray, boost: bool = False) -> np.ndarray:
        """
        Fast local contrast enhancement via YCrCb color space (< 10ms).
        Avoids slow CIE-Lab cube root transforms while preserving chrominance.
        """
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        clahe_op = self._clahe_boost if boost else self._clahe_fast
        y_enh = clahe_op.apply(y)
        return cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)

    def fast_dehaze(self, img: np.ndarray, strength: float = 0.75, preserve_tiny: bool = True) -> np.ndarray:
        """
        Fast Guided Dark Channel Dehazing (< 25ms on 1080p).
        Downsamples dark channel and transmission estimation adaptively (2x on <=640p, 4x on HD+),
        preserving <16px tiny targets without haloing.
        """
        h, w = img.shape[:2]
        sub = 2 if min(h, w) <= 640 else 4
        sh, sw = max(32, h // sub), max(32, w // sub)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        dark_small = cv2.erode(np.min(small, axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        # He et al. (2009) airlight: brightest luminance among top-1% dark-channel veil pixels
        thresh_dc = float(np.percentile(dark_small, 99.0))
        top_veil = gray_small[dark_small >= thresh_dc]
        a_val = float(np.max(top_veil)) if top_veil.size > 0 else thresh_dc
        a_val = max(110.0, min(a_val, 248.0))
        raw_t_small = np.clip(1.0 - strength * (dark_small.astype(np.float32) / a_val), 0.18, 1.0)

        if preserve_tiny:
            refined_t_small = self.fast_guided_filter(gray_small, (raw_t_small * 255.0).astype(np.uint8), radius=3, eps=1e-3, subsample=1)
            t = cv2.resize(refined_t_small.astype(np.float32) * (1.0 / 255.0), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            t = cv2.resize(raw_t_small, (w, h), interpolation=cv2.INTER_LINEAR)

        t_3ch = cv2.merge([t, t, t])
        diff = cv2.subtract(img.astype(np.float32), a_val)
        res = cv2.add(cv2.divide(diff, t_3ch), a_val)
        return np.clip(res, 0, 255).astype(np.uint8)

    _clahe_rain = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))

    @classmethod
    def fast_rain_filter(cls, img: np.ndarray) -> np.ndarray:
        """
        Directional rain streak suppression + isotropic small object protection (< 12ms).
        Extracts directional streaks along rain trajectory without eroding compact objects.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k = np.zeros((9, 9), dtype=np.uint8)
        cv2.line(k, (2, 8), (6, 0), 1, thickness=1)  # ~75 degree rain streak kernel
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k)
        streak_diff = cv2.subtract(gray, opened)
        streak_mask = cv2.merge([streak_diff, streak_diff, streak_diff]).astype(np.float32)

        # Local contrast on Y channel
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_enh = cls._clahe_rain.apply(y)
        contrast = cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)

        return cv2.subtract(contrast, (streak_mask * 0.40).astype(np.uint8))

    def fast_snow_filter(self, img: np.ndarray) -> np.ndarray:
        """
        Fast snowflake speckle reduction with chromatic protection (< 15ms).
        Safeguards tiny colored objects (traffic lights, traffic signs) from smoothing.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)

        flake_mask = (tophat > 22).astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        # Snowflakes are white/grey (sat < 25); colored small objects have sat > 25
        pure_flakes = ((flake_mask > 0) & (sat < 25)).astype(np.uint8)

        med = cv2.medianBlur(img, 3)
        mask_3ch = cv2.merge([pure_flakes, pure_flakes, pure_flakes])
        cleaned = np.where(mask_3ch == 1, med, img)
        return self.fast_contrast(cleaned, boost=False)

    @staticmethod
    def fast_msr(img: np.ndarray, sigmas: Tuple[float, ...] = (15.0, 80.0)) -> np.ndarray:
        """
        Fast 2-scale Retinex for dynamic range compression and shadow recovery (< 15ms).
        Reveals tiny objects in deep shadows or heavy atmospheric veil.
        """
        img_f = img.astype(np.float32) + 1.0
        msr = np.zeros_like(img_f)
        w = 1.0 / len(sigmas)
        for s in sigmas:
            blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=s) + 1.0
            msr += w * (np.log(img_f) - np.log(blur))

        res = np.zeros_like(img, dtype=np.uint8)
        for c in range(3):
            ch = msr[:, :, c]
            vmin = float(np.percentile(ch, 1.0))
            vmax = float(np.percentile(ch, 99.0))
            res[:, :, c] = np.clip((ch - vmin) / (vmax - vmin + 1e-5) * 255.0, 0, 255).astype(np.uint8)
        return res

    @staticmethod
    def fast_sharpen(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
        """Calls noise-gated structural edge crispening."""
        return HighlyEfficientImageEnhancer.fast_noise_gated_crispen(img, strength=strength)

    # -------------------------------------------------------------------------
    # Unified Automated Enhance Interface
    # -------------------------------------------------------------------------

    def enhance_adaptive(self, img: np.ndarray, analysis: Dict[str, Any]) -> np.ndarray:
        """
        Composable multi-factor physical restoration for mixed/compound and unseen
        weather degradations, driven continuously by `analysis["degradation_vector"]`.
        Safeguards scenes that already have full dynamic contrast from over-darkening or cloud halos.
        """
        deg = analysis.get("degradation_vector") or {}
        if not deg:
            base, detail = self.fast_base_detail(img, radius=4, eps=0.025)
            return self.fast_noise_gated_crispen(
                self.fast_reconstruct_detail(base, detail, boost=1.18), strength=0.25
            )

        out = img
        veil = float(deg.get("veil", 0.0))
        darkness = float(deg.get("darkness", 0.0))
        rain_streak = float(deg.get("rain_streak", 0.0))
        snow_speckle = float(deg.get("snow_speckle", 0.0))
        color_cast = float(deg.get("color_cast", 0.0))
        blur_softness = float(deg.get("blur_softness", 0.0))

        gray_in = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_lum = float(np.mean(gray_in))
        std_lum = float(np.std(gray_in))
        bright_ratio = float(std_lum > 75.0)
        already_contrasted = False

        # 1. Underexposure / Low-light illumination recovery
        if darkness >= 0.25 and not (darkness < 0.45 and bright_ratio > 0.5):
            gamma = float(np.clip(0.88 - darkness * 0.30, 0.56, 0.90))
            out = self.fast_gamma(out, gamma=gamma)

        # 2. Damped Gray-World color-cast neutralization (safe for sand/dust/amber/tinted casts)
        if color_cast >= 0.30 and (std_lum < 48.0 or analysis.get("condition") == "sand"):
            f = out.astype(np.float32)
            ch_means = [max(float(f[:, :, i].mean()), 1.0) for i in range(3)]
            mean_gray = sum(ch_means) / 3.0
            blend = float(np.clip(color_cast * 0.55, 0.15, 0.60))
            for i in range(3):
                gain = float(np.clip(mean_gray / ch_means[i], 0.82, 1.24))
                f[:, :, i] = np.clip(f[:, :, i] * (1.0 - blend + blend * gain), 0.0, 255.0)
            out = f.astype(np.uint8)

        # 3. Speckle / Streak attenuation while preserving tiny <16px objects (avoid stacking multiple CLAHEs)
        if snow_speckle >= 0.38:
            out = self.fast_snow_filter(out)
            already_contrasted = True
        if rain_streak >= 0.38:
            out = self.fast_rain_filter(out)
            already_contrasted = True

        # 4. Guided atmospheric dehazing proportional to genuine veil density (damped on high-contrast scenes)
        if veil >= 0.30:
            max_str = 0.35 if std_lum >= 48.0 else 0.72
            strength = float(np.clip(0.24 + veil * 0.45, 0.22, max_str))
            out = self.fast_dehaze(out, strength=strength, preserve_tiny=True)

        # 5. Edge-preserving micro-contrast + blur recovery
        base, detail = self.fast_base_detail(out, radius=4, eps=0.025)
        boost_contrast = (not already_contrasted) and (darkness >= 0.32 or (veil >= 0.32 and std_lum < 46.0))
        base_enh = self.fast_contrast(base, boost=(darkness >= 0.40 or std_lum < 34.0)) if boost_contrast else base
        detail_gain = float(np.clip(1.12 + 0.14 * max(blur_softness, veil), 1.12, 1.25))
        reconstructed = self.fast_reconstruct_detail(base_enh, detail, boost=detail_gain)
        crispen_str = float(np.clip(0.20 + 0.12 * blur_softness, 0.20, 0.32))
        restored = self.fast_noise_gated_crispen(reconstructed, strength=crispen_str)

        # Blend conservatively when input already exhibits full daylight/highway contrast
        if 85.0 <= mean_lum <= 190.0 and std_lum >= 45.0 and darkness < 0.25:
            restored = cv2.addWeighted(restored, 0.42, img, 0.58, 0.0)
        return restored

    def enhance(
        self,
        img: np.ndarray,
        mode: str = "auto",
        weather: str = "auto",
        filename_hint: Optional[str] = None,
    ) -> np.ndarray:
        """
        Executes adverse weather image enhancement tailored for tiny object detection.
        Routes mixed/compound and unseen degradations through composable adaptive restoration.
        Runtime: typically 12ms - 32ms on standard 720p/1080p images.
        """
        if img is None or img.size == 0:
            return img
        if mode == "none":
            return img

        analysis = self.analyze_scene(img, filename_hint=filename_hint)
        # Auto-detect weather condition if not provided
        if weather == "auto" or not weather:
            target_weather = analysis["condition"]
        else:
            target_weather = weather.lower()

        if (
            target_weather == "mixed"
            or "+" in target_weather
            or target_weather.startswith("mixed_")
            or (
                (weather == "auto" or not weather)
                and (analysis.get("is_mixed") or analysis.get("is_unseen"))
                and mode in ("auto", "micro_preserve", "micro", "adaptive")
            )
        ):
            return self.enhance_adaptive(img, analysis)

        # ── Targeted Multi-Method Pipelines with Tiny Object Preservation ──
        if mode in ("micro_preserve", "micro"):
            # Dedicated Micro-Object Detail Preserving Pipeline (< 16x16 px)
            # 1. Weather-conditioned restoration to clear atmospheric veil
            if target_weather in ("fog", "haze", "sand"):
                cleaned = self.fast_dehaze(img, strength=0.65, preserve_tiny=True)
            elif target_weather in ("night", "low_light"):
                cleaned = self.fast_gamma(img, gamma=0.65)
            elif target_weather == "rain":
                cleaned = self.fast_rain_filter(img)
            elif target_weather == "snow":
                cleaned = self.fast_snow_filter(img)
            else:
                cleaned = img
            # 2. Fine-grained base/detail decomposition isolating 4-16px micro structures
            base, detail = self.fast_base_detail(cleaned, radius=2, eps=0.01)
            # 3. Local micro-contrast only when scene isn't already a near-uniform flat veil
            base_enh = self.fast_contrast(base, boost=True) if float(np.std(base)) > 16.0 else base
            # 4. Detail layer boost (1.35x) to strongly emphasize micro target boundaries
            reconstructed = self.fast_reconstruct_detail(base_enh, detail, boost=1.35)
            # 5. Fine edge crispening without amplifying noise
            return self.fast_noise_gated_crispen(reconstructed, strength=0.35)

        elif mode in ("guided_dehaze", "dehaze"):
            dehazed = self.fast_dehaze(img, strength=0.75 if target_weather in ("fog", "sand") else 0.55, preserve_tiny=True)
            base, detail = self.fast_base_detail(dehazed, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=False)
            out = self.fast_reconstruct_detail(base_enh, detail, boost=1.20)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif mode == "msrcr":
            out = self.fast_msr(img)
            base, detail = self.fast_base_detail(out, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=True)
            reconstructed = self.fast_reconstruct_detail(base_enh, detail, boost=1.20)
            return self.fast_noise_gated_crispen(reconstructed, strength=0.30)

        elif mode == "clahe":
            contrast = self.fast_contrast(img, boost=True)
            base, detail = self.fast_base_detail(contrast, radius=3, eps=0.02)
            reconstructed = self.fast_reconstruct_detail(base, detail, boost=1.18)
            return self.fast_noise_gated_crispen(reconstructed, strength=0.25)

        elif mode == "gamma":
            bright = self.fast_gamma(img, gamma=0.58 if target_weather == "night" else 0.72)
            base, detail = self.fast_base_detail(bright, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=True)
            out = self.fast_reconstruct_detail(base_enh, detail, boost=1.22)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif mode == "rain_removal":
            filtered = self.fast_rain_filter(img)
            base, detail = self.fast_base_detail(filtered, radius=4, eps=0.02)
            out = self.fast_reconstruct_detail(base, detail, boost=1.20)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif mode == "snow_removal":
            filtered = self.fast_snow_filter(img)
            base, detail = self.fast_base_detail(filtered, radius=4, eps=0.03)
            out = self.fast_reconstruct_detail(base, detail, boost=1.15)
            return self.fast_noise_gated_crispen(out, strength=0.25)

        elif target_weather in ("fog", "haze"):
            dehazed = self.fast_dehaze(img, strength=0.75 if target_weather == "fog" else 0.55, preserve_tiny=True)
            base, detail = self.fast_base_detail(dehazed, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=False)
            out = self.fast_reconstruct_detail(base_enh, detail, boost=1.20)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif target_weather == "sand":
            # Sandstorm / dust: guided dehaze + gray-world channel balancing + detail boost
            dehazed = self.fast_dehaze(img, strength=0.70, preserve_tiny=True)
            b_ch, g_ch, r_ch = cv2.split(dehazed.astype(np.float32))
            mean_gray = (b_ch.mean() + g_ch.mean() + r_ch.mean()) / 3.0
            balanced = cv2.merge([
                np.clip(b_ch * (mean_gray / max(b_ch.mean(), 1.0)), 0, 255),
                np.clip(g_ch * (mean_gray / max(g_ch.mean(), 1.0)), 0, 255),
                np.clip(r_ch * (mean_gray / max(r_ch.mean(), 1.0)), 0, 255),
            ]).astype(np.uint8)
            base, detail = self.fast_base_detail(balanced, radius=3, eps=0.025)
            base_enh = self.fast_contrast(base, boost=True)
            out = self.fast_reconstruct_detail(base_enh, detail, boost=1.25)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif target_weather in ("night", "low_light"):
            g = 0.55 if target_weather == "night" else 0.75
            bright = self.fast_gamma(img, gamma=g)
            base, detail = self.fast_base_detail(bright, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=True)
            out = self.fast_reconstruct_detail(base_enh, detail, boost=1.25)
            return self.fast_noise_gated_crispen(out, strength=0.35)

        elif target_weather == "rain":
            filtered = self.fast_rain_filter(img)
            base, detail = self.fast_base_detail(filtered, radius=4, eps=0.02)
            out = self.fast_reconstruct_detail(base, detail, boost=1.20)
            return self.fast_noise_gated_crispen(out, strength=0.30)

        elif target_weather == "snow":
            filtered = self.fast_snow_filter(img)
            base, detail = self.fast_base_detail(filtered, radius=4, eps=0.03)
            out = self.fast_reconstruct_detail(base, detail, boost=1.15)
            return self.fast_noise_gated_crispen(out, strength=0.25)

        elif mode == "efficient":
            out = self.fast_msr(img)
            base, detail = self.fast_base_detail(out, radius=4, eps=0.03)
            base_enh = self.fast_contrast(base, boost=True)
            reconstructed = self.fast_reconstruct_detail(base_enh, detail, boost=1.20)
            return self.fast_noise_gated_crispen(reconstructed, strength=0.30)

        else:
            # Normal / Clear condition: micro-contrast and edge boost for tiny targets
            base, detail = self.fast_base_detail(img, radius=4, eps=0.02)
            out = self.fast_reconstruct_detail(base, detail, boost=1.15)
            return self.fast_noise_gated_crispen(out, strength=0.20)
