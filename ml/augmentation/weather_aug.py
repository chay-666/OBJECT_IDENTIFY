"""
Reproducible weather augmentation for training images.

Implements the following augmentations (configurable severity + seed):
  - fog           : overlays white haze layer
  - rain          : adds rain streak lines
  - haze          : global atmosphere scattering (dark + whitish)
  - snow          : adds snow flake overlay
  - motion_blur   : directional linear blur
  - defocus_blur  : disk-kernel blur
  - low_light     : gamma reduction + noise
  - contrast_degrade : reduced contrast

Design rules:
  - Annotations (YOLO bboxes) are PRESERVED unchanged for all augmentations
  - Augmentations are DETERMINISTIC given (seed, severity)
  - Training-only by default; never applied to val/test unless explicitly requested
  - Compound = apply two augmentations sequentially (order matters)
  - All functions take and return BGR uint8 numpy arrays (OpenCV convention)
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Individual augmentations
# ─────────────────────────────────────────────────────────────────────────────

def add_fog(img: np.ndarray, severity: float = 0.5, rng: np.random.Generator = None) -> np.ndarray:
    """
    Add fog by blending a white layer with the image.

    severity: 0..1 (0 = no fog, 1 = very dense fog)
    """
    if rng is None:
        rng = np.random.default_rng()
    s      = float(np.clip(severity, 0.0, 1.0))
    alpha  = s * 0.8          # max 80% opacity
    fog    = np.ones_like(img, dtype=np.float32) * 230.0   # off-white fog
    result = img.astype(np.float32) * (1 - alpha) + fog * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def add_rain(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Add rain streaks by drawing semi-transparent white diagonal lines.

    severity: 0..1
    """
    if rng is None:
        rng = np.random.default_rng()
    h, w    = img.shape[:2]
    s       = float(np.clip(severity, 0.0, 1.0))
    n_drops = int(s * 800) + 50

    overlay = img.copy().astype(np.float32)
    angle   = rng.uniform(70, 110)   # near-vertical
    rad     = math.radians(angle)
    dx      = int(20 * math.cos(rad))
    dy      = int(20 * math.sin(rad))

    for _ in range(n_drops):
        x1 = int(rng.integers(0, w))
        y1 = int(rng.integers(0, h))
        x2 = int(np.clip(x1 + dx, 0, w - 1))
        y2 = int(np.clip(y1 + dy, 0, h - 1))
        alpha = float(rng.uniform(0.3, 0.8))
        cv2.line(overlay, (x1, y1), (x2, y2), (200, 200, 220), 1)

    result = cv2.addWeighted(img.astype(np.float32), 1.0, overlay, s * 0.5, 0)
    return np.clip(result, 0, 255).astype(np.uint8)


def add_haze(img: np.ndarray, severity: float = 0.5, rng: np.random.Generator = None) -> np.ndarray:
    """
    Add atmospheric haze using the Koschmieder equation:
      I(x) = J(x) * t(x) + A * (1 - t(x))
    where t(x) = exp(-beta * depth) and depth increases toward the horizon.

    Simplified: blend with a bright sky color with depth-dependent transmittance.
    """
    h, w    = img.shape[:2]
    s       = float(np.clip(severity, 0.0, 1.0))
    A       = np.array([210, 210, 200], dtype=np.float32)   # atmospheric light (BGR)
    beta    = s * 1.5

    # Depth map: increases from top (near) to bottom (far)
    depth = np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1)
    depth = np.tile(depth, (1, w))
    t     = np.exp(-beta * depth)[:, :, np.newaxis]

    out = img.astype(np.float32) * t + A * (1 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_snow(img: np.ndarray, severity: float = 0.5, rng: np.random.Generator = None) -> np.ndarray:
    """Add snow by overlaying white dots with a slight blur."""
    if rng is None:
        rng = np.random.default_rng()
    h, w  = img.shape[:2]
    s     = float(np.clip(severity, 0.0, 1.0))
    n     = int(s * h * w * 0.01)

    mask = np.zeros((h, w), dtype=np.float32)
    xs   = rng.integers(0, w, n)
    ys   = rng.integers(0, h, n)
    mask[ys, xs] = 1.0
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    overlay = np.stack([mask * 255] * 3, axis=-1)
    alpha   = s * 0.6
    result  = img.astype(np.float32) * (1 - alpha) + overlay * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def add_motion_blur(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Directional motion blur using a linear kernel."""
    if rng is None:
        rng = np.random.default_rng()
    s      = float(np.clip(severity, 0.0, 1.0))
    ksize  = int(s * 25) | 1     # must be odd, max ~25
    ksize  = max(3, ksize)
    angle  = float(rng.uniform(0, 180))

    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    M      = cv2.getRotationMatrix2D((ksize // 2, ksize // 2), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
    kernel /= kernel.sum()

    return cv2.filter2D(img, -1, kernel)


def add_defocus_blur(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Defocus blur using a disk kernel."""
    s     = float(np.clip(severity, 0.0, 1.0))
    r     = max(1, int(s * 10))
    d     = 2 * r + 1
    Y, X  = np.ogrid[-r:r + 1, -r:r + 1]
    mask  = (X**2 + Y**2 <= r**2).astype(np.float32)
    mask /= mask.sum()
    return cv2.filter2D(img, -1, mask)


def add_low_light(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Simulate low-light conditions with gamma compression + Gaussian noise."""
    if rng is None:
        rng = np.random.default_rng()
    s     = float(np.clip(severity, 0.0, 1.0))
    gamma = 1.0 + s * 2.2   # gamma > 1 compresses shadows -> genuinely darker image

    lut    = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)],
                      dtype=np.uint8)
    dark   = cv2.LUT(img, lut)

    noise  = rng.normal(0, s * 15, dark.shape).astype(np.float32)
    result = dark.astype(np.float32) + noise
    return np.clip(result, 0, 255).astype(np.uint8)


def add_contrast_degrade(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Reduce contrast by squeezing the dynamic range."""
    s      = float(np.clip(severity, 0.0, 1.0))
    alpha  = 1.0 - s * 0.7    # reduce contrast
    result = img.astype(np.float32) * alpha + 128.0 * (1 - alpha)
    return np.clip(result, 0, 255).astype(np.uint8)


def add_sand_dust(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Simulate sandstorm/dust haze with warm ochre atmospheric scattering."""
    if rng is None:
        rng = np.random.default_rng()
    s = float(np.clip(severity, 0.0, 1.0))
    # BGR ochre/sand atmospheric veil
    veil = np.array([105.0, 155.0, 195.0], dtype=np.float32)
    alpha = s * 0.65
    noise = rng.normal(0.0, s * 6.0, img.shape).astype(np.float32)
    out = img.astype(np.float32) * (1.0 - alpha) + veil * alpha + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def add_glare_haze(
    img: np.ndarray,
    severity: float = 0.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Simulate wet-windshield / nocturnal headlight bloom & glare halation."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = img.shape[:2]
    s = float(np.clip(severity, 0.0, 1.0))
    # Bloom from highlights
    f = img.astype(np.float32)
    highlights = np.maximum(f - (195.0 - 45.0 * s), 0.0)
    k = max(15, (int(min(h, w) * 0.08) | 1))
    bloom = cv2.GaussianBlur(highlights, (k, k), 0) * (1.2 + 1.5 * s)
    # Add 1-2 radial glare kernels
    overlay = np.zeros_like(f)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cx = float(rng.uniform(0.15 * w, 0.85 * w))
        cy = float(rng.uniform(0.20 * h, 0.75 * h))
        rad = float(rng.uniform(0.08, 0.22) * min(h, w))
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad + 1e-6))
        overlay += g[:, :, None] * np.array([210.0, 235.0, 255.0], dtype=np.float32) * (0.35 * s)
    out = f * (1.0 - 0.15 * s) + bloom + overlay
    return np.clip(out, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

_AUGMENTATIONS = {
    "fog":              add_fog,
    "rain":             add_rain,
    "haze":             add_haze,
    "snow":             add_snow,
    "motion_blur":      add_motion_blur,
    "defocus_blur":     add_defocus_blur,
    "low_light":        add_low_light,
    "contrast_degrade": add_contrast_degrade,
    "sand_dust":        add_sand_dust,
    "glare_haze":       add_glare_haze,
}


def get_augmentation_names() -> List[str]:
    return list(_AUGMENTATIONS.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Main interface
# ─────────────────────────────────────────────────────────────────────────────

def apply_augmentation(
    img: np.ndarray,
    augmentation: str,
    severity: float = 0.5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Apply a single named augmentation to a BGR image.

    Args:
        img:          BGR uint8 numpy array
        augmentation: name (see get_augmentation_names())
        severity:     0..1
        seed:         random seed for deterministic output

    Returns:
        augmented BGR uint8 numpy array (same shape)
        Annotations (YOLO bboxes) are preserved unchanged.
    """
    if augmentation not in _AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation '{augmentation}'. "
                         f"Available: {get_augmentation_names()}")
    rng = np.random.default_rng(seed)
    return _AUGMENTATIONS[augmentation](img, severity=severity, rng=rng)


def apply_compound(
    img: np.ndarray,
    conditions: List[str],
    severity: float = 0.5,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Apply multiple weather conditions sequentially.

    Returns:
        (augmented_img, metadata)

    metadata contains:
      - source_conditions: list of condition names applied
      - severity: severity used
      - seed: seed used
      - order: order of application
    """
    rng     = np.random.default_rng(seed)
    result  = img.copy()

    for condition in conditions:
        if condition not in _AUGMENTATIONS:
            raise ValueError(f"Unknown condition '{condition}'")
        # Each condition gets a child seed derived from the parent
        child_seed = int(rng.integers(0, 2**31))
        child_rng  = np.random.default_rng(child_seed)
        result = _AUGMENTATIONS[condition](result, severity=severity, rng=child_rng)

    meta = {
        "source_conditions": list(conditions),
        "severity":          severity,
        "seed":              seed,
        "order":             list(conditions),
    }
    return result, meta


# ─────────────────────────────────────────────────────────────────────────────
# Compound weather presets
# ─────────────────────────────────────────────────────────────────────────────

COMPOUND_PRESETS: Dict[str, List[str]] = {
    "rain_fog":        ["rain", "fog"],
    "night_rain":      ["low_light", "rain"],
    "fog_lowlight":    ["fog", "low_light"],
    "rain_haze":       ["rain", "haze"],
    "blur_rain":       ["motion_blur", "rain"],
    "fog_snow":        ["snow", "fog"],
    "night_haze":      ["low_light", "haze"],
    "night_glare_rain":["low_light", "glare_haze", "rain"],
    "snow_blur":       ["snow", "motion_blur"],
    "sand_rain":       ["sand_dust", "rain"],
}


def apply_compound_preset(
    img: np.ndarray,
    preset_name: str,
    severity: float = 0.5,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Apply a named compound weather preset.

    Args:
        preset_name: one of COMPOUND_PRESETS keys
        severity:    0..1
        seed:        deterministic seed

    Returns:
        (augmented_img, metadata)
    """
    if preset_name not in COMPOUND_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. "
                         f"Available: {list(COMPOUND_PRESETS.keys())}")
    conditions = COMPOUND_PRESETS[preset_name]
    img_out, meta = apply_compound(img, conditions, severity=severity, seed=seed)
    meta["preset_name"] = preset_name
    return img_out, meta


# ─────────────────────────────────────────────────────────────────────────────
# WeatherAugDataset: wraps WeatherDataset with augmentation
# ─────────────────────────────────────────────────────────────────────────────

class WeatherAugTransform:
    """
    Transform that applies weather augmentation to an OpenCV BGR image.

    For training use only. Never apply to val/test.
    Augmentation is reproducible given (image_index, global_seed).

    Args:
        condition:    weather condition name or 'random' to pick randomly
        severity:     0..1
        global_seed:  base seed; each image gets seed = global_seed + image_idx
        enabled:      if False, this transform is a no-op
    """

    def __init__(
        self,
        condition:   str   = "random",
        severity:    float = 0.5,
        global_seed: int   = 42,
        enabled:     bool  = True,
    ):
        self.condition   = condition
        self.severity    = severity
        self.global_seed = global_seed
        self.enabled     = enabled
        self._aug_names  = get_augmentation_names()

    def __call__(self, img: np.ndarray, img_idx: int = 0) -> Tuple[np.ndarray, Dict]:
        """
        Args:
            img:     BGR uint8 numpy array
            img_idx: image index for deterministic seed derivation

        Returns:
            (augmented_img, meta)
        """
        if not self.enabled:
            return img, {"augmented": False}

        seed = (self.global_seed * 1000 + img_idx) % (2**31)

        if self.condition == "random":
            rng       = np.random.default_rng(seed)
            condition = rng.choice(self._aug_names)
        else:
            condition = self.condition

        augmented = apply_augmentation(img, condition, self.severity, seed=seed)
        return augmented, {
            "augmented": True,
            "condition": condition,
            "severity":  self.severity,
            "seed":      seed,
        }
