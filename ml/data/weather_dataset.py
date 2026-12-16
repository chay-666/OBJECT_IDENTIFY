"""
Weather-aware dataset abstraction for domain-adversarial tiny-object detection.

Domain labels are extracted from image filename prefixes:
  fog_0042.jpg   → domain label 0  (fog)
  night_0001.jpg → domain label 1  (night)
  rain_0100.jpg  → domain label 2  (rain)
  snow_0050.jpg  → domain label 3  (snow)

This convention avoids requiring a separate label file for domain information
and makes dataset construction fully reproducible from filenames alone.

Supported weather domains (ACDC 4-condition adverse weather dataset):
  fog, night, rain, snow
"""
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


# Default domain label map (overridden by configs/dataset.yaml)
DEFAULT_DOMAIN_MAP: Dict[str, int] = {
    "normal": 0,
    "rain": 1, "mixed_cloudy_rainy": 1, "mixed_rainy_cloudy": 1, "mixed_rainy_sunny": 1, "mixed_sunny_rainy": 1,
    "fog": 2, "mixed_sunny_foggy": 2, "mixed_foggy_sunny": 2,
    "haze": 3, "sand": 3,
    "snow": 4,
    "night": 5, "low_light": 5,
}


def extract_domain_label(
    filename: str,
    domain_map: Dict[str, int] = None,
    default: int = -1,
) -> int:
    """
    Extract the integer domain label from an image filename or path.

    Convention: filename starts with a weather prefix followed by '_' or '-'.
    Also supports path-based domain detection for ACDC directories (e.g. rgb_anon/fog/...).
    """
    if domain_map is None:
        domain_map = DEFAULT_DOMAIN_MAP

    p = Path(filename)
    stem = p.stem.lower()
    for prefix, label in domain_map.items():
        if stem.startswith(prefix + "_") or stem.startswith(prefix + "-"):
            return label

    # Check path parts (e.g. for ACDC directories: .../fog/... or .../val_ref/...)
    if len(p.parts) > 1:
        parts = [part.lower() for part in p.parts[:-1]]
        if any(part.endswith("_ref") for part in parts):
            return domain_map.get("normal", 0)
        for part in parts:
            if part in domain_map:
                return domain_map[part]

    return default



def read_yolo_labels(label_path: str) -> np.ndarray:
    """
    Read YOLO-format label file.

    Each line: class_id cx cy w h  (all normalized 0..1)

    Returns:
        np.ndarray of shape (N, 5) or (0, 5) if empty/missing
    """
    if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    try:
        data = np.loadtxt(label_path, dtype=np.float32, ndmin=2)
        if data.size == 0:
            return np.zeros((0, 5), dtype=np.float32)
        return data if data.ndim == 2 else data.reshape(1, 5)
    except Exception:
        return np.zeros((0, 5), dtype=np.float32)


class WeatherDataset(Dataset):
    """
    PyTorch Dataset for weather-domain-aware object detection.

    Expected directory layout:
        data/processed/
            images/
                train/  ← image files, prefixed with weather condition
                val/
                test/
            labels/
                train/  ← matching YOLO .txt files
                val/
                test/

    Domain labels are extracted from filename prefixes.
    Only images whose domain prefix is in `source_domains` are included
    (unless `include_all=True`).

    Args:
        images_dir:     absolute path to the images split directory
        labels_dir:     absolute path to the labels split directory
        image_size:     target image size (square), default 640
        domain_map:     dict mapping weather prefix → int label
        source_domains: list of domain prefixes to include (None = include all)
        include_all:    if True, include images regardless of domain prefix
        augment:        whether to apply basic augmentation (flip, color jitter)
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_size: int = 640,
        domain_map: Dict[str, int] = None,
        source_domains: Optional[List[str]] = None,
        include_all: bool = False,
        augment: bool = False,
    ):
        self.images_dir     = Path(images_dir)
        self.labels_dir     = Path(labels_dir)
        self.image_size     = image_size
        self.domain_map     = domain_map or DEFAULT_DOMAIN_MAP
        self.source_domains = source_domains
        self.augment        = augment

        # Collect valid image paths (from file list, direct iterdir, or recursive rglob)
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        all_images = []
        if self.images_dir.is_file():
            # Support text file listing of images (standard YOLO dataset practice)
            try:
                with open(self.images_dir, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                all_images = [Path(line) for line in lines if Path(line).exists()]
            except Exception as e:
                print(f"[WeatherDataset] Warning reading file list {self.images_dir}: {e}")
        elif self.images_dir.exists():
            all_images = sorted([
                p for p in self.images_dir.iterdir()
                if p.is_file() and p.suffix.lower() in image_exts
            ])
            # If images_dir is a parent folder containing nested subdirs (like ACDC structure)
            if not all_images:
                all_images = sorted([
                    p for p in self.images_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in image_exts
                ])

        # Filter by domain if source_domains specified
        if not include_all and source_domains is not None:
            filtered = []
            for p in all_images:
                label = extract_domain_label(str(p), self.domain_map, default=-1)
                if label >= 0:
                    filtered.append(p)
            all_images = filtered

        self.image_paths: List[Path] = all_images
        self._domain_labels: List[int] = [
            extract_domain_label(str(p), self.domain_map, default=0)
            for p in self.image_paths
        ]

    def __len__(self) -> int:
        return len(self.image_paths)

    def _get_label_path(self, img_path: Path) -> Path:
        lbl = self.labels_dir / (img_path.stem + ".txt") if self.labels_dir.is_dir() else img_path.with_suffix(".txt")
        if lbl.exists():
            return lbl
        # Derived standard YOLO path by substituting 'images' with 'labels'
        derived = Path(str(img_path).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt")
        if derived.exists():
            return derived
        # Derived with forward slash fallback
        derived_slash = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
        if derived_slash.exists():
            return derived_slash
        # Support looking for condition-prefixed label if img_path wasn't prefixed
        if self.labels_dir.is_dir():
            for prefix in self.domain_map.keys():
                cand = self.labels_dir / f"{prefix}_{img_path.stem}.txt"
                if cand.exists():
                    return cand
        return lbl


    def __getitem__(self, idx: int) -> Dict:
        img_path = self.image_paths[idx]
        lbl_path = self._get_label_path(img_path)

        # Load image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            # Return a black image on read failure (prevents DataLoader crash)
            img_bgr = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        # Physics-based domain randomization for unseen & compound adverse weather (training only)
        if self.augment and random.random() < 0.55:
            try:
                from ml.augmentation.weather_aug import (
                    apply_augmentation,
                    apply_compound_preset,
                    COMPOUND_PRESETS,
                    get_augmentation_names,
                )
                sev = float(random.uniform(0.20, 0.55))
                if random.random() < 0.60:
                    preset = random.choice(list(COMPOUND_PRESETS.keys()))
                    img_bgr, _ = apply_compound_preset(
                        img_bgr, preset, severity=sev, seed=random.randint(0, 2**31 - 1)
                    )
                else:
                    cond = random.choice(get_augmentation_names())
                    img_bgr = apply_augmentation(
                        img_bgr, cond, severity=sev, seed=random.randint(0, 2**31 - 1)
                    )
            except Exception:
                pass

        # Resize
        img_bgr = cv2.resize(img_bgr, (self.image_size, self.image_size),
                             interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Mild photometric brightness/contrast jitter (boxes preserved)
        if self.augment and random.random() < 0.5:
            alpha = float(random.uniform(0.88, 1.12))
            beta = float(random.uniform(-12.0, 12.0))
            img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Basic augmentation (horizontal flip with bounding-box synchronization)
        flipped = False
        if self.augment and random.random() > 0.5:
            img_rgb = cv2.flip(img_rgb, 1)  # horizontal flip
            flipped = True

        # Convert to tensor (C, H, W), normalize 0..1
        img_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0

        # Load labels and synchronize cx coordinate if flipped
        labels = read_yolo_labels(str(lbl_path))  # (N, 5) [cls, cx, cy, w, h]
        if flipped and len(labels) > 0:
            labels = labels.copy()
            labels[:, 1] = 1.0 - labels[:, 1]  # flip normalized center x
        labels_tensor = torch.from_numpy(labels)

        domain_label = self._domain_labels[idx]

        return {
            "image":        img_tensor,           # (3, H, W)
            "labels":       labels_tensor,         # (N, 5) [cls, cx, cy, w, h]
            "domain_label": torch.tensor(domain_label, dtype=torch.long),
            "image_path":   str(img_path),
            "label_path":   str(lbl_path),
        }

    def get_domain_labels(self) -> List[int]:
        """Return all domain labels for sampler construction."""
        return self._domain_labels

    def has_tiny_objects(self, idx: int, tiny_threshold: float = 0.0015) -> bool:
        """
        Returns True if image idx contains at least one tiny object
        (bbox area relative to image area <= tiny_threshold).
        """
        lbl_path = self._get_label_path(self.image_paths[idx])
        labels = read_yolo_labels(str(lbl_path))
        if len(labels) == 0:
            return False
        areas = labels[:, 3] * labels[:, 4]  # w * h (normalized)
        return bool(np.any(areas <= tiny_threshold))

    def compute_tiny_flags(self, tiny_threshold: float = 0.0015) -> List[bool]:
        """Compute tiny-object flags for all images. Used by TinyObjectSampler."""
        return [self.has_tiny_objects(i, tiny_threshold) for i in range(len(self))]


class TinyObjectSampler:
    """
    Weighted sampler that over-samples images containing tiny objects.

    Design:
    - Images with at least one tiny object (bbox area <= tiny_threshold) get weight `tiny_weight`
    - Other images get weight 1.0
    - Creates a WeightedRandomSampler for use with DataLoader

    Args:
        dataset:         WeatherDataset instance
        tiny_weight:     sampling multiplier for tiny-object images (default 2.0)
        tiny_threshold:  area ratio below which an object is considered tiny
        replacement:     whether to sample with replacement (must be True for weighted sampling)

    Usage:
        sampler = TinyObjectSampler(dataset, tiny_weight=2.0)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler.get_sampler())
    """

    def __init__(
        self,
        dataset: WeatherDataset,
        tiny_weight: float = 2.0,
        tiny_threshold: float = 0.0015,
        replacement: bool = True,
    ):
        self.dataset        = dataset
        self.tiny_weight    = tiny_weight
        self.tiny_threshold = tiny_threshold
        self.replacement    = replacement

        tiny_flags = dataset.compute_tiny_flags(tiny_threshold)
        weights    = [tiny_weight if is_tiny else 1.0 for is_tiny in tiny_flags]
        self._weights      = torch.tensor(weights, dtype=torch.float)
        self._num_tiny     = sum(tiny_flags)
        self._num_total    = len(dataset)

    def get_sampler(self) -> WeightedRandomSampler:
        return WeightedRandomSampler(
            weights=self._weights,
            num_samples=self._num_total,
            replacement=self.replacement,
        )

    def stats(self) -> Dict:
        return {
            "total_images": self._num_total,
            "tiny_images":  self._num_tiny,
            "tiny_fraction": self._num_tiny / max(1, self._num_total),
            "tiny_weight":  self.tiny_weight,
        }
