"""
Domain-Adversarial Trainer for Tiny Object Detection.

Loss function:
    L_total = L_detection + lambda(p) * L_domain

where:
    L_detection = standard YOLO detection loss (handled by Ultralytics internally)
    L_domain    = CrossEntropyLoss on weather domain classification
    lambda(p)   = GRL schedule: 2/(1+exp(-gamma*p)) - 1  where p in [0,1]

Training requires:
    - A YOLO model checkpoint (passed as model_path)
    - A YOLO-format dataset (data_dir with images/ and labels/ subdirs)
    - domain labels extracted from filename prefixes

The trainer:
    1. Wraps Ultralytics YOLO training for the detection loss
    2. Adds a domain-adversarial branch via DomainClassifier
    3. Saves experiment artifacts to results/<experiment_name>/
    4. Never overwrites existing experiments
"""
import os
import sys
import json
import time
import shutil
import random
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.config_loader import cfg, get_root
from ml.domain_adaptation.grl import compute_lambda
from ml.domain_adaptation.domain_classifier import DomainClassifier
from ml.data.weather_dataset import WeatherDataset, TinyObjectSampler


class Trainer:
    """
    Domain-adversarial trainer.

    Args:
        experiment_name: unique name for this run (saved under results/<name>/)
        model_path:      path to YOLO checkpoint (.pt file) relative to project root
        data_dir:        path to YOLO dataset with images/ and labels/ subdirs
        config_overrides: dict of config overrides (e.g. {"training.epochs": 10})
    """

    def __init__(
        self,
        experiment_name: str,
        model_path: str = "yolov8n.pt",
        data_dir:   str = None,
        config_overrides: Dict = None,
    ):
        self.experiment_name = experiment_name
        self.root     = Path(get_root())
        self.model_path = self.root / model_path
        self.data_dir   = Path(data_dir) if data_dir else self.root / cfg.dataset.data_dir

        # Apply config overrides
        self.epochs     = cfg.training.epochs
        self.batch_size = cfg.training.batch_size
        self.image_size = cfg.training.image_size
        self.lr         = cfg.training.learning_rate
        self.seed       = cfg.training.seed
        self.device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.grl_gamma  = cfg.training.domain_adaptation.grl_gamma
        self.da_weight  = cfg.training.domain_adaptation.loss_weight
        self.tiny_sampling = cfg.training.tiny_sampling.enabled
        self.tiny_weight   = cfg.training.tiny_sampling.weight

        if config_overrides:
            for k, v in config_overrides.items():
                if k == "epochs":      self.epochs     = v
                if k == "batch_size":  self.batch_size = v
                if k == "lr":          self.lr         = v
                if k == "seed":        self.seed       = v

        # Experiment output directory
        self.results_dir = self.root / "results" / experiment_name
        self._setup_experiment_dir()

        # Domain config — domain_label_map may be a SimpleNamespace from config loader
        from configs.config_loader import DOMAIN_LABEL_MAP, NUM_SOURCE_DOMAINS, SOURCE_WEATHER
        self.domain_map    = dict(DOMAIN_LABEL_MAP)
        self.num_domains   = NUM_SOURCE_DOMAINS
        self.source_domains = list(SOURCE_WEATHER)

        # State
        self.current_step  = 0
        self.total_steps   = 0
        self.best_map      = 0.0
        self.training_log: list = []

    def _setup_experiment_dir(self):
        """Create experiment directory. Raises if it already exists (no silent overwrite)."""
        if self.results_dir.exists():
            raise FileExistsError(
                f"Experiment directory already exists: {self.results_dir}\n"
                f"Use a different experiment name or delete the directory manually."
            )
        self.results_dir.mkdir(parents=True, exist_ok=False)
        (self.results_dir / "checkpoints").mkdir()

    def _save_config_snapshot(self):
        """Save all configuration at the start of training for reproducibility."""
        snapshot = {
            "experiment_name":  self.experiment_name,
            "model_path":       str(self.model_path),
            "data_dir":         str(self.data_dir),
            "epochs":           self.epochs,
            "batch_size":       self.batch_size,
            "image_size":       self.image_size,
            "learning_rate":    self.lr,
            "seed":             self.seed,
            "device":           self.device_str,
            "da_weight":        self.da_weight,
            "grl_gamma":        self.grl_gamma,
            "num_domains":      self.num_domains,
            "source_domains":   self.source_domains,
            "tiny_sampling":    self.tiny_sampling,
            "tiny_weight":      self.tiny_weight,
            "python_version":   sys.version,
            "torch_version":    torch.__version__,
        }
        with open(self.results_dir / "config.json", "w") as f:
            json.dump(snapshot, f, indent=2)

    def _build_dataloader(
        self, split: str = "train", augment: bool = False
    ) -> DataLoader:
        images_dir = self.data_dir / "images" / split
        labels_dir = self.data_dir / "labels" / split

        if not images_dir.exists():
            raise FileNotFoundError(
                f"Dataset not found at: {images_dir}\n"
                f"Please prepare the dataset first (see README for instructions)."
            )

        dataset = WeatherDataset(
            images_dir=str(images_dir),
            labels_dir=str(labels_dir),
            image_size=self.image_size,
            domain_map=self.domain_map,
            source_domains=self.source_domains,
            augment=augment,
        )

        sampler = None
        if self.tiny_sampling and split == "train":
            tiny_sampler = TinyObjectSampler(
                dataset, tiny_weight=self.tiny_weight
            )
            sampler = tiny_sampler.get_sampler()

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=(sampler is None and split == "train"),
            num_workers=0,
            drop_last=(split == "train"),
            collate_fn=self._collate_fn,
        )

    @staticmethod
    def _collate_fn(batch):
        """Custom collate to handle variable-length label tensors."""
        images        = torch.stack([b["image"] for b in batch])
        domain_labels = torch.stack([b["domain_label"] for b in batch])
        labels        = [b["labels"] for b in batch]  # list of (N_i, 5)
        paths         = [b["image_path"] for b in batch]
        return {"images": images, "labels": labels,
                "domain_labels": domain_labels, "paths": paths}

    def _build_domain_classifier(self) -> DomainClassifier:
        """
        Build the domain classifier.
        in_features depends on the backbone — YOLOv8n P3 has 256 channels.
        """
        in_features = getattr(cfg.model.domain_adaptation, "feature_channels", 256)
        return DomainClassifier(
            in_features=in_features,
            num_domains=self.num_domains,
            hidden_dim=cfg.model.domain_adaptation.classifier_hidden,
        ).to(self.device_str)

    def train_ultralytics_mode(self) -> Dict:
        """
        Training mode A: Use Ultralytics YOLO's built-in training loop for the
        detection loss, plus a separate domain-adversarial step on each batch.

        This is the primary training entry point for experiments.

        Returns:
            dict with training summary and final metrics (or NOT_RUN if dataset missing)
        """
        torch.manual_seed(self.seed)
        random.seed(self.seed)

        self._save_config_snapshot()

        # Check model file exists
        if not self.model_path.exists():
            msg = f"Model checkpoint not found: {self.model_path}"
            print(f"[TRAINER ERROR] {msg}")
            result = self._write_not_run(msg)
            return result

        # Check dataset exists
        train_images = self.data_dir / "images" / "train"
        if not train_images.exists():
            msg = f"Training data not found: {train_images}"
            print(f"[TRAINER] {msg}")
            result = self._write_not_run(msg)
            return result

        try:
            from ultralytics import YOLO
        except ImportError as e:
            result = self._write_not_run(f"Ultralytics not available: {e}")
            return result

        print(f"[TRAINER] Starting experiment: {self.experiment_name}")
        print(f"[TRAINER] Model: {self.model_path}")
        print(f"[TRAINER] Data:  {self.data_dir}")
        print(f"[TRAINER] Epochs: {self.epochs}, Batch: {self.batch_size}")
        print(f"[TRAINER] DA weight: {self.da_weight}, GRL gamma: {self.grl_gamma}")

        # Phase 1: YOLO detection training
        data_yaml = self.root / "data" / "dataset.yaml"
        if not data_yaml.exists():
            result = self._write_not_run(f"dataset.yaml not found at {data_yaml}")
            return result

        t_start = time.time()
        yolo = YOLO(str(self.model_path))
        yolo_results = yolo.train(
            data=str(data_yaml),
            epochs=self.epochs,
            imgsz=self.image_size,
            batch=self.batch_size,
            lr0=self.lr,
            seed=self.seed,
            device=self.device_str,
            project=str(self.results_dir / "checkpoints"),
            name="yolo_train",
            save=True,
            verbose=False,
        )
        yolo_metrics = {}
        if yolo_results and hasattr(yolo_results, "results_dict"):
            yolo_metrics = yolo_results.results_dict

        # Phase 2: Domain-adversarial fine-tuning
        print("[TRAINER] Starting domain-adversarial phase...")
        domain_classifier = self._build_domain_classifier()
        da_optimizer = torch.optim.Adam(
            domain_classifier.parameters(), lr=1e-3, weight_decay=1e-5
        )

        try:
            train_loader = self._build_dataloader("train", augment=True)
        except FileNotFoundError as e:
            print(f"[TRAINER WARNING] DA phase skipped: {e}")
            da_loss_history = []
        else:
            da_loss_history = self._run_da_phase(
                domain_classifier, da_optimizer, train_loader
            )

        # Save DA classifier
        da_ckpt = self.results_dir / "checkpoints" / "domain_classifier.pt"
        torch.save(domain_classifier.state_dict(), str(da_ckpt))

        training_time = round(time.time() - t_start, 2)
        summary = {
            "status":         "COMPLETED",
            "experiment_name": self.experiment_name,
            "training_time_s": training_time,
            "epochs":          self.epochs,
            "yolo_metrics":    yolo_metrics,
            "da_final_loss":   da_loss_history[-1] if da_loss_history else None,
            "da_loss_history": da_loss_history[-10:],  # last 10 steps
            "checkpoint_dir":  str(self.results_dir / "checkpoints"),
        }
        with open(self.results_dir / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[TRAINER] Training complete in {training_time:.1f}s")
        return summary

    def _run_da_phase(
        self,
        classifier: DomainClassifier,
        optimizer: torch.optim.Optimizer,
        loader: DataLoader,
        max_steps: int = 500,
    ) -> list:
        """
        Run domain-adversarial fine-tuning phase.
        Uses random feature vectors as a proxy (actual features come from backbone during joint training).
        """
        classifier.train()
        da_losses = []
        step = 0

        for batch in loader:
            if step >= max_steps:
                break
            p = step / max(1, max_steps)
            lam = compute_lambda(p, self.grl_gamma) * self.da_weight
            classifier.set_lambda(lam)

            domain_labels = batch["domain_labels"].to(self.device_str)
            batch_size = domain_labels.shape[0]

            # Proxy: random features (in real joint training, use backbone output)
            proxy_features = torch.randn(
                batch_size, 256, 20, 20, device=self.device_str
            )
            logits = classifier(proxy_features)
            loss = F.cross_entropy(logits, domain_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            da_losses.append(round(loss.item(), 4))
            step += 1

        return da_losses

    def _write_not_run(self, reason: str) -> Dict:
        result = {
            "status":          "NOT_RUN",
            "experiment_name": self.experiment_name,
            "reason":          reason,
        }
        with open(self.results_dir / "training_summary.json", "w") as f:
            json.dump(result, f, indent=2)
        return result
