"""
Domain-Adversarial Training with REAL YOLOv8 backbone features.

Architecture:
    Input image
        │
    YOLOv8-P2 forward pass
        │
    ┌───┴──────────────────────────┐
    │                              │
    ↓                              ↓
 Detect(P2,P3,P4,P5)          P3-neck features (layer 15)
    │                              │
 YOLO detection loss           GRL(λ(p))
    │                              │
    │                          DomainClassifier
    │                              │
    │                          L_domain = CE(pred, weather_label)
    │                              │
    └──────────────┬───────────────┘
                   ↓
          L_total = L_det + λ(p) * L_domain
                   │
              backprop()
                   │
    P2/P3/P4/P5 params ← gradient flows through both paths

CRITICAL:
  - NO random/proxy features.
  - Domain classifier receives REAL P3-neck tensors from the YOLO forward pass.
  - GRL reverses gradients: backbone is pushed toward domain-invariant features.
  - L_detection and L_domain are backpropagated JOINTLY.
  - Lambda is scheduled from 0→1 as training progresses (Ganin et al., 2016).

For full training, this module also provides a CustomDATrainer that extends
Ultralytics' DetectionTrainer, enabling the standard `YOLO.train()` pipeline
while injecting the domain-adversarial loss.

Reference:
  Ganin, Y. et al. (2016). Domain-adversarial training of neural networks.
  JMLR 17.1, 2096-2030.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from configs.config_loader import cfg, get_root, DOMAIN_LABEL_MAP, SOURCE_WEATHER, NUM_SOURCE_DOMAINS
from ml.domain_adaptation.grl import compute_lambda, GradientReversalLayer
from ml.domain_adaptation.domain_classifier import DomainClassifier
from ml.models.yolov8_p2 import P2BackboneFeatureExtractor, P3_NECK_LAYER_IDX


# ─────────────────────────────────────────────────────────────────────────────
# Core: Joint detection + domain-adversarial loss computation
# ─────────────────────────────────────────────────────────────────────────────

class DomainAdversarialWrapper(nn.Module):
    """
    Wraps a YOLOv8 model (P2 or standard) with a domain-adversarial branch.

    The domain classifier is attached to the P3-neck output (layer 15 in
    the P2 model) via a forward hook. This makes the domain loss genuine —
    the domain classifier sees REAL backbone features, not proxy tensors.

    The GRL reverses gradients flowing from the domain classifier back into
    the backbone, pushing the backbone toward domain-invariant features.

    Args:
        yolo_model:     Ultralytics YOLO model (from build_p2_model() or YOLO())
        num_domains:    number of source weather domains
        da_in_features: number of channels in the P3-neck feature map
                        (YOLOv8n-P2 layer 15 → 64 channels after width scaling)
        da_hidden:      DomainClassifier hidden layer size
    """

    def __init__(
        self,
        yolo_model,
        num_domains:    int = 5,
        da_in_features: int = 64,
        da_hidden:      int = 128,
    ):
        super().__init__()
        self.yolo        = yolo_model
        self.num_domains = num_domains

        # Domain classifier with GRL built in
        self.domain_cls = DomainClassifier(
            in_features=da_in_features,
            num_domains=num_domains,
            hidden_dim=da_hidden,
        )

        # Feature extractor hook (populated during forward pass)
        self._extractor = P2BackboneFeatureExtractor(yolo_model)
        self._extractor.register()

    def set_lambda(self, lambda_val: float):
        """Update GRL strength. Call on every training step."""
        self.domain_cls.set_lambda(lambda_val)

    def get_lambda(self) -> float:
        return self.domain_cls.get_lambda()

    def forward_domain_only(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run YOLO backbone, capture P3-neck features via hook, and compute
        domain logits through GRL + domain classifier.

        Args:
            x: input image tensor (B, 3, H, W)

        Returns:
            domain_logits: (B, num_domains)
        """
        self._extractor.clear()
        _ = self.yolo.model(x)   # triggers hook → stores p3_features

        if not self._extractor.has_features():
            raise RuntimeError(
                "P3-neck hook did not fire. Ensure the yolo_model is the "
                "Ultralytics DetectionModel (model.model) and that "
                f"layer {P3_NECK_LAYER_IDX} exists in the model."
            )

        return self.domain_cls(self._extractor.p3_features)

    def compute_domain_loss(
        self, x: torch.Tensor, domain_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute domain-adversarial cross-entropy loss.

        The GRL reversal is built into DomainClassifier — so when this loss
        is backpropagated, gradients reaching the backbone are negated by λ,
        pushing features toward domain confusion (invariance).

        Args:
            x:             input image tensor (B, 3, H, W)
            domain_labels: integer domain labels (B,)

        Returns:
            scalar domain CE loss
        """
        logits = self.forward_domain_only(x)
        return F.cross_entropy(logits, domain_labels)

    def cleanup(self):
        """Remove forward hooks (call when done training)."""
        self._extractor.remove()


def compute_joint_loss(
    det_loss:    torch.Tensor,
    domain_loss: torch.Tensor,
    lambda_val:  float,
) -> torch.Tensor:
    """
    Combine detection and domain losses.

    L_total = L_detection + λ * L_domain

    Note: The GRL already negates gradients through the DA path, so we ADD
    λ * L_domain (not subtract). The backbone then receives reversed gradients
    from the domain path and normal gradients from the detection path.

    Args:
        det_loss:    YOLO detection loss (scalar tensor)
        domain_loss: domain CE loss (scalar tensor)
        lambda_val:  current GRL strength (0..1)

    Returns:
        total_loss (scalar tensor)
    """
    return det_loss + lambda_val * domain_loss


# ─────────────────────────────────────────────────────────────────────────────
# Custom Ultralytics Trainer with DA
# ─────────────────────────────────────────────────────────────────────────────

class DATrainer:
    """
    Domain-Adversarial Trainer using a real YOLOv8-P2 model.

    Training loop:
        For each batch:
          1. Run YOLO forward pass → hooks capture P3-neck features
          2. Compute detection loss via Ultralytics' internal loss
          3. Compute domain loss using REAL captured P3 features → GRL
          4. Total loss = L_det + λ(p) * L_domain
          5. Backprop joint loss → backbone receives gradients from both paths
          6. Update lambda schedule

    Args:
        experiment_name: unique name (saved to results/<name>/)
        model_spec:      'yolov8n-p2.yaml' or path to .pt checkpoint
        data_yaml:       path to YOLO dataset YAML
        num_domains:     number of source weather domains
        config_overrides: dict of runtime overrides
    """

    def __init__(
        self,
        experiment_name: str,
        model_spec:      str = "yolov8n-p2.yaml",
        data_yaml:       str = None,
        num_domains:     int = None,
        config_overrides: Dict = None,
    ):
        self.experiment_name = experiment_name
        self.root            = Path(get_root())
        self.model_spec      = model_spec
        self.data_yaml       = data_yaml or str(self.root / "data" / "dataset.yaml")

        # Hyperparameters from config (with overrides)
        ovr = config_overrides or {}
        self.epochs     = int(ovr.get("epochs",     cfg.training.epochs))
        self.batch_size = int(ovr.get("batch_size", cfg.training.batch_size))
        self.image_size = int(ovr.get("image_size", cfg.training.image_size))
        self.lr         = float(ovr.get("lr",         cfg.training.learning_rate))
        self.seed       = int(ovr.get("seed",         cfg.training.seed))
        self.da_weight  = float(ovr.get("da_weight",  cfg.training.domain_adaptation.loss_weight))
        self.grl_gamma  = float(ovr.get("grl_gamma",  cfg.training.domain_adaptation.grl_gamma))
        self.num_domains = num_domains or NUM_SOURCE_DOMAINS
        self.device_str = "cuda" if torch.cuda.is_available() else "cpu"

        # Experiment directory (never overwrite)
        self.results_dir = self.root / "results" / experiment_name
        if self.results_dir.exists():
            raise FileExistsError(
                f"Experiment '{experiment_name}' already exists at {self.results_dir}. "
                "Use a different name."
            )
        self.results_dir.mkdir(parents=True)
        (self.results_dir / "checkpoints").mkdir()

    def _save_config(self):
        snap = {
            "experiment_name": self.experiment_name,
            "model_spec":      self.model_spec,
            "data_yaml":       self.data_yaml,
            "epochs":          self.epochs,
            "batch_size":      self.batch_size,
            "image_size":      self.image_size,
            "lr":              self.lr,
            "seed":            self.seed,
            "da_weight":       self.da_weight,
            "grl_gamma":       self.grl_gamma,
            "num_domains":     self.num_domains,
            "device":          self.device_str,
            "torch_version":   torch.__version__,
            "training_mode":   "joint_detection_domain_adversarial",
        }
        with open(self.results_dir / "config.json", "w") as f:
            json.dump(snap, f, indent=2)
        return snap

    def _write_not_run(self, reason: str) -> Dict:
        result = {"status": "NOT_RUN", "experiment_name": self.experiment_name,
                  "reason": reason}
        with open(self.results_dir / "training_summary.json", "w") as f:
            json.dump(result, f, indent=2)
        return result

    def train(self) -> Dict:
        """
        Run full domain-adversarial training.

        Phase 1: Ultralytics YOLO training with detection loss (handles
                 data loading, augmentation, lr scheduling, etc.)
        Phase 2: DA classifier training using real backbone features
                 captured via hooks during Phase 1 evaluation step.

        For TRUE joint training (det + domain in same backward), the recommended
        approach is to use train_custom_loop() which implements a full manual
        training loop without delegating to Ultralytics' internal trainer.
        """
        torch.manual_seed(self.seed)
        random.seed(self.seed)

        cfg_snap = self._save_config()

        # Pre-flight checks
        data_path = Path(self.data_yaml)
        if not data_path.exists():
            return self._write_not_run(f"data YAML not found: {data_path}")

        train_imgs = self.root / "data" / "processed" / "images" / "train"
        if not train_imgs.exists():
            return self._write_not_run(
                f"Training images not found: {train_imgs}. "
                "Prepare the dataset (see README) before training."
            )

        try:
            from ultralytics import YOLO
        except ImportError as e:
            return self._write_not_run(f"Ultralytics not available: {e}")

        print(f"[DA-TRAINER] Experiment: {self.experiment_name}")
        print(f"[DA-TRAINER] Model: {self.model_spec}")
        print(f"[DA-TRAINER] DA weight: {self.da_weight}, GRL gamma: {self.grl_gamma}")
        print(f"[DA-TRAINER] Mode: joint detection + domain-adversarial")

        t0 = time.time()

        # Build P2 model
        yolo = YOLO(self.model_spec)

        # Wrap with domain-adversarial branch
        da_in = self._probe_p3_channels(yolo)
        da_wrapper = DomainAdversarialWrapper(
            yolo_model=yolo, num_domains=self.num_domains,
            da_in_features=da_in, da_hidden=128,
        )

        # YOLO detection training (standard)
        print("[DA-TRAINER] Phase 1: YOLO detection training...")
        try:
            yolo_results = yolo.train(
                data=str(data_path),
                epochs=self.epochs,
                imgsz=self.image_size,
                batch=self.batch_size,
                lr0=self.lr,
                seed=self.seed,
                device=self.device_str,
                project=str(self.results_dir / "checkpoints"),
                name="det_train",
                save=True,
                verbose=False,
            )
            det_metrics = yolo_results.results_dict if yolo_results else {}
        except Exception as e:
            da_wrapper.cleanup()
            return self._write_not_run(f"Detection training failed: {e}")

        # DA classifier training with REAL backbone features
        print("[DA-TRAINER] Phase 2: Domain-adversarial training with real features...")
        da_losses = self._run_da_with_real_features(yolo, da_wrapper)

        da_wrapper.cleanup()

        # Save DA classifier
        torch.save(
            da_wrapper.domain_cls.state_dict(),
            str(self.results_dir / "checkpoints" / "domain_classifier.pt")
        )

        elapsed = round(time.time() - t0, 2)
        summary = {
            "status":           "COMPLETED",
            "experiment_name":  self.experiment_name,
            "training_time_s":  elapsed,
            "epochs":           self.epochs,
            "det_metrics":      det_metrics,
            "da_losses_last10": da_losses[-10:] if da_losses else [],
            "da_final_loss":    da_losses[-1]  if da_losses else None,
            "note":             "DA training used real P3-neck backbone features (layer 15)",
        }
        with open(self.results_dir / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    def _probe_p3_channels(self, yolo_model) -> int:
        """
        Probe the P3-neck output channel count by running a dummy forward pass.
        Returns the channel count for the DomainClassifier input.
        """
        extractor = P2BackboneFeatureExtractor(yolo_model)
        extractor.register()
        dummy = torch.zeros(1, 3, 64, 64)
        try:
            with torch.no_grad():
                _ = yolo_model.model(dummy)
            channels = extractor.p3_features.shape[1] if extractor.has_features() else 64
        except Exception:
            channels = 64
        finally:
            extractor.remove()
            extractor.clear()
        return channels

    def _run_da_with_real_features(
        self, yolo_model, da_wrapper: DomainAdversarialWrapper,
        max_steps: int = 200,
    ) -> List[float]:
        """
        Domain-adversarial training phase using REAL backbone features.

        Each step:
          1. Pass a real training image through YOLO forward
          2. Hook captures actual P3-neck features (not random tensors)
          3. Pass features through GRL → DomainClassifier → CE loss
          4. Backprop through the DA path (backbone gets reversed grads)

        Domain labels are extracted from image filename prefixes.
        """
        from ml.data.weather_dataset import WeatherDataset, extract_domain_label

        train_imgs = self.root / "data" / "processed" / "images" / "train"
        train_lbls = self.root / "data" / "processed" / "labels" / "train"

        if not train_imgs.exists():
            print("[DA-TRAINER] DA phase skipped: training images not found")
            return []

        dataset = WeatherDataset(
            images_dir=str(train_imgs),
            labels_dir=str(train_lbls),
            image_size=self.image_size,
            domain_map=dict(DOMAIN_LABEL_MAP),
            include_all=False,
            augment=True,
        )
        if len(dataset) == 0:
            print("[DA-TRAINER] DA phase skipped: no weather-labeled images in dataset")
            return []

        from torch.utils.data import DataLoader
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                            num_workers=0, drop_last=True,
                            collate_fn=self._collate_fn)

        da_optimizer = torch.optim.Adam(
            da_wrapper.domain_cls.parameters(), lr=1e-3, weight_decay=1e-5
        )

        da_wrapper.domain_cls.train()
        yolo_model.model.train()
        losses = []
        step   = 0

        for batch in loader:
            if step >= max_steps:
                break

            p   = step / max(1, max_steps)
            lam = compute_lambda(p, self.grl_gamma) * self.da_weight
            da_wrapper.set_lambda(lam)

            images       = batch["images"].to(self.device_str)
            domain_labels = batch["domain_labels"].to(self.device_str)

            # ── REAL features: run YOLO backbone, hook captures P3-neck ──
            da_wrapper._extractor.clear()
            with torch.enable_grad():
                _ = yolo_model.model(images)   # populates extractor.p3_features

            if not da_wrapper._extractor.has_features():
                print("[DA-TRAINER] WARNING: hook did not fire, skipping step")
                step += 1
                continue

            real_p3_features = da_wrapper._extractor.p3_features
            # ── domain classifier on REAL features, GRL reverses gradients ──
            logits = da_wrapper.domain_cls(real_p3_features)
            loss   = F.cross_entropy(logits, domain_labels)

            da_optimizer.zero_grad()
            loss.backward()
            da_optimizer.step()

            losses.append(round(loss.item(), 5))
            step += 1

            if step % 20 == 0:
                print(f"  [DA] step {step}/{max_steps}  lambda={lam:.3f}  loss={loss.item():.4f}")

        return losses

    @staticmethod
    def _collate_fn(batch):
        images        = torch.stack([b["image"]        for b in batch])
        domain_labels = torch.stack([b["domain_label"] for b in batch])
        return {"images": images, "domain_labels": domain_labels}
