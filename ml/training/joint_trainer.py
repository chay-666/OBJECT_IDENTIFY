"""
True Joint Domain-Adversarial Training Loop.

Implements a manual PyTorch training loop that performs:
    1 batch → 1 forward → joint loss → 1 backward → 1 optimizer step

Loss function:
    L_total = L_detection + lambda(p) * da_weight * L_domain

This completely replaces the old two-phase da_trainer.py logic, ensuring that
the YOLO backbone receives gradients from both detection and domain adaptation
simultaneously.
"""
import os
import sys
import json
import time
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from configs.config_loader import cfg, get_root
from ml.data.weather_dataset import WeatherDataset
from ml.domain_adaptation.grl import compute_lambda
from ml.training.da_trainer import DomainAdversarialWrapper
from ml.models.research_model import ResearchDetector, apply_detect_cls_width
from ml.models.scale_aware_loss import build_scale_aware_detection_loss, ScaleAwareBboxLoss
from ml.models.spd_conv import replace_stride2_conv_with_spd, SPDConv
from ultralytics import YOLO

try:
    from ultralytics.utils.loss import v8DetectionLoss
    HAS_V8_LOSS = True
except ImportError:
    try:
        from ultralytics.models.yolo.detect.loss import v8DetectionLoss
        HAS_V8_LOSS = True
    except ImportError:
        HAS_V8_LOSS = False

def _cfg_get(ns, key: str, default=None):
    """Safely retrieves nested attributes from SimpleNamespace or dict."""
    curr = ns
    for part in key.split('.'):
        if curr is None:
            return default
        if isinstance(curr, dict):
            curr = curr.get(part, default)
        else:
            curr = getattr(curr, part, default)
    return curr if curr is not None else default


class JointDATrainer:
    def __init__(
        self,
        experiment_name: str,
        model_spec: str = 'yolov8n-p2.yaml',
        data_yaml: str = None,
        config_overrides: dict = None
    ):
        self.experiment_name = experiment_name
        self.root = Path(get_root())
        self.model_spec = model_spec
        self.data_yaml = data_yaml or str(self.root / "data" / "dataset.yaml")
        
        ovr = config_overrides or {}
        self.epochs = int(ovr.get("epochs", cfg.training.epochs))
        self.batch_size = int(ovr.get("batch_size", cfg.training.batch_size))
        self.image_size = int(ovr.get("image_size", cfg.training.image_size))
        self.lr = float(ovr.get("lr", cfg.training.learning_rate))
        self.seed = int(ovr.get("seed", cfg.training.seed))
        self.da_weight = float(ovr.get("da_weight", cfg.training.domain_adaptation.loss_weight))
        self.grl_gamma = float(ovr.get("grl_gamma", cfg.training.domain_adaptation.grl_gamma))
        self.num_domains = int(ovr.get("num_domains", 5))
        self.bifpn_enabled = ovr.get("bifpn", False)
        self.spd_enabled = bool(ovr.get("spd_conv", _cfg_get(cfg, "model.spd_conv.enabled", False)))
        self.spd_stages = list(ovr.get("spd_stages", _cfg_get(cfg, "model.spd_conv.stages", [1, 3])))

        # Feature fusion type
        if "fusion_type" in ovr:
            self.fusion_type = ovr["fusion_type"]
        elif self.bifpn_enabled:
            self.fusion_type = "adaptive"
        else:
            self.fusion_type = _cfg_get(cfg, "model.feature_fusion.type", "none")

        # Scale-aware loss
        self.scale_aware_loss = bool(ovr.get("scale_aware_loss", _cfg_get(cfg, "training.scale_aware_loss.enabled", True)))
        self.scale_loss_alpha = float(ovr.get("scale_loss_alpha", ovr.get("loss_alpha", _cfg_get(cfg, "training.scale_aware_loss.alpha", 0.15))))
        self.augmentation_enabled = ovr.get("augmentation", False)
        self.pretrained_weights = ovr.get("pretrained", True)
        self.num_workers = int(ovr.get("workers", 0))
        self.resume_from = ovr.get("resume_from")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        override_dir = ovr.get("results_dir_override")
        self.export_weights = bool(ovr.get("export_weights", not bool(override_dir)))
        if override_dir:
            self.results_dir = Path(override_dir)
        else:
            self.results_dir = self.root / "results" / experiment_name
            if self.results_dir.exists() and not ovr.get("overwrite", True):
                self.results_dir = self.root / "results" / f"{experiment_name}_{int(time.time())}"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _collate_fn(batch):
        """Format batch for Ultralytics v8DetectionLoss."""
        images = torch.stack([b["image"] for b in batch])
        domain_labels = torch.stack([b["domain_label"] for b in batch])
        
        bboxes_list = []
        cls_list = []
        batch_idx_list = []
        
        for i, b in enumerate(batch):
            labels = b["labels"] # (N, 5) [cls, cx, cy, w, h]
            if len(labels) > 0:
                cls_list.append(labels[:, 0:1])
                bboxes_list.append(labels[:, 1:5])
                batch_idx_list.append(torch.full((len(labels),), i, dtype=torch.long))
                
        if len(bboxes_list) > 0:
            bboxes = torch.cat(bboxes_list, dim=0)
            cls = torch.cat(cls_list, dim=0)
            batch_idx = torch.cat(batch_idx_list, dim=0)
        else:
            bboxes = torch.zeros((0, 4))
            cls = torch.zeros((0, 1))
            batch_idx = torch.zeros((0,), dtype=torch.long)
            
        return {
            "img": images,
            "bboxes": bboxes,
            "cls": cls,
            "batch_idx": batch_idx,
            "domain_labels": domain_labels
        }

    @staticmethod
    def _transfer_coco_pretrained(yolo_obj: YOLO, pretrained_path: str, target_names: dict) -> None:
        """
        Transfers pretrained COCO weights cleanly into a 3-head or 4-head (P2)
        DetectionModel, including:
          - Backbone (0..9) & Top-Down Neck (10..15)
          - Bottom-Up Neck remapping (PT 16..21 -> P2 22..27)
          - Detect cv2 box-regression head (PT P3/P4/P5 -> TGT P3/P4/P5 + P2 init)
          - Detect cv3 classification head via saliency channel selection mapped to
            COCO indices (person=0, bicycle=1, car=2, motorcycle=3, bus=5, train=6, truck=7)
        """
        coco_name_to_idx = {
            "person": 0, "pedestrian": 0,
            "bicycle": 1,
            "car": 2,
            "motorcycle": 3, "motorbike": 3,
            "bus": 5,
            "train": 6,
            "truck": 7,
        }
        pt_yolo = YOLO(pretrained_path)
        pt_seq = pt_yolo.model.model
        tgt_seq = yolo_obj.model.model

        copied_tensors = 0

        def _copy_module_exact(src_mod: nn.Module, dst_mod: nn.Module) -> int:
            s_sd = src_mod.state_dict()
            d_sd = dst_mod.state_dict()
            cnt = 0
            for k, v in s_sd.items():
                if k in d_sd and d_sd[k].shape == v.shape:
                    d_sd[k].copy_(v)
                    cnt += 1
            return cnt

        # 1. Backbone + top-down neck (indices 0..15 match between yolov8n and yolov8n-p2)
        is_p2_4head = (len(tgt_seq) == 29 and len(pt_seq) == 23)
        for i in range(min(len(pt_seq) - 1, 16 if is_p2_4head else len(tgt_seq) - 1)):
            copied_tensors += _copy_module_exact(pt_seq[i], tgt_seq[i])

        # 2. Bottom-up neck remapping for P2 4-head architecture
        if is_p2_4head:
            for src_i, dst_i in ((16, 22), (18, 24), (19, 25), (21, 27)):
                copied_tensors += _copy_module_exact(pt_seq[src_i], tgt_seq[dst_i])
            # Initialize C2f layer 21 to pass top-down P3 (layer 15) cleanly at step 0
            c21 = tgt_seq[21]
            if hasattr(c21, "cv1") and hasattr(c21, "cv2") and c21.cv1.conv.weight.shape == (64, 96, 1, 1):
                with torch.no_grad():
                    c21.cv1.conv.weight.zero_()
                    for j in range(32):
                        c21.cv1.conv.weight[j, 32 + j, 0, 0] = 1.0
                        c21.cv1.conv.weight[32 + j, 64 + j, 0, 0] = 1.0
                    c21.cv1.bn.weight.fill_(1.0)
                    c21.cv1.bn.bias.fill_(3.0)
                    c21.cv1.bn.running_mean.fill_(0.0)
                    c21.cv1.bn.running_var.fill_(1.0)
                    for m in c21.m:
                        m.cv2.bn.weight.fill_(0.0)
                        m.cv2.bn.bias.fill_(0.0)
                    c21.cv2.conv.weight.zero_()
                    for j in range(32):
                        c21.cv2.conv.weight[j, j, 0, 0] = 1.0
                        c21.cv2.conv.weight[32 + j, 32 + j, 0, 0] = 1.0
                    c21.cv2.bn.weight.fill_(1.0)
                    c21.cv2.bn.bias.fill_(0.0)
                    c21.cv2.bn.running_mean.fill_(3.0)
                    c21.cv2.bn.running_var.fill_(1.0)

        # 3. Detect head surgery (cv2 box DFL + lossless cv3 cls subset)
        pt_det = pt_seq[-1]
        tgt_det = tgt_seq[-1]
        if hasattr(pt_det, "cv2") and hasattr(tgt_det, "cv2") and hasattr(pt_det, "cv3") and hasattr(tgt_det, "cv3"):
            scale_pairs = (
                [(0, 0), (0, 1), (1, 2), (2, 3)]
                if (len(tgt_det.cv2) == 4 and len(pt_det.cv2) == 3)
                else [(i, i) for i in range(min(len(pt_det.cv2), len(tgt_det.cv2)))]
            )

            # Determine COCO class indices matching target_names
            coco_sel = []
            valid_map = True
            for cid in range(int(tgt_det.nc)):
                cname = str(target_names.get(cid, "")).lower().strip()
                if cname in coco_name_to_idx:
                    coco_sel.append(coco_name_to_idx[cname])
                else:
                    valid_map = False
                    break

            # Widen tgt Detect.cv3 to match COCO c3 width (e.g. 80) for lossless feature transfer
            if valid_map and len(pt_det.cv3) > 0:
                pt_c3 = int(pt_det.cv3[0][0].conv.weight.shape[0])
                apply_detect_cls_width(yolo_obj.model, pt_c3)

            with torch.no_grad():
                for src_h, tgt_h in scale_pairs:
                    # 3a. Box regression branch cv2
                    s_cv2, t_cv2 = pt_det.cv2[src_h], tgt_det.cv2[tgt_h]
                    for li in range(min(len(s_cv2), len(t_cv2))):
                        s_l, t_l = s_cv2[li], t_cv2[li]
                        if li == 0 and hasattr(s_l, "conv") and hasattr(t_l, "conv") and s_l.conv.weight.shape != t_l.conv.weight.shape:
                            sw = s_l.conv.weight  # (64, 64, 3, 3) -> (64, 32, 3, 3) for P2
                            tw = t_l.conv.weight
                            if sw.shape[0] == tw.shape[0] and sw.shape[1] == 2 * tw.shape[1]:
                                tw.copy_(sw[:, 0::2] + sw[:, 1::2])
                                copied_tensors += 1
                            copied_tensors += _copy_module_exact(s_l.bn, t_l.bn)
                        else:
                            copied_tensors += _copy_module_exact(s_l, t_l)

                    # 3b. Classification branch cv3 via saliency channel preservation
                    if not valid_map:
                        continue
                    s_cv3, t_cv3 = pt_det.cv3[src_h], tgt_det.cv3[tgt_h]
                    s_w2 = s_cv3[2].weight  # (80, c_pt, 1, 1)
                    c_tgt = t_cv3[0].conv.weight.shape[0]
                    c_pt = s_cv3[0].conv.weight.shape[0]

                    if c_tgt == c_pt:
                        idx = torch.arange(c_pt)
                    else:
                        # Rank existing channels by L2 contribution to the selected COCO classes
                        sub_cls_w = s_w2[coco_sel, :, 0, 0]  # (7, c_pt)
                        ch_score = torch.linalg.norm(sub_cls_w, dim=0) + 0.1 * torch.linalg.norm(
                            s_cv3[1].conv.weight[:, :, :, :].flatten(1), dim=1
                        )
                        _, idx = torch.topk(ch_score, k=min(c_tgt, c_pt), sorted=True)
                        idx, _ = torch.sort(idx)

                    # Layer 0: in -> c_tgt
                    sw0 = s_cv3[0].conv.weight[idx]
                    tw0 = t_cv3[0].conv.weight
                    if sw0.shape == tw0.shape:
                        tw0.copy_(sw0)
                        copied_tensors += 1
                    elif sw0.shape[1] == 2 * tw0.shape[1] and sw0.shape[0] == tw0.shape[0]:
                        tw0.copy_(sw0[:, 0::2] + sw0[:, 1::2])
                        copied_tensors += 1
                    for attr in ("weight", "bias", "running_mean", "running_var"):
                        getattr(t_cv3[0].bn, attr).copy_(getattr(s_cv3[0].bn, attr)[idx])
                        copied_tensors += 1

                    # Layer 1: c_tgt -> c_tgt
                    t_cv3[1].conv.weight.copy_(s_cv3[1].conv.weight[idx][:, idx])
                    copied_tensors += 1
                    for attr in ("weight", "bias", "running_mean", "running_var"):
                        getattr(t_cv3[1].bn, attr).copy_(getattr(s_cv3[1].bn, attr)[idx])
                        copied_tensors += 1

                    # Layer 2: c_tgt -> 7 target classes
                    t_cv3[2].weight.copy_(s_cv3[2].weight[coco_sel][:, idx])
                    if s_cv3[2].bias is not None and t_cv3[2].bias is not None:
                        t_cv3[2].bias.copy_(s_cv3[2].bias[coco_sel])
                    copied_tensors += 2

        print(f"[JointDATrainer] COCO Weight Surgery complete from {Path(pretrained_path).name} ({copied_tensors} tensors mapped for nc={tgt_det.nc}).")

    def train(self, epochs: int = None, batch_size: int = None, lr: float = None) -> dict:
        if epochs is not None:
            self.epochs = int(epochs)
        if batch_size is not None:
            self.batch_size = int(batch_size)
        if lr is not None:
            self.lr = float(lr)

        torch.manual_seed(self.seed)
        if self.device.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        
        # Resolve dataset directories from data_yaml if present
        train_imgs = self.root / "data" / "processed" / "images" / "train"
        train_lbls = self.root / "data" / "processed" / "labels" / "train"
        
        target_nc = 7
        target_names = {
            0: "person", 1: "bicycle", 2: "car",
            3: "motorcycle", 4: "bus", 5: "train", 6: "truck",
        }
        if self.data_yaml and Path(self.data_yaml).exists():
            try:
                import yaml
                with open(self.data_yaml, "r", encoding="utf-8") as yf:
                    ydata = yaml.safe_load(yf) or {}
                if ydata.get("nc"):
                    target_nc = int(ydata["nc"])
                raw_names = ydata.get("names")
                if isinstance(raw_names, list):
                    target_names = {i: str(n) for i, n in enumerate(raw_names)}
                elif isinstance(raw_names, dict):
                    target_names = {int(k): str(v) for k, v in raw_names.items()}
                base_p = Path(ydata.get("path", self.root / "data" / "processed"))
                if not base_p.is_absolute():
                    base_p = self.root / base_p
                if "train" in ydata:
                    custom_train = base_p / ydata["train"] if not Path(ydata["train"]).is_absolute() else Path(ydata["train"])
                    if custom_train.exists():
                        train_imgs = custom_train
                        if custom_train.is_file():
                            train_lbls = base_p / "labels" / "train"
                        else:
                            train_lbls = Path(str(custom_train).replace("images", "labels"))
            except Exception as e:
                print(f"[JointDATrainer] Warning parsing {self.data_yaml}: {e}")
        
        if not train_imgs.exists():
            status = {"status": "NOT_RUN", "reason": f"Training data not found at {train_imgs}"}
            with open(self.results_dir / "training_summary.json", "w") as f:
                json.dump(status, f)
            return status

        dataset = WeatherDataset(str(train_imgs), str(train_lbls), self.image_size, augment=self.augmentation_enabled)
        if len(dataset) == 0:
            return {"status": "NOT_RUN", "reason": "Dataset empty"}

        # Ensure domain classifier covers all domain label indices present in dataset (e.g., night=5)
        raw_labels = dataset.get_domain_labels()
        max_dom_label = max((lbl for lbl in raw_labels if lbl >= 0), default=0)
        effective_num_domains = max(self.num_domains, int(max_dom_label) + 1)

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            drop_last=True,
            num_workers=self.num_workers,
            persistent_workers=(self.num_workers > 0),
        )

        # Build Research Model (YOLO with target_nc classes + SPD-Conv + Adaptive Fusion)
        yolo = YOLO(self.model_spec)
        if getattr(yolo.model.model[-1], "nc", None) != target_nc and hasattr(yolo.model, "yaml"):
            from ultralytics.nn.tasks import DetectionModel
            ycfg = dict(yolo.model.yaml)
            ycfg["nc"] = target_nc
            yolo.model = DetectionModel(ycfg, ch=3, nc=target_nc, verbose=False)
        yolo.model.names = target_names

        if self.pretrained_weights:
            base_name = Path(self.model_spec).stem.replace("-p2", "") + ".pt"
            pretrained_candidate = self.root / base_name
            if not pretrained_candidate.exists():
                pretrained_candidate = self.root / "yolov8n.pt"
            if pretrained_candidate.exists():
                try:
                    self._transfer_coco_pretrained(yolo, str(pretrained_candidate), target_names)
                except Exception as exc:
                    print(f"[JointDATrainer] Pretrained transfer fallback ({exc})")
                    try:
                        yolo.load(str(pretrained_candidate))
                    except Exception:
                        pass

        research_model = ResearchDetector(
            yolo,
            fusion_type=self.fusion_type,
            spd_conv_enabled=self.spd_enabled,
            spd_stages=self.spd_stages,
        )
        # Optional warm-resume from an existing research checkpoint
        resume_from = getattr(self, "resume_from", None)
        if resume_from and Path(resume_from).exists():
            try:
                ckpt_prev = torch.load(str(resume_from), map_location="cpu", weights_only=False)
                if isinstance(ckpt_prev, dict) and ckpt_prev.get("detect_c3"):
                    apply_detect_cls_width(research_model.yolo_nn, int(ckpt_prev["detect_c3"]))
                if isinstance(ckpt_prev, dict) and "state_dict" in ckpt_prev:
                    research_model.load_compatible_state_dict(ckpt_prev["state_dict"])
                    print(f"[JointDATrainer] Resumed compatible weights from {resume_from}")
            except Exception as exc:
                print(f"[JointDATrainer] Resume skipped ({exc})")
        research_model.to(self.device)

        # Dynamically probe P3-neck channel dimension for the DomainClassifier
        from ml.models.yolov8_p2 import P2BackboneFeatureExtractor
        probe = P2BackboneFeatureExtractor(yolo)
        probe.register()
        da_in = 64
        try:
            research_model.eval()
            with torch.no_grad():
                _ = yolo.model(torch.zeros(1, 3, 128, 128, device=self.device))
            if probe.has_features():
                da_in = int(probe.p3_features.shape[1])
        finally:
            probe.remove()
            probe.clear()
        research_model.train()

        da_wrapper = DomainAdversarialWrapper(yolo, num_domains=effective_num_domains, da_in_features=da_in)
        da_wrapper.domain_cls.to(self.device)
        
        # Criterion: scale-aware loss if enabled
        if HAS_V8_LOSS:
            from ultralytics.cfg import get_cfg
            yolo.model.args = get_cfg()
            if self.scale_aware_loss and self.scale_loss_alpha > 0:
                criterion = build_scale_aware_detection_loss(yolo.model, alpha=self.scale_loss_alpha)
            else:
                criterion = v8DetectionLoss(yolo.model)
        else:
            raise RuntimeError("Could not import v8DetectionLoss")
            
        # Differential LRs: 2.5x higher LR for newly initialized SPD-Conv / P2 / Fusion / GRL layers
        # than COCO-pretrained backbone/neck/head weights, plus linear warmup -> cosine decay.
        new_prefixes = ("fusion_module.",)
        new_seq_idxs = {f"yolo_nn.model.{i}." for i in list(self.spd_stages) + [16, 17, 18, 19, 20, 21]}
        new_params, pre_params = [], []
        for pname, p in research_model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith(new_prefixes) or any(pname.startswith(px) for px in new_seq_idxs):
                new_params.append(p)
            else:
                pre_params.append(p)
        for p in da_wrapper.domain_cls.parameters():
            if p.requires_grad:
                new_params.append(p)

        all_params = pre_params + new_params
        param_groups = [
            {"params": pre_params, "lr": self.lr, "weight_decay": 1e-4},
            {"params": new_params, "lr": self.lr * 2.5, "weight_decay": 1e-4},
        ] if pre_params and new_params else [{"params": all_params, "lr": self.lr, "weight_decay": 1e-4}]
        optimizer = torch.optim.AdamW(param_groups)
        total_steps = max(1, self.epochs * len(loader))
        warmup_steps = min(250, max(10, int(0.08 * total_steps)))

        def _lr_lambda(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return 0.15 + 0.85 * (cur_step / float(max(1, warmup_steps)))
            progress = (cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return max(0.05, cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        step = 0
        epoch_history = []
        t_train_start = time.time()
        best_det_loss = float("inf")
        best_pt_path = self.results_dir / "checkpoints" / "best.pt"
        last_pt_path = self.results_dir / "checkpoints" / "last.pt"

        def _save_ckpt(path_obj: Path, extra: dict = None) -> None:
            det_mod = research_model._find_detect_layer()
            det_c3 = int(det_mod.cv3[0][0].conv.weight.shape[0]) if hasattr(det_mod, "cv3") else None
            payload = {
                "model_spec": self.model_spec,
                "nc": target_nc,
                "names": target_names,
                "detect_c3": det_c3,
                "bifpn_enabled": (self.fusion_type not in ("none", "", None, False)),
                "fusion_type": self.fusion_type,
                "spd_conv_enabled": self.spd_enabled,
                "spd_stages": self.spd_stages,
                "scale_aware_loss": self.scale_aware_loss,
                "scale_loss_alpha": self.scale_loss_alpha,
                "state_dict": research_model.state_dict(),
            }
            if extra:
                payload.update(extra)
            torch.save(payload, path_obj)

        for epoch in range(self.epochs):
            t_ep = time.time()
            ep_det_loss = 0.0
            ep_dom_loss = 0.0
            ep_batches = 0

            for batch in loader:
                batch_dev = {k: v.to(self.device) for k, v in batch.items()}

                # 1. Forward
                da_wrapper._extractor.clear()
                preds = research_model(batch_dev["img"])
                p3_features = da_wrapper._extractor.p3_features

                # 2. Detection loss (scale-aware)
                det_loss, _ = criterion(preds, batch_dev)
                det_scalar = det_loss.sum()

                # 3. Domain loss
                lam = compute_lambda(step / total_steps, self.grl_gamma)
                da_wrapper.set_lambda(lam)

                valid_mask = batch_dev["domain_labels"] >= 0
                if p3_features is not None and valid_mask.any():
                    domain_logits = da_wrapper.domain_cls(p3_features[valid_mask])
                    domain_loss = F.cross_entropy(domain_logits, batch_dev["domain_labels"][valid_mask])
                else:
                    domain_loss = torch.tensor(0.0, device=self.device)

                # 4. Joint loss
                total_loss = det_scalar + lam * self.da_weight * domain_loss

                # 5. Backward, Gradient Clipping & Step
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)
                optimizer.step()
                scheduler.step()

                step += 1
                ep_batches += 1
                ep_det_loss += float(det_scalar.detach().item())
                ep_dom_loss += float(domain_loss.detach().item())
                if ep_batches % 50 == 0 or ep_batches == len(loader):
                    print(
                        f"  [Epoch {epoch+1}/{self.epochs}] Step {ep_batches}/{len(loader)} | "
                        f"det_loss={ep_det_loss/ep_batches:.4f} dom_loss={ep_dom_loss/ep_batches:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.6f} elapsed={time.time()-t_ep:.1f}s",
                        flush=True,
                    )

            mean_ep_det = round(ep_det_loss / max(1, ep_batches), 4)
            epoch_history.append({
                "epoch": epoch + 1,
                "det_loss": mean_ep_det,
                "dom_loss": round(ep_dom_loss / max(1, ep_batches), 4),
                "elapsed_s": round(time.time() - t_ep, 2),
            })

            # Save per-epoch last.pt & best.pt safely
            _save_ckpt(last_pt_path, {"epoch": epoch + 1, "det_loss": mean_ep_det})
            if mean_ep_det <= best_det_loss:
                best_det_loss = mean_ep_det
                _save_ckpt(best_pt_path, {"epoch": epoch + 1, "det_loss": mean_ep_det})
                if self.export_weights:
                    weights_dir = self.root / "weights"
                    weights_dir.mkdir(parents=True, exist_ok=True)
                    _save_ckpt(weights_dir / "proposed_spd_p2_adaptive.pt", {"epoch": epoch + 1, "det_loss": mean_ep_det})

        train_elapsed_s = round(time.time() - t_train_start, 2)

        da_wrapper.cleanup()
        if getattr(research_model, "_hook_handle", None) is not None:
            research_model._hook_handle.remove()

        # Ensure final weights are saved
        if not best_pt_path.exists():
            _save_ckpt(best_pt_path)
            if self.export_weights:
                weights_dir = self.root / "weights"
                weights_dir.mkdir(parents=True, exist_ok=True)
                _save_ckpt(weights_dir / "proposed_spd_p2_adaptive.pt")
        print(f"[JointDATrainer] Best checkpoint saved to: {best_pt_path} (best_det_loss={best_det_loss:.4f})")
        
        status = {
            "status": "COMPLETED",
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "image_size": self.image_size,
            "steps": step,
            "elapsed_s": train_elapsed_s,
            "epoch_history": epoch_history,
            "checkpoint_path": str(best_pt_path),
            "model_spec": self.model_spec,
            "spd_conv_enabled": self.spd_enabled,
            "fusion_type": self.fusion_type,
            "scale_aware_loss": self.scale_aware_loss,
        }
        with open(self.results_dir / "training_summary.json", "w") as f:
            json.dump(status, f, indent=2)
            
        return status

    @classmethod
    def run_smoke_test(cls):
        """Runs a 3-step synthetic smoke test to verify gradient flow with all modules."""
        import tempfile
        import time
        with tempfile.TemporaryDirectory() as d:
            _trainer = cls(
                experiment_name=f"smoke_test_{int(time.time())}",
                model_spec="yolov8n-p2.yaml",
                config_overrides={
                    "epochs": 1,
                    "batch_size": 2,
                    "image_size": 128,
                    "results_dir_override": str(Path(d) / "smoke"),
                },
            )
            
            yolo = YOLO("yolov8n-p2.yaml")
            research_model = ResearchDetector(
                yolo,
                fusion_type="adaptive",
                spd_conv_enabled=True,
                spd_stages=[1, 3],
            )
            
            from ml.training.da_trainer import DomainAdversarialWrapper
            da_wrapper = DomainAdversarialWrapper(yolo, num_domains=5, da_in_features=64)
            
            optimizer = torch.optim.Adam(
                list(research_model.parameters()) + list(da_wrapper.domain_cls.parameters()), 
                lr=0.01
            )
            
            # Synthetic batch
            batch = {
                "img": torch.randn(2, 3, 128, 128),
                "bboxes": torch.tensor([[0.5, 0.5, 0.05, 0.05], [0.4, 0.4, 0.2, 0.2]]),
                "cls": torch.tensor([[0], [1]]),
                "batch_idx": torch.tensor([0, 1]),
                "domain_labels": torch.tensor([0, 1])
            }
            
            if HAS_V8_LOSS:
                from ultralytics.cfg import get_cfg
                yolo.model.args = get_cfg()
                criterion = build_scale_aware_detection_loss(yolo.model, alpha=0.15)
            else:
                criterion = lambda p, b: (sum(x.sum() for x in p.values() if isinstance(x, torch.Tensor)), None) if isinstance(p, dict) else (sum(x.sum() for x in p if isinstance(x, torch.Tensor)), None)
            
            bb_param = next(yolo.model.model[0].parameters()).clone()
            dc_param = next(da_wrapper.domain_cls.parameters()).clone()
            bf_param = next(research_model.fusion_module.parameters()).clone()
            
            for _ in range(3):
                da_wrapper._extractor.clear()
                preds = research_model(batch["img"])
                
                det_loss = criterion(preds, batch)[0] if HAS_V8_LOSS else criterion(preds, batch)[0]
                
                domain_logits = da_wrapper.domain_cls(da_wrapper._extractor.p3_features)
                domain_loss = F.cross_entropy(domain_logits, batch["domain_labels"])
                
                total_loss = (det_loss + 1.0 * domain_loss).sum()
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
            # Verify parameters changed
            bb_changed = not torch.allclose(bb_param, next(yolo.model.model[0].parameters()))
            dc_changed = not torch.allclose(dc_param, next(da_wrapper.domain_cls.parameters()))
            bf_changed = not torch.allclose(bf_param, next(research_model.fusion_module.parameters()))
            
            return {
                "smoke_pass": bb_changed and dc_changed and bf_changed,
                "bb_changed": bb_changed,
                "dc_changed": dc_changed,
                "bf_changed": bf_changed,
                "bifpn_ran": research_model.bifpn_ran,
                "spd_conv_enabled": research_model.spd_conv_enabled,
            }
