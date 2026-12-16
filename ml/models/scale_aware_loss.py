"""
Scale-Aware Tiny-Object Detection Loss.

Modifies bounding-box regression loss by weighting positive samples according
to their normalized ground-truth bounding box area:
    w_i = 1.0 + alpha / (sqrt(a_i) + eps)

where:
    a_i = (w_gt * h_gt) / (img_w * img_h) is the normalized ground truth box area
    alpha = configurable scaling factor (default 0.25, 0.0 disables weighting)
    eps = numerical stability constant (default 1e-4)

Weights are clipped to [1.0, max_weight] and normalized across positive samples
to prevent gradient explosion while giving tiny objects the necessary training emphasis.
"""
from __future__ import annotations

import math
from typing import Tuple, Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.loss import BboxLoss, DFLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist


class ScaleAwareBboxLoss(nn.Module):
    """
    Scale-Aware Bounding Box Loss for Tiny Object Detection.
    
    Replaces standard unweighted BboxLoss in v8DetectionLoss.
    Applies size-dependent weighting strictly to positive foreground samples:
        w_i = 1.0 + alpha / (sqrt(a_i) + eps)
    where a_i is normalized bounding-box area.
    """
    def __init__(
        self,
        reg_max: int = 16,
        alpha: float = 0.15,
        eps: float = 1e-4,
        max_weight: float = 15.0,
        normalize_weights: bool = True,
    ):
        super().__init__()
        self.reg_max = reg_max
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.max_weight = float(max_weight)
        self.normalize_weights = normalize_weights
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None

    def compute_scale_weights(
        self,
        target_bboxes: torch.Tensor,
        imgsz: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes scale weights w_i = 1 + alpha / (sqrt(a_i) + eps) for positive samples.
        
        Args:
            target_bboxes: (N_pos, 4) in absolute xyxy format
            imgsz: (2,) tensor containing [height, width]
            
        Returns:
            weights: (N_pos,) tensor of scale weights
        """
        if target_bboxes.numel() == 0:
            return torch.empty(0, device=target_bboxes.device)

        bw = (target_bboxes[:, 2] - target_bboxes[:, 0]).clamp(min=1e-3)
        bh = (target_bboxes[:, 3] - target_bboxes[:, 1]).clamp(min=1e-3)
        img_area = (imgsz[0] * imgsz[1]).clamp(min=1.0)
        norm_area = (bw * bh) / img_area

        if self.alpha <= 0.0:
            return torch.ones_like(norm_area)

        # Scale weight formula
        weights = 1.0 + self.alpha / (torch.sqrt(norm_area) + self.eps)
        weights = torch.clamp(weights, min=1.0, max=self.max_weight)

        # Normalize weights so the gradient scale stays consistent with standard loss
        if self.normalize_weights and weights.numel() > 1:
            mean_w = weights.mean().clamp(min=1e-4)
            weights = weights / mean_w

        return weights

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes scale-weighted IoU (CIoU) and DFL losses.
        """
        if not fg_mask.any():
            return torch.tensor(0.0, device=pred_dist.device), torch.tensor(0.0, device=pred_dist.device)

        base_weight = target_scores[fg_mask].sum(-1, keepdim=True)

        # Compute size-dependent scale weights on foreground samples
        fg_targets = target_bboxes[fg_mask]
        scale_weights = self.compute_scale_weights(fg_targets, imgsz).unsqueeze(-1)
        effective_weight = base_weight * scale_weights

        denom = effective_weight.sum().clamp(min=1e-4)

        # 1. Scale-weighted CIoU loss
        iou = bbox_iou(pred_bboxes[fg_mask], fg_targets, xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * effective_weight).sum() / denom

        # 2. Scale-weighted DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])
                * effective_weight
            ).sum() / denom
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist_norm = pred_dist * stride
            pred_dist_norm[..., 0::2] /= imgsz[1]
            pred_dist_norm[..., 1::2] /= imgsz[0]
            loss_dfl = (
                F.l1_loss(pred_dist_norm[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True)
                * effective_weight
            ).sum() / denom

        return loss_iou, loss_dfl


def build_scale_aware_detection_loss(
    model: nn.Module,
    alpha: float = 0.15,
    max_weight: float = 15.0,
    reg_max: int = 16,
) -> v8DetectionLoss:
    """
    Constructs a v8DetectionLoss with ScaleAwareBboxLoss installed.
    Retains original TaskAlignedAssigner, BCE classification loss, and anchors.
    Ensures model hyperparameters (box, cls, dfl gains) are correctly initialized.
    """
    yolo_model = model if hasattr(model, "stride") else getattr(model, "model", model)
    if not hasattr(yolo_model, "args") or isinstance(yolo_model.args, dict) or yolo_model.args is None:
        try:
            from ultralytics.cfg import get_cfg
            yolo_model.args = get_cfg()
        except Exception:
            pass

    loss_fn = v8DetectionLoss(yolo_model)
    loss_fn.bbox_loss = ScaleAwareBboxLoss(
        reg_max=reg_max,
        alpha=alpha,
        max_weight=max_weight,
    )
    return loss_fn
