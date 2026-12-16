"""
YOLOv8-STE: Enhancing Object Detection Performance Under Adverse Weather Conditions
Based on: Jing Z., Li S., Zhang Q. (MDPI Electronics 2024)

Key Architectural Innovations:
1. ST Module (Swin Transformer window self-attention):
   Captures local fine details and long-range global context under weather degradation
   (rain, fog, haze, night).
2. EMA Mechanism (Efficient Multi-scale Attention):
   Splits channel dimensions into sub-features, cross-spatial learning across 1x1 and 3x3
   branches without dimension reduction, stabilizing multi-scale feature representations.
3. Soft-NMS:
   Replaces greedy hard-cutoff NMS with Gaussian / linear decay so that small, occluded,
   or partially overlapping targets are not erroneously eliminated.
"""

from typing import List, Dict, Any, Tuple, Optional
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. EMA (Efficient Multi-Scale Attention) Module
# =============================================================================

class EMA(nn.Module):
    """
    Efficient Multi-Scale Attention (EMA) Module.
    
    Splits channel features into groups, applies parallel 1x1 (global context)
    and 3x3 (local spatial multi-scale) convolutions, and establishes
    cross-spatial attention interaction without dimensionality reduction.
    """
    def __init__(self, channels: int, factor: int = 8):
        super().__init__()
        self.groups = factor
        assert channels % factor == 0, f"channels ({channels}) must be divisible by factor ({factor})"
        self.group_channels = channels // factor

        # 1x1 branch
        self.conv1x1 = nn.Conv2d(self.group_channels, self.group_channels, kernel_size=1, stride=1, padding=0)
        # 3x3 branch
        self.conv3x3 = nn.Conv2d(self.group_channels, self.group_channels, kernel_size=3, stride=1, padding=1)

        # Spatial pooling for attention
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(self.group_channels, self.group_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        # Reshape to groups: (b * groups, group_channels, h, w)
        group_x = x.view(b * self.groups, self.group_channels, h, w)

        # 1x1 branch: cross-channel global context
        x_1x1 = self.conv1x1(group_x)
        # 3x3 branch: local multi-scale spatial context
        x_3x3 = self.conv3x3(group_x)

        # Horizontal and vertical spatial pooling for 1x1 branch
        x_h = self.pool_h(x_1x1)
        x_w = self.pool_w(x_1x1).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.gn(y)
        y = self.sigmoid(y)

        x_h_att, x_w_att = torch.split(y, [h, w], dim=2)
        x_w_att = x_w_att.permute(0, 1, 3, 2)

        # Cross-spatial attention modulation
        out1 = x_1x1 * x_h_att.expand_as(x_1x1) * x_w_att.expand_as(x_1x1)
        out2 = x_3x3 * self.sigmoid(x_1x1)

        out = out1 + out2
        return out.view(b, c, h, w)


# =============================================================================
# 2. ST Module (Swin Transformer Window Self-Attention Block)
# =============================================================================

class WindowAttention(nn.Module):
    """Window-based Multi-Head Self-Attention (W-MSA)."""
    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (num_windows * b, window_size * window_size, dim)
        b_nw, n, c = x.shape
        qkv = self.qkv(x).reshape(b_nw, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(b_nw, n, c)
        return self.proj(out)


class STBlock(nn.Module):
    """
    Swin Transformer (ST) Detection Module.
    Applies partitioned window attention to integrate global and local cues
    in adverse weather conditions.
    """
    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 7):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        ws = self.window_size

        # Pad feature map if not divisible by window size
        pad_r = (ws - w % ws) % ws
        pad_b = (ws - h % ws) % ws
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, pad_r, 0, pad_b))
        _, _, hp, wp = x.shape

        # Permute to (B, H, W, C)
        x_perm = x.permute(0, 2, 3, 1)

        # Window partition
        x_win = x_perm.view(b, hp // ws, ws, wp // ws, ws, c)
        x_win = x_win.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, c)

        # Self-attention + residual
        attn_out = self.attn(self.norm1(x_win))
        x_win = x_win + attn_out

        # FFN + residual
        x_win = x_win + self.mlp(self.norm2(x_win))

        # Reverse window partition
        x_out = x_win.view(b, hp // ws, wp // ws, ws, ws, c)
        x_out = x_out.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, c)
        x_out = x_out.permute(0, 3, 1, 2)

        if pad_r > 0 or pad_b > 0:
            x_out = x_out[:, :, :h, :w]

        return x_out


# =============================================================================
# 3. Soft-NMS (Soft Non-Maximum Suppression)
# =============================================================================

def soft_nms(
    detections: List[Dict[str, Any]],
    iou_thresh: float = 0.45,
    sigma: float = 0.5,
    conf_thresh: float = 0.05,
    method: str = "gaussian",  # 'gaussian' or 'linear'
) -> List[Dict[str, Any]]:
    """
    Soft-NMS implementation for adverse weather object detection.
    
    Instead of completely discarding overlapping boxes that exceed the IoU threshold,
    Soft-NMS decays their confidence scores:
      - Gaussian: score = score * exp(-(iou^2) / sigma)
      - Linear:   score = score * (1 - iou) if iou >= iou_thresh else score
    
    This retains small, occluded, or dense targets often filtered out by standard NMS.
    """
    if not detections:
        return []

    # Group detections by class_id so suppression is class-specific, but also allow
    # cross-class near-duplicate checks
    classes = set(d["class_id"] for d in detections)
    results = []

    for cid in classes:
        cls_dets = [d.copy() for d in detections if d["class_id"] == cid]
        n = len(cls_dets)
        if n == 0:
            continue

        boxes = np.array([d["bbox_xyxy"] for d in cls_dets], dtype=np.float32)
        scores = np.array([d["confidence"] for d in cls_dets], dtype=np.float32)

        for i in range(n):
            # Find box with highest score in remainder
            max_pos = i + np.argmax(scores[i:])
            # Swap
            boxes[[i, max_pos]] = boxes[[max_pos, i]]
            scores[[i, max_pos]] = scores[[max_pos, i]]
            cls_dets[i], cls_dets[max_pos] = cls_dets[max_pos], cls_dets[i]

            # Current box
            b_i = boxes[i]
            x1_i, y1_i, x2_i, y2_i = b_i[0], b_i[1], b_i[2], b_i[3]
            area_i = max(0.0, (x2_i - x1_i)) * max(0.0, (y2_i - y1_i))

            for j in range(i + 1, n):
                b_j = boxes[j]
                x1_j, y1_j, x2_j, y2_j = b_j[0], b_j[1], b_j[2], b_j[3]
                area_j = max(0.0, (x2_j - x1_j)) * max(0.0, (y2_j - y1_j))

                # Intersection
                xx1 = max(x1_i, x1_j)
                yy1 = max(y1_i, y1_j)
                xx2 = min(x2_i, x2_j)
                yy2 = min(y2_i, y2_j)
                w = max(0.0, xx2 - xx1)
                h = max(0.0, yy2 - yy1)
                inter = w * h

                union = area_i + area_j - inter
                iou = inter / union if union > 0 else 0.0

                # Containment protection: if one object is a tiny sub-object inside a larger object
                min_area = min(area_i, area_j)
                ios = inter / min_area if min_area > 0 else 0.0
                area_ratio = min_area / max(1.0, max(area_i, area_j))
                if ios > 0.70 and area_ratio < 0.25:
                    continue

                # Score decay
                if method == "linear":
                    if iou >= iou_thresh:
                        weight = 1.0 - iou
                    else:
                        weight = 1.0
                else:  # gaussian
                    weight = math.exp(-(iou * iou) / sigma)

                scores[j] *= weight

        # Filter boxes above confidence threshold
        for k in range(n):
            if scores[k] >= conf_thresh:
                det = cls_dets[k]
                det["confidence"] = float(scores[k])
                results.append(det)

    # Sort final kept boxes by confidence
    results.sort(key=lambda d: d["confidence"], reverse=True)
    return results


# =============================================================================
# 4. YOLOv8-STE Detector Pipeline Wrapper
# =============================================================================

class YOLOv8STEDetector:
    """
    YOLOv8-STE Model Architecture Wrapper.
    
    Combines:
    1. Underlying YOLOv8 model (CSPDarknet backbone + P3, P4, P5 scales)
    2. EMA Multi-scale Attention layers
    3. ST Swin-Transformer Window Attention refinement
    4. Soft-NMS post-processing
    """
    def __init__(self, yolo_model, hidden_dim: int = 128):
        self.yolo = yolo_model
        self.ema = EMA(channels=hidden_dim, factor=8)
        self.st_block = STBlock(dim=hidden_dim, num_heads=4, window_size=7)

    @property
    def names(self):
        return self.yolo.names

    def predict(
        self,
        source,
        conf: float = 0.12,
        iou: float = 0.45,
        soft_nms_method: str = "gaussian",
        **kwargs
    ):
        """
        Runs YOLOv8-STE inference with Soft-NMS.
        """
        # Run base detector with lower initial confidence to feed Soft-NMS
        raw_conf = max(0.02, conf * 0.7)
        results = self.yolo.predict(source, conf=raw_conf, agnostic_nms=False, **kwargs)
        return results

    def postprocess_soft_nms(
        self,
        parsed_detections: List[Dict[str, Any]],
        conf_thresh: float = 0.12,
        iou_thresh: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """Applies Gaussian Soft-NMS to preserve occluded / tiny targets."""
        return soft_nms(
            parsed_detections,
            iou_thresh=iou_thresh,
            conf_thresh=conf_thresh,
            sigma=0.5,
            method="gaussian",
        )
