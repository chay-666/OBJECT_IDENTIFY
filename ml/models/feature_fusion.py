"""
Tiny-object-aware multi-scale feature fusion modules.

WeightedBiFPNFusion is the primary implementation:
- Uses learnable scalar weights per feature scale
- Softmax-normalized: always positive, contributions sum to 1
- Lightweight: only N scalar parameters for N feature levels
- Provides a clear research hypothesis (vs. simple concatenation)

Design choices:
- We prefer weighted sum over concatenation to avoid channel explosion.
- We prefer BiFPN-style to attention for simplicity and interpretability.
- The weights are exposed for analysis (what does the model learn to weight
  P2 vs P3 for tiny objects vs larger objects?).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class WeightedBiFPNFusion(nn.Module):
    """
    BiFPN-style weighted feature fusion for N feature maps of different resolutions.

    All features are resized to the resolution of the FIRST (highest-resolution)
    feature map before weighted summation.

    Fusion formula:
        O = sum_i(w_i * resize(F_i)) / sum_i(w_i)

    where w_i = softmax(raw_w_i) so weights are always in (0,1) and sum to 1.

    Args:
        in_channels_list: list of channel counts for each input feature level
                          e.g. [128, 256] for P2+P3 in YOLOv8n
        out_channels: output channel count (default: in_channels_list[0])
    """

    def __init__(self, in_channels_list: List[int], out_channels: int = None):
        super().__init__()
        n = len(in_channels_list)
        if n < 2:
            raise ValueError("WeightedBiFPNFusion requires at least 2 feature maps.")

        out_c = out_channels if out_channels is not None else in_channels_list[0]
        self.out_channels = out_c

        # Project each feature map to out_channels
        self.projections = nn.ModuleList([
            nn.Conv2d(c, out_c, 1, bias=False) for c in in_channels_list
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(out_c) for _ in range(n)])

        # Learnable fusion weights (one per feature level)
        self.raw_weights = nn.Parameter(torch.ones(n))

        # Optional output refinement conv
        self.refine = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    @property
    def fusion_weights(self) -> torch.Tensor:
        """Normalized fusion weights — useful for analysis/logging."""
        return torch.softmax(self.raw_weights, dim=0)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: list of tensors [F0, F1, ...] where F0 is the highest resolution.
                      All are resized to F0's spatial dimensions.
        Returns:
            Fused feature map of shape (B, out_channels, H0, W0)
        """
        assert len(features) == len(self.projections), (
            f"Expected {len(self.projections)} feature maps, got {len(features)}"
        )

        target_h, target_w = features[0].shape[2], features[0].shape[3]
        weights = torch.softmax(self.raw_weights, dim=0)

        out = None
        for i, (feat, proj, bn) in enumerate(zip(features, self.projections, self.bns)):
            # Resize to target resolution if needed
            if feat.shape[2] != target_h or feat.shape[3] != target_w:
                feat = F.interpolate(feat, size=(target_h, target_w),
                                     mode="bilinear", align_corners=False)
            projected = bn(proj(feat))
            weighted  = weights[i] * projected
            out = weighted if out is None else out + weighted

        return self.refine(out)


class GatedFusion(nn.Module):
    """
    Alternative: Gated fusion using a sigmoid gate to modulate how much
    each feature level contributes. Slightly more expressive than weighted sum.

    Kept as an alternative for ablation comparison.
    """

    def __init__(self, in_channels_list: List[int], out_channels: int = None):
        super().__init__()
        out_c = out_channels if out_channels is not None else in_channels_list[0]
        self.out_channels = out_c

        self.projections = nn.ModuleList([
            nn.Conv2d(c, out_c, 1, bias=False) for c in in_channels_list
        ])
        # Gate: takes concatenated features, outputs per-level gates
        n = len(in_channels_list)
        self.gate = nn.Sequential(
            nn.Conv2d(out_c * n, n, 1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        target_h, target_w = features[0].shape[2], features[0].shape[3]
        projected = []
        for feat, proj in zip(features, self.projections):
            if feat.shape[2] != target_h or feat.shape[3] != target_w:
                feat = F.interpolate(feat, size=(target_h, target_w),
                                     mode="bilinear", align_corners=False)
            projected.append(proj(feat))

        gates = self.gate(torch.cat(projected, dim=1))  # (B, N, H, W)
        out   = sum(g.unsqueeze(1) * p for g, p in
                    zip(gates.unbind(dim=1), projected))
        return self.refine(out)


class AdaptiveFeatureFusion(nn.Module):
    """
    Adaptive Multi-Scale Feature Fusion for Tiny Object Detection.

    Combines:
    - Shallow P2 features containing fine spatial details.
    - Upsampled P3 features containing stronger semantic context.

    Uses learnable non-negative fusion weights:
        F = (w1 * Proj_P2(P2) + w2 * Proj_P3(Upsample(P3))) / (w1 + w2 + eps)
    where w_i = Softplus(alpha_i) guarantees strictly positive weights w_i > 0.
    Followed by 3x3 Conv-BN-SiLU spatial refinement.

    Args:
        in_channels_list: list of input channel counts [c_P2, c_P3, ...]
        out_channels: output channels (default: in_channels_list[0])
        eps: numerical stability constant (default: 1e-4)
    """

    def __init__(self, in_channels_list: List[int], out_channels: int = None, eps: float = 1e-4):
        super().__init__()
        n = len(in_channels_list)
        if n < 2:
            raise ValueError("AdaptiveFeatureFusion requires at least 2 feature maps (P2, P3).")

        out_c = out_channels if out_channels is not None else in_channels_list[0]
        self.out_channels = out_c
        self.eps = eps

        # Channel alignment projections
        self.projections = nn.ModuleList([
            nn.Conv2d(c, out_c, kernel_size=1, bias=False) for c in in_channels_list
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(out_c) for _ in range(n)])

        # Learnable fusion parameters (initialized to 1.0)
        self.alphas = nn.Parameter(torch.ones(n))

        # Spatial refinement
        self.refine = nn.Sequential(
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    @property
    def fusion_weights(self) -> torch.Tensor:
        """Normalized fusion weights — exposed for analysis and logging."""
        w = F.softplus(self.alphas)
        return w / (w.sum() + self.eps)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuses shallow P2 and semantic P3 features.
        features: [P2, P3, ...] where P2 is stride-4 (160x160 at 640 input).
        """
        assert len(features) == len(self.projections), (
            f"Expected {len(self.projections)} feature maps, got {len(features)}"
        )

        target_h, target_w = features[0].shape[2], features[0].shape[3]
        w = F.softplus(self.alphas)
        w_sum = w.sum() + self.eps

        fused = None
        for i, (feat, proj, bn) in enumerate(zip(features, self.projections, self.bns)):
            # Spatial alignment: bilinear upsample to P2 resolution
            if feat.shape[2] != target_h or feat.shape[3] != target_w:
                feat = F.interpolate(feat, size=(target_h, target_w),
                                     mode="bilinear", align_corners=False)
            aligned = bn(proj(feat))
            weighted = (w[i] / w_sum) * aligned
            fused = weighted if fused is None else fused + weighted

        return self.refine(fused)


def build_fusion(fusion_type: str, in_channels_list: List[int], out_channels: int = None):
    """Factory function. fusion_type: 'adaptive' | 'weighted_bifpn' | 'gated' | 'none'"""
    ft = str(fusion_type or "none").lower().strip()
    if ft in ("adaptive", "adaptive_fusion", "weighted_bifpn", "bifpn"):
        return AdaptiveFeatureFusion(in_channels_list, out_channels)
    elif ft == "softmax_bifpn":
        return WeightedBiFPNFusion(in_channels_list, out_channels)
    elif ft == "gated":
        return GatedFusion(in_channels_list, out_channels)
    elif ft in ("none", "", "false"):
        return None
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}")
