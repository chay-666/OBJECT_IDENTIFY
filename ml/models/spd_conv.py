"""
Space-to-Depth Convolution (SPD-Conv) for Tiny Object Feature Preservation.

Reference:
    Sunkara R., Luo T., "No More Strided Convolutions or Pooling: A New CNN
    Building Block for Low-Resolution Images and Small Objects", ECMR 2022.

Architecture:
    Input: [B, C_in, H, W]
    -> Space-to-Depth rearrangement: slices 2x2 spatial neighborhoods into channels
       [B, 4*C_in, H/2, W/2]
    -> Non-strided Conv2d (k=3, s=1, p=1):
       [B, C_out, H/2, W/2]
    -> BatchNorm2d -> SiLU activation.

This replaces lossy stride-2 convolutions in the backbone, preserving 100% of fine-grained
sub-pixel spatial information crucial for tiny objects (< 16x16 pixels).
"""
from __future__ import annotations

import math
from typing import Optional, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpaceToDepth(nn.Module):
    """
    Rearranges blocks of spatial data into channel depth.
    Equivalent to pixel unshuffle with block_size=2.
    
    Transforms:
        [B, C, H, W] -> [B, C * (block_size^2), H // block_size, W // block_size]
    
    Safely handles odd dimensions by applying replication padding on the bottom/right.
    """
    def __init__(self, block_size: int = 2):
        super().__init__()
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bs = self.block_size

        # Handle odd dimensions gracefully with replicate padding
        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            h, w = x.shape[2], x.shape[3]

        # Space-to-depth via sub-grid slicing
        sub_tensors = [
            x[:, :, i::bs, j::bs]
            for i in range(bs)
            for j in range(bs)
        ]
        return torch.cat(sub_tensors, dim=1)


class SPDConv(nn.Module):
    """
    SPD-Conv: Space-to-Depth Convolution block.
    
    Replaces stride-2 convolution with SpaceToDepth + stride-1 Conv.
    Maintains the same input/output spatial downsampling (factor of 2)
    without dropping 75% of spatial feature points.
    
    Args:
        c1: Number of input channels
        c2: Number of output channels
        k: Kernel size (default 3)
        s: Stride for convolution (always 1 for SPD-Conv)
        p: Padding (default k // 2)
        g: Groups
        act: Activation (default True -> SiLU)
        block_size: Spatial downsampling block size (default 2)
    """
    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        act: Union[bool, nn.Module] = True,
        block_size: int = 2,
    ):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.block_size = block_size
        self.spd = SpaceToDepth(block_size=block_size)

        in_channels = c1 * (block_size ** 2)
        pad = (k // 2) if p is None else p

        self.conv = nn.Conv2d(
            in_channels,
            c2,
            kernel_size=k,
            stride=1,  # Non-strided to retain all rearranged features
            padding=pad,
            groups=g,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
            x: (B, c1, H, W)
            spd(x): (B, 4*c1, H/2, W/2)
            conv: (B, c2, H/2, W/2)
        """
        return self.act(self.bn(self.conv(self.spd(x))))

    def init_from_conv(self, standard_conv: nn.Conv2d):
        """
        Initializes SPDConv weights from a standard strided Conv2d layer.
        Replicates the original weights across the 4 space-to-depth channels
        with appropriate scaling to preserve activation magnitude.
        """
        with torch.no_grad():
            orig_w = standard_conv.weight.data  # (c2, c1, k, k)
            bs2 = self.block_size ** 2
            # Replicate along channel dimension divided by bs2
            replicated = orig_w.repeat(1, bs2, 1, 1) / float(bs2)
            self.conv.weight.copy_(replicated)


def replace_stride2_conv_with_spd(
    model: nn.Module,
    layer_indices: List[int] = [1, 3],
) -> List[int]:
    """
    Replaces stride-2 Conv2d layers in a YOLO backbone with SPDConv blocks.
    
    Args:
        model: YOLO PyTorch model (e.g. yolo.model.model)
        layer_indices: List of layer indices to replace (default: [1, 3] for P2 & P3 downsampling)
        
    Returns:
        List of successfully replaced layer indices.
    """
    replaced = []
    seq = model if isinstance(model, (nn.Sequential, nn.ModuleList)) else getattr(model, "model", None)
    if seq is None:
        return replaced

    for idx in layer_indices:
        if idx >= len(seq):
            continue
        layer = seq[idx]
        
        # Check if layer is an Ultralytics Conv module
        if hasattr(layer, "conv") and hasattr(layer, "bn"):
            c_layer = layer.conv
            if isinstance(c_layer, nn.Conv2d) and c_layer.stride == (2, 2):
                c1 = c_layer.in_channels
                c2 = c_layer.out_channels
                k = c_layer.kernel_size[0]
                act_fn = getattr(layer, "act", nn.SiLU(inplace=True))

                spd_block = SPDConv(c1=c1, c2=c2, k=k, s=1, act=act_fn)
                # Transfer weights
                try:
                    spd_block.init_from_conv(c_layer)
                    spd_block.bn.load_state_dict(layer.bn.state_dict())
                except Exception:
                    pass

                # Preserve Ultralytics metadata attributes
                for attr in ("i", "f", "type"):
                    if hasattr(layer, attr):
                        setattr(spd_block, attr, getattr(layer, attr))

                seq[idx] = spd_block
                replaced.append(idx)

    return replaced
