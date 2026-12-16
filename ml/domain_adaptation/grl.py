"""
Gradient Reversal Layer (GRL) for domain-adversarial training.

Theory:
  In domain-adversarial neural networks (Ganin et al., 2016), the GRL
  acts as an identity function during forward pass, but negates and scales
  gradients during backward pass. When combined with a domain classifier,
  this forces the backbone to learn features that are INVARIANT to the domain
  (weather condition), because the classification loss pushes features to be
  domain-discriminative, but the GRL reverses those gradients so the backbone
  is pushed in the opposite direction — toward domain-confusion.

  L_total = L_detection - lambda * L_domain

  Lambda schedule (gradual warmup avoids instability at start of training):
  lambda(p) = 2 / (1 + exp(-gamma * p)) - 1

  where:
    p = current_step / total_steps  (normalized training progress, 0→1)
    gamma = sharpness parameter (default 10.0)

  lambda starts at 0 (no domain confusion), ramps to 1.0 at the end.

References:
  Ganin, Y., et al. "Domain-adversarial training of neural networks."
  Journal of Machine Learning Research 17.1 (2016): 2096-2030.
"""
import math
import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """
    Custom autograd function implementing the Gradient Reversal Layer.

    Forward:  identity (passes features through unchanged)
    Backward: negates gradients by factor -lambda_val

    This is the standard DANN implementation.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_val: float) -> torch.Tensor:
        ctx.save_for_backward(torch.tensor(lambda_val))
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (lambda_val,) = ctx.saved_tensors
        return -lambda_val.item() * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer (nn.Module wrapper for GradientReversalFunction).

    Args:
        lambda_val: the gradient reversal strength (0 = no reversal, 1 = full reversal).
                    Typically scheduled from 0 → 1 over training.
                    Can be updated externally by calling set_lambda().
    """

    def __init__(self, lambda_val: float = 1.0):
        super().__init__()
        self._lambda = lambda_val

    def set_lambda(self, lambda_val: float):
        """Update the GRL strength. Called by the trainer on each step."""
        self._lambda = lambda_val

    def get_lambda(self) -> float:
        return self._lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self._lambda)

    def extra_repr(self) -> str:
        return f"lambda={self._lambda:.4f}"


def compute_lambda(p: float, gamma: float = 10.0) -> float:
    """
    Compute the GRL lambda (gradient reversal strength) at normalized
    training progress p in [0, 1].

    Formula: lambda(p) = 2 / (1 + exp(-gamma * p)) - 1

    At p=0:   lambda ≈ 0.0  (no reversal — stable early training)
    At p=0.5: lambda ≈ 0.95 (mostly reversed)
    At p=1.0: lambda ≈ 1.0  (full reversal)

    Args:
        p:     normalized training progress (current_step / total_steps), in [0, 1]
        gamma: controls the ramp steepness (default 10.0 per Ganin et al.)

    Returns:
        float in [0, 1]
    """
    p = max(0.0, min(1.0, p))
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0
