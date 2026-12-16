"""
Domain Classifier for weather-domain adversarial training.

Attached after the Gradient Reversal Layer, this classifier attempts to predict
which weather domain (normal / rain / fog / haze / snow) a feature map came from.
Because the GRL reverses gradients, the backbone is pushed toward domain-invariant
representations — it learns features that make the domain classifier FAIL.

Architecture:
  Input features (P3 feature map from YOLOv8 backbone)
  → AdaptiveAvgPool2d(1)   — global spatial pooling
  → Flatten
  → Linear(in_features, 256) → ReLU → Dropout(0.3)
  → Linear(256, 128) → ReLU
  → Linear(128, num_domains)
  → CrossEntropyLoss

The input feature size is auto-detected from the feature map dimensions.
"""
import torch
import torch.nn as nn
from .grl import GradientReversalLayer


class DomainClassifier(nn.Module):
    """
    Domain discriminator network with integrated Gradient Reversal Layer.

    Usage:
        classifier = DomainClassifier(in_features=256, num_domains=5)
        # During training:
        classifier.set_lambda(current_lambda)  # update GRL strength
        domain_pred = classifier(backbone_features)  # (B, num_domains)
        loss = F.cross_entropy(domain_pred, domain_labels)

    Args:
        in_features:  number of channels in the input feature map
        num_domains:  number of source weather domains (default 5)
        hidden_dim:   hidden layer size (default 256)
        dropout:      dropout rate (default 0.3)
    """

    def __init__(
        self,
        in_features: int,
        num_domains: int = 5,
        hidden_dim:  int = 256,
        dropout:     float = 0.3,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_domains = num_domains

        self.grl = GradientReversalLayer(lambda_val=0.0)  # starts at 0

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_domains),
        )

    def set_lambda(self, lambda_val: float):
        """Update GRL strength. Should be called on every training step."""
        self.grl.set_lambda(lambda_val)

    def get_lambda(self) -> float:
        return self.grl.get_lambda()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: backbone feature map (B, C, H, W) or flat (B, C)
        Returns:
            domain_logits: (B, num_domains)
        """
        if features.dim() == 4:
            features = self.pool(features)  # (B, C, 1, 1)
        reversed_features = self.grl(features)
        return self.classifier(reversed_features)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, num_domains={self.num_domains}, "
                f"grl_lambda={self.grl.get_lambda():.4f}")
