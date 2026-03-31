"""
models.py — Three models for cross-subject motor imagery BCI.

1. EEGNet:            Compact CNN baseline (Lawhern et al., 2018)
2. EEGTransformer:    Conv patch embedding → Transformer encoder
3. DANNTransformer:   EEGTransformer + Gradient Reversal + Domain Discriminator

All models take input shape (batch, n_channels, n_timepoints) = (B, 22, 512).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from config import CFG


# ═══════════════════════════════════════════════════════════════════════════════
# Gradient Reversal Layer (Ganin et al., 2016)
# ═══════════════════════════════════════════════════════════════════════════════

class GradientReversalFn(Function):
    """Reverses gradients during backprop, passes forward unchanged."""

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda_ = 0.0

    def set_lambda(self, lambda_):
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFn.apply(x, self.lambda_)


def dann_lambda_schedule(epoch, n_epochs):
    """
    Progressive λ schedule from Ganin et al.
    Starts near 0, smoothly increases to 1 over training.
    λ = 2 / (1 + exp(-10 * p)) - 1, where p ∈ [0, 1]
    """
    p = epoch / n_epochs
    return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# Model 1: EEGNet (Baseline)
# ═══════════════════════════════════════════════════════════════════════════════

class EEGNet(nn.Module):
    """
    Compact CNN for EEG classification (Lawhern et al., 2018).

    Architecture:
        temporal conv → depthwise spatial conv → separable conv → classifier

    ~2,600 params for 4-class, 22-channel input. Trains in seconds.
    """

    def __init__(self, n_channels=CFG.n_channels, n_timepoints=None,
                 n_classes=CFG.n_classes, F1=CFG.eegnet_F1, D=CFG.eegnet_D,
                 F2=CFG.eegnet_F2, dropout=CFG.eegnet_dropout):
        super().__init__()
        if n_timepoints is None:
            n_timepoints = CFG.n_timepoints

        # Block 1: Temporal + Spatial filtering
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        # Depthwise: each temporal filter gets D spatial filters
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_channels, 1),
                                   groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)

        # Block 2: Separable convolution
        self.separable1 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8),
                                    groups=F1 * D, bias=False)
        self.separable2 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)

        # Calculate flattened size
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_timepoints)
            dummy = self._forward_features(dummy)
            flat_size = dummy.shape[1]

        self.classifier = nn.Linear(flat_size, n_classes)

    def _forward_features(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        # Block 2
        x = self.separable1(x)
        x = self.separable2(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)

        return x.flatten(1)

    def forward(self, x):
        # x: (batch, channels, timepoints) → add conv2d dim
        x = x.unsqueeze(1)  # (batch, 1, channels, timepoints)
        features = self._forward_features(x)
        return self.classifier(features)


# ═══════════════════════════════════════════════════════════════════════════════
# Model 2: EEG Transformer
# ═══════════════════════════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """
    Convert raw EEG into patch embeddings via convolution.

    1. Spatial reduction: (B, C_eeg, T) → (B, embed_dim, T) via 1×1 conv
    2. Temporal patching: (B, embed_dim, T) → (B, n_patches, embed_dim) via strided conv
    """

    def __init__(self, n_channels=CFG.n_channels, patch_size=CFG.tf_patch_size,
                 embed_dim=CFG.tf_embed_dim):
        super().__init__()
        # Spatial mixing: merge EEG channels into embed_dim features
        self.spatial_conv = nn.Conv1d(n_channels, embed_dim, kernel_size=1, bias=False)
        self.spatial_bn = nn.BatchNorm1d(embed_dim)

        # Temporal patching: extract local temporal features
        self.temporal_conv = nn.Conv1d(
            embed_dim, embed_dim,
            kernel_size=patch_size, stride=patch_size // 2,
            padding=patch_size // 4, bias=False
        )
        self.temporal_bn = nn.BatchNorm1d(embed_dim)

    def forward(self, x):
        # x: (B, n_channels, n_timepoints)
        x = F.gelu(self.spatial_bn(self.spatial_conv(x)))
        x = F.gelu(self.temporal_bn(self.temporal_conv(x)))
        # (B, embed_dim, n_patches) → (B, n_patches, embed_dim)
        return x.transpose(1, 2)


class PositionalEncoding(nn.Module):
    """Learnable positional encoding for patch sequences."""

    def __init__(self, embed_dim, max_len=256, dropout=0.1):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, seq_len, embed_dim)
        x = x + self.pos_embed[:, :x.size(1), :]
        return self.dropout(x)


class EEGTransformer(nn.Module):
    """
    Convolutional Transformer for EEG classification.

    Architecture:
        Conv patch embedding → positional encoding → Transformer encoder → [CLS] → classifier

    Inspired by EEG Conformer (Song et al., 2022) but simplified.
    """

    def __init__(self, n_channels=CFG.n_channels, n_timepoints=None,
                 n_classes=CFG.n_classes, embed_dim=CFG.tf_embed_dim,
                 num_heads=CFG.tf_num_heads, num_layers=CFG.tf_num_layers,
                 ff_dim=CFG.tf_ff_dim, dropout=CFG.tf_dropout):
        super().__init__()

        self.patch_embed = PatchEmbedding(n_channels, CFG.tf_patch_size, embed_dim)
        self.pos_enc = PositionalEncoding(embed_dim, dropout=dropout)

        # CLS token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_classes),
        )

    def extract_features(self, x):
        """Shared feature extraction (used by DANN variant)."""
        # x: (B, n_channels, n_timepoints)
        x = self.patch_embed(x)           # (B, n_patches, embed_dim)

        # Prepend CLS token
        B = x.size(0)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)    # (B, 1 + n_patches, embed_dim)

        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.norm(x)

        # Use CLS token as sequence representation
        return x[:, 0, :]                  # (B, embed_dim)

    def forward(self, x):
        features = self.extract_features(x)
        return self.classifier(features)


# ═══════════════════════════════════════════════════════════════════════════════
# Model 3: DANN-Transformer (Domain-Adversarial)
# ═══════════════════════════════════════════════════════════════════════════════

class DANNTransformer(nn.Module):
    """
    EEG Transformer + Domain-Adversarial Neural Network (Ganin et al., 2016).

    The gradient reversal layer sits between the shared feature extractor
    and a domain discriminator. During backprop, it REVERSES the gradient,
    forcing the feature extractor to produce subject-invariant representations.

    Architecture:
        ┌──────────────────────┐
        │  EEG Transformer     │ ← shared feature extractor
        │  (patch embed +      │
        │   transformer enc)   │
        └──────────┬───────────┘
                   │ features
            ┌──────┴──────┐
            │             │
            ▼             ▼
      ┌──────────┐  ┌─────────────────┐
      │ Task     │  │ Gradient        │
      │ Classifier│  │ Reversal Layer  │
      │ (4-class)│  │     ↓           │
      └──────────┘  │ Domain          │
                    │ Discriminator   │
                    │ (subject ID)    │
                    └─────────────────┘
    """

    def __init__(self, n_channels=CFG.n_channels, n_timepoints=None,
                 n_classes=CFG.n_classes, n_domains=8,
                 embed_dim=CFG.tf_embed_dim, num_heads=CFG.tf_num_heads,
                 num_layers=CFG.tf_num_layers, ff_dim=CFG.tf_ff_dim,
                 dropout=CFG.tf_dropout, hidden_dim=CFG.dann_hidden_dim):
        super().__init__()

        # Shared feature extractor (same as EEGTransformer)
        self.feature_extractor = EEGTransformer(
            n_channels=n_channels, n_timepoints=n_timepoints,
            n_classes=n_classes, embed_dim=embed_dim, num_heads=num_heads,
            num_layers=num_layers, ff_dim=ff_dim, dropout=dropout,
        )

        # Task classifier (reuse the one in the transformer)
        # Already exists as self.feature_extractor.classifier

        # Domain discriminator with gradient reversal
        self.grl = GradientReversalLayer()
        self.domain_discriminator = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_domains),
        )

    def set_lambda(self, lambda_):
        """Update gradient reversal strength."""
        self.grl.set_lambda(lambda_)

    def forward(self, x, return_domain=False):
        """
        Args:
            x: (B, n_channels, n_timepoints)
            return_domain: if True, also return domain predictions

        Returns:
            class_output: (B, n_classes) task predictions
            domain_output: (B, n_domains) domain predictions (if return_domain)
        """
        features = self.feature_extractor.extract_features(x)

        # Task prediction (normal gradient flow)
        class_output = self.feature_extractor.classifier(features)

        if return_domain:
            # Domain prediction (REVERSED gradient flow)
            reversed_features = self.grl(features)
            domain_output = self.domain_discriminator(reversed_features)
            return class_output, domain_output

        return class_output


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(model_name, n_domains=8):
    """Factory function to create models by name."""
    if model_name == "eegnet":
        model = EEGNet()
    elif model_name == "transformer":
        model = EEGTransformer()
    elif model_name == "dann":
        model = DANNTransformer(n_domains=n_domains)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"  {model_name}: {count_parameters(model):,} parameters")
    return model.to(CFG.device)
