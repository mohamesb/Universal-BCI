"""
config.py — All hyperparameters in one place.

Tuned for BCI Competition IV Dataset 2a on a MacBook Pro (CPU).
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ── Dataset ──────────────────────────────────────────────
    n_subjects: int = 9
    n_classes: int = 4           # left hand, right hand, feet, tongue
    n_channels: int = 22         # EEG channels in BCI-IV 2a
    freq_min: float = 4.0        # bandpass lower (Hz) — captures mu/beta
    freq_max: float = 38.0       # bandpass upper (Hz)
    resample_freq: float = 128.0 # downsample target (Hz)
    tmin: float = 0.0            # trial start relative to cue (seconds)
    tmax: float = 4.0            # trial end relative to cue (seconds)

    @property
    def n_timepoints(self) -> int:
        return int((self.tmax - self.tmin) * self.resample_freq)  # 512

    # ── Training ─────────────────────────────────────────────
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    n_epochs: int = 100
    patience: int = 15           # early stopping patience
    device: str = "cpu"          # "cuda" if you have a GPU

    # ── EEGNet hyperparams ───────────────────────────────────
    eegnet_F1: int = 8           # temporal filters
    eegnet_D: int = 2            # depth multiplier
    eegnet_F2: int = 16          # separable filters (F1 * D)
    eegnet_dropout: float = 0.25

    # ── Transformer hyperparams ──────────────────────────────
    tf_patch_size: int = 32      # temporal patch size for conv embedding
    tf_embed_dim: int = 64       # transformer hidden dimension
    tf_num_heads: int = 4        # attention heads
    tf_num_layers: int = 2       # transformer encoder layers
    tf_dropout: float = 0.3
    tf_ff_dim: int = 128         # feedforward dimension

    # ── DANN hyperparams ────────────────────────────────────
    dann_lambda_max: float = 1.0 # max gradient reversal strength
    dann_hidden_dim: int = 64    # domain discriminator hidden size

    # ── Output ───────────────────────────────────────────────
    results_dir: Path = Path("results")

    def __post_init__(self):
        self.results_dir.mkdir(exist_ok=True)


# Global config instance
CFG = Config()
