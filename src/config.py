"""Shared, side-effect-free configuration for LinkLens.

AI assistance attribution: this file was generated with OpenAI Codex and is
documented in ``ATTRIBUTION.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
DEFAULT_SEED = 42


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Desired group-disjoint dataset partition ratios."""

    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Split ratios must sum to 1.0, received {total:.6f}")
        if min(self.train_ratio, self.validation_ratio, self.test_ratio) <= 0:
            raise ValueError("Every split ratio must be positive")


def ensure_runtime_directories() -> None:
    """Create only the local directories needed by data and experiment commands."""

    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CHECKPOINT_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

