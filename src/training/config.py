"""Typed experiment configuration for neural training.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hyperparameters that control one reproducible neural training run."""

    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 4
    early_stopping_min_delta: float = 1e-4
    gradient_clip_norm: float | None = 5.0
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    num_workers: int = 0
    seed: int = 42
    checkpoint_path: Path | None = None

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")
        if self.early_stopping_patience < 0 or self.scheduler_patience < 0:
            raise ValueError("patience values must be nonnegative")
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be nonnegative")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when provided")
        if not 0.0 < self.scheduler_factor < 1.0:
            raise ValueError("scheduler_factor must be between 0 and 1")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.checkpoint_path is not None:
            data["checkpoint_path"] = str(self.checkpoint_path)
        return data
