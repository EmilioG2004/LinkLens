"""Typed configuration for reproducible LinkLens experiments.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

ExperimentProfile = Literal["smoke", "fast", "full"]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """All choices needed to reproduce one controlled experiment run."""

    profile: str = "custom"
    generation_id: str | None = None
    data_directory: Path = Path("data/processed")
    output_directory: Path = Path("results")
    checkpoint_directory: Path = Path("models/checkpoints")
    seed: int = 42
    train_limit: int | None = 20_000
    validation_limit: int | None = 5_000
    test_limit: int | None = 5_000
    max_url_length: int = 200
    batch_size: int = 256
    epochs: int = 4
    tuning_epochs: int = 2
    ablation_epochs: int = 2
    early_stopping_patience: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.30
    embedding_dim: int = 32
    num_filters: int = 48
    hidden_dim: int = 96
    lexical_hidden_dim: int = 48
    tfidf_max_features: int | None = 40_000
    tfidf_min_df: int = 2
    device: str = "auto"
    run_neural: bool = True
    run_tuning: bool = True
    run_ablation: bool = True
    error_examples_per_class: int = 20

    def __post_init__(self) -> None:
        for name in ("train_limit", "validation_limit", "test_limit"):
            value = getattr(self, name)
            if value is not None and value < 2:
                raise ValueError(f"{name} must be at least 2 or None")
        positive = {
            "max_url_length": self.max_url_length,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "tuning_epochs": self.tuning_epochs,
            "ablation_epochs": self.ablation_epochs,
            "embedding_dim": self.embedding_dim,
            "num_filters": self.num_filters,
            "hidden_dim": self.hidden_dim,
            "lexical_hidden_dim": self.lexical_hidden_dim,
            "tfidf_min_df": self.tfidf_min_df,
            "error_examples_per_class": self.error_examples_per_class,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"positive configuration values required: {invalid}")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.device not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("device must be auto, cpu, mps, or cuda")

    @classmethod
    def for_profile(cls, profile: ExperimentProfile, **overrides: Any) -> ExperimentConfig:
        """Return documented smoke, fast, or full experiment settings."""

        presets: dict[str, dict[str, Any]] = {
            "smoke": {
                "train_limit": 1_000,
                "validation_limit": 400,
                "test_limit": 400,
                "batch_size": 128,
                "epochs": 1,
                "tuning_epochs": 1,
                "ablation_epochs": 1,
                "embedding_dim": 16,
                "num_filters": 16,
                "hidden_dim": 32,
                "lexical_hidden_dim": 24,
                "tfidf_max_features": 5_000,
            },
            "fast": {},
            "full": {
                "train_limit": None,
                "validation_limit": None,
                "test_limit": None,
                "batch_size": 512,
                "epochs": 20,
                "tuning_epochs": 8,
                "ablation_epochs": 8,
                "early_stopping_patience": 4,
                "learning_rate": 7e-4,
                "dropout": 0.35,
                "embedding_dim": 48,
                "num_filters": 96,
                "hidden_dim": 192,
                "lexical_hidden_dim": 64,
                "tfidf_max_features": 100_000,
            },
        }
        if profile not in presets:
            raise ValueError(f"unknown experiment profile: {profile}")
        return cls(**{"profile": profile, **presets[profile], **overrides})

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("data_directory", "output_directory", "checkpoint_directory"):
            payload[key] = str(payload[key])
        return payload
