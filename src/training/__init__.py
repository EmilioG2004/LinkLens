"""Reusable datasets, configuration, and training loops.

AI assistance attribution: OpenAI Codex helped scaffold this package interface.
"""

from .config import TrainingConfig
from .dataset import URLBatch, URLDataset, create_data_loader
from .reproducibility import detect_device, set_reproducible_seed
from .trainer import (
    ModelTrainer,
    TrainingHistory,
    TrainingResult,
    load_checkpoint,
    restore_model_from_checkpoint,
)

__all__ = [
    "ModelTrainer",
    "TrainingConfig",
    "TrainingHistory",
    "TrainingResult",
    "URLBatch",
    "URLDataset",
    "create_data_loader",
    "detect_device",
    "load_checkpoint",
    "restore_model_from_checkpoint",
    "set_reproducible_seed",
]
