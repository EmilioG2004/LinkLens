"""Reusable neural network training loop with validation checkpointing.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .dataset import URLBatch
from .reproducibility import detect_device, set_reproducible_seed


@dataclass(slots=True)
class TrainingHistory:
    """Epoch-aligned values used to create training-curve figures."""

    train_loss: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[float]]:
        return asdict(self)


@dataclass(slots=True)
class TrainingResult:
    """Summary of validation-based model selection."""

    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    history: TrainingHistory
    checkpoint_path: Path | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
            "stopped_early": self.stopped_early,
            "history": self.history.to_dict(),
            "checkpoint_path": (
                str(self.checkpoint_path) if self.checkpoint_path is not None else None
            ),
        }


class ModelTrainer:
    """Train any compatible binary PyTorch model via dependency injection."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        *,
        device: torch.device | str | None = None,
        optimizer: Optimizer | None = None,
        loss_function: nn.Module | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = detect_device() if device is None else torch.device(device)
        self.model.to(self.device)
        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.loss_function = loss_function or nn.BCEWithLogitsLoss()
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )

    def _forward(self, batch: URLBatch) -> tuple[Tensor, Tensor]:
        tokens = batch["tokens"].to(self.device, non_blocking=True)
        labels = batch["label"].to(self.device, non_blocking=True)
        features = batch.get("features")
        if features is None:
            logits = self.model(tokens)
        else:
            logits = self.model(tokens, features.to(self.device, non_blocking=True))
        if logits.shape != labels.shape:
            raise ValueError(
                f"model logits shape {tuple(logits.shape)} does not match labels "
                f"shape {tuple(labels.shape)}"
            )
        return logits, labels

    def _run_epoch(self, loader: DataLoader[URLBatch], *, training: bool) -> float:
        self.model.train(mode=training)
        total_loss = 0.0
        sample_count = 0
        context = torch.enable_grad() if training else torch.inference_mode()
        with context:
            for batch in loader:
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                logits, labels = self._forward(batch)
                loss = self.loss_function(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("encountered non-finite training loss")
                if training:
                    loss.backward()
                    if self.config.gradient_clip_norm is not None:
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.gradient_clip_norm
                        )
                    self.optimizer.step()
                batch_size = int(labels.shape[0])
                total_loss += float(loss.detach().cpu()) * batch_size
                sample_count += batch_size
        if sample_count == 0:
            raise ValueError("data loader must yield at least one sample")
        return total_loss / sample_count

    def fit(
        self,
        train_loader: DataLoader[URLBatch],
        validation_loader: DataLoader[URLBatch],
    ) -> TrainingResult:
        """Train, select the lowest validation-loss state, and restore it."""

        set_reproducible_seed(self.config.seed)
        history = TrainingHistory()
        best_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, Tensor] | None = None
        epochs_without_improvement = 0
        stopped_early = False

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._run_epoch(train_loader, training=True)
            validation_loss = self._run_epoch(validation_loader, training=False)
            self.scheduler.step(validation_loss)
            history.train_loss.append(train_loss)
            history.validation_loss.append(validation_loss)
            history.learning_rate.append(float(self.optimizer.param_groups[0]["lr"]))

            improved = validation_loss < best_loss - self.config.early_stopping_min_delta
            if improved:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
                if self.config.checkpoint_path is not None:
                    self._save_checkpoint(
                        self.config.checkpoint_path,
                        epoch=epoch,
                        validation_loss=validation_loss,
                        state_dict=best_state,
                        history=history,
                    )
            else:
                epochs_without_improvement += 1
                if (
                    self.config.early_stopping_patience >= 0
                    and epochs_without_improvement >= self.config.early_stopping_patience
                ):
                    stopped_early = True
                    break

        if best_state is None:
            raise RuntimeError("training completed without a finite validation checkpoint")
        self.model.load_state_dict(best_state)
        return TrainingResult(
            best_epoch=best_epoch,
            best_validation_loss=best_loss,
            stopped_early=stopped_early,
            history=history,
            checkpoint_path=self.config.checkpoint_path,
        )

    def _save_checkpoint(
        self,
        path: Path,
        *,
        epoch: int,
        validation_loss: float,
        state_dict: dict[str, Tensor],
        history: TrainingHistory,
    ) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "checkpoint_schema_version": 1,
                "model_class": self.model.__class__.__name__,
                "model_config": (
                    asdict(self.model.config)
                    if hasattr(self.model, "config") and is_dataclass(self.model.config)
                    else None
                ),
                "model_state_dict": state_dict,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_config": self.config.to_dict(),
                "epoch": epoch,
                "validation_loss": validation_loss,
                "history": history.to_dict(),
            },
            target,
        )


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device: torch.device | str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load a saved state into an explicitly constructed model instance."""

    target_device = detect_device() if device is None else torch.device(device)
    try:
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=False)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        checkpoint = torch.load(Path(path), map_location=target_device)
    if "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing model_state_dict")
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    model.to(target_device)
    model.eval()
    return checkpoint


def restore_model_from_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct a LinkLens neural model using trusted checkpoint metadata."""

    from src.classifiers.factory import ModelFactory

    target_device = detect_device() if device is None else torch.device(device)
    try:
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=False)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        checkpoint = torch.load(Path(path), map_location=target_device)
    model_type_by_class = {
        "CharacterCNN": "character_cnn",
        "HybridClassifier": "hybrid",
    }
    model_class = checkpoint.get("model_class")
    model_config = checkpoint.get("model_config")
    if model_class not in model_type_by_class or not isinstance(model_config, dict):
        raise ValueError("checkpoint lacks a supported model class/configuration")
    model = ModelFactory.create(model_type_by_class[model_class], model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint
