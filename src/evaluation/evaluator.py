"""Consistent evaluation adapters for traditional and neural classifiers.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import nn
from torch.utils.data import DataLoader

from src.classifiers.base import ClassifierProtocol
from src.training.dataset import URLBatch
from src.training.reproducibility import detect_device

from .metrics import BinaryMetrics, compute_binary_metrics, curve_data


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Serializable evaluation record with raw scores retained for analysis."""

    model_name: str
    split: str
    threshold: float
    sample_count: int
    mean_latency_ms: float
    metrics: BinaryMetrics
    labels: NDArray[np.int64]
    scores: NDArray[np.float64]

    def to_dict(self, *, include_predictions: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "split": self.split,
            "threshold": self.threshold,
            "sample_count": self.sample_count,
            "mean_latency_ms": self.mean_latency_ms,
            "metrics": self.metrics.to_dict(),
        }
        if np.unique(self.labels).size == 2:
            payload["curves"] = curve_data(self.labels, self.scores)
        if include_predictions:
            payload["labels"] = self.labels.tolist()
            payload["scores"] = self.scores.tolist()
            payload["predictions"] = (self.scores >= self.threshold).astype(np.int64).tolist()
        return payload


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


class ModelEvaluator:
    """Evaluate all strategies under the same phishing-positive conventions."""

    @staticmethod
    def evaluate_traditional(
        model: ClassifierProtocol,
        inputs: Any,
        labels: ArrayLike,
        *,
        threshold: float = 0.5,
        split: str = "test",
    ) -> EvaluationResult:
        y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
        start = time.perf_counter()
        scores = np.asarray(model.predict_scores(inputs), dtype=np.float64)
        elapsed = time.perf_counter() - start
        return EvaluationResult(
            model_name=model.model_name,
            split=split,
            threshold=threshold,
            sample_count=int(y_true.size),
            mean_latency_ms=(elapsed * 1_000.0 / max(1, y_true.size)),
            metrics=compute_binary_metrics(y_true, scores, threshold=threshold),
            labels=y_true,
            scores=scores,
        )

    @staticmethod
    def evaluate_neural(
        model: nn.Module,
        loader: DataLoader[URLBatch],
        *,
        model_name: str,
        threshold: float = 0.5,
        split: str = "test",
        device: torch.device | str | None = None,
    ) -> EvaluationResult:
        target_device = detect_device() if device is None else torch.device(device)
        model.to(target_device)
        previous_mode = model.training
        model.eval()
        label_batches: list[NDArray[np.int64]] = []
        score_batches: list[NDArray[np.float64]] = []
        elapsed = 0.0
        with torch.inference_mode():
            for batch in loader:
                tokens = batch["tokens"].to(target_device, non_blocking=True)
                features = batch.get("features")
                if features is not None:
                    features = features.to(target_device, non_blocking=True)
                _synchronize(target_device)
                start = time.perf_counter()
                logits = model(tokens, features) if features is not None else model(tokens)
                probabilities = torch.sigmoid(logits)
                _synchronize(target_device)
                elapsed += time.perf_counter() - start
                label_batches.append(batch["label"].detach().cpu().numpy().astype(np.int64))
                score_batches.append(probabilities.detach().cpu().numpy().astype(np.float64))
        model.train(previous_mode)
        if not label_batches:
            raise ValueError("evaluation loader must yield at least one batch")
        labels = np.concatenate(label_batches)
        scores = np.concatenate(score_batches)
        return EvaluationResult(
            model_name=model_name,
            split=split,
            threshold=threshold,
            sample_count=int(labels.size),
            mean_latency_ms=(elapsed * 1_000.0 / labels.size),
            metrics=compute_binary_metrics(labels, scores, threshold=threshold),
            labels=labels,
            scores=scores,
        )
