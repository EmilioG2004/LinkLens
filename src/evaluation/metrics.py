"""Phishing-positive evaluation metrics and validation threshold selection.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
except ImportError as exc:  # pragma: no cover - exercised in minimal installs.
    _SKLEARN_IMPORT_ERROR: ImportError | None = exc
else:
    _SKLEARN_IMPORT_ERROR = None


def _require_sklearn() -> None:
    if _SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Evaluation metrics require scikit-learn; install project requirements"
        ) from _SKLEARN_IMPORT_ERROR


def _validated_arrays(
    labels: ArrayLike, scores: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y_true.shape != y_score.shape or y_true.size == 0:
        raise ValueError("labels and scores must be nonempty arrays of equal length")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("labels must use 0 for legitimate and 1 for phishing")
    if not np.isfinite(y_score).all():
        raise ValueError("scores must contain only finite values")
    return y_true, y_score


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Metrics where phishing is consistently the positive class."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    false_positive_rate: float
    false_negative_rate: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_binary_metrics(
    labels: ArrayLike,
    scores: ArrayLike,
    *,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute classification, ranking, and security error-rate metrics."""

    _require_sklearn()
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y_true, y_score = _validated_arrays(labels, scores)
    y_pred = (y_score >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if fp + tn else 0.0
    fnr = float(fn / (fn + tp)) if fn + tp else 0.0
    has_both_classes = np.unique(y_true).size == 2
    return BinaryMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_score)) if has_both_classes else float("nan"),
        pr_auc=(
            float(average_precision_score(y_true, y_score)) if has_both_classes else float("nan")
        ),
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
    )


def curve_data(labels: ArrayLike, scores: ArrayLike) -> dict[str, Any]:
    """Return machine-readable ROC and precision-recall curve coordinates."""

    _require_sklearn()
    y_true, y_score = _validated_arrays(labels, scores)
    if np.unique(y_true).size != 2:
        raise ValueError("curve computation requires both classes")
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score)
    return {
        "roc": {
            "false_positive_rate": fpr.tolist(),
            "true_positive_rate": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
        "precision_recall": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
    }


@dataclass(frozen=True, slots=True)
class ThresholdSelection:
    threshold: float
    f1: float
    precision: float
    recall: float


def select_f1_threshold(labels: ArrayLike, scores: ArrayLike) -> ThresholdSelection:
    """Select a threshold using validation labels only, never held-out test data."""

    _require_sklearn()
    y_true, y_score = _validated_arrays(labels, scores)
    candidates = np.unique(np.concatenate(([0.0], y_score, [1.0])))
    best = ThresholdSelection(threshold=0.5, f1=-1.0, precision=0.0, recall=0.0)
    for threshold in candidates:
        predictions = (y_score >= threshold).astype(np.int64)
        candidate = ThresholdSelection(
            threshold=float(threshold),
            f1=float(f1_score(y_true, predictions, zero_division=0)),
            precision=float(precision_score(y_true, predictions, zero_division=0)),
            recall=float(recall_score(y_true, predictions, zero_division=0)),
        )
        # Prefer recall, then the threshold closest to 0.5, when F1 ties.
        if (candidate.f1, candidate.recall, -abs(candidate.threshold - 0.5)) > (
            best.f1,
            best.recall,
            -abs(best.threshold - 0.5),
        ):
            best = candidate
    return best
