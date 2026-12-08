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
    # A cohort with no negatives or no positives cannot estimate that error rate.
    fpr = float(fp / (fp + tn)) if fp + tn else float("nan")
    fnr = float(fn / (fn + tp)) if fn + tp else float("nan")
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
    """Select an F1-optimal validation threshold in ``O(n log n)`` time.

    The returned operating point uses predictions ``score >= threshold`` and
    preserves the documented tie-break: prefer recall, then proximity to 0.5.
    Held-out test labels must never be passed to this function.
    """

    _require_sklearn()
    y_true, y_score = _validated_arrays(labels, scores)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score, drop_intermediate=False)
    # sklearn's last precision/recall pair has no corresponding threshold.
    candidate_thresholds = np.asarray(thresholds, dtype=np.float64)
    candidate_precision = np.asarray(precision[:-1], dtype=np.float64)
    candidate_recall = np.asarray(recall[:-1], dtype=np.float64)

    # Retain the original explicit boundary candidates even when no score is
    # exactly 0 or 1. Only these two masks are linear in the sample count.
    boundary_precision: list[float] = []
    boundary_recall: list[float] = []
    positives = int(y_true.sum())
    for boundary in (0.0, 1.0):
        predicted = y_score >= boundary
        true_positives = int(y_true[predicted].sum())
        predicted_positives = int(predicted.sum())
        boundary_precision.append(
            true_positives / predicted_positives if predicted_positives else 0.0
        )
        boundary_recall.append(true_positives / positives if positives else 0.0)

    candidate_thresholds = np.concatenate((candidate_thresholds, [0.0, 1.0]))
    candidate_precision = np.concatenate((candidate_precision, boundary_precision))
    candidate_recall = np.concatenate((candidate_recall, boundary_recall))
    denominator = candidate_precision + candidate_recall
    candidate_f1 = np.divide(
        2.0 * candidate_precision * candidate_recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = max(
        range(len(candidate_thresholds)),
        key=lambda index: (
            candidate_f1[index],
            candidate_recall[index],
            -abs(candidate_thresholds[index] - 0.5),
        ),
    )
    return ThresholdSelection(
        threshold=float(candidate_thresholds[best_index]),
        f1=float(candidate_f1[best_index]),
        precision=float(candidate_precision[best_index]),
        recall=float(candidate_recall[best_index]),
    )
