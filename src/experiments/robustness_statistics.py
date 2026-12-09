"""Aggregate statistics for the frozen-model robustness audit.

AI assistance attribution: OpenAI Codex helped implement these calculations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, roc_curve


def _validated_binary_arrays(
    labels: ArrayLike, scores: ArrayLike
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    y_true = np.asarray(labels, dtype=np.int64).reshape(-1)
    y_score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y_true.size == 0 or y_true.shape != y_score.shape:
        raise ValueError("labels and scores must be nonempty and aligned")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("labels must use 0 for benign and 1 for phishing")
    if not np.isfinite(y_score).all() or np.any((y_score < 0.0) | (y_score > 1.0)):
        raise ValueError("scores must be finite values in [0, 1]")
    return y_true, y_score


def _average_precision_or_none(
    labels: NDArray[np.int64], scores: NDArray[np.float64]
) -> float | None:
    if np.unique(labels).size != 2:
        return None
    return float(average_precision_score(labels, scores))


def operating_metrics(
    labels: ArrayLike,
    scores: ArrayLike,
    threshold: float,
) -> dict[str, int | float | None]:
    """Return alert metrics with undefined class denominators represented by null."""

    y_true, y_score = _validated_binary_arrays(labels, scores)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    predicted = y_score >= float(threshold)
    positives = y_true == 1
    negatives = ~positives
    true_positives = int(np.logical_and(predicted, positives).sum())
    false_positives = int(np.logical_and(predicted, negatives).sum())
    positive_count = int(positives.sum())
    negative_count = int(negatives.sum())
    alerts = int(predicted.sum())
    return {
        "sample_count": int(y_true.size),
        "benign_count": negative_count,
        "phishing_count": positive_count,
        "accuracy": float(np.mean(predicted == positives)),
        "alerts": alerts,
        "alert_rate": float(alerts / y_true.size),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "recall": float(true_positives / positive_count) if positive_count else None,
        "false_positive_rate": (
            float(false_positives / negative_count) if negative_count else None
        ),
        "precision": float(true_positives / alerts) if alerts else None,
        "average_precision": _average_precision_or_none(y_true, y_score),
    }


def paired_domain_bootstrap_ap_delta(
    labels: ArrayLike,
    reference_scores: ArrayLike,
    challenger_scores: ArrayLike,
    domain_groups: Sequence[str],
    *,
    replicates: int = 2_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate a paired AP delta by resampling complete domain groups."""

    y_true, reference = _validated_binary_arrays(labels, reference_scores)
    _, challenger = _validated_binary_arrays(labels, challenger_scores)
    groups = np.asarray(domain_groups, dtype=object).reshape(-1)
    if groups.shape != y_true.shape:
        raise ValueError("domain groups must align with labels")
    if np.unique(y_true).size != 2:
        raise ValueError("paired AP bootstrap requires both classes")
    if replicates < 1:
        raise ValueError("replicates must be positive")

    _, inverse = np.unique(groups.astype(str), return_inverse=True)
    group_count = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(replicates):
        sampled = rng.integers(0, group_count, size=group_count)
        group_weights = np.bincount(sampled, minlength=group_count)
        sample_weights = group_weights[inverse].astype(np.float64)
        if sample_weights[y_true == 0].sum() == 0 or sample_weights[y_true == 1].sum() == 0:
            continue
        reference_ap = average_precision_score(y_true, reference, sample_weight=sample_weights)
        challenger_ap = average_precision_score(y_true, challenger, sample_weight=sample_weights)
        deltas.append(float(challenger_ap - reference_ap))
    if not deltas:
        raise ValueError("bootstrap produced no class-complete resamples")
    values = np.asarray(deltas, dtype=np.float64)
    point_delta = float(
        average_precision_score(y_true, challenger) - average_precision_score(y_true, reference)
    )
    return {
        "metric": "average_precision",
        "unit_of_resampling": "registrable_domain_group",
        "domain_group_count": group_count,
        "requested_replicates": replicates,
        "valid_replicates": int(values.size),
        "seed": seed,
        "point_delta_challenger_minus_reference": point_delta,
        "percentile_95_ci": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
        "bootstrap_probability_delta_above_zero": float(np.mean(values > 0.0)),
    }


def select_threshold_at_fpr(
    labels: ArrayLike,
    scores: ArrayLike,
    *,
    fpr_budget: float,
) -> dict[str, float]:
    """Maximize validation recall while remaining within a common FPR budget."""

    y_true, y_score = _validated_binary_arrays(labels, scores)
    if np.unique(y_true).size != 2:
        raise ValueError("FPR-constrained selection requires both classes")
    if not 0.0 <= fpr_budget < 1.0:
        raise ValueError("fpr_budget must be in [0, 1)")
    false_positive_rates, recalls, thresholds = roc_curve(
        y_true,
        y_score,
        drop_intermediate=False,
    )
    eligible = np.flatnonzero(false_positive_rates <= fpr_budget + 1e-15)
    if eligible.size == 0:
        raise ValueError("no threshold satisfies the FPR budget")
    best = max(
        eligible.tolist(),
        key=lambda index: (
            float(recalls[index]),
            -float(false_positive_rates[index]),
            float(thresholds[index]),
        ),
    )
    threshold = float(thresholds[best])
    if not math.isfinite(threshold):
        threshold = float(np.nextafter(y_score.max(), np.inf))
    return {
        "threshold": threshold,
        "fpr_budget": float(fpr_budget),
        "validation_false_positive_rate": float(false_positive_rates[best]),
        "validation_recall": float(recalls[best]),
    }
