"""AI-assisted tests for security metrics and machine-readable evaluation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch import nn

from src.classifiers.traditional import MajorityClassifier
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import (
    compute_binary_metrics,
    curve_data,
    select_f1_threshold,
)
from src.evaluation.serialization import load_json, save_json
from src.training.dataset import URLDataset, create_data_loader


def test_binary_metrics_use_phishing_as_positive_class() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.7, 0.8, 0.2]
    metrics = compute_binary_metrics(labels, scores, threshold=0.5)
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.false_positive_rate == pytest.approx(0.5)
    assert metrics.false_negative_rate == pytest.approx(0.5)
    assert (metrics.true_negatives, metrics.false_positives) == (1, 1)
    assert (metrics.false_negatives, metrics.true_positives) == (1, 1)


def test_threshold_is_selected_from_validation_scores() -> None:
    selection = select_f1_threshold([0, 0, 1, 1], [0.1, 0.4, 0.45, 0.9])
    assert selection.threshold == pytest.approx(0.45)
    assert selection.f1 == pytest.approx(1.0)


def test_single_class_slice_does_not_report_missing_error_rate_as_zero() -> None:
    positives = compute_binary_metrics([1], [0.9])
    negatives = compute_binary_metrics([0], [0.1])
    assert np.isnan(positives.false_positive_rate)
    assert np.isnan(negatives.false_negative_rate)
    assert positives.false_negative_rate == negatives.false_positive_rate == 0.0


def test_vectorized_threshold_matches_brute_force_tie_break() -> None:
    labels = np.asarray([0, 1, 1, 0, 1, 0, 1, 0])
    scores = np.asarray([0.1, 0.8, 0.8, 0.4, 0.5, 0.5, 0.2, 0.9])
    expected: tuple[float, float, float, float] | None = None
    for threshold in np.unique(np.concatenate(([0.0], scores, [1.0]))):
        predicted = scores >= threshold
        true_positives = int(((labels == 1) & predicted).sum())
        predicted_positives = int(predicted.sum())
        positives = int(labels.sum())
        precision = true_positives / predicted_positives if predicted_positives else 0.0
        recall = true_positives / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        candidate = (f1, recall, -abs(float(threshold) - 0.5), float(threshold))
        if expected is None or candidate[:3] > expected[:3]:
            expected = candidate
    assert expected is not None
    selection = select_f1_threshold(labels, scores)
    assert selection.threshold == pytest.approx(expected[3])
    assert selection.f1 == pytest.approx(expected[0])
    assert selection.recall == pytest.approx(expected[1])


def test_curve_data_has_roc_and_precision_recall_coordinates() -> None:
    curves = curve_data([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert set(curves) == {"roc", "precision_recall"}
    assert len(curves["roc"]["false_positive_rate"]) >= 2


def test_traditional_evaluator_records_latency_and_metrics() -> None:
    labels = np.array([0, 0, 1])
    model = MajorityClassifier().fit(None, labels)
    result = ModelEvaluator.evaluate_traditional(model, ["a", "b", "c"], labels)
    assert result.sample_count == 3
    assert result.mean_latency_ms >= 0
    assert result.model_name == "majority_baseline"


class _FirstTokenModel(nn.Module):
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens[:, 0].float() - 1.5) * 8.0


def test_neural_evaluator_returns_scores_and_restores_train_mode() -> None:
    dataset = URLDataset([[1, 0], [1, 0], [2, 0], [2, 0]], [0, 0, 1, 1])
    loader = create_data_loader(dataset, batch_size=2, shuffle=False)
    model = _FirstTokenModel()
    model.train()
    result = ModelEvaluator.evaluate_neural(model, loader, model_name="token_rule", device="cpu")
    assert model.training
    assert result.metrics.accuracy == pytest.approx(1.0)
    assert result.scores.shape == (4,)


def test_json_serialization_converts_numpy_and_nonfinite_values(tmp_path) -> None:
    target = save_json(
        {"array": np.array([1, 2]), "missing": np.float64(np.nan)},
        tmp_path / "result.json",
    )
    assert load_json(target) == {"array": [1, 2], "missing": None}
    assert json.loads(target.read_text()) == {"array": [1, 2], "missing": None}
