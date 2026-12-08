"""Evaluation metrics, adapters, and result persistence."""

from .evaluator import EvaluationResult, ModelEvaluator
from .metrics import (
    BinaryMetrics,
    ThresholdSelection,
    compute_binary_metrics,
    curve_data,
    select_f1_threshold,
)
from .serialization import load_json, save_json

__all__ = [
    "BinaryMetrics",
    "EvaluationResult",
    "ModelEvaluator",
    "ThresholdSelection",
    "compute_binary_metrics",
    "curve_data",
    "load_json",
    "save_json",
    "select_f1_threshold",
]
