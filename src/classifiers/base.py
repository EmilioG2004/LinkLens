"""Shared classifier contracts for LinkLens.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class ClassifierProtocol(Protocol):
    """Strategy interface shared by scikit-learn classifier adapters.

    Neural models intentionally use PyTorch's ``nn.Module`` interface and are
    adapted by the prediction service. Keeping this protocol small prevents the
    UI from depending on a concrete scikit-learn pipeline.
    """

    model_name: str

    def fit(self, inputs: Any, labels: Any) -> Self:
        """Fit the classifier and return ``self``."""

    def predict_scores(self, inputs: Any) -> NDArray[np.float64]:
        """Return a phishing score for every input row."""

    def predict(self, inputs: Any, threshold: float = 0.5) -> NDArray[np.int64]:
        """Return binary predictions where phishing is class ``1``."""

    def save(self, path: str | Path) -> Path:
        """Persist the fitted strategy."""

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Restore a fitted strategy."""


def validate_threshold(threshold: float) -> float:
    """Validate and normalize a binary classification threshold."""

    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be between 0 and 1 inclusive")
    return value
