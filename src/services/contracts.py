"""Shared application contracts.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class LinkLensServiceError(Exception):
    """Base class for expected application-layer failures."""


class InputValidationError(LinkLensServiceError, ValueError):
    """Raised when a submitted URL or file is not safe to process."""


class PredictionError(LinkLensServiceError, RuntimeError):
    """Raised when a configured model cannot produce a valid score."""


class NoModelsAvailableError(PredictionError):
    """Raised when inference is requested without any loaded artifacts."""


class BatchInputError(LinkLensServiceError, ValueError):
    """Raised when a batch file is malformed or exceeds a configured limit."""


@runtime_checkable
class PredictorProtocol(Protocol):
    """Minimal strategy interface consumed by :class:`PredictionService`."""

    def predict_score(self, url: str) -> float:
        """Return a phishing score where larger values mean greater risk."""


@runtime_checkable
class FeatureProviderProtocol(Protocol):
    """Interface for the training/inference-shared lexical feature extractor."""

    def extract(self, url: str) -> Mapping[str, float]:
        """Return named lexical features computed without network access."""


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """A single model's prediction and supporting observations."""

    model_name: str
    phishing_score: float
    predicted_label: str
    risk_category: str
    threshold: float
    latency_ms: float
    lexical_indicators: tuple[str, ...] = ()
    lexical_features: Mapping[str, float] = field(default_factory=dict)
    feature_contributions: Mapping[str, float] = field(default_factory=dict)
    disclaimer: str = (
        "This is an uncalibrated model score, not a verified real-world "
        "probability or proof that a URL is malicious."
    )


@dataclass(frozen=True, slots=True)
class ModelComparison:
    """Successful predictions and sanitized per-model failures."""

    predictions: tuple[PredictionResult, ...]
    errors: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OcclusionSpan:
    """Sensitivity of a score to replacing one character span."""

    start: int
    end: int
    text: str
    score_delta: float


@dataclass(frozen=True, slots=True)
class BatchRow:
    """One batch input row and either its prediction or validation error."""

    row_number: int
    url: str
    classification: str | None
    phishing_score: float | None
    risk_category: str | None
    model_name: str | None
    latency_ms: float | None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a display/export-friendly representation."""

        return {
            "row_number": self.row_number,
            "url": self.url,
            "classification": self.classification or "",
            "phishing_score": self.phishing_score,
            "risk_category": self.risk_category or "",
            "model_name": self.model_name or "",
            "latency_ms": self.latency_ms,
            "error": self.error or "",
        }


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Aggregate counts for a completed batch analysis."""

    total_rows: int
    analyzed_rows: int
    invalid_rows: int
    phishing_rows: int
    legitimate_rows: int


@dataclass(frozen=True, slots=True)
class BatchAnalysisResult:
    """Complete batch output kept independent of any UI framework."""

    rows: Sequence[BatchRow]
    summary: BatchSummary
