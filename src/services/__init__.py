"""Public service-layer API for LinkLens.

AI attribution: this package was generated with OpenAI Codex assistance and
must be reviewed and understood by the submitting student before submission.
"""

from .adapters import NeuralURLPredictor, TraditionalURLPredictor
from .batch import BatchProcessor, safe_spreadsheet_cell
from .bootstrap import AppContext, build_app_context
from .contracts import (
    BatchAnalysisResult,
    BatchInputError,
    BatchRow,
    BatchSummary,
    InputValidationError,
    LinkLensServiceError,
    ModelComparison,
    NoModelsAvailableError,
    OcclusionSpan,
    PredictionError,
    PredictionResult,
)
from .prediction import PredictionService, derive_lexical_indicators, score_to_risk
from .repository import LoadedModelSet, ModelRepository
from .validation import URLValidator

__all__ = [
    "AppContext",
    "BatchAnalysisResult",
    "BatchInputError",
    "BatchProcessor",
    "BatchRow",
    "BatchSummary",
    "InputValidationError",
    "LinkLensServiceError",
    "LoadedModelSet",
    "ModelComparison",
    "ModelRepository",
    "NeuralURLPredictor",
    "NoModelsAvailableError",
    "OcclusionSpan",
    "PredictionError",
    "PredictionResult",
    "PredictionService",
    "TraditionalURLPredictor",
    "URLValidator",
    "build_app_context",
    "derive_lexical_indicators",
    "safe_spreadsheet_cell",
    "score_to_risk",
]
