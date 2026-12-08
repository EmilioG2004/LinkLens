"""Application dependency wiring kept outside Streamlit page code.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing import CharacterTokenizer, URLFeatureExtractor
from src.training.trainer import restore_model_from_checkpoint

from .adapters import NeuralURLPredictor, TraditionalURLPredictor
from .prediction import PredictionService
from .repository import LoadedModelSet, ModelRepository, PublishedRelease


@dataclass(frozen=True, slots=True)
class AppContext:
    """Dependencies and honest startup diagnostics presented by the UI."""

    service: PredictionService | None
    warnings: tuple[str, ...]


def load_url_predictors(
    project_root: str | Path,
    checkpoint_directory: str | Path | None = None,
    *,
    use_pointer: bool = True,
) -> LoadedModelSet:
    """Load fitted URL predictors from a published pointer or a specific bundle."""
    root = Path(project_root).resolve()
    checkpoints = (
        Path(checkpoint_directory)
        if checkpoint_directory is not None
        else (root / "models" / "checkpoints")
    )
    if not checkpoints.is_absolute():
        checkpoints = root / checkpoints
    checkpoints = checkpoints.resolve()
    try:
        release = (
            ModelRepository(checkpoints).resolve_release()
            if use_pointer
            else PublishedRelease(checkpoints / "manifest.json", None)
        )
    except (OSError, ValueError) as exc:
        return LoadedModelSet({}, {}, None, (f"Invalid model release: {exc}",))
    bundle = release.manifest_path.parent
    extractor = URLFeatureExtractor()

    def load_classical(path: Path, _: Mapping[str, Any]) -> Any:
        artifact = joblib.load(path)
        batch = getattr(artifact, "predict_scores", None)
        if not callable(batch):
            raise ValueError("Artifact does not support batch URL scoring.")
        if callable(getattr(artifact, "predict_score", None)):
            return artifact
        return TraditionalURLPredictor(artifact, extractor)

    def load_neural(path: Path, entry: Mapping[str, Any]) -> NeuralURLPredictor:
        model, _ = restore_model_from_checkpoint(path, device="cpu")
        tokenizer = CharacterTokenizer.load(
            _bundle_file(bundle, entry.get("tokenizer", "character_tokenizer.json"))
        )
        scaler_value = entry.get("scaler")
        scaler = joblib.load(_bundle_file(bundle, scaler_value)) if scaler_value else None
        return NeuralURLPredictor(
            model,
            tokenizer,
            feature_extractor=extractor,
            feature_scaler=scaler,
            model_name=str(entry.get("name", "neural_classifier")),
        )

    return ModelRepository(
        checkpoints,
        loaders={"joblib": load_classical, "neural_checkpoint": load_neural},
    ).load(release)


def build_app_context(
    project_root: str | Path, checkpoint_directory: str | Path | None = None
) -> AppContext:
    """Wire the prediction service to a resolved bundle."""
    loaded = load_url_predictors(project_root, checkpoint_directory)
    if not loaded.models:
        return AppContext(None, loaded.warnings)
    service = PredictionService(
        loaded.models,
        recommended_model=loaded.recommended_model,
        thresholds=loaded.thresholds,
        feature_provider=URLFeatureExtractor().transform_one,
    )
    return AppContext(service, loaded.warnings)


def _bundle_file(root: Path, relative_path: str) -> Path:
    """Resolve companion artifacts inside the same bundle, including legacy references."""
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Companion artifact path must be a nonempty string.")
    value = Path(relative_path.removeprefix("models/checkpoints/"))
    if value.is_absolute():
        raise ValueError("Companion artifact path must be relative to its bundle.")
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Companion artifact path escapes its bundle.") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
