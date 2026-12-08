"""Application dependency wiring kept outside Streamlit page code.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import NeuralURLPredictor, TraditionalURLPredictor
from .prediction import PredictionService
from .repository import ModelRepository


@dataclass(frozen=True, slots=True)
class AppContext:
    """Dependencies and honest startup diagnostics presented by the UI."""

    service: PredictionService | None
    warnings: tuple[str, ...]


class _FeatureProviderAdapter:
    def __init__(self, extractor: Any) -> None:
        self._extractor = extractor

    def extract(self, url: str) -> Mapping[str, float]:
        if hasattr(self._extractor, "extract"):
            result = self._extractor.extract(url)
        elif hasattr(self._extractor, "extract_one"):
            result = self._extractor.extract_one(url)
        elif hasattr(self._extractor, "transform_one"):
            result = self._extractor.transform_one(url)
        else:
            return {}
        if isinstance(result, Mapping):
            return result
        names_method = getattr(self._extractor, "get_feature_names_out", None)
        if names_method is None:
            return {}
        names = list(names_method())
        values = result
        if hasattr(values, "tolist"):
            values = values.tolist()
        if values and isinstance(values[0], (list, tuple)):
            values = values[0]
        return dict(zip(names, values, strict=False))


def _find_feature_provider() -> _FeatureProviderAdapter | None:
    candidates = (
        ("src.preprocessing.features", "URLFeatureExtractor"),
        ("src.preprocessing.feature_extraction", "URLFeatureExtractor"),
        ("src.preprocessing.lexical", "URLFeatureExtractor"),
    )
    for module_name, class_name in candidates:
        try:
            extractor_class = getattr(importlib.import_module(module_name), class_name)
            return _FeatureProviderAdapter(extractor_class())
        except (ImportError, AttributeError, TypeError):
            continue
    return None


def build_app_context(project_root: str | Path) -> AppContext:
    """Load cached model dependencies; never substitute mock results."""

    root = Path(project_root).resolve()
    feature_provider = _find_feature_provider()
    extractor = getattr(feature_provider, "_extractor", None)

    def load_neural(path: Path, entry: Mapping[str, Any]) -> NeuralURLPredictor:
        from src.preprocessing import CharacterTokenizer, URLFeatureExtractor
        from src.training.trainer import restore_model_from_checkpoint

        model, _ = restore_model_from_checkpoint(path, device="cpu")
        tokenizer_path = _project_artifact(
            root,
            str(entry.get("tokenizer", "data/processed/character_tokenizer.json")),
        )
        tokenizer = CharacterTokenizer.load(tokenizer_path)
        scaler = None
        scaler_value = entry.get("scaler")
        if scaler_value:
            import joblib

            scaler = joblib.load(_project_artifact(root, str(scaler_value)))
        return NeuralURLPredictor(
            model,
            tokenizer,
            feature_extractor=extractor or URLFeatureExtractor(),
            feature_scaler=scaler,
        )

    loaded = ModelRepository(
        root / "models" / "checkpoints",
        loaders={"neural_checkpoint": load_neural},
    ).load()
    if not loaded.models:
        return AppContext(None, loaded.warnings)
    adapted: dict[str, Any] = {}
    for name, model in loaded.models.items():
        if hasattr(model, "predict_score"):
            adapted[name] = model
        elif hasattr(model, "predict_scores"):
            if extractor is None:
                from src.preprocessing import URLFeatureExtractor

                extractor = URLFeatureExtractor()
            adapted[name] = TraditionalURLPredictor(model, extractor)
        else:
            adapted[name] = model
    service = PredictionService(
        adapted,
        recommended_model=loaded.recommended_model,
        thresholds=loaded.thresholds,
        feature_provider=feature_provider,
    )
    return AppContext(service, loaded.warnings)


def _project_artifact(root: Path, relative_path: str) -> Path:
    """Resolve manifest metadata without permitting path traversal."""

    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("project artifact path escapes the repository") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
