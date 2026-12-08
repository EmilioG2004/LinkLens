"""Adapters that present traditional and neural models as URL predictors.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.preprocessing import URLFeatureExtractor


class TraditionalURLPredictor:
    """Adapt a fitted scikit-learn classifier for both single and bulk scoring."""

    def __init__(self, classifier: Any, feature_extractor: Any | None = None) -> None:
        self.classifier = classifier
        self.extractor = feature_extractor or URLFeatureExtractor()

    @property
    def _uses_lexical_matrix(self) -> bool:
        return hasattr(self.classifier, "feature_contributions")

    def predict_scores(self, urls: Iterable[str]) -> NDArray[np.float64]:
        values = list(urls)
        if not values:
            return np.empty(0, dtype=np.float64)
        inputs = self.extractor.transform(values) if self._uses_lexical_matrix else values
        return np.asarray(self.classifier.predict_scores(inputs), dtype=np.float64)

    def predict_score(self, url: str) -> float:
        return float(self.predict_scores([url])[0])

    def explain(self, url: str) -> Mapping[str, float]:
        if not self._uses_lexical_matrix:
            return {}
        matrix = self.extractor.transform([url])
        contributions = self.classifier.feature_contributions(matrix)[0]
        names = self.extractor.get_feature_names_out()
        return {str(name): float(value) for name, value in zip(names, contributions, strict=True)}


class LexicalURLPredictor(TraditionalURLPredictor):
    """Named adapter kept for compatibility with bundled lexical artifacts."""


class NeuralURLPredictor:
    """Adapt a restored PyTorch model plus train-fitted preprocessors."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        feature_extractor: Any | None = None,
        feature_scaler: Any | None = None,
        model_name: str = "neural_classifier",
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.feature_scaler = feature_scaler
        self.model_name = model_name
        self.requires_lexical = bool(
            getattr(getattr(model, "config", None), "use_lexical_branch", False)
        )
        if self.requires_lexical and (feature_extractor is None or feature_scaler is None):
            raise ValueError("Hybrid inference requires a feature extractor and fitted scaler.")

    def predict_scores(self, urls: Iterable[str]) -> NDArray[np.float64]:
        values = list(urls)
        if not values:
            return np.empty(0, dtype=np.float64)
        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        token_values = self.tokenizer.transform(values)
        tokens = torch.as_tensor(token_values, dtype=torch.long, device=device)
        with torch.inference_mode():
            if self.requires_lexical:
                raw = self.feature_extractor.transform(values)
                scaled = self.feature_scaler.transform(raw)
                features = torch.as_tensor(scaled, dtype=torch.float32, device=device)
                logits = self.model(tokens, features)
            else:
                logits = self.model(tokens)
            return torch.sigmoid(logits.reshape(-1)).cpu().numpy().astype(np.float64)

    def predict_score(self, url: str) -> float:
        return float(self.predict_scores([url])[0])
