"""Raw-URL prediction adapters persisted for application inference.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from src.preprocessing import CharacterTokenizer, URLFeatureExtractor


class LexicalURLPredictor:
    """Adapt a numeric lexical classifier to the application's raw-URL contract."""

    def __init__(self, classifier: Any, extractor: URLFeatureExtractor | None = None) -> None:
        self.classifier = classifier
        self.extractor = extractor or URLFeatureExtractor()
        self.model_name = getattr(classifier, "model_name", "lexical_classifier")

    def predict_scores(self, urls: Iterable[str]) -> NDArray[np.float64]:
        url_list = list(urls)
        features = self.extractor.transform(url_list)
        return np.asarray(self.classifier.predict_scores(features), dtype=np.float64)

    def predict_score(self, url: str) -> float:
        return float(self.predict_scores([url])[0])

    def explain(self, url: str) -> dict[str, float]:
        matrix = self.extractor.transform([url])
        contributions = self.classifier.feature_contributions(matrix)[0]
        return dict(zip(self.extractor.feature_names, contributions.tolist(), strict=True))


class NeuralURLPredictor:
    """Bundle a trained torch model with its train-fitted preprocessing state."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: CharacterTokenizer,
        *,
        scaler: Any | None = None,
        extractor: URLFeatureExtractor | None = None,
        model_name: str = "neural_classifier",
    ) -> None:
        self.model = model.to("cpu").eval()
        self.tokenizer = tokenizer
        self.scaler = scaler
        self.extractor = extractor or URLFeatureExtractor()
        self.model_name = model_name

    def predict_scores(self, urls: Iterable[str]) -> NDArray[np.float64]:
        url_list = list(urls)
        if not url_list:
            return np.empty(0, dtype=np.float64)
        tokens = torch.as_tensor(self.tokenizer.transform(url_list), dtype=torch.long)
        features = None
        if self.scaler is not None:
            raw = self.extractor.transform(url_list)
            features = torch.as_tensor(self.scaler.transform(raw), dtype=torch.float32)
        with torch.inference_mode():
            logits = self.model(tokens, features) if features is not None else self.model(tokens)
            return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)

    def predict_score(self, url: str) -> float:
        return float(self.predict_scores([url])[0])
