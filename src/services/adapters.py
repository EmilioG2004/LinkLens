"""Adapters that present traditional and neural models as URL predictors.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class TraditionalURLPredictor:
    """Adapt LinkLens scikit-learn classifiers to one-URL score inference."""

    def __init__(self, classifier: Any, feature_extractor: Any) -> None:
        self.classifier = classifier
        self.feature_extractor = feature_extractor
        model_name = str(getattr(classifier, "model_name", ""))
        self._uses_lexical_matrix = model_name == "lexical_logistic_regression" or hasattr(
            classifier, "feature_contributions"
        )

    def predict_score(self, url: str) -> float:
        inputs = self.feature_extractor.transform([url]) if self._uses_lexical_matrix else [url]
        return float(self.classifier.predict_scores(inputs)[0])

    def explain(self, url: str) -> Mapping[str, float]:
        if not self._uses_lexical_matrix or not hasattr(self.classifier, "feature_contributions"):
            return {}
        matrix = self.feature_extractor.transform([url])
        contributions = self.classifier.feature_contributions(matrix)[0]
        names = self.feature_extractor.get_feature_names_out()
        return {str(name): float(value) for name, value in zip(names, contributions, strict=True)}


class NeuralURLPredictor:
    """Adapt a restored PyTorch model plus train-fitted preprocessors."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        feature_extractor: Any | None = None,
        feature_scaler: Any | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.feature_scaler = feature_scaler

    def predict_score(self, url: str) -> float:
        import torch

        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        token_values = self.tokenizer.transform([url])
        tokens = torch.as_tensor(token_values, dtype=torch.long, device=device)
        requires_lexical = bool(
            getattr(getattr(self.model, "config", None), "use_lexical_branch", False)
        )
        features = None
        if requires_lexical:
            if self.feature_extractor is None:
                raise RuntimeError("Hybrid inference requires the lexical feature extractor.")
            values = self.feature_extractor.transform([url])
            if self.feature_scaler is not None:
                values = self.feature_scaler.transform(values)
            features = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(tokens, features) if requires_lexical else self.model(tokens)
            score = torch.sigmoid(logits.reshape(-1)[0])
        return float(score.detach().cpu())
