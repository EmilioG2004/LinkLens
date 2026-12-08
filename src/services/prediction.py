"""Framework-independent prediction facade for LinkLens.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from time import perf_counter_ns
from typing import Any

from .contracts import (
    FeatureProviderProtocol,
    ModelComparison,
    NoModelsAvailableError,
    OcclusionSpan,
    PredictionError,
    PredictionResult,
)
from .validation import URLValidator

LOGGER = logging.getLogger(__name__)


def _first_feature(features: Mapping[str, float], *names: str) -> float | None:
    for name in names:
        if name in features:
            try:
                return float(features[name])
            except (TypeError, ValueError):
                return None
    return None


def derive_lexical_indicators(features: Mapping[str, float]) -> tuple[str, ...]:
    """Translate measured lexical features into cautious, human-readable cues.

    These rules are observations, not a second phishing classifier. Alias names
    keep the service decoupled from one concrete feature extractor.
    """

    indicators: list[str] = []
    url_length = _first_feature(features, "url_length", "length")
    if url_length is not None and url_length >= 100:
        indicators.append("Unusually long URL (observed lexical characteristic).")
    ip_host = _first_feature(features, "is_ip_address", "has_ip_address", "is_ip")
    if ip_host is not None and ip_host >= 0.5:
        indicators.append("Hostname is an IP address rather than a domain name.")
    keywords = _first_feature(features, "suspicious_keyword_count", "num_suspicious_keywords")
    if keywords is not None and keywords > 0:
        indicators.append("Contains words often associated with account or login flows.")
    subdomains = _first_feature(features, "num_subdomains", "subdomain_count")
    if subdomains is not None and subdomains >= 3:
        indicators.append("Contains several nested subdomains.")
    encoded = _first_feature(
        features,
        "has_percent_encoding",
        "encoded_character_count",
        "encoded_char_count",
        "has_encoded_chars",
    )
    if encoded is not None and encoded > 0:
        indicators.append("Contains percent-encoded characters.")
    digit_ratio = _first_feature(features, "digit_to_letter_ratio", "digit_letter_ratio")
    if digit_ratio is not None and digit_ratio >= 0.3:
        indicators.append("Contains a high ratio of digits to letters.")
    hyphens = _first_feature(features, "num_hyphens", "hyphen_count")
    if hyphens is not None and hyphens >= 3:
        indicators.append("Contains several hyphens.")
    query_count = _first_feature(features, "num_query_parameters", "query_param_count")
    if query_count is not None and query_count >= 5:
        indicators.append("Contains many query parameters.")
    https = _first_feature(features, "uses_https", "has_https", "https_scheme", "is_https")
    if https is not None and https < 0.5:
        indicators.append("Uses HTTP rather than HTTPS; this alone does not prove phishing.")
    return tuple(indicators)


def score_to_risk(score: float, threshold: float = 0.5) -> str:
    """Map an uncalibrated score to a threshold-relative triage band.

    The validation-selected decision threshold separates non-alert bands
    (``Low``/``Elevated``) from alert bands (``High``/``Critical``). Within
    each side, the midpoint to the nearest score boundary distinguishes the
    weaker and stronger band. This keeps the displayed risk consistent with
    the model verdict without presenting the score as a calibrated probability.
    """

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("score must be finite and between 0 and 1 inclusive")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and between 0 and 1 inclusive")
    if score < threshold:
        return "Low" if score < threshold / 2 else "Elevated"
    if threshold == 1.0:
        return "Critical"
    upper_midpoint = threshold + (1.0 - threshold) / 2
    return "High" if score < upper_midpoint else "Critical"


class PredictionService:
    """Facade over interchangeable model strategies and shared preprocessing."""

    def __init__(
        self,
        models: Mapping[str, Any],
        *,
        recommended_model: str | None = None,
        thresholds: Mapping[str, float] | None = None,
        validator: URLValidator | None = None,
        feature_provider: FeatureProviderProtocol
        | Callable[[str], Mapping[str, float]]
        | None = None,
        clock: Callable[[], int] = perf_counter_ns,
        logger: logging.Logger = LOGGER,
    ) -> None:
        self._models = dict(models)
        self._thresholds = dict(thresholds or {})
        self._validator = validator or URLValidator()
        self._feature_provider = feature_provider
        self._clock = clock
        self._logger = logger
        if recommended_model is not None and recommended_model not in self._models:
            raise ValueError("Recommended model must be present in the model mapping.")
        self._recommended_model = recommended_model or next(iter(self._models), None)

    @property
    def available_models(self) -> tuple[str, ...]:
        """Return model names in deterministic repository order."""

        return tuple(self._models)

    @property
    def recommended_model(self) -> str | None:
        return self._recommended_model

    def scan(self, url: str, model_name: str | None = None) -> PredictionResult:
        """Validate once, reuse training preprocessing, and run one model."""

        if not self._models:
            raise NoModelsAvailableError("No trained model artifacts are available.")
        normalized = self._validator.validate(url)
        selected = model_name or self._recommended_model
        if selected is None or selected not in self._models:
            raise PredictionError("Requested model is not available.")
        features = self._extract_features(normalized)
        return self._predict_normalized(selected, normalized, features)

    def compare(self, url: str) -> ModelComparison:
        """Run all available models under the same validated input conditions."""

        if not self._models:
            raise NoModelsAvailableError("No trained model artifacts are available.")
        normalized = self._validator.validate(url)
        features = self._extract_features(normalized)
        predictions: list[PredictionResult] = []
        errors: dict[str, str] = {}
        for name in self._models:
            try:
                predictions.append(self._predict_normalized(name, normalized, features))
            except PredictionError:
                errors[name] = "Model inference failed; inspect application logs."
        return ModelComparison(tuple(predictions), errors)

    def character_occlusion(
        self,
        url: str,
        model_name: str | None = None,
        *,
        window: int = 4,
        max_spans: int = 40,
    ) -> tuple[OcclusionSpan, ...]:
        """Measure score sensitivity to masked spans without claiming causality."""

        if window < 1 or max_spans < 1:
            raise ValueError("window and max_spans must be positive.")
        if not self._models:
            raise NoModelsAvailableError("No trained model artifacts are available.")
        normalized = self._validator.validate(url)
        selected = model_name or self._recommended_model
        if selected is None or selected not in self._models:
            raise PredictionError("Requested model is not available.")
        baseline = self._score(self._models[selected], normalized, selected)
        starts = list(range(0, len(normalized), window))[:max_spans]
        spans: list[OcclusionSpan] = []
        for start in starts:
            end = min(start + window, len(normalized))
            perturbed = f"{normalized[:start]}{'_' * (end - start)}{normalized[end:]}"
            perturbed_score = self._score(self._models[selected], perturbed, selected)
            spans.append(
                OcclusionSpan(start, end, normalized[start:end], baseline - perturbed_score)
            )
        return tuple(sorted(spans, key=lambda item: abs(item.score_delta), reverse=True))

    def _extract_features(self, url: str) -> Mapping[str, float]:
        provider = self._feature_provider
        if provider is None:
            return {}
        try:
            if callable(provider) and not hasattr(provider, "extract"):
                result = provider(url)
            else:
                result = provider.extract(url)  # type: ignore[union-attr]
        except Exception as exc:
            self._logger.error(
                "Lexical feature extraction failed error_type=%s", type(exc).__name__
            )
            return {}
        if not isinstance(result, Mapping):
            self._logger.error("Feature provider returned unnamed features; indicators omitted.")
            return {}
        clean: dict[str, float] = {}
        for key, value in result.items():
            try:
                clean[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        return clean

    def _predict_normalized(
        self, name: str, url: str, features: Mapping[str, float]
    ) -> PredictionResult:
        model = self._models[name]
        start = self._clock()
        score = self._score(model, url, name)
        latency_ms = (self._clock() - start) / 1_000_000
        threshold = self._thresholds.get(name, float(getattr(model, "threshold", 0.5)))
        if not 0.0 <= threshold <= 1.0:
            raise PredictionError("Configured decision threshold is outside [0, 1].")
        contributions = self._explain(model, url)
        result = PredictionResult(
            model_name=name,
            phishing_score=score,
            predicted_label="phishing" if score >= threshold else "legitimate",
            risk_category=score_to_risk(score, threshold),
            threshold=threshold,
            latency_ms=latency_ms,
            lexical_indicators=derive_lexical_indicators(features),
            lexical_features=dict(features),
            feature_contributions=contributions,
        )
        self._logger.info(
            "Prediction completed model=%s label=%s latency_ms=%.3f",
            name,
            result.predicted_label,
            latency_ms,
        )
        return result

    def _score(self, model: Any, url: str, name: str) -> float:
        try:
            if hasattr(model, "predict_score"):
                raw = model.predict_score(url)
            elif hasattr(model, "predict_scores"):
                raw = model.predict_scores([url])[0]
            elif hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([url])
                row = probabilities[0]
                try:
                    raw = row[1]
                except (IndexError, TypeError):
                    raw = row
            elif callable(model):
                raw = model(url)
            else:
                raise TypeError("Predictor has no supported scoring method.")
            score = float(raw)
        except Exception as exc:
            # Do not attach the exception or traceback: third-party predictors can
            # echo their raw URL argument in exception messages.
            self._logger.error("Prediction failed model=%s error_type=%s", name, type(exc).__name__)
            raise PredictionError(f"Model '{name}' could not produce a prediction.") from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise PredictionError(f"Model '{name}' returned a score outside [0, 1].")
        return score

    def _explain(self, model: Any, url: str) -> Mapping[str, float]:
        if not hasattr(model, "explain"):
            return {}
        try:
            explanation = model.explain(url)
            if not isinstance(explanation, Mapping):
                return {}
            return {
                str(key): float(value)
                for key, value in explanation.items()
                if isinstance(value, (int, float))
            }
        except Exception as exc:
            self._logger.error(
                "Optional model explanation failed error_type=%s", type(exc).__name__
            )
            return {}
