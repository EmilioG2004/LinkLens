"""Tests for validation and the model-agnostic prediction facade.

AI attribution: this test module was generated with OpenAI Codex assistance.
"""

from __future__ import annotations

import logging
import unittest
from io import StringIO

import numpy as np
import torch
from torch import nn

from src.services import (
    InputValidationError,
    NeuralURLPredictor,
    PredictionError,
    PredictionService,
    TraditionalURLPredictor,
    URLValidator,
    derive_lexical_indicators,
    score_to_risk,
)


class _Predictor:
    threshold = 0.6

    def __init__(self, score: float = 0.75) -> None:
        self.score = score
        self.seen: list[str] = []

    def predict_score(self, url: str) -> float:
        self.seen.append(url)
        return self.score

    def explain(self, url: str) -> dict[str, float]:
        return {"url_length": 0.42}


class _FailingPredictor:
    def predict_score(self, url: str) -> float:
        raise RuntimeError(f"do not log {url}")


class _Clock:
    def __init__(self) -> None:
        self.value = 0

    def __call__(self) -> int:
        self.value += 1_000_000
        return self.value


class URLValidatorTests(unittest.TestCase):
    def test_preserves_scheme_less_training_representation(self) -> None:
        self.assertEqual(URLValidator().validate("example.com/path"), "example.com/path")

    def test_never_accepts_active_or_non_http_scheme(self) -> None:
        for value in ("javascript:alert(1)", "file:///etc/passwd", "ftp://example.com"):
            with self.subTest(value=value), self.assertRaises(InputValidationError):
                URLValidator().validate(value)

    def test_rejects_control_characters_and_malformed_ports(self) -> None:
        for value in ("https://exam ple.com", "https://example.com:abc", "x\n.example"):
            with self.subTest(value=value), self.assertRaises(InputValidationError):
                URLValidator().validate(value)

    def test_accepts_trailing_dot_and_ip_literal(self) -> None:
        self.assertEqual(URLValidator().validate("https://example.com./"), "https://example.com./")
        self.assertEqual(URLValidator().validate("http://127.0.0.1/a"), "http://127.0.0.1/a")


class PredictionServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _Predictor()
        self.clock = _Clock()
        self.service = PredictionService(
            {"hybrid": self.model},
            recommended_model="hybrid",
            feature_provider=lambda _: {
                "url_length": 140,
                "has_ip_address": 0,
                "suspicious_keyword_count": 1,
            },
            clock=self.clock,
        )

    def test_prediction_uses_threshold_features_and_latency(self) -> None:
        result = self.service.scan("example.com/account")
        self.assertEqual(result.model_name, "hybrid")
        self.assertEqual(result.predicted_label, "phishing")
        self.assertEqual(result.risk_category, "High")
        self.assertEqual(result.latency_ms, 1.0)
        self.assertIn("url_length", result.lexical_features)
        self.assertEqual(result.feature_contributions, {"url_length": 0.42})
        self.assertEqual(self.model.seen, ["example.com/account"])
        self.assertIn("uncalibrated", result.disclaimer)
        self.assertGreaterEqual(len(result.lexical_indicators), 2)

    def test_compare_isolates_model_failure(self) -> None:
        service = PredictionService(
            {"good": _Predictor(0.2), "bad": _FailingPredictor()}, clock=_Clock()
        )
        comparison = service.compare("https://example.com")
        self.assertEqual([item.model_name for item in comparison.predictions], ["good"])
        self.assertIn("bad", comparison.errors)

    def test_logs_never_contain_submitted_url_even_on_failure(self) -> None:
        output = StringIO()
        logger = logging.getLogger("linklens-test-private-logging")
        logger.handlers.clear()
        logger.propagate = False
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler(output))
        service = PredictionService({"bad": _FailingPredictor()}, logger=logger)
        with self.assertRaises(PredictionError):
            service.scan("https://secret.example/private-token")
        self.assertNotIn("secret.example", output.getvalue())
        self.assertIn("error_type=RuntimeError", output.getvalue())

    def test_occlusion_is_bounded_and_sorted(self) -> None:
        spans = self.service.character_occlusion(
            "https://example.com/abcdef", window=3, max_spans=4
        )
        self.assertEqual(len(spans), 4)
        self.assertTrue(all(span.end - span.start <= 3 for span in spans))

    def test_indicators_use_actual_extractor_feature_names(self) -> None:
        indicators = derive_lexical_indicators({"has_percent_encoding": 1.0, "uses_https": 0.0})
        self.assertTrue(any("percent-encoded" in item for item in indicators))
        self.assertTrue(any("HTTP rather than HTTPS" in item for item in indicators))

    def test_risk_band_cannot_contradict_model_threshold_verdict(self) -> None:
        service = PredictionService(
            {"sensitive": _Predictor(0.3)},
            thresholds={"sensitive": 0.2},
            clock=_Clock(),
        )
        result = service.scan("https://example.com")
        self.assertEqual(result.predicted_label, "phishing")
        self.assertEqual(result.risk_category, "High")
        self.assertIn(score_to_risk(0.19, 0.2), {"Low", "Elevated"})
        self.assertIn(score_to_risk(0.2, 0.2), {"High", "Critical"})

    def test_threshold_relative_risk_mapping_validates_inputs(self) -> None:
        self.assertEqual(score_to_risk(0.1, 0.8), "Low")
        self.assertEqual(score_to_risk(0.7, 0.8), "Elevated")
        self.assertEqual(score_to_risk(0.3, 0.2), "High")
        self.assertEqual(score_to_risk(0.9, 0.2), "Critical")
        with self.assertRaises(ValueError):
            score_to_risk(1.1, 0.5)
        with self.assertRaises(ValueError):
            score_to_risk(0.5, -0.1)


class AdapterTests(unittest.TestCase):
    class _Extractor:
        def transform(self, urls: list[str]) -> np.ndarray:
            return np.asarray([[len(url)] for url in urls], dtype=np.float32)

        def get_feature_names_out(self) -> np.ndarray:
            return np.asarray(["url_length"])

    class _Lexical:
        model_name = "lexical_logistic_regression"

        def predict_scores(self, matrix: np.ndarray) -> np.ndarray:
            return np.asarray([0.8 if row[0] > 5 else 0.1 for row in matrix])

        def feature_contributions(self, matrix: np.ndarray) -> np.ndarray:
            return matrix * 0.25

    class _Tokenizer:
        def transform(self, urls: list[str]) -> np.ndarray:
            return np.asarray([[1, 2, 0] for _ in urls], dtype=np.int64)

    class _Neural(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            return torch.ones(tokens.shape[0], device=tokens.device) + self.bias

    def test_lexical_adapter_reuses_feature_extractor_and_explains(self) -> None:
        adapter = TraditionalURLPredictor(self._Lexical(), self._Extractor())
        self.assertEqual(adapter.predict_score("https://example.com"), 0.8)
        self.assertIn("url_length", adapter.explain("https://example.com"))

    def test_neural_adapter_applies_sigmoid(self) -> None:
        adapter = NeuralURLPredictor(self._Neural(), self._Tokenizer())
        self.assertAlmostEqual(adapter.predict_score("https://example.com"), 0.7310586, places=6)


if __name__ == "__main__":
    unittest.main()
