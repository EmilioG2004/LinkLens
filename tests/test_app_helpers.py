"""Tests for UI artifact readers that do not require a Streamlit runtime.

AI attribution: this test module was generated with OpenAI Codex assistance.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest

from src.ui.artifacts import ResultCatalog, flatten_metric_payload, score_histogram
from src.ui.pages import (
    batch_selection_identity,
    model_default_index,
    sync_batch_result_state,
)


class ResultCatalogTests(unittest.TestCase):
    def test_reads_actual_tables_metrics_and_figures(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model_comparison.csv").write_text("model,f1\ncnn,0.9\n", encoding="utf-8")
            (root / "metrics.json").write_text(
                json.dumps({"models": {"cnn": {"f1": 0.9, "curve": [1, 2]}}}),
                encoding="utf-8",
            )
            (root / "figures").mkdir()
            (root / "figures" / "roc.png").write_bytes(b"not-rendered-in-test")
            catalog = ResultCatalog(root)
            self.assertEqual(catalog.load_csv("model_comparison.csv")[0]["model"], "cnn")
            rows = flatten_metric_payload(catalog.load_json("metrics.json"))
            self.assertEqual(rows, [{"model": "cnn", "f1": 0.9}])
            self.assertEqual(catalog.figures()[0].name, "roc.png")

    def test_missing_or_malformed_artifacts_are_empty_not_fabricated(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bad.json").write_text("{", encoding="utf-8")
            catalog = ResultCatalog(root)
            self.assertEqual(catalog.load_csv("missing.csv"), [])
            self.assertIsNone(catalog.load_json("bad.json"))
            self.assertEqual(catalog.figures(), ())
            with self.assertRaises(ValueError):
                catalog.load_csv("../outside.csv")

    def test_score_histogram_handles_boundary_one(self) -> None:
        rows = score_histogram([0.0, 0.09, 0.1, 1.0], bins=10)
        self.assertEqual(sum(row["count"] for row in rows), 4)
        self.assertEqual(rows[0]["count"], 2)
        self.assertEqual(rows[-1]["count"], 1)


class DashboardStateHelperTests(unittest.TestCase):
    def test_task_specific_model_defaults(self) -> None:
        models = (
            "majority_baseline",
            "lexical_logistic_regression",
            "character_tfidf_logistic_regression",
        )
        self.assertEqual(model_default_index(models, "character_tfidf_logistic_regression"), 2)
        self.assertEqual(
            model_default_index(
                models,
                "character_tfidf_logistic_regression",
                prefer_lexical=True,
            ),
            1,
        )
        self.assertEqual(model_default_index(models, "missing"), 0)

    def test_batch_result_is_invalidated_by_file_or_model_change(self) -> None:
        original = batch_selection_identity(b"url\nhttps://a.example\n", "model-a")
        state: dict[str, object] = {
            "batch_result": object(),
            "batch_result_identity": original,
        }
        sync_batch_result_state(state, original)
        self.assertIn("batch_result", state)

        changed_file = batch_selection_identity(b"url\nhttps://b.example\n", "model-a")
        sync_batch_result_state(state, changed_file)
        self.assertNotIn("batch_result", state)

        state.update(batch_result=object(), batch_result_identity=changed_file)
        changed_model = batch_selection_identity(b"url\nhttps://b.example\n", "model-b")
        sync_batch_result_state(state, changed_model)
        self.assertNotIn("batch_result", state)

    def test_no_upload_always_removes_previous_batch_result(self) -> None:
        state: dict[str, object] = {"batch_result": object()}
        sync_batch_result_state(state, None)
        self.assertNotIn("batch_result", state)


class ScannerStateAppTests(unittest.TestCase):
    _SOURCE = """
import streamlit as st
from src.services import AppContext, ModelComparison, PredictionResult
from src.ui.pages import render_scanner

class FakeService:
    available_models = ("recommended", "lexical_logistic_regression")
    recommended_model = "recommended"

    def scan(self, url, model_name=None):
        return PredictionResult(
            model_name=model_name or self.recommended_model,
            phishing_score=0.7,
            predicted_label="phishing",
            risk_category="High",
            threshold=0.6,
            latency_ms=1.0,
        )

    def compare(self, url):
        return ModelComparison(tuple(self.scan(url, name) for name in self.available_models))

render_scanner(st, AppContext(FakeService(), ()))
"""

    def test_scan_and_comparison_persist_with_original_identity(self) -> None:
        app = AppTest.from_string(self._SOURCE, default_timeout=10).run()
        app.text_input[0].set_value("https://original.example/path")
        app.selectbox[0].select("lexical_logistic_regression")
        app.button[0].click().run()
        self.assertEqual(
            app.session_state["latest_scan"]["model_name"], "lexical_logistic_regression"
        )

        app.text_input[0].set_value("https://edited.example/path").run()
        self.assertEqual(app.session_state["latest_scan"]["url"], "https://original.example/path")
        self.assertIn("https://original.example/path", [element.value for element in app.code])

        next(
            button for button in app.button if button.label == "Compare all trained models"
        ).click().run()
        self.assertEqual(
            app.session_state["latest_comparison"]["identity"],
            ("https://original.example/path", "lexical_logistic_regression"),
        )
        app.run()
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(
            list(app.dataframe[0].value["model"]),
            [
                "recommended",
                "lexical_logistic_regression",
            ],
        )


if __name__ == "__main__":
    unittest.main()
