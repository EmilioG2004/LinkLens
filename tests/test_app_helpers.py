"""Tests for UI artifact readers that do not require a Streamlit runtime.

AI attribution: this test module was generated with OpenAI Codex assistance.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ui.artifacts import ResultCatalog, flatten_metric_payload, score_histogram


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


if __name__ == "__main__":
    unittest.main()
