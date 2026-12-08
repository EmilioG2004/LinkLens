"""Tests for bounded uploads and spreadsheet-safe batch exports.

AI attribution: this test module was generated with OpenAI Codex assistance.
"""

from __future__ import annotations

import csv
import unittest

from src.services import BatchInputError, BatchProcessor, PredictionService


class _Predictor:
    def predict_score(self, url: str) -> float:
        return 0.8 if "login" in url else 0.2


class BatchProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = BatchProcessor(
            PredictionService({"model": _Predictor()}), max_bytes=500, max_rows=2
        )

    def test_analyzes_valid_rows_and_preserves_invalid_row_error(self) -> None:
        payload = b"url\nhttps://example.com\nhttps://login.example/account\n"
        result = self.processor.analyze_csv(payload)
        self.assertEqual(result.summary.total_rows, 2)
        self.assertEqual(result.summary.phishing_rows, 1)
        self.assertEqual(result.summary.legitimate_rows, 1)
        self.assertEqual(result.summary.invalid_rows, 0)

    def test_export_neutralizes_formula_like_invalid_input(self) -> None:
        processor = BatchProcessor(PredictionService({"model": _Predictor()}))
        result = processor.analyze_csv(b"url\n=HYPERLINK(1)\nhttps://example.com\n")
        exported = processor.to_safe_csv(result).decode("utf-8")
        self.assertIn("'=HYPERLINK(1)", exported)
        self.assertEqual(result.summary.invalid_rows, 1)

    def test_rejects_size_row_header_and_empty_data_limits(self) -> None:
        with self.assertRaises(BatchInputError):
            self.processor.analyze_csv(b"x" * 501)
        with self.assertRaises(BatchInputError):
            self.processor.analyze_csv(
                b"url\nhttps://a.example\nhttps://b.example\nhttps://c.example\n"
            )
        with self.assertRaises(BatchInputError):
            self.processor.analyze_csv(b"address\nhttps://example.com\n")
        with self.assertRaises(BatchInputError):
            self.processor.analyze_csv(b"url\n")

    def test_malformed_or_excessively_long_csv_field_has_actionable_error(self) -> None:
        limit = csv.field_size_limit()
        processor = BatchProcessor(
            PredictionService({"model": _Predictor()}), max_bytes=limit + 1_000
        )
        cases = (
            b'url\n"https://example.com\n',
            b"url\n" + b"a" * (limit + 1) + b"\n",
        )
        for payload in cases:
            with (
                self.subTest(size=len(payload)),
                self.assertRaisesRegex(BatchInputError, "quotes are balanced.*each field under"),
            ):
                processor.analyze_csv(payload)


if __name__ == "__main__":
    unittest.main()
