"""Tests for manifest-driven model artifact loading.

AI attribution: this test module was generated with OpenAI Codex assistance.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.services import ModelRepository


class ModelRepositoryTests(unittest.TestCase):
    def test_loads_manifest_with_injected_loader_and_threshold(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.fake").write_text("artifact", encoding="utf-8")
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "recommended_model": "hybrid",
                        "models": [
                            {
                                "name": "hybrid",
                                "artifact": "model.fake",
                                "format": "fake",
                                "threshold": 0.42,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sentinel = object()
            loaded = ModelRepository(root, loaders={"fake": lambda _path, _entry: sentinel}).load()
            self.assertIs(loaded.models["hybrid"], sentinel)
            self.assertEqual(loaded.thresholds["hybrid"], 0.42)
            self.assertEqual(loaded.recommended_model, "hybrid")
            self.assertEqual(loaded.warnings, ())

    def test_path_escape_is_skipped_and_reported(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(
                json.dumps(
                    {"models": [{"name": "bad", "artifact": "../bad.fake", "format": "fake"}]}
                ),
                encoding="utf-8",
            )
            loaded = ModelRepository(root, loaders={"fake": lambda *_: object()}).load()
            self.assertEqual(loaded.models, {})
            self.assertTrue(any("escapes" in warning for warning in loaded.warnings))

    def test_missing_manifest_degrades_without_mock_model(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lexical_scaler.joblib").write_bytes(b"an undeclared artifact")
            loaded = ModelRepository(root).load()
            self.assertEqual(loaded.models, {})
            self.assertIsNone(loaded.recommended_model)
            self.assertEqual(loaded.warnings, ("No model manifest was found.",))

    def test_loads_release_and_catalog_from_same_pointer(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "releases" / "trial"
            release.mkdir(parents=True)
            results = root / "results" / "trial"
            results.mkdir(parents=True)
            (release / "model.fake").touch()
            (release / "manifest.json").write_text(
                json.dumps(
                    {"models": [{"name": "trial", "format": "fake", "artifact": "model.fake"}]}
                )
            )
            (root / "current.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "manifest": "releases/trial/manifest.json",
                        "results": "results/trial",
                    }
                )
            )
            repository = ModelRepository(root, loaders={"fake": lambda path, _: path})
            self.assertEqual(repository.resolve_release().results_directory, results.resolve())
            self.assertEqual(repository.load().models["trial"], (release / "model.fake").resolve())


if __name__ == "__main__":
    unittest.main()
