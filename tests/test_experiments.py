"""Focused tests for experiment controls and evidence generation.

AI assistance attribution: this test module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import EvaluationResult, compute_binary_metrics
from src.experiments.analysis import defang_url, error_examples, performance_by_url_length
from src.experiments.cli import build_parser, config_from_args
from src.experiments.config import ExperimentConfig
from src.experiments.data import ExperimentFrames, deterministic_subset, stratified_subset
from src.experiments.runner import ExperimentRunner


def _frame(prefix: str, size: int) -> pd.DataFrame:
    rows = []
    for index in range(size):
        label = index % 2
        cue = "verify-account" if label else "article"
        rows.append(
            {
                "url": f"https://{prefix}{index}.example/{cue}/{index}?source=test",
                "label": label,
                "domain_group": f"{prefix}-domain-{index}",
            }
        )
    return pd.DataFrame(rows)


def _write_splits(directory: Path) -> ExperimentFrames:
    directory.mkdir(parents=True)
    frames = ExperimentFrames(
        train=_frame("train", 60),
        validation=_frame("validation", 24),
        test=_frame("test", 24),
    )
    frames.assert_valid()
    for name, frame in frames.items():
        frame.to_csv(directory / f"{name}.csv", index=False)
    return frames


def test_stratified_subset_is_deterministic_and_preserves_classes() -> None:
    frame = _frame("sample", 100)
    first = stratified_subset(frame, 21, seed=17)
    second = stratified_subset(frame, 21, seed=17)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 21
    assert set(first["label"]) == {0, 1}
    assert abs(float(first["label"].mean()) - 0.5) < 0.06


def test_held_out_subset_membership_does_not_depend_on_labels() -> None:
    frame = _frame("heldout", 100)
    relabeled = frame.copy()
    relabeled["label"] = 1 - relabeled["label"]

    first = deterministic_subset(frame, 20, seed=91)
    second = deterministic_subset(relabeled, 20, seed=91)

    assert first["url"].tolist() == second["url"].tolist()


def test_analysis_defangs_urls_and_groups_errors_by_length() -> None:
    frame = pd.DataFrame(
        {
            "url": [
                "https://safe.example/home",
                "http://login.example/verify-account",
                "https://long.example/" + "a" * 100,
                "https://docs.example/article",
            ],
            "label": [0, 1, 1, 0],
            "domain_group": ["safe.example", "login.example", "long.example", "docs.example"],
        }
    )
    scores = np.asarray([0.9, 0.1, 0.8, 0.2])
    labels = frame["label"].to_numpy()
    result = EvaluationResult(
        model_name="test_model",
        split="test",
        threshold=0.5,
        sample_count=4,
        mean_latency_ms=0.1,
        metrics=compute_binary_metrics(labels, scores),
        labels=labels,
        scores=scores,
    )

    errors = error_examples(frame, result, limit_per_type=2)
    length = performance_by_url_length(frame, result)

    assert set(errors["error_type"]) == {"false_positive", "false_negative"}
    assert errors["defanged_url"].str.contains(r"\[\.\]", regex=True).all()
    assert not errors["defanged_url"].str.contains("http://", regex=False).any()
    assert length["sample_count"].sum() == 4
    assert defang_url("https://example.test") == "hxxps[:]//example[.]test"


def test_cli_profile_and_speed_flags() -> None:
    args = build_parser().parse_args(
        ["--profile", "smoke", "--baselines-only", "--device", "cpu", "--train-limit", "80"]
    )
    config = config_from_args(args)

    assert config.train_limit == 80
    assert config.validation_limit == 400
    assert config.run_neural is False
    assert config.run_tuning is False
    assert config.device == "cpu"


def test_baseline_runner_writes_actual_artifacts_and_cleans_stale_figures(
    tmp_path: Path,
) -> None:
    data_directory = tmp_path / "processed"
    _write_splits(data_directory)
    output = tmp_path / "results"
    figures = output / "figures"
    figures.mkdir(parents=True)
    stale = figures / "ablation_study.png"
    stale.write_bytes(b"stale")
    checkpoints = tmp_path / "checkpoints"
    config = ExperimentConfig(
        data_directory=data_directory,
        output_directory=output,
        checkpoint_directory=checkpoints,
        train_limit=None,
        validation_limit=None,
        test_limit=None,
        device="cpu",
        run_neural=False,
        run_tuning=False,
        run_ablation=False,
        tfidf_min_df=1,
        tfidf_max_features=500,
        epochs=1,
        tuning_epochs=1,
        ablation_epochs=1,
    )

    result = ExperimentRunner(config).run()

    assert result.model_count == 3
    assert result.model_comparison_path.is_file()
    assert result.metrics_path.is_file()
    assert not stale.exists()
    comparison = pd.read_csv(result.model_comparison_path)
    assert set(comparison["model"]) == {
        "majority_baseline",
        "lexical_logistic_regression",
        "character_tfidf_logistic_regression",
    }
    assert comparison["sample_count"].eq(24).all()
    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics["recommended_model"] == result.recommended_model
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["recommended_model"] == result.recommended_model
    assert len(manifest["models"]) == 3
    assert {entry["format"] for entry in manifest["models"]} == {"joblib"}
    assert (output / "error_analysis.csv").is_file()
    assert (output / "figures" / "model_comparison.png").is_file()
