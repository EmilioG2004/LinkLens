"""Focused tests for experiment controls and evidence generation.

AI assistance attribution: this test module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.classifiers import MajorityClassifier
from src.config import PROJECT_ROOT
from src.evaluation import EvaluationResult, compute_binary_metrics
from src.experiments.analysis import defang_url, error_examples, performance_by_url_length
from src.experiments.cli import build_parser, config_from_args
from src.experiments.config import ExperimentConfig
from src.experiments.data import ExperimentFrames, deterministic_subset, stratified_subset
from src.experiments.runner import ExperimentRunner
from src.services.bootstrap import load_url_predictors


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
        [
            "--profile",
            "smoke",
            "--generation-id",
            "cli-smoke",
            "--baselines-only",
            "--device",
            "cpu",
            "--train-limit",
            "80",
        ]
    )
    config = config_from_args(args)

    assert config.profile == "smoke"
    assert config.generation_id == "cli-smoke"
    assert config.train_limit == 80
    assert config.validation_limit == 400
    assert config.run_neural is False
    assert config.run_tuning is False
    assert config.device == "cpu"


def test_runner_publishes_portable_immutable_generation(tmp_path: Path) -> None:
    data_directory = tmp_path / "processed"
    _write_splits(data_directory)
    output = tmp_path / "custom evidence" / "results"
    checkpoints = tmp_path / "custom model store" / "checkpoints"
    output.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    old_result = output / "legacy-result.txt"
    old_checkpoint = checkpoints / "legacy-model.bin"
    old_result.write_text("preserve me", encoding="utf-8")
    old_checkpoint.write_bytes(b"preserve me")
    config = ExperimentConfig(
        profile="test",
        generation_id="portable-neural-test",
        data_directory=data_directory,
        output_directory=output,
        checkpoint_directory=checkpoints,
        train_limit=None,
        validation_limit=None,
        test_limit=None,
        device="cpu",
        run_neural=True,
        run_tuning=False,
        run_ablation=False,
        tfidf_min_df=1,
        tfidf_max_features=500,
        max_url_length=80,
        batch_size=16,
        embedding_dim=8,
        num_filters=8,
        hidden_dim=12,
        lexical_hidden_dim=8,
        epochs=1,
        tuning_epochs=1,
        ablation_epochs=1,
    )

    result = ExperimentRunner(config).run()

    assert result.generation_id == "portable-neural-test"
    assert result.model_count == 5
    assert result.result_directory == output.resolve() / "runs" / result.generation_id
    assert result.checkpoint_directory == (
        checkpoints.resolve() / "releases" / result.generation_id
    )
    assert result.model_comparison_path.is_file()
    assert result.metrics_path.is_file()
    assert old_result.read_text(encoding="utf-8") == "preserve me"
    assert old_checkpoint.read_bytes() == b"preserve me"
    comparison = pd.read_csv(result.model_comparison_path)
    assert set(comparison["model"]) == {
        "majority_baseline",
        "lexical_logistic_regression",
        "character_tfidf_logistic_regression",
        "character_cnn",
        "hybrid",
    }
    assert comparison["sample_count"].eq(24).all()
    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics["recommended_model"] == result.recommended_model
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["generation_id"] == result.generation_id
    assert manifest["recommended_model"] == result.recommended_model
    assert len(manifest["models"]) == 5
    assert {entry["format"] for entry in manifest["models"]} == {
        "joblib",
        "neural_checkpoint",
    }
    for entry in manifest["models"]:
        artifact = Path(entry["artifact"])
        assert not artifact.is_absolute()
        assert (result.manifest_path.parent / artifact).is_file()
        for companion in ("tokenizer", "scaler"):
            if companion in entry:
                companion_path = Path(entry[companion])
                assert not companion_path.is_absolute()
                assert (result.manifest_path.parent / companion_path).is_file()
    neural_entries = {
        entry["name"]: entry
        for entry in manifest["models"]
        if entry["format"] == "neural_checkpoint"
    }
    assert neural_entries["character_cnn"]["tokenizer"] == "character_tokenizer.json"
    assert "scaler" not in neural_entries["character_cnn"]
    assert neural_entries["hybrid"]["scaler"] == "lexical_scaler.joblib"

    pointer_text = result.pointer_path.read_text(encoding="utf-8")
    pointer = json.loads(pointer_text)
    assert pointer["generation_id"] == result.generation_id
    assert (checkpoints / pointer["manifest"]).resolve() == result.manifest_path
    assert (checkpoints / pointer["results"]).resolve() == result.result_directory

    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["config"]["generation_id"] == result.generation_id
    assert metadata["provenance"]["packages"]["scikit-learn"]
    for split in ("train", "validation", "test"):
        membership_hash = metadata["provenance"]["selected_membership"][split]["sha256"]
        assert len(membership_hash) == 64
    assert (result.result_directory / "run_config.json").is_file()
    assert (result.result_directory / "error_analysis.csv").is_file()
    assert (result.result_directory / "figures" / "model_comparison.png").is_file()

    loaded = load_url_predictors(PROJECT_ROOT, checkpoints)
    assert not loaded.warnings
    assert loaded.recommended_model == result.recommended_model
    assert set(loaded.models) == set(comparison["model"])

    with pytest.raises(FileExistsError, match="generation is immutable"):
        ExperimentRunner(config).run()
    assert result.pointer_path.read_text(encoding="utf-8") == pointer_text


@pytest.mark.parametrize("failure_kind", ["input", "training"])
def test_failed_generation_preserves_active_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    output = tmp_path / "results"
    checkpoints = tmp_path / "checkpoints"
    prior_results = output / "runs" / "prior"
    prior_release = checkpoints / "releases" / "prior"
    prior_results.mkdir(parents=True)
    prior_release.mkdir(parents=True)
    (prior_results / "metrics.json").write_text('{"prior": true}\n', encoding="utf-8")
    prior_model = MajorityClassifier().fit([], np.asarray([0, 1], dtype=np.int64))
    joblib.dump(prior_model, prior_release / "majority_baseline.joblib")
    (prior_release / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "recommended_model": "majority_baseline",
                "models": [
                    {
                        "name": "majority_baseline",
                        "artifact": "majority_baseline.joblib",
                        "format": "joblib",
                        "threshold": 0.5,
                    }
                ],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    pointer = {
        "schema_version": 1,
        "generation_id": "prior",
        "manifest": "releases/prior/manifest.json",
        "results": "../results/runs/prior",
    }
    pointer_path = checkpoints / "current.json"
    pointer_path.write_text(json.dumps(pointer, sort_keys=True) + "\n", encoding="utf-8")
    original_pointer = pointer_path.read_bytes()
    active_before = load_url_predictors(PROJECT_ROOT, checkpoints)
    assert not active_before.warnings
    score_before = active_before.models["majority_baseline"].predict_score(
        "https://www.example.com/"
    )
    generation = f"failed-{failure_kind}"

    if failure_kind == "training":
        data_directory = tmp_path / "processed"
        _write_splits(data_directory)

        def fail_fit(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("injected training failure")

        monkeypatch.setattr(
            "src.experiments.runner.LexicalLogisticClassifier.fit",
            fail_fit,
        )
    else:
        data_directory = tmp_path / "missing-processed-data"

    config = ExperimentConfig(
        generation_id=generation,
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
    )

    with pytest.raises((FileNotFoundError, RuntimeError)):
        ExperimentRunner(config).run()

    assert pointer_path.read_bytes() == original_pointer
    assert (prior_results / "metrics.json").is_file()
    assert (prior_release / "manifest.json").is_file()
    active_after = load_url_predictors(PROJECT_ROOT, checkpoints)
    assert not active_after.warnings
    assert active_after.recommended_model == "majority_baseline"
    assert (
        active_after.models["majority_baseline"].predict_score("https://www.example.com/")
        == score_before
    )
    assert not (output / "runs" / generation).exists()
    assert not (checkpoints / "releases" / generation).exists()
    for failure_path in (
        output / ".staging" / f"results-{generation}" / "failure.json",
        checkpoints / ".staging" / f"checkpoints-{generation}" / "failure.json",
    ):
        payload = json.loads(failure_path.read_text(encoding="utf-8"))
        assert payload["generation_id"] == generation
        assert payload["published"] is False
