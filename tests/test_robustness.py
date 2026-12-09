"""Focused tests for aggregate-only robustness and external-holdout evidence.

AI assistance attribution: OpenAI Codex helped write these regression tests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.experiments.data import ExperimentFrames
from src.experiments.robustness import (
    load_external_holdout,
    load_external_provenance,
    matched_format_cohort,
    operating_metrics,
    paired_domain_bootstrap_ap_delta,
    run_robustness_audit,
    select_threshold_at_fpr,
    shortcut_baseline_aggregate,
    url_format_shortcut_scores,
)
from src.preprocessing.url_utils import parse_url


class _FakePredictor:
    def __init__(self, *, offset: float = 0.0) -> None:
        self.offset = offset

    def predict_scores(self, urls: list[str]) -> np.ndarray:
        values = []
        for url in urls:
            cue = any(token in url for token in ("phish", "verify", "/help"))
            values.append(min(max((0.85 if cue else 0.15) + self.offset, 0.001), 0.999))
        return np.asarray(values, dtype=np.float64)

    def explain(self, url: str) -> dict[str, float]:
        return {
            "url_length": float(len(url)) / 100.0,
            "uses_https": -0.5 if url.startswith("https://") else 0.5,
        }


def _domain(url: str) -> str:
    return parse_url(url).domain_group


def _frame(prefix: str) -> pd.DataFrame:
    rows = []
    specifications = (
        (f"https://www.{prefix}-benign-a.test", 0),
        (f"https://www.{prefix}-phish-a.test", 1),
        (f"https://{prefix}-benign-b.test", 0),
        (f"https://{prefix}-phish-b.test", 1),
        (f"https://www.{prefix}-benign-c.test/help", 0),
        (f"https://www.{prefix}-phish-c.test/help", 1),
        (f"http://www.{prefix}-benign-d.test", 0),
        (f"http://www.{prefix}-phish-d.test", 1),
    )
    for url, label in specifications:
        rows.append({"url": url, "label": label, "domain_group": _domain(url)})
    return pd.DataFrame(rows)


def _write_project(root: Path) -> tuple[ExperimentFrames, list[str]]:
    data = root / "data" / "processed"
    results = root / "results"
    data.mkdir(parents=True)
    results.mkdir(parents=True)
    frames = ExperimentFrames(
        train=_frame("train"),
        validation=_frame("validation"),
        test=_frame("test"),
    )
    frames.assert_valid()
    all_urls: list[str] = []
    for name, frame in frames.items():
        frame.to_csv(data / f"{name}.csv", index=False)
        all_urls.extend(frame["url"].tolist())
    metadata = {
        "config": {
            "data_directory": "data/processed",
            "seed": 42,
            "train_limit": None,
            "validation_limit": None,
            "test_limit": None,
        },
        "sample_membership": frames.summary(),
    }
    (results / "experiment_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return frames, all_urls


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_url_format_shortcut_and_matched_cohort_are_deterministic() -> None:
    frame = _frame("cohort")
    scores = url_format_shortcut_scores(frame["url"].tolist())
    aggregate = shortcut_baseline_aggregate(frame)
    first_positions, first_summary = matched_format_cohort(frame, seed=17)
    second_positions, second_summary = matched_format_cohort(frame, seed=17)

    assert scores.tolist()[:2] == [0.0, 0.0]
    assert aggregate["canonical_benign_rows"] == 1
    assert aggregate["canonical_phishing_rows"] == 1
    assert np.array_equal(first_positions, second_positions)
    assert first_summary == second_summary
    assert first_summary["selected_benign"] == first_summary["selected_phishing"]
    assert first_summary["strata_with_both_classes"] == 4


def test_bootstrap_threshold_selection_and_undefined_denominators() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1])
    reference = np.asarray([0.1, 0.4, 0.7, 0.3, 0.6, 0.8])
    challenger = np.asarray([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    groups = ["a", "b", "c", "d", "e", "f"]

    bootstrap = paired_domain_bootstrap_ap_delta(
        labels,
        reference,
        challenger,
        groups,
        replicates=100,
        seed=9,
    )
    selection = select_threshold_at_fpr(labels, challenger, fpr_budget=0.0)
    selected_metrics = operating_metrics(labels, challenger, selection["threshold"])
    positive_only = operating_metrics([1, 1], [0.2, 0.8], 0.5)

    assert bootstrap["valid_replicates"] > 0
    assert bootstrap["point_delta_challenger_minus_reference"] > 0
    assert selected_metrics["false_positive_rate"] == 0.0
    assert selected_metrics["recall"] == 1.0
    assert positive_only["false_positive_rate"] is None


def test_external_holdout_excludes_overlap_and_verifies_provenance(tmp_path: Path) -> None:
    overlap_url = "https://overlap.test/original"
    rows = pd.DataFrame(
        {
            "URL": [
                "https://overlap.test/new-path",
                "https://new-benign.test/",
                "https://new-phish.test/verify",
                "https://new-benign.test/",
                "not a url",
            ],
            "LABEL": [0, 0, 1, 0, 1],
        }
    )
    external = tmp_path / "external.csv"
    rows.to_csv(external, index=False)
    provenance = tmp_path / "external.source.json"
    provenance.write_text(
        json.dumps(
            {
                "repository": "example/source",
                "revision": "abc123",
                "sample_rows": len(rows),
                "sha256": _sha256(external),
            }
        ),
        encoding="utf-8",
    )

    eligible, summary = load_external_holdout(
        external,
        excluded_domain_groups={_domain(overlap_url)},
        url_column="url",
        label_column="label",
    )
    source = load_external_provenance(provenance, external_csv=external)

    assert summary["prepared_overlap_rows_removed"] == 1
    assert summary["duplicate_rows_removed"] == 1
    assert summary["invalid_url_rows"] == 1
    assert summary["eligible_rows"] == 2
    assert set(eligible["label"]) == {0, 1}
    assert source["sha256_verified"] is True


def test_full_audit_persists_only_aggregate_evidence(tmp_path: Path) -> None:
    frames, internal_urls = _write_project(tmp_path)
    external_rows = pd.DataFrame(
        {
            "url": [
                frames.train.iloc[0]["url"] + "/overlap",
                "https://external-benign.test/",
                "https://external-phish.test/verify",
            ],
            "label": [0, 0, 1],
        }
    )
    external = tmp_path / "external.csv"
    external_rows.to_csv(external, index=False)
    provenance = tmp_path / "external.source.json"
    provenance.write_text(
        json.dumps(
            {
                "repository": "example/source",
                "revision": "abc123",
                "sample_rows": len(external_rows),
                "sha256": _sha256(external),
            }
        ),
        encoding="utf-8",
    )
    model_names = (
        "majority_baseline",
        "lexical_logistic_regression",
        "character_tfidf_logistic_regression",
        "character_cnn",
        "hybrid",
    )
    predictor_set = SimpleNamespace(
        models={
            name: _FakePredictor(offset=index * 0.005) for index, name in enumerate(model_names)
        },
        thresholds={name: 0.5 for name in model_names},
        recommended_model="character_tfidf_logistic_regression",
        warnings=(),
    )
    output = tmp_path / "results" / "robustness_audit.json"

    payload = run_robustness_audit(
        tmp_path,
        external_csv=external,
        external_provenance=provenance,
        output_path=output.relative_to(tmp_path),
        fpr_budget=0.0,
        bootstrap_replicates=20,
        batch_size=16,
        predictor_set=predictor_set,
    )

    lexical = tmp_path / "results" / "robustness_audit_lexical_explanations.csv"
    occlusion = tmp_path / "results" / "robustness_audit_neural_occlusion.csv"
    persisted = output.read_text(encoding="utf-8")
    persisted += lexical.read_text(encoding="utf-8")
    persisted += occlusion.read_text(encoding="utf-8")
    raw_urls = [*internal_urls, *external_rows["url"].tolist()]

    assert payload["published_membership"]["matches_metadata"] is True
    assert payload["external_holdout"]["status"] == "evaluated"
    assert payload["external_holdout"]["provenance"]["sha256_verified"] is True
    assert payload["external_holdout"]["cohort"]["prepared_overlap_rows_removed"] == 1
    assert payload["interpretability_artifacts"]["lexical_rows"] > 0
    assert payload["interpretability_artifacts"]["neural_occlusion_rows"] > 0
    assert lexical.is_file() and occlusion.is_file()
    assert all(url not in persisted for url in raw_urls)
