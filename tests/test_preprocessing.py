"""Focused preprocessing tests.

AI attribution: These tests were generated with OpenAI Codex and validate the
course-critical label mapping, leakage prevention, and train-only tokenizer.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CharacterTokenizer,
    DatasetManager,
    DatasetSplitter,
    SplitConfig,
    URLFeatureExtractor,
    clean_phiusiil_frame_with_report,
    is_valid_url,
    parse_url,
    registrable_domain,
)


def test_offline_domain_parsing_and_validation() -> None:
    parsed = parse_url("https://shop.accounts.example.co.uk/login?q=1")
    assert parsed.domain_group == "example.co.uk"
    assert not parsed.is_ip_address
    assert registrable_domain("192.0.2.5") == ("ip:192.0.2.5", True)
    assert is_valid_url("example.com/path")
    assert not is_valid_url("javascript:alert(1)")
    assert not is_valid_url("")


def test_cleaning_inverts_labels_and_audits_quality_issues() -> None:
    raw = pd.DataFrame(
        {
            "URL": [
                "https://legit.example/home",
                "https://phish.test/login",
                "https://phish.test/login",  # same-label duplicate
                "https://conflict.example/a",
                "https://conflict.example/a",
                None,
                "javascript:bad()",
                "https://bad-label.example",
            ],
            "label": [1, 0, 0, 1, 0, 1, 0, 7],
        }
    )
    cleaned, report = clean_phiusiil_frame_with_report(raw)
    assert dict(zip(cleaned["url"], cleaned["label"], strict=True)) == {
        "https://legit.example/home": 0,
        "https://phish.test/login": 1,
    }
    assert report.missing_url_rows == 1
    assert report.invalid_url_rows == 1
    assert report.invalid_label_rows == 1
    assert report.conflicting_url_rows == 2
    assert report.duplicate_rows_removed == 1


def test_lexical_features_are_ordered_and_label_free() -> None:
    extractor = URLFeatureExtractor()
    named = extractor.transform_one("https://192.0.2.10/verify/account?q=1&x=2")
    assert tuple(named) == extractor.feature_names
    assert named["has_ip_address"] == 1.0
    assert named["uses_https"] == 1.0
    assert named["suspicious_keyword_count"] == 2.0
    assert named["num_query_parameters"] == 2.0
    matrix = extractor.transform(["https://example.com", "example.org/path"])
    assert matrix.shape == (2, len(extractor.feature_names))
    assert matrix.dtype == np.float32


def test_character_tokenizer_padding_truncation_unknown_and_round_trip(tmp_path) -> None:
    tokenizer = CharacterTokenizer(max_length=4).fit(["abca", "bc"])
    encoded = tokenizer.encode("azzzzz")
    assert len(encoded) == 4
    assert encoded[0] == tokenizer.vocabulary["a"]
    assert encoded[1:] == [tokenizer.vocabulary["<UNK>"]] * 3
    assert tokenizer.encode("a")[-3:] == [0, 0, 0]

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    restored = CharacterTokenizer.load(path)
    assert restored.to_dict() == tokenizer.to_dict()
    with pytest.raises(RuntimeError):
        CharacterTokenizer().encode("not fitted")


def _grouped_frame(groups: int = 60) -> pd.DataFrame:
    rows = []
    for index in range(groups):
        label = index % 2
        for item in range(2 + index % 3):
            rows.append(
                {
                    "url": f"https://host{item}.domain{index}.example/path/{item}",
                    "label": label,
                    "domain_group": f"domain{index}.example",
                }
            )
    return pd.DataFrame(rows)


def test_grouped_split_is_deterministic_balanced_and_domain_disjoint() -> None:
    frame = _grouped_frame()
    splitter = DatasetSplitter(SplitConfig(random_seed=11, search_trials=64))
    first = splitter.split(frame)
    second = splitter.split(frame)
    first.assert_domain_disjoint()
    assert first.train["url"].tolist() == second.train["url"].tolist()
    summary = first.summary()
    assert summary["domain_overlap"] is False
    assert summary["train"]["ratio"] == pytest.approx(0.70, abs=0.06)
    assert summary["validation"]["ratio"] == pytest.approx(0.15, abs=0.05)
    assert summary["test"]["ratio"] == pytest.approx(0.15, abs=0.05)
    for name in ("train", "validation", "test"):
        assert summary[name]["phishing_rate"] == pytest.approx(0.5, abs=0.12)


def test_grouped_split_balances_large_single_class_domain_groups() -> None:
    """Regression test for class drift found in the first full-data split."""

    rows = []
    for group_index in range(240):
        label = int(group_index < 40)
        group_size = 25 + group_index % 9 if label else 2 + group_index % 3
        rows.extend(
            {
                "url": f"https://host{item}.domain{group_index}.example/{item}",
                "label": label,
                "domain_group": f"domain{group_index}.example",
            }
            for item in range(group_size)
        )
    frame = pd.DataFrame(rows)
    global_rate = float(frame["label"].mean())
    splits = DatasetSplitter(SplitConfig(random_seed=19, search_trials=256)).split(frame)
    for partition in (splits.train, splits.validation, splits.test):
        assert float(partition["label"].mean()) == pytest.approx(global_rate, abs=0.06)


def test_dataset_manager_persists_machine_readable_evidence(tmp_path) -> None:
    frame = _grouped_frame(groups=30).rename(columns={"url": "URL"})
    # Convert internal labels back to the documented source semantics.
    frame["label"] = 1 - frame["label"]
    source = tmp_path / "source.csv"
    output = tmp_path / "processed"
    frame.to_csv(source, index=False)

    manager = DatasetManager(
        DatasetSplitter(SplitConfig(random_seed=7, search_trials=12)),
        tokenizer_max_length=32,
    )
    result = manager.prepare(source, output)
    payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert payload["label_mapping"]["internal_1"] == "phishing"
    assert payload["splits"]["domain_overlap"] is False
    assert payload["tokenizer"]["fit_partition"] == "train"
    assert (output / "train.csv").is_file()
    assert (output / "validation.csv").is_file()
    assert (output / "test.csv").is_file()
    assert (output / "character_tokenizer.json").is_file()
