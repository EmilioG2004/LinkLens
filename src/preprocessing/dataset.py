"""PhiUSIIL schema validation, cleaning, and persisted split preparation.

AI attribution: This file was generated with OpenAI Codex. It explicitly
inverts the source label (source 1=legitimate, 0=phishing) so phishing is the
positive class internally. See ``ATTRIBUTION.md``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .splitter import DatasetSplits, DatasetSplitter, SplitConfig
from .tokenizer import CharacterTokenizer
from .url_utils import parse_url

_URL_COLUMN_NAMES = ("url", "url_string", "urlstring", "website", "link")
_LABEL_COLUMN_NAMES = ("label", "class", "target", "status")


@dataclass(frozen=True)
class CleaningReport:
    input_rows: int
    missing_url_rows: int
    invalid_url_rows: int
    invalid_label_rows: int
    conflicting_url_rows: int
    duplicate_rows_removed: int
    output_rows: int
    source_legitimate_rows: int
    source_phishing_rows: int


@dataclass(frozen=True)
class PreparationResult:
    splits: DatasetSplits
    cleaning_report: CleaningReport
    tokenizer: CharacterTokenizer
    summary_path: Path


def discover_schema(frame: pd.DataFrame) -> tuple[str, str]:
    """Discover raw URL and source-label columns case-insensitively."""

    normalized = {str(column).strip().lower(): str(column) for column in frame.columns}
    url_column = next((normalized[name] for name in _URL_COLUMN_NAMES if name in normalized), None)
    label_column = next(
        (normalized[name] for name in _LABEL_COLUMN_NAMES if name in normalized), None
    )
    if url_column is None or label_column is None:
        raise ValueError(
            "could not identify URL/label columns; available columns: "
            f"{[str(column) for column in frame.columns]}"
        )
    return url_column, label_column


def _source_label(value: object) -> int | None:
    """Coerce PhiUSIIL source labels while preserving their documented meaning."""

    if pd.isna(value):
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        named = {"legitimate": 1, "benign": 1, "phishing": 0, "malicious": 0}
        if normalized in named:
            return named[normalized]
        value = normalized
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric not in (0.0, 1.0):
        return None
    return int(numeric)


def clean_phiusiil_frame_with_report(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a raw PhiUSIIL frame and return canonical columns plus audit counts."""

    url_column, label_column = discover_schema(frame)
    working = pd.DataFrame(
        {
            "url": frame[url_column],
            "source_label": frame[label_column],
        }
    )
    missing_mask = working["url"].isna() | working["url"].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    missing_count = int(missing_mask.sum())
    working = working.loc[~missing_mask].copy()

    working["source_label"] = working["source_label"].map(_source_label)
    invalid_label_mask = working["source_label"].isna()
    invalid_label_count = int(invalid_label_mask.sum())
    working = working.loc[~invalid_label_mask].copy()
    working["source_label"] = working["source_label"].astype("int8")
    working["url"] = working["url"].map(
        lambda value: value.strip() if isinstance(value, str) else value
    )

    parsed_values: list[Any | None] = []
    for value in working["url"]:
        try:
            parsed_values.append(parse_url(value))
        except (ValueError, RuntimeError):
            parsed_values.append(None)
    invalid_url_mask = pd.Series([value is None for value in parsed_values], index=working.index)
    invalid_url_count = int(invalid_url_mask.sum())
    working = working.loc[~invalid_url_mask].copy()
    valid_parsed = [value for value in parsed_values if value is not None]
    working["domain_group"] = [value.domain_group for value in valid_parsed]

    labels_per_url = working.groupby("url")["source_label"].nunique()
    conflicting_urls = set(labels_per_url[labels_per_url > 1].index)
    conflict_mask = working["url"].isin(conflicting_urls)
    conflicting_rows = int(conflict_mask.sum())
    working = working.loc[~conflict_mask].copy()

    before_deduplication = len(working)
    working = working.drop_duplicates(subset=["url", "source_label"], keep="first")
    duplicate_rows = int(before_deduplication - len(working))
    source_legitimate = int((working["source_label"] == 1).sum())
    source_phishing = int((working["source_label"] == 0).sum())

    # The source mapping is 1=legitimate and 0=phishing. LinkLens consistently
    # uses phishing as positive, so the transformation is intentionally 1-y.
    working["label"] = (1 - working["source_label"]).astype("int8")
    cleaned = working[["url", "label", "domain_group"]].reset_index(drop=True)
    report = CleaningReport(
        input_rows=int(len(frame)),
        missing_url_rows=missing_count,
        invalid_url_rows=invalid_url_count,
        invalid_label_rows=invalid_label_count,
        conflicting_url_rows=conflicting_rows,
        duplicate_rows_removed=duplicate_rows,
        output_rows=int(len(cleaned)),
        source_legitimate_rows=source_legitimate,
        source_phishing_rows=source_phishing,
    )
    return cleaned, report


def clean_phiusiil_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only the canonical cleaned frame for convenient programmatic use."""

    cleaned, _ = clean_phiusiil_frame_with_report(frame)
    return cleaned


class DatasetManager:
    """Orchestrate raw CSV cleaning, grouped splitting, and artifact persistence."""

    def __init__(
        self,
        splitter: DatasetSplitter | None = None,
        *,
        tokenizer_max_length: int = 200,
    ) -> None:
        self.splitter = splitter or DatasetSplitter()
        self.tokenizer_max_length = tokenizer_max_length

    def prepare(
        self,
        csv_path: str | Path,
        output_directory: str | Path,
        *,
        max_rows: int | None = None,
    ) -> PreparationResult:
        """Prepare persisted splits; learned tokenizer state uses train only."""

        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        frame = pd.read_csv(csv_path, low_memory=False)
        if max_rows is not None:
            if max_rows <= 0:
                raise ValueError("max_rows must be positive")
            if len(frame) > max_rows:
                seed = self.splitter.config.random_seed
                frame = frame.sample(n=max_rows, random_state=seed).reset_index(drop=True)

        cleaned, report = clean_phiusiil_frame_with_report(frame)
        splits = self.splitter.split(cleaned)
        tokenizer = CharacterTokenizer(max_length=self.tokenizer_max_length).fit(
            splits.train["url"]
        )

        destination = Path(output_directory)
        destination.mkdir(parents=True, exist_ok=True)
        splits.train.to_csv(destination / "train.csv", index=False)
        splits.validation.to_csv(destination / "validation.csv", index=False)
        splits.test.to_csv(destination / "test.csv", index=False)
        tokenizer.save(destination / "character_tokenizer.json")
        summary = {
            "source_file": str(csv_path),
            "label_mapping": {
                "source_1": "legitimate",
                "source_0": "phishing",
                "internal_1": "phishing",
                "internal_0": "legitimate",
            },
            "cleaning": asdict(report),
            "splits": splits.summary(),
            "split_config": asdict(self.splitter.config),
            "tokenizer": {
                "fit_partition": "train",
                "max_length": tokenizer.max_length,
                "vocab_size": tokenizer.vocab_size,
            },
        }
        summary_path = destination / "preprocessing_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        return PreparationResult(splits, report, tokenizer, summary_path)


__all__ = [
    "CleaningReport",
    "DatasetManager",
    "PreparationResult",
    "SplitConfig",
    "clean_phiusiil_frame",
    "clean_phiusiil_frame_with_report",
    "discover_schema",
]
