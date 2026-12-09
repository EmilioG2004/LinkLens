"""Membership, cohort, and external-input handling for robustness evidence.

AI assistance attribution: OpenAI Codex helped implement these data checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.experiments.data import ExperimentFrames, load_experiment_frames
from src.preprocessing.url_utils import parse_url

from .robustness_statistics import operating_metrics

_EXPLICIT_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def resolve_project_input(project_root: Path, value: str | Path) -> Path:
    """Resolve trusted published inputs without permitting a repository escape."""

    path = (project_root / Path(value)).resolve()
    try:
        path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError("published metadata path escapes the project root") from exc
    return path


def _summary_matches(expected: Mapping[str, Any], observed: Mapping[str, Any]) -> bool:
    if bool(expected.get("domain_overlap")) != bool(observed.get("domain_overlap")):
        return False
    integer_keys = ("rows", "domain_groups", "phishing_rows", "legitimate_rows")
    for split in ("train", "validation", "test"):
        expected_split = expected.get(split)
        observed_split = observed.get(split)
        if not isinstance(expected_split, Mapping) or not isinstance(observed_split, Mapping):
            return False
        if any(int(expected_split[key]) != int(observed_split[key]) for key in integer_keys):
            return False
        if not math.isclose(
            float(expected_split["phishing_rate"]),
            float(observed_split["phishing_rate"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            return False
    return True


def load_published_membership(
    project_root: str | Path,
    *,
    metadata_path: str | Path = "results/experiment_metadata.json",
) -> tuple[ExperimentFrames, dict[str, Any]]:
    """Recreate the exact deterministic membership recorded by the published run."""

    root = Path(project_root).resolve()
    metadata_file = resolve_project_input(root, metadata_path)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    config = metadata.get("config")
    expected = metadata.get("sample_membership")
    if not isinstance(config, Mapping) or not isinstance(expected, Mapping):
        raise ValueError("experiment metadata lacks config or sample_membership")
    data_directory = resolve_project_input(root, str(config["data_directory"]))
    frames = load_experiment_frames(
        data_directory,
        train_limit=config.get("train_limit"),
        validation_limit=config.get("validation_limit"),
        test_limit=config.get("test_limit"),
        seed=int(config["seed"]),
    )
    frames.assert_valid(check_test_labels=True)
    if not _summary_matches(expected, frames.summary()):
        raise ValueError("recreated membership does not match published experiment metadata")
    return frames, metadata


def _explicit_scheme(url: str) -> str:
    if not _EXPLICIT_SCHEME.match(url):
        return "schemeless"
    return urlsplit(url).scheme.casefold()


def _format_signature(url: str) -> str:
    parsed = parse_url(url)
    hostname = parsed.hostname.casefold().rstrip(".")
    root_hosts = {parsed.domain_group.casefold(), f"www.{parsed.domain_group.casefold()}"}
    fields = (
        ("scheme", _explicit_scheme(parsed.normalized)),
        ("www", int(hostname.startswith("www."))),
        ("root_host", int(hostname in root_hosts)),
        ("path", int(bool(parsed.parts.path.strip("/")))),
        ("query", int(bool(parsed.parts.query))),
    )
    return ";".join(f"{name}={value}" for name, value in fields)


def _is_canonical_benign_template(url: str) -> bool:
    """Return whether a URL has the dominant source-wide benign template."""

    parsed = parse_url(url)
    hostname = parsed.hostname.casefold().rstrip(".")
    return bool(
        _explicit_scheme(parsed.normalized) == "https"
        and hostname.startswith("www.")
        and parsed.parts.path in ("", "/")
        and not parsed.parts.query
        and not parsed.parts.fragment
    )


def url_format_shortcut_scores(urls: Sequence[str]) -> NDArray[np.float64]:
    """Score the canonical HTTPS/www/root-only shape as benign and all else phishing."""

    return np.asarray(
        [0.0 if _is_canonical_benign_template(str(url)) else 1.0 for url in urls],
        dtype=np.float64,
    )


def shortcut_baseline_aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    urls = frame["url"].astype(str).tolist()
    labels = frame["label"].to_numpy(dtype=np.int64)
    canonical = np.asarray([_is_canonical_benign_template(url) for url in urls], dtype=bool)
    metrics = operating_metrics(labels, (~canonical).astype(np.float64), 0.5)
    metrics["canonical_template_rows"] = int(canonical.sum())
    metrics["canonical_benign_rows"] = int(np.logical_and(canonical, labels == 0).sum())
    metrics["canonical_phishing_rows"] = int(np.logical_and(canonical, labels == 1).sum())
    metrics["rule"] = "https + www + empty-or-slash path + no query/fragment => benign"
    return metrics


def matched_format_cohort(
    frame: pd.DataFrame, *, seed: int
) -> tuple[NDArray[np.int64], dict[str, Any]]:
    """Select equal class counts within coarse URL-format strata."""

    urls = frame["url"].astype(str).tolist()
    labels = frame["label"].to_numpy(dtype=np.int64)
    signatures = [_format_signature(url) for url in urls]
    grouped: dict[tuple[str, int], list[int]] = {}
    for position, (signature, label) in enumerate(zip(signatures, labels, strict=True)):
        grouped.setdefault((signature, int(label)), []).append(position)

    def stable_key(position: int) -> bytes:
        value = f"{seed}:{urls[position]}".encode("utf-8", errors="surrogatepass")
        return hashlib.sha256(value).digest()

    selected: list[int] = []
    strata: list[dict[str, Any]] = []
    for signature in sorted(set(signatures)):
        benign = grouped.get((signature, 0), [])
        phishing = grouped.get((signature, 1), [])
        matched_count = min(len(benign), len(phishing))
        if matched_count == 0:
            continue
        selected.extend(sorted(benign, key=stable_key)[:matched_count])
        selected.extend(sorted(phishing, key=stable_key)[:matched_count])
        strata.append(
            {
                "signature": signature,
                "available_benign": len(benign),
                "available_phishing": len(phishing),
                "selected_per_class": matched_count,
            }
        )
    positions = np.asarray(sorted(selected), dtype=np.int64)
    return positions, {
        "definition": "equal class counts within scheme/www/root-host/path/query strata",
        "strata_with_both_classes": len(strata),
        "selected_rows": int(positions.size),
        "selected_benign": int((labels[positions] == 0).sum()) if positions.size else 0,
        "selected_phishing": int((labels[positions] == 1).sum()) if positions.size else 0,
        "strata": strata,
    }


def prepared_domain_groups(data_directory: Path) -> set[str]:
    groups: set[str] = set()
    for split in ("train", "validation", "test"):
        path = data_directory / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"prepared split is missing: {path.name}")
        frame = pd.read_csv(path, usecols=["domain_group"])
        groups.update(frame["domain_group"].dropna().astype(str))
    return groups


def _casefold_column(columns: Sequence[object], requested: str) -> object:
    matches = [
        column for column in columns if str(column).strip().casefold() == requested.casefold()
    ]
    if len(matches) != 1:
        raise ValueError(f"external CSV must contain exactly one {requested!r} column")
    return matches[0]


def load_external_holdout(
    path: str | Path,
    *,
    excluded_domain_groups: set[str],
    url_column: str = "url",
    label_column: str = "label",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a local binary holdout and remove every prepared-split domain overlap."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError("external labeled CSV was not found")
    raw = pd.read_csv(source, low_memory=False)
    actual_url_column = _casefold_column(list(raw.columns), url_column)
    actual_label_column = _casefold_column(list(raw.columns), label_column)
    working = pd.DataFrame({"url": raw[actual_url_column], "label": raw[actual_label_column]})
    input_rows = len(working)
    numeric_labels = pd.to_numeric(working["label"], errors="coerce")
    valid_label = numeric_labels.isin((0, 1))
    invalid_label_rows = int((~valid_label).sum())
    working = working.loc[valid_label].copy()
    working["label"] = numeric_labels.loc[valid_label].astype("int8")

    parsed_values: list[Any | None] = []
    normalized_urls: list[str | None] = []
    for value in working["url"]:
        if not isinstance(value, str) or not value.strip():
            parsed_values.append(None)
            normalized_urls.append(None)
            continue
        normalized = value.strip()
        try:
            parsed_values.append(parse_url(normalized))
            normalized_urls.append(normalized)
        except (ValueError, RuntimeError):
            parsed_values.append(None)
            normalized_urls.append(None)
    valid_url = np.asarray([value is not None for value in parsed_values], dtype=bool)
    invalid_url_rows = int((~valid_url).sum())
    working = working.loc[valid_url].copy()
    working["url"] = [value for value in normalized_urls if value is not None]
    valid_parsed = [value for value in parsed_values if value is not None]
    working["domain_group"] = [value.domain_group for value in valid_parsed]

    labels_per_url = working.groupby("url")["label"].nunique()
    conflicting_urls = set(labels_per_url[labels_per_url > 1].index)
    conflict_mask = working["url"].isin(conflicting_urls)
    conflicting_rows = int(conflict_mask.sum())
    working = working.loc[~conflict_mask].copy()
    before_deduplication = len(working)
    working = working.drop_duplicates(subset=["url", "label"], keep="first")
    duplicate_rows_removed = int(before_deduplication - len(working))

    overlap_mask = working["domain_group"].astype(str).isin(excluded_domain_groups)
    overlap_rows_removed = int(overlap_mask.sum())
    overlap_groups_removed = int(working.loc[overlap_mask, "domain_group"].nunique())
    eligible = working.loc[~overlap_mask, ["url", "label", "domain_group"]].reset_index(drop=True)
    summary = {
        "input_rows": int(input_rows),
        "invalid_label_rows": invalid_label_rows,
        "invalid_url_rows": invalid_url_rows,
        "conflicting_label_rows_removed": conflicting_rows,
        "duplicate_rows_removed": duplicate_rows_removed,
        "prepared_overlap_rows_removed": overlap_rows_removed,
        "prepared_overlap_groups_removed": overlap_groups_removed,
        "eligible_rows": int(len(eligible)),
        "eligible_domain_groups": int(eligible["domain_group"].nunique()),
        "eligible_benign_rows": int((eligible["label"] == 0).sum()),
        "eligible_phishing_rows": int((eligible["label"] == 1).sum()),
        "label_mapping": {"0": "benign", "1": "phishing"},
    }
    return eligible, summary


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_external_provenance(
    path: str | Path,
    *,
    external_csv: str | Path,
) -> dict[str, Any]:
    """Load aggregate source metadata and verify the local projected CSV hash."""

    provenance = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(provenance, dict):
        raise ValueError("external provenance must be a JSON object")
    expected_hash = str(provenance.get("sha256", "")).casefold()
    observed_hash = _sha256_file(Path(external_csv))
    if len(expected_hash) != 64 or observed_hash != expected_hash:
        raise ValueError("external CSV SHA-256 does not match its provenance")
    allowed = (
        "repository",
        "revision",
        "split",
        "projection",
        "shards",
        "seed",
        "label_mapping",
        "eligible_rows",
        "sample_rows",
        "collection_dates",
        "sha256",
    )
    return {
        **{key: provenance[key] for key in allowed if key in provenance},
        "sha256_verified": True,
    }
