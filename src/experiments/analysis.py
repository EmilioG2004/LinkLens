"""Safe, machine-readable error and distribution-shift analysis.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import EvaluationResult, compute_binary_metrics


def defang_url(url: str) -> str:
    """Make a URL non-clickable before saving it in public result artifacts."""

    value = str(url).strip()
    value = value.replace("https://", "hxxps[:]//").replace("http://", "hxxp[:]//")
    value = value.replace("https%3A", "hxxps%3A").replace("http%3A", "hxxp%3A")
    value = value.replace(".", "[.]").replace("@", "[at]")
    if value.startswith(("=", "+", "-", "@")):
        value = "'" + value
    return value


def metric_row(result: EvaluationResult) -> dict[str, Any]:
    """Flatten an evaluation result into one comparison-table row."""

    return {
        "model": result.model_name,
        "split": result.split,
        "sample_count": result.sample_count,
        "threshold": result.threshold,
        "mean_latency_ms": result.mean_latency_ms,
        **result.metrics.to_dict(),
    }


def error_examples(
    frame: pd.DataFrame,
    result: EvaluationResult,
    *,
    limit_per_type: int = 20,
) -> pd.DataFrame:
    """Return highest-confidence false positives/negatives with defanged URLs."""

    if len(frame) != result.sample_count:
        raise ValueError("frame and evaluation result must have matching row order")
    predictions = (result.scores >= result.threshold).astype(np.int64)
    working = frame[["url", "label", "domain_group"]].copy()
    working["score"] = result.scores
    working["prediction"] = predictions
    working["url_length"] = working["url"].astype(str).str.len()
    false_positive = working.loc[(working["label"] == 0) & (working["prediction"] == 1)].nlargest(
        limit_per_type, "score"
    )
    false_negative = working.loc[(working["label"] == 1) & (working["prediction"] == 0)].nsmallest(
        limit_per_type, "score"
    )
    false_positive = false_positive.assign(error_type="false_positive")
    false_negative = false_negative.assign(error_type="false_negative")
    errors = pd.concat([false_positive, false_negative], ignore_index=True)
    if errors.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "error_type",
                "defanged_url",
                "domain_group_hash",
                "label",
                "prediction",
                "score",
                "url_length",
            ]
        )
    # Domain values can also be live destinations. Retain a stable, non-reversible
    # identifier for grouping rather than publishing the hostname.
    domain_codes = pd.util.hash_pandas_object(errors["domain_group"].astype(str), index=False)
    errors["domain_group_hash"] = domain_codes.map(lambda value: f"domain-{int(value):016x}")
    errors["defanged_url"] = errors["url"].map(defang_url)
    errors["model"] = result.model_name
    return errors[
        [
            "model",
            "error_type",
            "defanged_url",
            "domain_group_hash",
            "label",
            "prediction",
            "score",
            "url_length",
        ]
    ]


def performance_by_url_length(
    frame: pd.DataFrame,
    result: EvaluationResult,
) -> pd.DataFrame:
    """Measure failure rates across fixed, interpretable URL-length bands."""

    if len(frame) != result.sample_count:
        raise ValueError("frame and evaluation result must have matching row order")
    lengths = frame["url"].astype(str).str.len()
    bands = pd.cut(
        lengths,
        bins=[-np.inf, 40, 80, 120, np.inf],
        labels=["short_0_40", "medium_41_80", "long_81_120", "very_long_121_plus"],
    )
    rows: list[dict[str, Any]] = []
    for band in bands.cat.categories:
        mask = (bands == band).to_numpy()
        if not mask.any():
            continue
        metrics = compute_binary_metrics(
            result.labels[mask], result.scores[mask], threshold=result.threshold
        )
        rows.append(
            {
                "model": result.model_name,
                "length_band": str(band),
                "sample_count": int(mask.sum()),
                "mean_url_length": float(lengths.to_numpy()[mask].mean()),
                **metrics.to_dict(),
            }
        )
    return pd.DataFrame(rows)


def distribution_shift_summary(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Summarize measurable train/test shifts without contacting any domain."""

    train_domains = set(train["domain_group"].astype(str))
    test_domains = set(test["domain_group"].astype(str))
    train_lengths = train["url"].astype(str).str.len()
    test_lengths = test["url"].astype(str).str.len()
    return {
        "domain_group_overlap": len(train_domains & test_domains),
        "test_domain_groups_unseen_in_train": len(test_domains - train_domains),
        "test_rows_on_unseen_domain_groups": int(
            test["domain_group"].astype(str).isin(test_domains - train_domains).sum()
        ),
        "train_mean_url_length": float(train_lengths.mean()),
        "test_mean_url_length": float(test_lengths.mean()),
        "train_p95_url_length": float(train_lengths.quantile(0.95)),
        "test_p95_url_length": float(test_lengths.quantile(0.95)),
        "train_phishing_rate": float(train["label"].mean()),
        "test_phishing_rate": float(test["label"].mean()),
    }


def reserved_edge_case_scores(predictor: Any) -> pd.DataFrame:
    """Probe safe reserved domains; scores are behavioral observations, not labels."""

    cases: Mapping[str, str] = {
        "ordinary_https": "https://portal.example/login",
        "long_subdomain": "https://secure.account.verify.portal.example/session",
        "ip_like_path": "https://docs.example/192.0.2.1/reference",
        "percent_encoding": "https://shop.example/account%2Fverify",
        "long_query": "https://example.test/search?a=1&b=2&c=3&d=4&e=5",
        "unicode_punycode_style": "https://xn--example-9za.test/login",
    }
    scores = predictor.predict_scores(list(cases.values()))
    return pd.DataFrame(
        {
            "case": list(cases),
            "defanged_url": [defang_url(url) for url in cases.values()],
            "phishing_score": scores,
            "ground_truth_available": False,
            "interpretation": "behavioral probe only; reserved domain has no dataset label",
        }
    )
