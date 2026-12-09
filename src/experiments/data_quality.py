"""Measure the validation impact of two URL data quality interventions.

AI assistance attribution: OpenAI Codex helped implement this experiment.
"""

from __future__ import annotations

import argparse
import re
from hashlib import file_digest
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from src.classifiers import TfidfClassifier
from src.evaluation import save_json
from src.preprocessing.url_utils import parse_url

from .data import stratified_subset

_URL_AUTHORITY = re.compile(r"\A(?:https?://|//)?([^/?#]+)", flags=re.IGNORECASE)


def load_split(path: Path, limit: int, seed: int) -> pd.DataFrame:
    """Load a deterministic subset of one prepared development split."""

    frame = pd.read_csv(path, usecols=["url", "label", "domain_group"])
    if frame.isna().any().any() or set(frame["label"].unique()) != {0, 1}:
        raise ValueError(f"{path} must have no missing values and both binary labels")
    return stratified_subset(frame, limit, seed=seed)


def format_masked_text(url: str) -> str:
    """Remove the scheme and leading www label and normalize the optional root slash."""

    parsed = parse_url(url)
    authority = _URL_AUTHORITY.match(parsed.normalized)
    if authority is None:
        raise ValueError("expected a URL authority")
    userinfo, separator, host_and_port = authority[1].rpartition("@")
    if host_and_port.casefold().startswith("www.") and len(parsed.hostname) > 4:
        host_and_port = host_and_port[4:]
    suffix = parsed.normalized[authority.end() :]
    if suffix == "/" or suffix.startswith(("/?", "/#")):
        suffix = suffix[1:]
    return f"{userinfo}{separator}{host_and_port}{suffix}"


def domain_label_weights(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Give each domain equal weight within its label, preserving label totals."""

    counts = frame.groupby(["label", "domain_group"])["url"].transform("size")
    inverse_counts = 1.0 / counts
    label_means = inverse_counts.groupby(frame["label"]).transform("mean")
    return (inverse_counts / label_means).to_numpy(dtype=np.float64)


def concentration(
    frame: pd.DataFrame, weights: NDArray[np.float64]
) -> dict[str, dict[str, int | float]]:
    """Summarize training concentration before and after domain weighting."""

    domain_totals = (
        frame.assign(weight=weights)
        .groupby(["label", "domain_group"])["weight"]
        .agg(rows="size", effective_weight="sum")
    )
    return {
        str(label): {
            "rows": int(part["rows"].sum()),
            "domains": len(part),
            "largest_domain_row_share": float(part["rows"].max() / part["rows"].sum()),
            "largest_domain_weight_share": float(
                part["effective_weight"].max() / part["effective_weight"].sum()
            ),
        }
        for label, part in domain_totals.groupby(level="label")
    }


def split_evidence(path: Path, frame: pd.DataFrame, masked: list[str]) -> dict[str, Any]:
    """Identify the prepared source and describe its evaluated sample in aggregate."""

    with path.open("rb") as handle:
        sha256 = file_digest(handle, "sha256").hexdigest()
    return {
        "source_path": str(path),
        "source_sha256": sha256,
        "sample_rows": len(frame),
        "sample_domains": int(frame["domain_group"].nunique()),
        "sample_phishing_rows": int(frame["label"].sum()),
        "distinct_original_strings": int(frame["url"].nunique()),
        "distinct_masked_strings": len(set(masked)),
    }


def run(directory: Path, train_limit: int, validation_limit: int, seed: int) -> dict[str, Any]:
    """Fit four fixed TF-IDF classifiers and score each on identical validation rows."""

    train_path, validation_path = directory / "train.csv", directory / "validation.csv"
    train = load_split(train_path, train_limit, seed)
    validation = load_split(validation_path, validation_limit, seed + 100)
    if set(train["domain_group"]) & set(validation["domain_group"]):
        raise ValueError("train and validation domain groups overlap")

    masked_train = [format_masked_text(url) for url in train["url"]]
    masked_validation = [format_masked_text(url) for url in validation["url"]]
    y_train = train["label"].to_numpy()
    y_validation = validation["label"].to_numpy()
    train_domain_weights = domain_label_weights(train)
    validation_domain_weights = domain_label_weights(validation)
    texts = {
        "original": (train["url"].tolist(), validation["url"].tolist()),
        "format_masked": (masked_train, masked_validation),
    }
    weights = {"unit": np.ones(len(train)), "domain_label": train_domain_weights}
    scores = {}
    max_features = 40_000
    for representation, weighting in product(texts, weights):
        train_text, validation_text = texts[representation]
        classifier = TfidfClassifier(max_features=max_features, random_state=seed)
        classifier.pipeline.fit(train_text, y_train, classifier__sample_weight=weights[weighting])
        predicted = classifier.predict_scores(validation_text)
        scores[f"{representation}_{weighting}"] = {
            "average_precision": float(average_precision_score(y_validation, predicted)),
            "domain_weighted_average_precision": float(
                average_precision_score(
                    y_validation, predicted, sample_weight=validation_domain_weights
                )
            ),
        }

    baseline = scores["original_unit"]
    return {
        "study": "PhiUSIIL data quality validation sensitivity",
        "protocol": "Fit on training only. Evaluate fixed validation rows. Do not load test.",
        "normalization": (
            "Remove the HTTP(S) scheme or protocol-relative prefix and a leading www label. "
            "Canonicalize an optional root slash. Preserve other text, including non-root paths, "
            "queries, fragments, user information and ports."
        ),
        "weighting": (
            "Inverse frequency of each domain-label pair, normalized to mean one within each label. "
            "Apply the weights to the logistic loss only. Keep the same balanced class weights. "
            "Evaluate with ordinary row weights and with domain-label weights computed within validation."
        ),
        "model": "TfidfClassifier default character n-gram logistic regression, max_features=40000",
        "scikit_learn_version": sklearn.__version__,
        "seed": seed,
        "train_validation_domain_overlap": 0,
        "train": split_evidence(train_path, train, masked_train),
        "validation": split_evidence(validation_path, validation, masked_validation),
        "training_domain_concentration_by_label": concentration(train, train_domain_weights),
        "validation_scores": scores,
        "validation_delta_vs_original_unit": {
            treatment: {metric: value - baseline[metric] for metric, value in metrics.items()}
            for treatment, metrics in scores.items()
            if treatment != "original_unit"
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-directory", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/data_quality_impact.json"))
    parser.add_argument("--train-limit", type=int, default=20_000)
    parser.add_argument("--validation-limit", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(args.data_directory, args.train_limit, args.validation_limit, args.seed)
    print(save_json(report, args.output))


if __name__ == "__main__":
    main()
