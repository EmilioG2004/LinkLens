"""Frozen predictor scoring and interpretation-artifact helpers.

AI assistance attribution: OpenAI Codex helped implement these evidence helpers.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.preprocessing import URLFeatureExtractor

LEXICAL_MODEL = "lexical_logistic_regression"
NEURAL_MODELS = ("character_cnn", "hybrid")
RESERVED_CASES: Mapping[str, str] = {
    "canonical_https_www": "https://www.example.com",
    "without_www": "https://example.com",
    "path_added": "https://www.example.com/help",
    "http_instead_of_https": "http://www.example.com",
    "query_added": "https://www.example.com/?source=demo",
}


class BatchPredictorProtocol(Protocol):
    """Minimal frozen-predictor contract required by the audit."""

    def predict_scores(self, urls: Sequence[str]) -> ArrayLike:
        """Return one phishing score per URL."""


class LoadedPredictorSetProtocol(Protocol):
    """Structural view of ``services.bootstrap.load_url_predictors`` output."""

    models: Mapping[str, BatchPredictorProtocol]
    thresholds: Mapping[str, float]
    recommended_model: str | None
    warnings: tuple[str, ...]


def score_predictor(
    name: str,
    predictor: BatchPredictorProtocol,
    urls: Sequence[str],
    *,
    batch_size: int,
) -> NDArray[np.float64]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches: list[NDArray[np.float64]] = []
    for start in range(0, len(urls), batch_size):
        batch = list(urls[start : start + batch_size])
        try:
            values = predictor.predict_scores(batch)
        except Exception:
            raise RuntimeError(
                f"frozen predictor {name!r} failed during aggregate scoring"
            ) from None
        scores = np.asarray(values, dtype=np.float64).reshape(-1)
        if scores.size != len(batch):
            raise ValueError(f"frozen predictor {name!r} returned the wrong score count")
        batches.append(scores)
    combined = np.concatenate(batches) if batches else np.empty(0, dtype=np.float64)
    if not np.isfinite(combined).all() or np.any((combined < 0.0) | (combined > 1.0)):
        raise ValueError(f"frozen predictor {name!r} returned invalid scores")
    return combined


def score_models(
    models: Mapping[str, BatchPredictorProtocol],
    urls: Sequence[str],
    *,
    batch_size: int,
) -> dict[str, NDArray[np.float64]]:
    return {
        name: score_predictor(name, predictor, urls, batch_size=batch_size)
        for name, predictor in models.items()
    }


def write_csv_atomic(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path


def lexical_explanation_rows(
    models: Mapping[str, BatchPredictorProtocol],
    reserved_scores: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    predictor = models.get(LEXICAL_MODEL)
    if predictor is None or not hasattr(predictor, "explain"):
        return []
    extractor = URLFeatureExtractor()
    rows: list[dict[str, Any]] = []
    for case, url in RESERVED_CASES.items():
        try:
            contributions = predictor.explain(url)  # type: ignore[attr-defined]
        except Exception:
            continue
        if not isinstance(contributions, Mapping):
            continue
        features = extractor.transform_one(url)
        ordered = sorted(
            (
                (str(name), float(value))
                for name, value in contributions.items()
                if isinstance(value, (int, float)) and math.isfinite(float(value))
            ),
            key=lambda item: abs(item[1]),
            reverse=True,
        )
        for rank, (feature, contribution) in enumerate(ordered, start=1):
            rows.append(
                {
                    "case": case,
                    "model": LEXICAL_MODEL,
                    "model_score": reserved_scores[case][LEXICAL_MODEL],
                    "absolute_rank": rank,
                    "feature": feature,
                    "feature_value": features.get(feature),
                    "signed_logit_contribution": contribution,
                    "direction": (
                        "increases_phishing_logit"
                        if contribution > 0
                        else "decreases_phishing_logit"
                        if contribution < 0
                        else "neutral"
                    ),
                }
            )
    return rows


def neural_occlusion_rows(
    models: Mapping[str, BatchPredictorProtocol],
    *,
    batch_size: int,
    window: int = 4,
    max_spans: int = 20,
    keep_per_case: int = 8,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name in NEURAL_MODELS:
        predictor = models.get(model_name)
        if predictor is None:
            continue
        for case, url in RESERVED_CASES.items():
            starts = list(range(0, len(url), window))[:max_spans]
            perturbed = [
                f"{url[:start]}{'_' * (min(start + window, len(url)) - start)}"
                f"{url[min(start + window, len(url)) :]}"
                for start in starts
            ]
            scores = score_predictor(
                model_name,
                predictor,
                [url, *perturbed],
                batch_size=batch_size,
            )
            baseline = float(scores[0])
            candidates = [
                {
                    "case": case,
                    "model": model_name,
                    "baseline_score": baseline,
                    "start": start,
                    "end": min(start + window, len(url)),
                    "score_delta_when_masked": baseline - float(scores[index + 1]),
                }
                for index, start in enumerate(starts)
            ]
            candidates.sort(
                key=lambda row: abs(float(row["score_delta_when_masked"])), reverse=True
            )
            for rank, row in enumerate(candidates[:keep_per_case], start=1):
                rows.append({**row, "absolute_rank": rank})
    return rows


def relative_artifact(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root))
    except ValueError:
        return path.name
