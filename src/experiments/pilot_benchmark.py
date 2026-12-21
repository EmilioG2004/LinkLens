"""Bounded, offline TF-IDF compatibility check for the Edge pilot.

AI attribution: OpenAI Codex assisted with this benchmark.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from src.config import CHECKPOINT_DIR, PROJECT_ROOT
from src.experiments.benchmark import DEFAULT_URLS
from src.services.bootstrap import load_url_predictors
from src.services.validation import URLValidator

MODEL = "character_tfidf_logistic_regression"
ARTIFACT_SHA256 = "19e93394f28da2cfed3788d198c06f991dde1bd13caf1903ee5551249600ec1a"
THRESHOLD = 0.20433318120617883
# Direct TfidfClassifier.predict_scores on the bundled model, Darwin ARM64.
REFERENCE_URL = "https://www.example.com/"
REFERENCE_SCORE = 0.2618133345276455
TOLERANCE = 1e-7


def _peak_mib() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes, Linux reports KiB.
    return round(peak / (2**20 if platform.system() == "Darwin" else 2**10), 2)


def _verified_predictor(directory: Path):
    bundle = load_url_predictors(PROJECT_ROOT, directory, use_pointer=False)
    predictor = bundle.models.get(MODEL)
    classifier = getattr(predictor, "classifier", None)
    if (
        bundle.recommended_model != MODEL
        or getattr(classifier, "model_name", None) != MODEL
        or bundle.thresholds.get(MODEL) != THRESHOLD
    ):
        raise ValueError("Pinned TF-IDF unavailable or changed. Model fallback is forbidden.")
    if bundle.warnings:
        raise ValueError("The full serving bundle did not load cleanly.")
    return predictor


def run_pilot_benchmark(iterations: int = 600) -> dict:
    """Compare one frozen reference and time single requests over six reserved URLs."""
    if not 1 <= iterations <= 2_000:
        raise ValueError("Use 1 to 2,000 requests.")
    if platform.system() not in {"Darwin", "Linux"}:
        raise ValueError("Peak RSS reporting requires Darwin or Linux.")

    manifest = (CHECKPOINT_DIR / "manifest.json").read_bytes()
    artifact = CHECKPOINT_DIR / f"{MODEL}.joblib"
    entries = [m for m in json.loads(manifest)["models"] if m["name"] == MODEL]
    if len(entries) != 1 or entries[0]["artifact"] != artifact.name:
        raise ValueError("The serving manifest must select the pinned TF-IDF file.")
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != ARTIFACT_SHA256:
        raise ValueError("TF-IDF artifact differs from the frozen reference.")
    peak_before = _peak_mib()
    predictor = _verified_predictor(CHECKPOINT_DIR)
    validate = URLValidator().validate
    score = predictor.predict_score(validate(REFERENCE_URL))
    if not math.isclose(score, REFERENCE_SCORE, abs_tol=TOLERANCE, rel_tol=0):
        raise ValueError("The reserved URL score differs from the frozen reference.")

    for url in DEFAULT_URLS:
        predictor.predict_score(validate(url))
    durations = []
    cpu_start = process_time_ns()
    wall_start = perf_counter_ns()
    for i in range(iterations):
        url = DEFAULT_URLS[i % len(DEFAULT_URLS)]
        start = perf_counter_ns()
        predictor.predict_score(validate(url))
        durations.append((perf_counter_ns() - start) / 1_000_000)
    wall_ns = perf_counter_ns() - wall_start
    cpu_ns = process_time_ns() - cpu_start
    peak_after = _peak_mib()
    p50, p95 = np.percentile(durations, [50, 95])
    packages = ("joblib", "numpy", "pandas", "scikit-learn", "scipy", "tldextract", "torch")
    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": {package: version(package) for package in packages},
        },
        "bundle": {
            "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "model": MODEL,
            "artifact_sha256": ARTIFACT_SHA256,
            "threshold": THRESHOLD,
            "reference_score": REFERENCE_SCORE,
            "observed_score": score,
            "absolute_tolerance": TOLERANCE,
        },
        "peak_rss_mib_before_loading": peak_before,
        "peak_rss_mib_after_scoring": peak_after,
        "warm_validation_and_scoring": {
            "requests": iterations,
            "reserved_urls": len(DEFAULT_URLS),
            "p50_ms": round(float(p50), 6),
            "p95_ms": round(float(p95), 6),
            "process_cpu_ms": round(cpu_ns / 1_000_000, 3),
            "wall_ms": round(wall_ns / 1_000_000, 3),
            "mean_cpu_cores": round(cpu_ns / wall_ns, 3),
        },
        "dns_comparison": None,
    }


if __name__ == "__main__":
    print(json.dumps(run_pilot_benchmark(), indent=2, allow_nan=False))
