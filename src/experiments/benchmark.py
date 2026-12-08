"""Benchmark the same raw-URL scoring path for all bundled CPU predictors.

AI assistance attribution: OpenAI Codex implemented this benchmark.
"""

from __future__ import annotations

import argparse
import platform
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch

from src.evaluation.serialization import save_json
from src.services.bootstrap import load_url_predictors
from src.services.validation import URLValidator

DEFAULT_URLS = (
    "https://www.example.com/",
    "https://docs.example.org/guide/overview",
    "https://portal.example.net/help?lang=en",
    "https://www.example.com/search?q=longer+query&sort=recent&page=2",
    "https://docs.example.org/" + "reference/" * 24,
    "https://example.net",
)


def run_benchmark(
    urls: Sequence[str],
    *,
    checkpoint_directory: Path | None = None,
    iterations: int = 100,
    repeats: int = 5,
    threads: int = 1,
) -> dict:
    """Time warm, synchronous single and batch scoring with identical CPU settings."""
    if not urls or min(iterations, repeats, threads) < 1:
        raise ValueError("Provide at least one URL and use positive benchmark settings.")
    validator = URLValidator()
    for url in urls:
        validator.validate(url)
    torch.set_num_threads(threads)
    loaded = load_url_predictors(Path.cwd(), checkpoint_directory)
    if not loaded.models or loaded.warnings:
        raise ValueError("Could not load a complete model bundle: " + "; ".join(loaded.warnings))

    rows = []
    for name, predictor in loaded.models.items():
        for url in urls[:8]:
            predictor.predict_score(validator.validate(url))
        predictor.predict_scores([validator.validate(url) for url in urls])

        single_ms = []
        for i in range(iterations):
            url = urls[i % len(urls)]
            start = perf_counter_ns()
            predictor.predict_score(validator.validate(url))
            single_ms.append((perf_counter_ns() - start) / 1_000_000)

        batch_rates = []
        for _ in range(repeats):
            start = perf_counter_ns()
            predictor.predict_scores([validator.validate(url) for url in urls])
            batch_rates.append(len(urls) * 1_000_000_000 / (perf_counter_ns() - start))
        rows.append(
            {
                "model": name,
                "single_p50_ms": float(np.median(single_ms)),
                "single_p95_ms": float(np.percentile(single_ms, 95)),
                "batch_p50_urls_per_second": float(np.median(batch_rates)),
            }
        )
    return {
        "measurement_scope": "CPU URL validation, model-specific preprocessing and scoring",
        "excluded": "artifact loading, explanations, rendering, network activity",
        "host": {"system": platform.system(), "machine": platform.machine()},
        "torch_version": str(torch.__version__),
        "torch_cpu_threads": threads,
        "single_requests_per_model": iterations,
        "batch_repeats_per_model": repeats,
        "urls_per_batch": len(urls),
        "models": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional local CSV containing a url column.")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample-size", default=256, type=int)
    parser.add_argument("--single-requests", default=200, type=int)
    parser.add_argument("--batch-repeats", default=5, type=int)
    parser.add_argument("--threads", default=1, type=int)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    urls: Sequence[str] = DEFAULT_URLS
    if args.input is not None:
        frame = pd.read_csv(args.input, usecols=["url"]).dropna()
        urls = frame.sample(n=min(args.sample_size, len(frame)), random_state=42)["url"].tolist()
    report = run_benchmark(
        urls,
        checkpoint_directory=args.checkpoints,
        iterations=args.single_requests,
        repeats=args.batch_repeats,
        threads=args.threads,
    )
    report["sample"] = (
        {"type": "reserved URLs"} if args.input is None else {"type": "local CSV", "seed": 42}
    )
    save_json(report, args.output)
    print(f"Benchmarked {len(report['models'])} predictors. Results saved to {args.output}.")


if __name__ == "__main__":
    main()
