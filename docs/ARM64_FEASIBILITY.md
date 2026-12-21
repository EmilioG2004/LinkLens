# TF-IDF serving on ARM64

[Issue #23](https://github.com/EmilioG2004/LinkLens/issues/23) · [Benchmark](../src/experiments/pilot_benchmark.py) · [Measured results and package versions](../results/arm64_feasibility.json)

**Local result.** The full serving bundle loaded on Darwin 25.5.0 ARM64 with Python 3.12.2. The selected model matched the reference. No working local Linux guest or container runtime was available. Linux packaging, Pi 5 capacity and DNS impact remain unverified.

## Reproduce offline

From the repository root with the [project dependencies](../requirements.txt) installed and the trusted [historical bundle](../models/checkpoints/manifest.json) present, run the benchmark in a fresh process.

```bash
python -m src.experiments.pilot_benchmark
python -m pytest -q tests/test_pilot_benchmark.py
```

The benchmark ignores the deployment pointer and checks the model file digest, manifest entry, actual classifier ID and threshold. The bundled `character_tfidf_logistic_regression` produced **0.2618133345276455** for the reserved root with a trailing slash. This matched the direct Python classifier score within an absolute tolerance of 0.0000001. The manifest threshold is 0.20433318120617883. This is a compatibility check only.

The [tests](../tests/test_pilot_benchmark.py) block Python socket creation and address resolution during scoring. A temporary bundle containing only the manifest and majority model reproduced the dashboard loader's fallback. The benchmark rejected it. It also rejected a changed reference score.

## Native measurements

| Measurement | One bounded run |
|---|---:|
| Warm requests | 600 across six reserved inputs |
| Validation and scoring p50 | 0.156188 ms |
| Validation and scoring p95 | 0.227473 ms |
| Process CPU time / elapsed time | 100.670 ms / 100.754 ms |
| Mean equivalent CPU cores during the loop | 0.999 |
| Process peak RSS before bundle loading | 364.72 MiB |
| Process peak RSS after scoring | 385.48 MiB |

Each request validates one string and runs preprocessing and inference. Timings exclude imports, loading, warmup, explanations and transport. The loop runs back to back. Process peak RSS includes experiment imports and, after loading, all five predictors. These high-water marks cannot isolate model memory or predict Pi performance. No DNS traffic was generated.

## Hosting decision still open

A separate package-index check found binary candidates for all seven recorded package versions for CPython 3.12 on Linux ARM64. It used pip 26.3 with binary-only selection, ABI `cp312`, `manylinux2014_aarch64` and `manylinux_2_17_aarch64` through `manylinux_2_36_aarch64`. This checks availability only. Dependency resolution and actual imports on Linux remain untested.

Keep the Pi 5 as the candidate for continuous operation. Before deployment, repeat the same command on Linux ARM64 and verify the model ID, score, hashes and versions. In an isolated local import check with PyTorch unavailable, the [serving adapters](../src/services/adapters.py) raised `ModuleNotFoundError`. If PyTorch blocks packaging, defer neural imports in the adapters, [bootstrap](../src/services/bootstrap.py) and package initializers. Load only the trusted TF-IDF entry through a classical-only path, then recheck parity. The [current experiment initializer](../src/experiments/__init__.py) also imports the training stack.

With approval, measure the Pi's idle and loaded resources. Compare DNS p95 and failures with scoring off and on, using the same controlled query mix, count, rate and cache conditions. Stop scoring if DNS degrades. Record missing measurements and review the result with the owner. If compatibility or contention blocks the Pi, test the Ubuntu VM for isolation and document downtime while the laptop sleeps. No permanent service or resolver changes are part of this benchmark.
