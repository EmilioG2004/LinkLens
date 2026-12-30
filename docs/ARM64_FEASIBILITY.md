# TF-IDF serving on ARM64

[Issue #23](https://github.com/EmilioG2004/LinkLens/issues/23) · [Benchmark](../src/experiments/pilot_benchmark.py) · [macOS results](../results/arm64_feasibility.json) · [Pi results](../results/pi_arm64_feasibility.json) · [Deployment plan](DEPLOYMENT_PLAN.md)

**Runtime verified on two ARM64 systems.** The full bundle loaded on both macOS and a Raspberry Pi 5 running Debian 13. Both matched the selected TF-IDF reference. No Pi-hole resolver was running on the Pi. The DNS comparison and final deployment decision remain open.

## Reproduce offline

From the repository root with the [project dependencies](../requirements.txt) installed and the trusted [historical bundle](../models/checkpoints/manifest.json) present, run the benchmark in a fresh process.

```bash
python -m src.experiments.pilot_benchmark
python -m pytest -q tests/test_pilot_benchmark.py
```

The benchmark ignores the deployment pointer and checks the model file digest, manifest entry, actual classifier ID and threshold. The bundled `character_tfidf_logistic_regression` produced **0.2618133345276455** for the reserved root with a trailing slash. This matched the direct Python classifier score within an absolute tolerance of 0.0000001. The manifest threshold is 0.20433318120617883. This is a compatibility check only.

The [tests](../tests/test_pilot_benchmark.py) block Python socket creation and address resolution during scoring. A temporary bundle containing only the manifest and majority model reproduced the dashboard loader's fallback. The benchmark rejected it. It also rejected a changed reference score.

## Native measurements

| Measurement | Darwin ARM64 | Raspberry Pi 5 ARM64 |
|---|---:|---:|
| Python | 3.12.2 | 3.13.5 |
| Warm requests over six reserved inputs | 600 | 600 |
| Validation and scoring p50 | 0.156188 ms | 0.727286 ms |
| Validation and scoring p95 | 0.227473 ms | 0.997718 ms |
| Process CPU time / elapsed time | 100.670 ms / 100.754 ms | 459.916 ms / 462.616 ms |
| Mean equivalent CPU cores during the loop | 0.999 | 0.994 |
| Process peak RSS before bundle loading | 364.72 MiB | 398.52 MiB |
| Process peak RSS after scoring | 385.48 MiB | 414.11 MiB |

Each request validates one string and runs preprocessing and inference. Timings exclude imports, loading, warmup, explanations and transport. Process peak RSS includes experiment imports and, after loading, all five predictors. The Pi run had about 4.39 times the p95 latency and 28.63 MiB more peak process memory. Different platforms, Python versions and scheduling limits preclude a controlled hardware comparison. These process peaks cannot isolate the TF-IDF model's memory use.

## Pi execution conditions

The test used a temporary, user-owned environment with CPython 3.13.5, the [CPU build of PyTorch](https://download.pytorch.org/whl/cpu/torch/) 2.15.0+cpu, and the package versions in the [result file](../results/pi_arm64_feasibility.json). Install the CPU wheel explicitly when reproducing this setup. The regular wheel selection attempted to resolve GPU dependencies. No system Python packages were changed.

For the Pi run, set OpenBLAS, OpenMP, MKL and NumExpr thread counts to one. The benchmark ran at nice level 15 on one core with a 2.5 GiB virtual address ceiling, a 60-second CPU allowance, a 95-second wall timeout and an unprivileged, isolated network namespace. It used the same manifest and artifact digests as the macOS run. The direct classifier also returned 0.021276 and 0.261813 on the bare and slash roots. Those results still disagree at the frozen threshold.

The benchmark generated no destination requests. A separate check found no local DNS listener available for an off/on comparison. Existing monitored services reported healthy before and after, with no observed restarts. That snapshot does not measure request latency or prove an absence of contention. The test environment was removed after verification.

## Hosting decision still open

The Pi can run the current bundle. A smaller runtime could avoid neural imports in the [serving adapters](../src/services/adapters.py), [bootstrap](../src/services/bootstrap.py) and [experiment initializer](../src/experiments/__init__.py). Recheck parity if the serving path changes.

With approval, measure the Pi's idle and loaded resources. Compare DNS p95 and failures with scoring off and on, using the same controlled query mix, count, rate and cache conditions. Stop scoring if DNS degrades. Record missing measurements and review the result with the owner. If compatibility or contention blocks the Pi, test the Ubuntu VM for isolation and document downtime while the laptop sleeps. No permanent service or resolver changes are part of this benchmark.
