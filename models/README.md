# Model artifacts and experiment profiles

The authoritative `smoke`, `fast`, and `full` profiles are executable presets in
`src/experiments/config.py`; CLI overrides are defined in `src/experiments/cli.py`. Each
completed generation saves its resolved configuration and environment/membership evidence
in `run_config.json` and `experiment_metadata.json`. Stale YAML files are not a source of
truth.

## Immutable release layout

New runs stage and validate models/results together, then publish them to:

```text
models/checkpoints/releases/<generation-id>/
results/runs/<generation-id>/
models/checkpoints/current.json
```

`current.json` is the canonical atomic pointer to one generation's manifest and results;
those two pointer paths are resolved relative to the checkpoint root.
Artifact, tokenizer, and scaler paths inside a generation manifest are relative to that
manifest's directory. Do not hand-edit the pointer or mutate a published generation; run a
new generation instead. Failed staging directories do not become active.

For backward compatibility, if `current.json` is absent the application still loads the
original bundled `models/checkpoints/manifest.json` with root `results/`. It never invents
a fallback predictor. Only load joblib/pickle artifacts produced by a trusted local
LinkLens training run.

Manifest formats are:

- `joblib` for the majority, lexical logistic-regression, and character TF-IDF strategies;
- `neural_checkpoint` for versioned PyTorch state dictionaries plus the exact train-fitted
  tokenizer and, for the hybrid, lexical scaler.

## Reproduce a generation

From the repository root:

```bash
python -m src.experiments --profile smoke --device cpu
python -m src.experiments --profile fast --device auto
python -m src.experiments --profile full --device auto
```

An explicit `--generation-id` is optional; otherwise the runner creates one from a UTC
timestamp and configuration fingerprint. Use `--device cpu` for the most portable
deterministic fallback. Apple MPS accelerates training, but PyTorch warns that embedding
backward is not fully deterministic on MPS; metadata records the actual device.

The historical fast-run latency column reflects model-specific evaluator pathways and is
not a controlled speed ranking. Reproduce comparable CPU latency and throughput through
the shared raw-URL adapters with:

```bash
python -m src.experiments.benchmark \
  --input data/processed/test.csv \
  --output results/cpu_latency.json \
  --sample-size 256 --single-requests 200 --batch-repeats 5 --threads 1
```

See `SETUP.md` and `docs/EXPERIMENTS.md` for the complete protocol. Local execution is not
claimed as public hosted deployment.
