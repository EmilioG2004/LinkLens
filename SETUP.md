# LinkLens Setup and Reproduction

Run every command from the repository root. LinkLens requires no API key and never contacts URLs contained in the dataset or entered in the dashboard.

## 1. Prerequisites

- Python 3.11 or 3.12
- Approximately 1 GB of free disk space for the environment, raw data, processed splits, checkpoints, and figures
- CPU support; CUDA and Apple Silicon MPS are detected when available
- Internet access only for installing packages and downloading the official UCI archive

The verified development computer used Python 3.12 on Apple Silicon with PyTorch MPS available. CPU remains the portable fallback.

## 2. Create the environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The dependency file pins the scikit-learn and joblib versions used by the bundled artifacts.

Confirm the important packages and device:

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()))
PY
```

## 3. Download the dataset safely

```bash
python data/download_dataset.py
```

The script contacts the official UCI archive URL, verifies its SHA-256 before extraction, rejects unsafe ZIP paths, and writes `data/raw/download_manifest.json`. It treats dataset URLs as text. The pinned archive SHA-256 is `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`.

To replace an existing download explicitly:

```bash
python data/download_dataset.py --force
```

## 4. Prepare leakage-resistant partitions

```bash
python data/prepare_dataset.py
```

This command discovers the URL/label columns; maps source `0` (phishing) to internal positive class `1`; audits missing, malformed, duplicate, and conflicting rows; derives registrable domains offline; assigns entire domains to deterministic approximately 70/15/15 partitions; verifies pairwise disjointness; and fits the character tokenizer from training URLs only.

Outputs are `data/processed/{train,validation,test}.csv`, `character_tokenizer.json`, and `preprocessing_summary.json`. To create a separate pipeline-only development dataset:

```bash
python data/prepare_dataset.py --max-rows 5000 --output data/processed-smoke
```

## 5. Run experiments

Start with a CPU smoke run:

```bash
python -m src.experiments --profile smoke --device cpu \
  --output-directory results/smoke \
  --checkpoint-directory models/checkpoints-smoke
```

It uses 1,000/400/400 train/validation/test rows and one epoch per neural run, including three tuning configurations and the 2×2 ablation. It proves wiring only. The isolated directories keep this diagnostic run from replacing the committed reportable fast evidence or application manifest.

If you prepared the separate 5,000-row dataset from step 4, add `--data-directory data/processed-smoke` to the smoke command.

For a meaningful development comparison:

```bash
python -m src.experiments --profile fast --device auto
```

The fast profile uses 20,000/5,000/5,000 rows, four main epochs, and two epochs for tuning/ablation. The final full-data command is:

```bash
python -m src.experiments --profile full --device auto \
  --output-directory results/full \
  --checkpoint-directory models/checkpoints-full
```

The full profile uses all 235,370 cleaned rows, up to 20 main epochs, and eight tuning/ablation epochs. Device choices are `auto`, `cpu`, `mps`, or `cuda`. Use `--device cpu` for the most portable deterministic fallback. MPS is faster on the verified machine, but PyTorch warns that embedding backward is not fully deterministic on MPS; seeds therefore provide best-effort, not bit-for-bit, repeatability on that device. Useful controlled shortcuts are `--baselines-only`, `--skip-tuning`, and `--skip-ablation`; explicit overrides include `--train-limit`, `--validation-limit`, `--test-limit`, `--epochs`, `--tuning-epochs`, and `--ablation-epochs`.

Each profile uses identical deterministic membership across its compared models. Learned transforms use training only; thresholds, tuning, and model selection use validation; the frozen choices then receive one held-out test evaluation.

Every successful run writes new directories under `<output-directory>/runs/<generation-id>/` and `<checkpoint-directory>/releases/<generation-id>/`, then replaces that checkpoint root’s `current.json` pointer after checking the completed bundle. The dashboard follows the pointer under its default checkpoint root. Its bundled results remain available before a new release is published there. Use custom directories for smoke or comparison runs to keep the dashboard on its current release.

Inside each run, look for `model_comparison.csv`, `metrics.json`, `evaluation_details.json`, `experiment_metadata.json`, tuning and ablation tables, `training_history.json`, and `figures/`. The release manifest keeps model and companion artifact paths relative to the bundle. The executable profiles are in `src/experiments/config.py` and the run metadata captures the effective values.

Do not present smoke-profile metrics as final-project findings. Preserve metadata so graders can see actual sample counts, configuration, device, and selection protocol.

## 6. Verify evaluation artifacts

```bash
python - <<'PY'
from pathlib import Path

from src.services.bootstrap import load_url_predictors
from src.services.repository import ModelRepository

root = Path.cwd()
repository = ModelRepository(root / "models" / "checkpoints")
release = repository.resolve_release(root / "results")
assert release.results_directory is not None
assert (release.results_directory / "model_comparison.csv").is_file()
loaded = load_url_predictors(root, release.manifest_path.parent)
assert loaded.models and not loaded.warnings, loaded.warnings
print(loaded.recommended_model)
PY
```

The performance page reads saved results directly and never substitutes sample metrics.

To benchmark CPU scoring on identical inputs across the bundled predictors:

```bash
python -m src.experiments.benchmark --checkpoints models/checkpoints \
  --input data/processed/validation.csv --output /tmp/linklens-cpu-latency.json
```

Omit `--input` to benchmark a small set of reserved examples. The benchmark includes local validation, each model’s preprocessing, and scoring. It records warm single-URL median and p95 latency and batch throughput.

To reproduce the frozen-model audit, first run UCI preprocessing. The second dataset is optional. Its preparation step projects only URL strings, class labels, and dates from a pinned PhreshPhish test export.

```bash
python -m pip install 'fsspec[http]'
python data/prepare_external_benchmark.py
python -m src.experiments.robustness \
  --external-csv data/raw/phreshphish_urls.csv \
  --external-provenance data/raw/phreshphish_urls.source.json \
  --output results/audit_reproduction/robustness_audit.json
```

Omit both external arguments to run the PhiUSIIL-only audit. An alternative CSV requires a `url` column and binary `label` values (0 legitimate, 1 phishing). The audit compares the original bundled models and produces aggregate reports plus explanations on reserved examples. External thresholds are set on PhiUSIIL validation, and external registrable domains found in any PhiUSIIL partition are filtered out.

## 7. Run tests and quality checks

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

Focused suites:

```bash
python -m pytest -q tests/test_preprocessing.py
python -m pytest -q tests/test_models.py tests/test_training.py tests/test_evaluation.py
python -m pytest -q tests/test_services_prediction.py tests/test_services_batch.py tests/test_services_repository.py tests/test_app_helpers.py
```

Do not report a pass count until these commands complete in the final repository state.

## 8. Launch and inspect the application

```bash
streamlit run src/app.py
```

Use the URL shown by Streamlit (normally `http://localhost:8501`). With trained artifacts present, verify all four pages:

1. **URL Scanner:** scan a reserved `example` domain and compare loaded models.
2. **Batch Analysis:** upload a UTF-8 CSV with a `url` column and download the formula-safe export.
3. **Model Performance:** confirm tables/figures match files in `results/`.
4. **Explainability:** inspect lexical features, signed logistic contributions when available, and qualified occlusion sensitivity.

If checkpoints are missing, the app should still start and explicitly report unavailable inference artifacts. That graceful state is a smoke check, not evidence that trained inference works.

## 9. Final submission checks

- Run a meaningful experiment and insert its exact metrics/screenshots into README/docs.
- Launch the app with trained artifacts and exercise every page.
- Record and verify the 3–5 minute demo and 5–10 minute technical walkthrough.
- Replace video placeholders with direct working links.
- Confirm solo/partner status and update contributions.
- Complete the official Canvas self-assessment template and reflection; the repository draft is only an aid.
- Make the repository publicly accessible only when ready and authorized.

