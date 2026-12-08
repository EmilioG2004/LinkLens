# LinkLens

LinkLens is an explainable phishing-URL detection platform and applied machine-learning study. It asks whether a hybrid neural network that fuses learned character patterns with engineered lexical features generalizes to previously unseen registrable domains better than traditional classifiers.

## What it Does

LinkLens safely analyzes URL **strings without visiting them**. It downloads the public UCI PhiUSIIL dataset, maps phishing to the positive class, removes duplicates, creates registrable-domain-disjoint train/validation/test partitions, and supports a majority baseline, lexical logistic regression, character n-gram TF-IDF, a custom character CNN, and a hybrid CNN/lexical network. A four-page Streamlit dashboard provides validated single-URL scanning, bounded batch CSV analysis, measured performance artifacts, and carefully qualified explanations. Raw sigmoid outputs are described as model scores—not verified real-world probabilities.

![LinkLens URL Scanner using the validation-selected trained model](docs/figures/dashboard_url_scanner.jpg)

## Quick Start

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run src/app.py
```

The committed trained artifacts and measured fast-profile results make the dashboard usable immediately. See [`SETUP.md`](SETUP.md) for safe data acquisition, isolated smoke checks, meaningful experiment profiles, full reproduction, and troubleshooting.

## Video Links

- **Project demo (3–5 minutes): TO RECORD AND LINK.** Use [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).
- **Technical walkthrough (5–10 minutes): TO RECORD AND LINK.** Use [`docs/TECHNICAL_WALKTHROUGH.md`](docs/TECHNICAL_WALKTHROUGH.md).

Do not replace these notices with links until both videos are recorded, checked for the required lengths, placed in `videos/` (or hosted at stable public URLs), and opened successfully.

## Evaluation

The verified preprocessing run started with 235,795 rows, removed 425 exact duplicates, found no conflicting labels or malformed/missing URLs, and retained 235,370 examples. The domain-grouped partitions contain 164,910 training rows (70.06%, 42.81% phishing), 35,124 validation rows (14.92%, 42.61% phishing), and 35,336 test rows (15.01%, 42.33% phishing), with zero registrable-domain overlap. The 73-character tokenizer was fit on training URLs only. These values come from [`data/processed/preprocessing_summary.json`](data/processed/preprocessing_summary.json).

A completed **fast-profile** experiment trained on 20,000 URLs, selected on 5,000 validation URLs, and evaluated once on 5,000 label-blind-sampled test URLs; all test domain groups were unseen in training. Validation PR-AUC selected character TF-IDF logistic regression (validation PR-AUC 0.99886) as the recommended model. On test it achieved 99.62% accuracy, 0.99546 F1, 0.99872 PR-AUC, 0.07% false-positive rate, 0.81% false-negative rate, and 0.0169 ms/example. The hybrid produced the best test PR-AUC (0.99909), F1 0.99737, and zero false positives; the character CNN produced the best test F1 (0.99761). Neither replaces the validation-selected recommendation after looking at test outcomes. Full metrics and sample/configuration provenance are in [`results/model_comparison.csv`](results/model_comparison.csv), [`results/metrics.json`](results/metrics.json), and [`results/experiment_metadata.json`](results/experiment_metadata.json). The automated handoff check passed 53 tests plus 6 subtests and both Ruff gates; trained-artifact loading found all five models with no warnings, returned valid scores, the Streamlit health endpoint returned `ok`, and AppTest reported zero exceptions. The run used MPS; PyTorch warned that embedding backward is not fully deterministic there, so seeds provide best-effort repeatability and CPU is the stricter portable fallback. Latency is device-specific.

![Fast-profile held-out model comparison](results/figures/model_comparison.png)

![Controlled two-choice ablation](results/figures/ablation_study.png)

## Individual Contributions

This repository is currently documented as a solo project, but the student must confirm that status before claiming the rubric’s solo-project credit. OpenAI Codex provided substantial agentic assistance with code, tests, experiment design, debugging, and documentation. The required disclosure, external sources, and a student-completion section are in [`ATTRIBUTION.md`](ATTRIBUTION.md). The submitting student is responsible for reviewing, understanding, validating, and accurately presenting every component.

