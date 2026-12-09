# LinkLens

LinkLens is an explainable phishing-URL detection platform and applied machine-learning study. It asks whether a hybrid neural network that fuses learned character patterns with engineered lexical features generalizes to previously unseen registrable domains better than traditional classifiers.

## What it Does

LinkLens safely analyzes URL **strings without visiting them**. It downloads the public UCI PhiUSIIL dataset, maps phishing to the positive class, removes duplicates, creates registrable-domain-disjoint train/validation/test partitions, and supports a majority baseline, lexical logistic regression, character n-gram TF-IDF, a custom character CNN, and a hybrid CNN/lexical network. A four-page Streamlit dashboard provides validated single-URL scanning, bounded batch CSV analysis, measured performance artifacts, and carefully qualified explanations. Raw sigmoid outputs are described as model scores—not verified real-world probabilities.

![LinkLens URL Scanner using the validation-selected trained model](docs/figures/dashboard_url_scanner.jpg)

## Quick Start

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run src/app.py
```

The committed trained artifacts and measured fast-profile results make the dashboard usable immediately. See [`SETUP.md`](SETUP.md) for safe data acquisition, isolated smoke checks, meaningful experiment profiles, full reproduction, and troubleshooting.

## Video Links

- **Project demo (3–5 minutes): TO RECORD AND LINK.** Use [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).
- **Technical walkthrough (5–10 minutes): TO RECORD AND LINK.** Use [`docs/TECHNICAL_WALKTHROUGH.md`](docs/TECHNICAL_WALKTHROUGH.md).

Place both recordings in `videos/` and link directly to them here after checking their lengths and access.

## Evaluation

The verified preprocessing run started with 235,795 rows, removed 425 exact duplicates, found no conflicting labels or malformed/missing URLs, and retained 235,370 examples. The domain-grouped partitions contain 164,910 training rows (70.06%, 42.81% phishing), 35,124 validation rows (14.92%, 42.61% phishing), and 35,336 test rows (15.01%, 42.33% phishing), with zero registrable-domain overlap. The 73-character tokenizer was fit on training URLs only. These values come from [`data/processed/preprocessing_summary.json`](data/processed/preprocessing_summary.json).

A completed **fast-profile** experiment trained on 20,000 URLs and evaluated on 5,000 validation and 5,000 held-out test URLs. Character TF-IDF was selected on validation and reached **99.62% test accuracy** and **0.99872 average precision (AP)**. The hybrid reached **0.99909 AP**, and the character CNN led F1 at **0.99761**. The saved CSV column `pr_auc` contains scikit-learn average precision. [Model comparison](results/model_comparison.csv) · [Run metadata](results/experiment_metadata.json)

A follow-up audit found that URL formatting alone reaches **99.58% accuracy** on the same sample. Among the 21 phishing URLs that share the legitimate formatting pattern, TF-IDF caught **5** and the hybrid caught **10** at the saved thresholds. On **3,572** eligible URLs from a pinned PhreshPhish test sample, TF-IDF reached **0.626 AP** and flagged **91.8% of benign URLs** using its threshold selected under a 0.1% PhiUSIIL validation false-positive budget. The result shows how poorly the original operating point transfers. [Robustness audit](results/robustness_audit.json) · [Experiment write-up](docs/EXPERIMENTS.md) · [CPU latency](results/cpu_latency.json)

![Fast-profile held-out model comparison](results/figures/model_comparison.png)

![Controlled two-choice ablation](results/figures/ablation_study.png)

The [self-assessment evidence map](docs/RUBRIC_MAPPING.md) links each proposed rubric claim to the relevant code and measured results.

## Individual Contributions

This repository is currently documented as a solo project, but the student must confirm that status before claiming the rubric’s solo-project credit. OpenAI Codex provided substantial agentic assistance with code, tests, experiment design, debugging, and documentation. The required disclosure, external sources, and a student-completion section are in [`ATTRIBUTION.md`](ATTRIBUTION.md). The submitting student is responsible for reviewing, understanding, validating, and accurately presenting every component.

