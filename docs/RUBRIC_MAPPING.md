# Evidence-Backed Rubric Mapping

The course handout is authoritative. Machine Learning selections are limited to **15**, category credit is capped at **73**, and one distinct contribution may support at most one selection. The table below contains exactly 15 strongest current candidates and does not double-count implementations. A conditional row must not be checked until its condition is met. The legacy result field `pr_auc` is computed with `average_precision_score`; this document therefore calls it Average Precision (AP).

## Proposed 15 Machine Learning selections

| # | Exact rubric item | Pts | Distinct contribution | Implementation evidence | Measured evidence | Status |
|---:|---|---:|---|---|---|---|
| 1 | Completed project individually without a partner | 10 | Human project organization | README/attribution currently say solo | Student statement and repository history | **Student confirmation required** |
| 2 | Performed error analysis with visualization and discussion of failure cases, including analysis of why the model fails and what types of inputs are most challenging | 7 | Held-out FP/FN, URL-length, and distribution-shift analysis | `src/experiments/analysis.py`, `plotting.py` | 2 FP/17 FN for recommended model; `error_analysis.csv`, length/shift artifacts and figure; discussion in `docs/EXPERIMENTS.md` | **Verified fast run** |
| 3 | Compared multiple model architectures or approaches quantitatively with controlled experimental setup | 7 | Four learned approaches compared on shared membership, with majority as the separate floor | `ExperimentRunner`, common evaluator | `model_comparison.csv`; 20k/5k/5k membership in metadata, zero domain overlap | **Verified fast run** |
| 4 | Conducted ablation study systematically varying at least two independent design choices | 7 | CNN/mean-pool × lexical off/on | `_run_ablation`, four controlled variants | `ablation_results.csv`, `ablation_study.png`; analysis in `EXPERIMENTS.md` | **Verified fast run** |
| 5 | Interpretable model design or explainability analysis conducted to understand model or prediction task | 7 | Signed standardized lexical contributions plus dedicated reserved-example/occlusion analysis | `feature_contributions`, `PredictionService.character_occlusion`, Explainability page | `lexical_feature_importance.csv`; `results/robustness_audit.json`; `results/robustness_audit_lexical_explanations.csv`; `results/robustness_audit_neural_occlusion.csv` | **Verified dedicated evidence** |
| 6 | Defined and trained a custom neural network architecture (substantially designed by you, not a pretrained model) using PyTorch or similar framework | 5 | Character CNN and hybrid fusion architecture | `src/classifiers/neural.py`, shape/checkpoint tests | MPS-trained CNN/hybrid checkpoints, histories, test rows | **Conditional: student must truthfully substantiate “designed by you”** |
| 7 | Conducted systematic hyperparameter tuning using validation data or cross-validation (evidence: comparison of at least three configurations with documented results) | 5 | Three hybrid configurations | `_run_tuning`, executable profile/config definitions | Three validation rows; compact/high-LR selected by AP in `hyperparameter_tuning.csv` | **Verified fast run** |
| 8 | Applied regularization techniques to prevent overfitting (at least two of: L1/L2 penalty, dropout, early stopping) | 5 | Dropout, AdamW weight decay, early stopping | neural configs and `ModelTrainer.fit` | Fast-run checkpoints/training histories record actual use | **Verified fast run** |
| 9 | Applied feature engineering (created polynomial features, embeddings, or other derived features) | 5 | 20 direct URL-string features | `URLFeatureExtractor`, ordered feature tests | Feature names in metadata; coefficients in importance CSV | **Verified** |
| 10 | Implemented proper train/validation/test split with documented split ratios | 3 | Offline registrable-domain group split | `DatasetSplitter`, disjointness/regression tests | Full summary: 70.064/14.923/15.013%, zero overlap | **Verified** |
| 11 | Tracked and visualized training curves showing loss and/or metrics over time | 3 | Per-epoch train/validation loss and learning rate | `TrainingHistory`, `plot_training_curves` | Nonempty `training_history.json` and `training_curves.png` | **Verified fast run** |
| 12 | Used appropriate data loading with batching and shuffling (PyTorch DataLoader or equivalent) | 3 | Custom Dataset; deterministic train shuffle only | `URLDataset`, `create_data_loader`, tests | Fast run used batch 256; metadata/history present | **Verified** |
| 13 | Created baseline model for comparison (e.g., constant prediction, random, simple heuristic) | 3 | Training-prevalence majority baseline | `MajorityClassifier`, tests | Test accuracy 0.58, F1 0, AP 0.42 in comparison | **Verified fast run** |
| 14 | Used at least three distinct and appropriate evaluation metrics for your task | 3 | Phishing-positive classification and ranking metrics | `compute_binary_metrics`, evaluator tests | Accuracy, precision, recall, F1, ROC-AUC, AP (legacy `pr_auc`), FPR, FNR, confusion counts in `metrics.json` | **Verified fast run** |
| 15 | Measured and reported inference time, throughput, or computational efficiency | 3 | Common-path CPU single-request latency and batch throughput | `src/experiments/benchmark.py` | `results/cpu_latency.json`: same raw-URL path, one CPU thread, 200 requests/model and five 256-URL batches | **Verified controlled benchmark** |

This proposed set totals 76 points before the 73-point category cap. That does not produce more than 73 category credit. Items 1 and 6 remain conditional: solo status and genuine student design contribution must each be confirmed. Remove any unmet item; never replace missing evidence with assumption.

## Why these do not double-count

- Custom architecture is the implementation; controlled comparison is the shared held-out study; ablation is the factorial component-isolation experiment.
- Feature engineering is constructing inputs; explainability uses fitted-model contributions and its own reserved examples. Held-out FP/FN and length/shift evidence remains exclusively assigned to error analysis.
- Regularization is the training mechanism; tuning is the validation comparison among three configurations; curves are persisted epoch evidence.
- Metrics are task quality measures; the common-path CPU latency/throughput benchmark is a separate computational-efficiency measure. Historical fast-run `mean_latency_ms` values are pathway-specific and are not used for the cross-model efficiency claim.
- The majority baseline is an experimental floor; the architecture comparison concerns the four learned approaches evaluated beside it.

## Strong alternates not simultaneously selected

- **Modular code design (3):** well supported by package boundaries/protocols but lower value than current measured choices.
- **Implemented comprehensive text preprocessing and tokenization pipeline (3):** supported, but avoid describing the same tokenizer/feature work again if claiming feature engineering.
- **Documented a design decision using measured tradeoffs (3):** TF-IDF is recommended from validation despite hybrid's higher test AP; strong alternate after the student explains the tradeoff in their own words.
- **AI tool account in ATTRIBUTION.md (3):** substantive draft exists, but student first-person review/rework must be added.
- **Data-quality pipeline with impact (7):** duplicate/conflict handling and allocator rework are substantial, but the rubric explicitly requests impact on **model performance**. Current evidence measures split balance, not a with/without model comparison, so this conservative mapping does not claim it.
- **Deployed functional web app (10):** claim only after course-acceptable hosting is actually verified. A local launch is not labeled deployment.

## Following Directions evidence

| Requirement | Evidence/status |
|---|---|
| Official self-assessment, ≤15 ML selections | Draft aid exists; official Canvas template/reflection remain manual |
| `SETUP.md` | End-to-end commands and profiles present; final clean reproduction pending |
| `ATTRIBUTION.md` | AI/data/library disclosure present; student first-person section pending |
| Accurate dependencies | `requirements.txt`; final clean-install check pending |
| README section order | Title → What it Does → Quick Start → Video Links → Evaluation → Individual Contributions |
| Evaluation section | Full preprocessing plus exact fast-run metrics/provenance |
| Demo video | Script present; 3–5 minute recording/link pending |
| Technical video | Script present; 5–10 minute recording/link pending |

## Cohesion evidence

- One research question connects leakage-resistant data, four learned classifiers plus a majority baseline, tuning, ablation, explanations, and the dashboard.
- Metrics directly evaluate unseen-domain phishing classification.
- Architecture and walkthrough trace problem → data controls → approaches → validation → held-out evaluation → application.
- No pretrained, generative, vision, RL, or unrelated component was added solely for points.

## Exploratory audit evidence (context, not an extra rubric selection)

- A post-hoc format-only diagnostic classified 4,979/5,000 published test rows correctly (99.58%). All 2,900 legitimate URLs shared HTTPS + `www.` + root-only formatting; the rule missed 21 phishing URLs with that same format. With thresholds already frozen, TF-IDF caught 5/21 and hybrid caught 10/21. This small discovered-after-evaluation subset is a shortcut warning, not a new selection metric.
- Hybrid minus TF-IDF test AP was `+0.00037`; an exploratory paired domain-bootstrap interval using the canonical 2,000 draws was approximately `[-0.00040, +0.00150]`. The interval includes zero, so it does not establish a statistically clear AP advantage. These diagnostics belong in `results/robustness_audit.json` and must not be presented as preregistered evidence.
- The pinned 5,000-row PhreshPhish test export left 3,572 eligible rows after excluding 1,428 domain-overlap rows (2,218 benign and 1,354 phishing). With thresholds frozen under a 0.1% PhiUSIIL-validation FPR budget, TF-IDF/CNN/hybrid external AP was `0.6259/0.5344/0.5220` and FPR was `91.84%/99.73%/98.92%`. This supports a distribution-shift limitation, not an external-generalization claim.

## Submission rule

Copy only verified selections into the official template. Cite exact files plus CSV/JSON/figure evidence, and include quantitative impact wherever requested. This repository draft is not a substitute for the Canvas template or first-person reflection.

