# Self-assessment evidence for LinkLens

The course handout caps Machine Learning at **73 points** and **15 selections**, including any stackable items. Follow one route below and use each distinct contribution once. The committed result field `pr_auc` is scikit-learn average precision (AP).

## Machine Learning evidence

Each row gives the grader a source location and a measured result. The 13 common claims total **61 points**.

| Rubric claim | Pts | Source location | Result or verification |
|---|---:|---|---|
| Compared multiple architectures or approaches in a controlled setup | 7 | [Common held-out evaluation in `ExperimentRunner._run_staged`](../src/experiments/runner.py#L322-L404) | [Four learned-model rows](../results/model_comparison.csv#L2-L5) and [shared split membership and sample sizes](../results/experiment_metadata.json). The majority baseline has its own row below. |
| Conducted an ablation varying two independent choices | 7 | [`ExperimentRunner._run_ablation`](../src/experiments/runner.py#L778-L819), CNN vs. mean pooling × lexical branch off vs. on | [Four validation configurations](../results/ablation_results.csv#L2-L5) and [comparison figure](../results/figures/ablation_study.png). |
| Performed error analysis with visualization and discussion of failure cases | 7 | [`error_examples` and `performance_by_url_length`](../src/experiments/analysis.py#L43-L132) | [Held-out false positives and negatives](../results/error_analysis.csv), [error-by-length figure](../results/figures/error_analysis_by_length.png), and [failure discussion](EXPERIMENTS.md#error-and-edge-case-findings). The recommended TF-IDF model made 2 FP and 17 FN. |
| Conducted explainability analysis to understand the models | 7 | [Signed standardized logit contributions](../src/classifiers/traditional.py#L153-L158) and [reserved-example analysis](../src/experiments/robustness_evidence.py#L101-L192) | [Lexical contributions](../results/robustness_audit_lexical_explanations.csv), [CNN and hybrid occlusion](../results/robustness_audit_neural_occlusion.csv), and [interpretation](EXPERIMENTS.md#explanation-evidence-on-reserved-examples). |
| Tuned hyperparameters using validation data and compared at least three configurations | 5 | [`ExperimentRunner._run_tuning`](../src/experiments/runner.py#L700-L777) | [Three trials and selected configuration](../results/hyperparameter_tuning.csv#L2-L4). Compact/high-LR led on validation AP. |
| Applied at least two regularization techniques | 5 | [CNN dropout](../src/classifiers/neural.py#L44-L65), [L2-regularized TF-IDF logistic estimator](../src/classifiers/traditional.py#L198-L219), and [validation-best neural early-stopping logic](../src/training/trainer.py#L130-L185) | [Run configuration](../results/experiment_metadata.json) and [training history](../results/training_history.json). The early-stopping implementation allows a patience budget, and the fast run had a short epoch budget. |
| Applied feature engineering | 5 | [`URLFeatureExtractor` feature names and construction](../src/preprocessing/features.py#L42-L116) | [Feature unit tests](../tests/test_preprocessing.py). The 20 inputs are derived from URL strings offline. |
| Implemented a proper train/validation/test split with documented ratios | 3 | [Domain-disjoint assertion](../src/preprocessing/splitter.py#L42-L53) and [group assignment](../src/preprocessing/splitter.py#L83-L120) | [Preprocessing summary](../data/processed/preprocessing_summary.json). The full prepared data splits are 70.064% / 14.923% / 15.013% with zero group overlap. |
| Tracked and visualized training curves | 3 | [Per-epoch history](../src/training/trainer.py#L130-L185) and [curve plotting](../src/experiments/plotting.py#L131-L141) | [Training history](../results/training_history.json) and [loss curves](../results/figures/training_curves.png). |
| Used appropriate batching and shuffling | 3 | [`create_data_loader`](../src/training/dataset.py#L74) and [train/validation loader construction](../src/experiments/runner.py#L588-L605) | [Run metadata](../results/experiment_metadata.json) records batch size 256. The seeded sampler shuffles training batches. |
| Created a baseline model for comparison | 3 | [`MajorityClassifier`](../src/classifiers/traditional.py#L66-L91) | [Majority row](../results/model_comparison.csv#L6) reports 0.58 accuracy, 0 phishing F1, and 0.42 AP. |
| Used at least three distinct and appropriate evaluation metrics | 3 | [`compute_binary_metrics`](../src/evaluation/metrics.py#L75-L109) | [Test metrics](../results/metrics.json) report class-wise error rates, ranking metrics, and confusion counts with phishing as positive. |
| Measured and reported inference time or throughput | 3 | [Common-path CPU benchmark](../src/experiments/benchmark.py#L32-L87) | [Measured latency and throughput](../results/cpu_latency.json) for 200 single requests per model and five batches of 256 on one CPU thread. |
| Analyzed out-of-distribution model behavior | 5 | [Frozen-threshold external evaluation](../src/experiments/robustness.py#L146-L197) and [domain-overlap filtering](../src/experiments/robustness_data.py#L206-L277) | [`external_holdout` in the robustness audit](../results/robustness_audit.json) and [PhreshPhish results](EXPERIMENTS.md#independent-url-only-evaluation). TF-IDF flagged 91.84% of benign URLs in the 3,572-row independent cohort. |
| Addressed two substantive data-quality challenges and documented their impact on model performance | 7 | [Format normalization and domain-frequency weights](../src/experiments/data_quality.py#L39-L84) and [four controlled model fits](../src/experiments/data_quality.py#L103-L166) | [Validation results](../results/data_quality_impact.json#L55-L71) and [study interpretation](EXPERIMENTS.md#data-quality-intervention-study). Validation AP was 0.99886 with original text and unit weights, 0.91346 with format normalization, 0.99880 with domain weighting, and 0.90037 with both. |

### Choosing the final claims

- **Evidence-only route:** The common 13, the independent out-of-distribution analysis, and the data-quality intervention study total **73 across 15 selections**. This is the selection used in the prepared form.
- **Solo confirmed:** Solo credit can replace the data-quality study. The resulting 15 selections total **76 raw**, capped at **73**. Confirm solo status in the README and in the official form.
- **Modular design reserve (3):** [Predictor and feature-provider interfaces](../src/services/contracts.py#L35-L47), [scoring adapters](../src/services/adapters.py), and [prediction orchestration](../src/services/prediction.py) give this claim distinct implementation evidence. With the common 13 and the independent out-of-distribution study, this route totals **69 raw across 15 selections**.
- **Personally designed custom neural network reserve (5):** Only claim it if you can substantiate your own substantial design role. Use [the character CNN and hybrid definitions](../src/classifiers/neural.py#L89-L199), [trained checkpoints](../models/checkpoints/manifest.json), and the student-authored account of what you designed and why. Using this instead of the modular reserve totals **71 raw across 15 selections**.
- **Attribution and technical tradeoff reserves (3 each):** Add these only if you have distinct evidence of your personal debugging/rework or a distinct measured decision that another claim has not used. See [student attribution](../ATTRIBUTION.md#student-modifications-debugging-testing-and-validation) and [design tradeoffs](ARCHITECTURE.md#tradeoffs-and-limitations).

Use the published held-out failures for error analysis, the independent PhreshPhish cohort for the out-of-distribution claim, and the reserved logistic and occlusion artifacts for explainability. The data-quality study retrains one fixed estimator on a development-only sample with two input treatments. The architecture ablation compares neural designs under fixed data inputs. The format-only shortcut check and paired bootstrap provide context for the main result. The application runs locally with trained models.

## Following Directions

| Rubric claim | Pts | Evidence or completion step |
|---|---:|---|
| Self-assessment with up to 15 evidenced ML selections | 3 | Upload the filled editable Word template to Gradescope with the repository link. |
| Step-by-step setup | 1 | [Environment and setup](../SETUP.md#1-prerequisites) and [grader application check](../SETUP.md#8-launch-and-inspect-the-application). |
| Detailed attribution | 1 | [AI and research sources](../ATTRIBUTION.md#generative-ai-usage), [model implementation credits](../ATTRIBUTION.md#models), [student contribution section](../ATTRIBUTION.md#student-modifications-debugging-testing-and-validation), and source-level AI notices. |
| Dependency file | 1 | [`requirements.txt`](../requirements.txt) and [environment commands](../SETUP.md#2-create-the-environment). |
| One-paragraph What it Does | 1 | [README](../README.md#what-it-does). |
| Concise Quick Start | 1 | [README](../README.md#quick-start). |
| Direct links to both videos | 1 | [README video placeholders](../README.md#video-links). Replace with verified links to files in `videos/`. |
| Evaluation | 1 | [README quantitative results and figures](../README.md#evaluation). |
| Individual Contributions for groups | 1 | [README](../README.md#individual-contributions). Applies to group projects. |
| 3–5 minute non-specialist demo with no code | 2 | [Demo script](DEMO_SCRIPT.md). Claim after recording and checking the actual video. |
| 5–10 minute technical walkthrough | 2 | [Walkthrough outline](TECHNICAL_WALKTHROUGH.md). Claim after recording and checking the actual video. |
| First-person reflection | 2 in the DOCX row, 3 in the handout | Answer the three questions in the form. Either value supports the 15-point cap when the remaining required items are complete. |

## Project Cohesion and Motivation

| Rubric claim | Pts | Evidence or completion step |
|---|---:|---|
| Unified goal | 3 | [Research question](../README.md#linklens) and [hypothesis](EXPERIMENTS.md#research-question). |
| Demo explains why the project matters to a non-specialist | 3 | Use the motivation segment in the [demo script](DEMO_SCRIPT.md). Use the actual recording timestamp when available. |
| Meaningful problem connected to concrete research | 3 | [PhiUSIIL and PhreshPhish research citations](../ATTRIBUTION.md#dataset-and-research-source) and [independent evaluation](EXPERIMENTS.md#independent-url-only-evaluation). |
| Walkthrough explains how components work together | 2 | [Walkthrough outline](TECHNICAL_WALKTHROUGH.md). Cite the actual recording segment tracing training, evaluation, and inference. |
| Progression from problem to evaluation | 2 | [Experiment report](EXPERIMENTS.md#research-question) and [architecture and data flow](ARCHITECTURE.md). |
| Design choices explicitly justified | 2 | [Validation-only selection](EXPERIMENTS.md#selection-protocol) and [documented tradeoffs](ARCHITECTURE.md#tradeoffs-and-limitations). |
| Metrics directly measure objectives | 2 | [Metrics definitions](EXPERIMENTS.md#metrics) and [frozen external recall and false-positive workload](EXPERIMENTS.md#independent-url-only-evaluation). |
| Major components serve the project goal | 2 | [Architecture boundaries](ARCHITECTURE.md) connect the split, predictors, evaluation, and app. |
| Readable code without extraneous components | 2 | [Source layout](../src), [regression tests](../tests), and [quality-check commands](../SETUP.md#7-run-tests-and-quality-checks). |
