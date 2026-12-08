# Technical Walkthrough Script (5–10 Minutes)

Target about 8 minutes. This video may show code. Treat the wording below as a factual
outline, not a personal account: add only genuine first-person details about decisions,
modifications, debugging, and validation the student actually performed.

## Before recording

- [ ] Open `models/checkpoints/current.json` and follow its relative `manifest` and
  `results` paths. If the bundled compatibility layout is active, say that explicitly.
- [ ] Open the active run's metadata, comparison, tuning, ablation, errors, robustness
  audit, training curves, and `results/cpu_latency.json`.
- [ ] Confirm all manifest artifacts restore through `ModelRepository` without warnings.
- [ ] Run final pytest/Ruff/format commands and state the exact visible output, not an
  earlier count copied from this document.
- [ ] Confirm the video duration is 5–10 minutes.

## 0:00–0:35 — Research question and map

**Show:** README research question, then repository tree.

“LinkLens tests whether fusing a character CNN with engineered URL features improves
unseen-domain phishing detection over traditional approaches. Four learned approaches—
lexical logistic, character TF-IDF, character CNN, and hybrid—answer that question; a
separate majority classifier establishes the floor. The repository separates
preprocessing, models, training, evaluation, experiments, services, and UI.”

## 0:35–1:30 — Safe preprocessing and leakage control

**Show:** `data/download_dataset.py`, preprocessing dataset/URL/splitter modules, and
`data/processed/preprocessing_summary.json`.

“Source label 1 is legitimate and 0 is phishing, so cleaning deliberately inverts it.
Only URL strings are predictive inputs. Registrable domains are parsed offline and each
domain belongs to one split.

The initial allocator preserved domain isolation but produced phishing rates of
41.01/46.50/46.50 percent because of large single-class hosting groups. A deterministic
proportional search reduced the drift to 42.81/42.61/42.33 percent. The final full prepared
split is 70.06/14.92/15.01 percent with zero overlap.”

Describe who diagnosed or changed this behavior only in the student's own truthful words.

## 1:30–2:35 — Models and tensor shapes

**Show:** `src/preprocessing/features.py`, `src/classifiers/traditional.py`, and
`src/classifiers/neural.py`.

“The lexical path standardizes 20 direct URL measurements; TF-IDF learns case-sensitive
character 3–5-grams. Neural IDs are `[B,200]`, embeddings `[B,200,D]`, and Conv1d receives
`[B,D,200]`. Three kernel widths plus global max pooling produce `[B,3F]`. The full profile
uses a 288-wide character vector and 64-wide lexical representation, producing 352 fused
values before a 192-unit head and one logit. Mean pooling removes character order for the
ablation.”

The custom-network rubric says “substantially designed by you.” Claim it only if the
student can substantiate a personal design contribution and defend the forward pass, loss,
regularization, and dimensions.

## 2:35–3:25 — Training and executable profiles

**Show:** `src/training/dataset.py`, `trainer.py`, `src/experiments/config.py`, and active
`experiment_metadata.json`.

“Seeded DataLoaders shuffle training only. `ModelTrainer` implements BCE-with-logits,
backpropagation, clipping, AdamW, scheduling, dropout/weight decay, early stopping, and
best-validation restoration on CPU/CUDA/MPS.

Authoritative smoke/fast/full profiles are executable `ExperimentConfig.for_profile`
presets, not YAML. CLI overrides and the actual device/membership are saved in
`run_config.json` and `experiment_metadata.json`. Tuning and thresholds use validation;
test metrics are computed after every choice freezes.”

## 3:25–4:05 — Immutable releases and shared adapters

**Show:** `src/experiments/release.py`, `models/checkpoints/current.json`, a generation
manifest, `src/services/repository.py`, and `adapters.py`.

“Models/results are written to private staging, validated together—including self-loading
the declared models—and published to immutable generation directories. Only then does an
atomic update advance `current.json`. Artifact/tokenizer/scaler paths are relative to the
generation manifest, and a failed run cannot replace the active release.

The runner and application share raw-URL adapters. `ModelRepository` resolves models and
results from one pointer, while the older root manifest/results bundle remains supported.”

## 4:05–5:05 — Actual findings and AP terminology

**Show:** validation/model comparison tables and ROC/precision-recall figures.

“The fast run used seed 42, Apple MPS, and 20,000/5,000/5,000 URLs. Validation selected
character TF-IDF with Average Precision 0.99886, so it remains recommended. On test,
TF-IDF reached F1 0.99546 and AP 0.99872; hybrid reached AP 0.99909; CNN led F1 at 0.99761.

The stored field `pr_auc` actually uses scikit-learn `average_precision_score`, so AP is the
correct term. Original files/charts retain the legacy label for provenance. Hybrid minus
TF-IDF test AP was +0.00037, but an exploratory paired domain-bootstrap interval using
2,000 draws was approximately -0.00040 to +0.00150. It crosses zero, and validation ranked TF-IDF first, so the evidence
is promising but mixed—not a statistically clear universal hybrid advantage.”

## 5:05–5:35 — Comparable latency

**Show:** `src/experiments/benchmark.py` and `results/cpu_latency.json`.

“Historical `mean_latency_ms` values used different evaluator paths and mixed traditional
evaluation with batched MPS neural evaluation, so they should not rank speed. The common
CPU raw-URL benchmark used one thread, warmup, 200 single requests, and five 256-URL
batches. TF-IDF/hybrid single p50 was 0.1615/0.1504 ms, while batch throughput was about
50,611/2,686 URLs per second; single latency and throughput answer different questions.”

## 5:35–6:35 — Ablation, held-out errors, and exploratory audit

**Show:** ablation, held-out error/length evidence, and `results/robustness_audit.json`.

“The 2×2 crosses CNN versus mean pooling and lexical off versus on under shared controls.
CNN character-only AP was 0.99857 versus 0.94107 for mean pooling; lexical features raised
mean pooling to 0.99875 and CNN to 0.99876.

The recommended model made 2 false positives and 17 false negatives. Those errors plus
length/shift artifacts support error analysis. Dedicated reserved-example explanations in
the robustness artifact support explainability, so the same examples are not counted twice.

The original post-hoc shortcut review found a format-only rule correct on 4,979/5,000 rows
(99.58%).
It missed 21 phishing URLs formatted like all 2,900 legitimate rows; frozen TF-IDF caught
5/21 and hybrid 10/21. This discovered-after-evaluation subset is a diagnostic and
follow-up hypothesis, not a new selection metric. Show the canonical reproducible audit
and its dedicated lexical and neural explanation CSVs as the supporting evidence.”

## 6:35–7:20 — OOP, application boundary, and explanations

**Show:** classifier protocol/factory, service repository/adapters/prediction, and UI.

“Strategy protocols keep models substitutable; the factory reconstructs architectures;
adapters unify scikit-learn and PyTorch inputs; `PredictionService` is a facade; and
`ModelRepository` owns persistence. The UI presents service/results data but never trains
or refits preprocessing.

Lexical signed contributions and reserved examples are model-specific evidence. Neural
occlusion is perturbation sensitivity, not causality. Scores are uncalibrated, and
threshold-relative risk bands cannot contradict the selected model's verdict.”

## 7:20–8:00 — Verification, attribution, and limitations

**Show:** live final test/lint output, `ATTRIBUTION.md`, dashboard limitations.

State only the verification visible in the recording. Explain AI disclosure at file and
project level, then provide a genuine personal account of review, changes, debugging, and
testing; do not use a generic unsupported ownership statement.

Close with 200-character truncation, one primary training dataset, the observed format
shortcut, shared hosting, uncalibrated scores, MPS nondeterminism, and sensitivity rather
than causality. The pinned 5,000-row PhreshPhish export left 3,572 eligible rows after 1,428
domain-overlap exclusions (2,218 benign and 1,354 phishing). At thresholds frozen under a
0.1% PhiUSIIL-validation FPR budget, TF-IDF/CNN/hybrid external AP was
0.6259/0.5344/0.5220 and FPR was 91.84%/99.73%/98.92%. Present this as severe distribution
shift and a deployment warning, not external generalization. Local Streamlit is not a
hosted deployment.

## Final video check

- Duration is 5–10 minutes; active generation paths and values match saved artifacts.
- AP terminology is explained despite legacy `pr_auc` keys/labels.
- Four learned models are distinguished from the majority baseline.
- Error analysis, explainability, ablation, and exploratory audits remain distinct.
- Ownership/design statements are true and in the student's own words.
- Final test/lint counts are read from the recorded run, not this draft.
- The link opens for the grader.
