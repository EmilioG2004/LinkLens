# Technical Walkthrough Script (5–10 Minutes)

Target 8 minutes. This video may show code, but orient the grader to specific contributions rather than scrolling through every file. Record only after final experiments/tests; replace bracketed cues from saved artifacts.

## Before recording

- [ ] Run final pytest/Ruff commands and record exact outcomes.
- [ ] Open `experiment_metadata.json`, model comparison, tuning, ablation, errors, and training curves.
- [ ] Confirm checkpoints restore through `ModelRepository` and the app loads the recommended model.
- [ ] Mark the files/line ranges below in the editor.
- [ ] Confirm video duration will be 5–10 minutes.

## 0:00–0:40 — Research question and map

**Show:** README research question, then repository tree.

“LinkLens tests whether fusing a character CNN with engineered URL features improves unseen-domain phishing detection over traditional approaches. The repository separates `preprocessing`, `classifiers`, `training`, `evaluation`, `experiments`, `services`, and `ui`; data/model/result artifacts have their own top-level directories.”

## 0:40–1:45 — Safe preprocessing and leakage control

**Show:**

- `data/download_dataset.py` (official URL, safe extraction, checksum)
- `src/preprocessing/dataset.py` (label mapping/cleaning)
- `src/preprocessing/url_utils.py` (offline `tldextract`)
- `src/preprocessing/splitter.py` (group allocation)
- `data/processed/preprocessing_summary.json`

“The source mapping is 1 legitimate and 0 phishing, so cleaning deliberately inverts it. Only raw URLs and labels are used; page-content and reputation-like dataset features are excluded. URLs are parsed locally, registrable domains use an offline suffix snapshot, and domain groups are disjoint.

The first greedy allocator exposed a real full-data failure: large phishing-only hosting groups shifted class balance. I replaced it with a seeded proportional search and added a regression test. The final split is 70.06/14.92/15.01 percent with 42.81/42.61/42.33 percent phishing and zero overlap.”

## 1:45–3:05 — Models and tensor shapes

**Show:**

- `src/preprocessing/features.py`
- `src/classifiers/traditional.py`
- `src/classifiers/neural.py` (`CharacterEncoder.forward`, `HybridClassifier`)

“The traditional paths are a majority baseline, standardized 20-feature lexical logistic regression, and character 3–5-gram TF-IDF logistic regression.

For the neural path, token IDs are `[B,200]`, embeddings `[B,200,D]`, and Conv1d sees `[B,D,200]`. Three kernel widths each produce `F` channels; global max pooling and concatenation give `[B,3F]`. In the full profile, that is 288 values. The 20 lexical inputs map to 64 values, so fusion is 352 wide before a 192-unit head and one logit. The mean-pool option deliberately removes character order for ablation.”

## 3:05–4:05 — Training pipeline

**Show:**

- `src/training/dataset.py`
- `src/training/trainer.py`
- `models/configs/{fast,full,tuning,ablations}.yaml`

“`URLDataset` and seeded DataLoaders batch tensors and shuffle training only. `ModelTrainer` performs forward propagation, `BCEWithLogitsLoss`, backpropagation, gradient clipping, AdamW updates, ReduceLROnPlateau scheduling, dropout/weight decay, early stopping, and best-validation checkpoint restoration. It supports CPU, CUDA, and MPS.

The three tuning trials use validation only. Test membership is label-blind for subset profiles, and test outcomes are computed only after choices freeze.”

## 4:05–5:20 — Experiment design and actual findings

**Show:**

- `src/experiments/runner.py` orchestration (do not dwell on every line)
- `results/experiment_metadata.json`
- `model_comparison.csv`, tuning table, training curves, ROC/PR plots

“This was the fast run on 20,000/5,000/5,000 examples using Apple MPS. Thresholds and the recommended model came from validation. Character TF-IDF had the best validation PR-AUC, 0.99886, so it was recommended. On test it reached 0.9955 F1, 0.99872 PR-AUC, 0.07 percent FPR, 0.81 percent FNR, and 0.0169 milliseconds per example.

On that same test membership, hybrid led PR-AUC at 0.99909 with zero false positives, while the character CNN led F1 at 0.9976. The hybrid exceeded TF-IDF test PR-AUC by 0.00037 and F1 by 0.00191, but validation ordered them the other way. I therefore call the research evidence promising but mixed and do not revise the recommendation using test results.”

Explain why PR-AUC and FNR matter; do not list numbers without interpretation.

## 5:20–6:10 — Ablation and error analysis

**Show:** ablation figure, `error_analysis.csv` with defanged strings, length plot, edge/shift summary.

“The controlled 2×2 crosses CNN versus order-insensitive mean pooling and lexical branch off versus on while holding data, seed, and budget fixed. Without lexical features, CNN PR-AUC was 0.99857 versus 0.94107 for mean pooling. The lexical branch rescued mean pooling to 0.99875 and nudged CNN to 0.99876, showing a strong interaction between the two choices.

The recommended model made 2 false positives and 17 false negatives. Several confident misses were short, ordinary-looking HTTPS domains without explicit suspicious words. All six unlabeled reserved-domain probes scored above 0.90, so the model is clearly sensitive to suspicious substrings even out of distribution. Those probes are behavioral observations, not classification errors or causal explanations.”

## 6:10–7:15 — OOP, patterns, and application boundary

**Show:**

- `src/classifiers/base.py` protocol and `factory.py`
- `src/services/repository.py`, `adapters.py`, `prediction.py`
- `src/ui/pages.py`
- optionally `docs/ARCHITECTURE.md` diagram

“Strategy protocols make classifiers/predictors substitutable. The factory reconstructs configured models. Adapters translate URL strings into the matrix or tensor each model needs. `PredictionService` is a facade injected with predictors and validators. `ModelRepository` owns trusted persistence. The UI only presents service/results data—it does not train or reimplement preprocessing.

This composition keeps sklearn and PyTorch differences out of Streamlit and makes unit tests use fakes.”

## 7:15–7:45 — Testing, AI attribution, and limitations

**Show:** final test command output, `ATTRIBUTION.md`, dashboard limitation note.

“At the documented handoff, the repository passed 53 tests plus 6 subtests, Ruff check, and Ruff format check across 68 files. All five trained models loaded without warnings and returned valid scores; the Streamlit health endpoint returned `ok`, and AppTest reported zero exceptions. Codex assistance is disclosed at file and project level, including generated work and the allocator bug/rework; I am responsible for the submitted result.

Limitations include 200-character truncation, one-dataset shift, shared hosting, uncalibrated scores, and sensitivity—not causality—for occlusion. The measured MPS run also emitted PyTorch’s nondeterministic embedding-backward warning, so exact MPS retraining is best-effort; CPU is the stricter fallback. Local execution is not claimed as hosted deployment.”

## 7:45–8:00 — Close

“The main technical result is not just a classifier; it is an evidence-controlled path from safe URL data through comparable models to transparent local inference, all focused on the same unseen-domain research question.”

## Final video check

- Duration is 5–10 minutes.
- All values match committed artifacts.
- The walkthrough explains mechanisms and tradeoffs, not only filenames.
- It includes the challenge/rework, controlled ablation, error analysis, OOP/patterns, limitations, and AI attribution.
- The link opens for the grader.

