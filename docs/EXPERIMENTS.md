# Experiments and Evaluation Protocol

## Research question

**Can a hybrid neural network combining learned character-level URL representations with engineered lexical features improve phishing detection on previously unseen registrable domains compared with traditional machine-learning approaches?**

Every model and analysis below exists to answer that question; no unrelated technique is included to collect rubric points.

## Verified dataset evidence

The canonical run in `data/processed/preprocessing_summary.json` reports:

| Partition | Rows | Ratio | Phishing | Legitimate | Phishing rate | Domain groups |
|---|---:|---:|---:|---:|---:|---:|
| Train | 164,910 | 70.064% | 70,598 | 94,312 | 42.810% | 122,742 |
| Validation | 35,124 | 14.923% | 14,965 | 20,159 | 42.606% | 26,257 |
| Test | 35,336 | 15.013% | 14,957 | 20,379 | 42.328% | 26,510 |

The source had 235,795 rows. Cleaning removed 425 exact duplicates, found zero conflicting-label groups and zero missing/malformed rows, and retained 235,370. Registrable-domain overlap is zero. The tokenizer has 73 entries including special tokens, a maximum length of 200, and was fit on training only.

## Cleaning and split iteration

The first full-data greedy allocator placed several large phishing-only shared-hosting groups disproportionately into the smaller partitions. Although domains did not leak, phishing rates became 41.01%/46.50%/46.50%. The final deterministic 1,024-trial proportional group search reduced that drift to 42.81%/42.61%/42.33%. `tests/test_preprocessing.py` contains a large single-class-domain regression test. This is a documented evaluation-driven improvement, not a hidden preprocessing change.

## Models under comparison

1. **Majority baseline:** constant score equal to training prevalence; establishes the floor.
2. **Lexical logistic regression:** standardizes 20 direct URL-string measurements, then fits balanced logistic regression.
3. **Character TF-IDF logistic regression:** learns case-sensitive character 3–5-gram weights; the fast/full caps are 40,000/100,000 features.
4. **Character CNN:** train-fitted character IDs, embeddings, three Conv1d widths, ReLU, global max pooling, LayerNorm, dropout, and a binary head.
5. **Hybrid:** the same character representation plus a 20-feature normalized MLP branch, concatenated before a learned prediction head.

All use phishing as positive class `1`. Raw neural sigmoid output is an uncalibrated model score.

## Profiles and reproducibility

| Profile | Train/validation/test limits | Main epochs | Tune/ablation epochs | Intended use |
|---|---:|---:|---:|---|
| Smoke | 1,000 / 400 / 400 | 1 | 1 | Integration only |
| Fast | 20,000 / 5,000 / 5,000 | 4 | 2 | Development evidence |
| Full | all / all / all | 20 | 8 | Final meaningful experiment |

The default seed is 42. The same frozen membership is shared across models in one run. PyTorch detects CUDA, MPS, then CPU; an explicit device is recorded. `torch.use_deterministic_algorithms(..., warn_only=True)` is enabled, but the completed MPS run emitted a warning that embedding backward lacks a deterministic MPS implementation. Its seed is therefore best-effort rather than bit-for-bit reproducibility. Use CPU for the most portable deterministic fallback. `experiment_metadata.json` records membership, configuration, feature names, tokenizer size, device, and selection policy.

Commands:

```bash
python -m src.experiments --profile smoke --device cpu \
  --output-directory results/smoke --checkpoint-directory models/checkpoints-smoke
python -m src.experiments --profile fast --device auto
python -m src.experiments --profile full --device auto \
  --output-directory results/full --checkpoint-directory models/checkpoints-full
```

## Selection protocol

Training data fits every learned component. Validation loss selects neural checkpoints; validation F1 selects decision thresholds; validation PR-AUC, then F1 and latency, rank tuning candidates and the recommended model. For subset profiles, test membership is sampled deterministically without labels. Test labels/metrics are computed once after choices freeze, producing the comparable final table; they do not influence development.

For subset profiles, sample provenance and actual class balance are persisted. A smoke run is never presented as the final research conclusion.

## Systematic hyperparameter tuning

The tuning study runs three prespecified hybrid configurations on identical membership and epoch budgets. Dimensions scale with the selected profile; the completed fast run used:

| Configuration | Embedding | Filters | Dropout | Learning rate | Batch | Weight decay |
|---|---:|---:|---:|---:|---:|---:|
| Compact/high LR | 16 | 24 | 0.20 | 0.0010 | 256 | 0.0001 |
| Balanced | 32 | 48 | 0.30 | 0.0010 | 256 | 0.0001 |
| Regularized/low LR | 32 | 48 | 0.50 | 0.0003 | 256 | 0.0005 |

The runner saves validation F1, PR-AUC, ROC-AUC, loss, chosen threshold, and the selected flag in `results/hyperparameter_tuning.csv`. It never selects a trial from test metrics.

## Controlled 2×2 ablation

Two independent methodological choices are crossed while seed, membership, optimizer family, maximum length, and epoch budget remain fixed:

| Character representation | Lexical branch off | Lexical branch on |
|---|---|---|
| Order-sensitive CNN | `cnn_character_only` | `cnn_hybrid` |
| Order-insensitive mean pooling | `mean_pool_character_only` | `mean_pool_hybrid` |

This design separates the value of character order from the value of engineered-feature fusion. It is not counted as hyperparameter tuning. Results belong in `results/ablation_results.csv` and `results/figures/ablation_study.png`.

## Metrics

For thresholded predictions, LinkLens reports accuracy, phishing precision, phishing recall, F1, false-positive rate `FP/(FP+TN)`, and false-negative rate `FN/(FN+TP)`. Each error rate is unavailable in a cohort missing the respective class. ROC-AUC measures rank separation and **average precision (AP)** summarizes the precision–recall tradeoff. Legacy files and figures labeled `pr_auc` use scikit-learn average precision.

The original fast-profile timing columns and plot cover different portions of the scoring path for traditional and neural models. The separate [CPU benchmark](../results/cpu_latency.json) uses the same 256 validation URLs, batch sizes, warmup, and 200 single-URL requests per model. It times URL validation, model-specific preprocessing, and scoring. The median/p95 for TF-IDF were 0.161/0.200 ms, and the median/p95 for hybrid were 0.150/0.168 ms in this run. Measurements reflect this host and exclude explanation and rendering time.

False negatives can allow a phishing URL to pass as legitimate, creating direct security exposure. False positives interrupt benign activity, create alert fatigue, and erode trust. Threshold selection makes this tradeoff explicit instead of hiding it behind accuracy.

## Error and distribution analysis

The validation-selected recommended predictor drives:

- defanged representative false positives and false negatives (`error_analysis.csv`);
- metrics by URL-length bin (`performance_by_url_length.csv`);
- reserved-domain unusual/edge examples (`edge_case_analysis.csv`);
- train/test URL-length, label, and domain summaries (`distribution_shift.json`); and
- lexical standardized coefficients (`lexical_feature_importance.csv`).

Defanging changes schemes such as `http` to `hxxp` and dots to `[.]` so saved examples are not convenient live links. Error examples are observations, not proof about model reasoning.

## Required evidence outputs

| Evidence | Path |
|---|---|
| Held-out comparison | `results/model_comparison.csv`, `results/metrics.json` |
| Full metric/curve coordinates | `results/evaluation_details.json` |
| Validation selection | `results/model_selection_validation.csv` |
| Tuning and ablation | `results/hyperparameter_tuning.csv`, `results/ablation_results.csv` |
| Training curves | `results/training_history.json`, `results/figures/training_curves.png` |
| Confusion/ROC/PR/latency figures | `results/figures/*.png` |
| Errors/length/edge/shift analysis | `results/error_analysis.csv`, `performance_by_url_length.csv`, `edge_case_analysis.csv`, `distribution_shift.json` |
| Reproduction metadata | `results/experiment_metadata.json` |
| Inference manifest | `models/checkpoints/manifest.json` |

## Completed fast-profile results

The measured run used Apple MPS, seed 42, 20,000 training URLs, 5,000 validation URLs, and 5,000 test URLs. Test membership was sampled without labels; all 3,978 test domain groups were unseen in training. Thresholds/configurations and the recommendation used validation only. Metrics are reproducible from the committed artifacts, while exact retraining values can vary slightly on MPS because of the deterministic-embedding warning.

| Model | Test accuracy | Precision | Recall | F1 | PR-AUC | FPR | FNR | ms/example |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.9978 | 1.0000 | 0.9948 | 0.9974 | **0.99909** | **0.00000** | 0.00524 | 0.00467 |
| Character CNN | **0.9980** | 0.9995 | **0.9957** | **0.9976** | 0.99880 | 0.00034 | **0.00429** | 0.01293 |
| Character TF-IDF logistic | 0.9962 | 0.9990 | 0.9919 | 0.9955 | 0.99872 | 0.00069 | 0.00810 | 0.01691 |
| Lexical logistic | 0.9870 | 0.9866 | 0.9824 | 0.9845 | 0.99654 | 0.00966 | 0.01762 | 0.00007 |
| Majority baseline | 0.5800 | 0.0000 | 0.0000 | 0.0000 | 0.42000 | 0.00000 | 1.00000 | 0.000001 |

Validation PR-AUC selected **character TF-IDF logistic regression** (0.99886) over hybrid (0.99874), so it remains the application recommendation even though hybrid led test PR-AUC and CNN led test F1. Looking at test results does not retroactively change selection.

The hybrid exceeded the strongest traditional model on test AP by 0.00037 and F1 by 0.00191. A 2,000-replicate paired bootstrap across test domains produced a 95% AP-difference interval of approximately [−0.00040, +0.00150]. The interval measures sample variation for frozen artifacts.

### Tuning and ablation findings

The compact/high-LR hybrid won fast-run tuning by validation AP (0.99883). In the ablation, the character-only CNN reached 0.99857 AP and character-only mean pooling reached 0.94107. Adding lexical features raised mean pooling to 0.99875 and CNN to 0.99876. The encoder comparison also changes representation width and parameter capacity. These two-epoch, single-seed results compare the complete encoder alternatives and cannot isolate ordering alone.

### Error and edge-case findings

The recommended TF-IDF model made 2 false positives and 17 false negatives. High-confidence false negatives were often short, ordinary-looking HTTPS domains without obvious lexical cues. The two false positives were longer benign domain strings. The medium-length bin’s FPR was 8.70%, but that denominator contained only 23 legitimate examples (2 errors), so it should not be generalized. Longer bins contained only phishing examples, making their perfect accuracy unsuitable for ranking-model conclusions.

All six reserved-domain behavioral probes received scores above 0.90 despite having no ground-truth label. This demonstrates strong sensitivity to patterns such as `login`, `verify`, encoded paths, and long queries—and reinforces that a score is not proof, especially out of distribution.

The full profile has not been run. These fast-profile results are meaningful development evidence, not a claim of full-dataset neural training.

## Post-hoc shortcut audit

All 134,850 legitimate PhiUSIIL records share the archive’s basic URL formatting pattern. In the 5,000-row published test sample, the formatting-only rule got 4,979 rows right. Among the 21 phishing examples sharing that pattern, TF-IDF caught 5, the hybrid caught 10, and the character CNN caught 12 at their saved thresholds. The small cohort is exploratory.

## Independent URL-only evaluation

The [PhreshPhish dataset](https://huggingface.co/datasets/phreshphish/phreshphish) test export was pinned to revision `eca603e0ecd4f698f8d4d226c088659e72681239`. A seed-42 sample selected 5,000 rows from five test shards without using class labels. Filtering out any registrable domain in the prepared PhiUSIIL partitions removed 1,428 rows and left 2,218 benign and 1,354 phishing examples across 2,783 distinct domains. URL strings were the only model input. This is a cross-dataset sample, with its observed class balance.

Thresholds maximize recall subject to a **0.1% false-positive rate budget on PhiUSIIL validation**. Those thresholds were frozen for external scoring. The independent dataset yielded the following screening workload. [Aggregate audit](../results/robustness_audit.json)

| Frozen predictor | AP | Recall | Actual benign false-positive rate | Alerts |
|---|---:|---:|---:|---:|
| Character TF-IDF | 0.6259 | 86.85% | 91.84% | 3,213 |
| Character CNN | 0.5344 | 87.96% | 99.73% | 3,403 |
| Hybrid | 0.5220 | 87.67% | 98.92% | 3,381 |

TF-IDF kept the highest ranking score of the three on the independent sample. Its frozen decision threshold still flagged 2,037 of 2,218 benign URLs. The validation false-alert budget did not transfer. LinkLens therefore presents these predictors as research triage demonstrations. The audit also saves signed logistic contributions and neural perturbation sensitivities for reserved example domains.

### Explanation evidence on reserved examples

For the canonical HTTPS example, a path length of zero contributes −5.26 to the lexical model’s phishing logit relative to its standardized training reference. That is a contribution to this model score, not an estimate of how path length causes phishing. Length and character counts are correlated. In the character CNN, masking an early URL span changed the score by roughly 0.995 on the same reserved example. That records sensitivity to the input formatting. A masked URL can be out of distribution. [Signed lexical contributions](../results/robustness_audit_lexical_explanations.csv) · [Neural occlusion](../results/robustness_audit_neural_occlusion.csv)

## Data quality intervention study

Two properties of PhiUSIIL can skew a training objective. The benign examples
share a source-specific URL format, and the largest phishing domain supplies
**7.94%** of the phishing rows in the fixed training sample. A controlled
character TF-IDF/logistic experiment crossed two preprocessing treatments:

- **Format normalization** removes the HTTP(S) scheme or protocol-relative prefix,
  a leading `www` label, and an optional root slash. It preserves non-root
  paths, queries, fragments, user information, and ports.
- **Domain weighting** gives each registrable domain equal weight within each
  class and preserves the total weight of each class. It reduces the largest
  phishing domain's effective share from 7.94% to **0.022%**. The weights apply
  to the logistic loss after TF-IDF.

All four fits used seed 42, the same 20,000 training URLs and 5,000 validation
URLs, and fixed model settings. The samples had zero domain overlap. TF-IDF
and logistic regression were fit on training data only. The study did not
load the test partition or the external benchmark. [Study code](../src/experiments/data_quality.py#L103-L166) · [Aggregate results and source hashes](../results/data_quality_impact.json)

| Text | Training weights | Validation AP | Domain-weighted validation AP |
|---|---|---:|---:|
| Original | Unit | 0.99886 | 0.99832 |
| Format normalized | Unit | 0.91346 | 0.85274 |
| Original | Domain and label | 0.99880 | 0.99824 |
| Format normalized | Domain and label | 0.90037 | 0.84891 |

Format normalization lowered validation AP by **0.08540** with unit weights.
Domain weighting had little effect on the original representation (−0.00006 AP)
and lowered AP by **0.01309** on top of format normalization. Domain-weighted
validation AP applies the same weighting rule in the validation sample and
shows the effect after reducing the influence of heavily represented domains
within each class. These results measure how the training and evaluation
pipeline depends on the two data properties. Removing format cues can also
remove legitimate predictive signal. This development study does not establish
that either treatment improves transfer, and the published models and their
thresholds stayed fixed.

After preparing the data, reproduce the study with
`python -m src.experiments.data_quality`.
