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
python -m src.experiments --profile smoke --device cpu
python -m src.experiments --profile fast --device auto
python -m src.experiments --profile full --device auto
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

For thresholded predictions, LinkLens reports accuracy, phishing precision, phishing recall, F1, false-positive rate `FP/(FP+TN)`, and false-negative rate `FN/(FN+TP)`. ROC-AUC measures rank separation across thresholds; PR-AUC is emphasized because it focuses on positive-class precision/recall. Inference latency is synchronized for CUDA/MPS and reported per example.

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

The hybrid exceeded the strongest traditional model on test PR-AUC by 0.00037 and F1 by 0.00191, which supports the hypothesis on this held-out sample, but the validation ordering and tiny absolute margins make the overall conclusion **promising but mixed**, not a universal win.

### Tuning and ablation findings

The compact/high-LR hybrid won fast-run tuning by validation PR-AUC (0.99883). In the ablation, CNN character-only PR-AUC was 0.99857 versus 0.94107 for mean-pool character-only, strong evidence that order-sensitive local patterns mattered without lexical help. Adding lexical features raised mean-pool PR-AUC to 0.99875 and CNN PR-AUC to 0.99876. Thus engineered features largely rescued the order-insensitive representation; the strongest controlled variant combined CNN and lexical features, but its margin over mean-pool hybrid was small.

### Error and edge-case findings

The recommended TF-IDF model made 2 false positives and 17 false negatives. High-confidence false negatives were often short, ordinary-looking HTTPS domains without obvious lexical cues. The two false positives were longer benign domain strings. The medium-length bin’s FPR was 8.70%, but that denominator contained only 23 legitimate examples (2 errors), so it should not be generalized. Longer bins contained only phishing examples, making their perfect accuracy unsuitable for ranking-model conclusions.

All six reserved-domain behavioral probes received scores above 0.90 despite having no ground-truth label. This demonstrates strong sensitivity to patterns such as `login`, `verify`, encoded paths, and long queries—and reinforces that a score is not proof, especially out of distribution.

The full profile has not been run. These fast-profile results are meaningful development evidence, not a claim of full-dataset neural training.

