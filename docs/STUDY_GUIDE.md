# LinkLens Study Guide

This guide connects each concept to the implementation so the project can be explained without relying on buzzwords. Read the referenced code and answer the defense questions aloud before recording.

## 1. Problem formulation

LinkLens performs binary classification from a URL string. Internal label `1` is phishing and `0` is legitimate. The research question is not merely “can a model classify rows?” It is whether a hybrid of learned character order and manually engineered URL structure improves generalization to **unseen registrable domains** relative to traditional alternatives.

Why unseen domains matter: a random row split can place URLs from `example.com` in both train and test. A model may memorize domain-specific strings and appear stronger than it is against a new campaign. `DatasetSplitter` keeps every `domain_group` in one partition.

## 2. Label mapping and data quality

UCI documents `1=legitimate`, `0=phishing`. `clean_phiusiil_frame_with_report` explicitly computes `1 - source_label`; forgetting this would reverse every security metric. It also:

- strips/validates raw strings locally;
- rejects non-HTTP schemes and malformed hosts;
- removes all rows for a URL if labels conflict;
- removes same-label exact duplicates; and
- records counts in `CleaningReport` instead of silently dropping data.

The actual data had 425 duplicates and no conflicts/missing/malformed rows. The cleaner is still defensive because inference and future data may differ.

**Defense question:** Why remove both copies of a conflicting URL rather than arbitrarily keep one?  
Because no evidence establishes which target is correct; keeping either injects label noise and an unprincipled decision.

## 3. Leakage prevention

Leakage controls occur at several levels:

1. registrable-domain group assignment precedes modeling;
2. pairwise group intersections are asserted empty;
3. tokenizer, scaler, TF-IDF vocabulary, and model parameters use training data;
4. validation selects thresholds/hyperparameters/checkpoints; and
5. subset test membership is sampled without labels, with test metrics computed once after choices freeze.

Offline suffix extraction (`suffix_list_urls=()`) avoids both a network request and an environment-dependent live list.

**Defense question:** Why is fitting `StandardScaler` on all data leakage even without labels?  
Test means/variances describe the future distribution and influence representation. The model would indirectly use held-out information.

## 4. Engineered lexical features

`URLFeatureExtractor` computes 20 label-free measurements: URL/host/path/query lengths, subdomain count, digit/letter/special counts, path depth, character and hostname entropy, digit-to-letter ratio, IP-host flag, suspicious-keyword count, hyphens, query-parameter count, percent encoding, HTTPS, at-sign count, and explicit-port flag.

These are risk indicators, not rules. HTTPS is common on phishing and legitimate sites. A keyword like `login` is ordinary on real services. Logistic regression learns how features combine from training evidence.

Entropy for characters with empirical probabilities `p_i` is `-Σ p_i log2(p_i)`. High entropy may represent random-looking text, but context determines its meaning.

## 5. Logistic regression

For feature vector `x`, logistic regression learns logit `z = w·x + b` and score `σ(z)=1/(1+e^-z)`. A threshold converts score to class. `LexicalLogisticClassifier` uses a pipeline with `StandardScaler` then balanced `LogisticRegression`.

Scaling matters because lengths may be hundreds while flags are 0/1. Standardization makes optimization and coefficient comparisons better behaved. `feature_contributions` multiplies standardized features by learned coefficients, producing signed per-feature logit contributions. Positive values push toward phishing; negative values push toward legitimate. Correlated features mean these are model contributions, not causal effects.

## 6. Character n-gram TF-IDF

`TfidfClassifier` extracts case-sensitive character sequences of length 3–5. Character n-grams suit URLs because punctuation, substrings, misspellings, and domain/path boundaries matter more than natural-language words.

Term frequency measures how often an n-gram occurs in a URL. Inverse document frequency downweights n-grams common across many training URLs. Sublinear TF dampens repeated counts. Logistic regression then weights the sparse vector. The vocabulary is learned from training only and capped for memory.

Compared with lexical features, TF-IDF can learn many local patterns automatically but is less compact/interpretable and does not explicitly compose longer ordered structures.

## 7. Character tokenization and embeddings

`CharacterTokenizer` counts training characters, assigns `<PAD>=0` and `<UNK>=1`, truncates to 200 characters, and right-pads shorter URLs. The actual vocabulary size is 73.

Input tokens have shape `[B, L]`, where `B` is batch size and `L=200`. `nn.Embedding(V,D,padding_idx=0)` maps each integer to a learned vector, producing `[B,L,D]`. Unlike one-hot encoding, embeddings learn continuous similarities useful for the task.

Truncation bounds compute but may remove a malicious suffix; that is why performance by URL length is part of error analysis.

## 8. One-dimensional convolution and pooling

`CharacterEncoder` transposes embeddings to `[B,D,L]` for `Conv1d`. Kernels of widths 3, 5, and 7 slide over contiguous character windows. With `F` filters, one convolution produces `[B,F,L-k+1]`. ReLU retains positive evidence. Global maximum over sequence positions yields `[B,F]` per width, and concatenation yields `[B,3F]`.

Pooling makes the representation location-tolerant: a learned pattern can matter in host, path, or query. It also discards exact location, a tradeoff. The mean-pool ablation ignores order entirely and yields `[B,D]`, testing whether ordered local patterns add value.

Full-profile dimensions: `D=48`, `F=96`; the CNN character vector is `3×96=288` wide.

## 9. Hybrid feature fusion

The lexical branch receives standardized `[B,20]` features, then LayerNorm, a linear layer, ReLU, and dropout produce `[B,64]` in the full profile. Concatenating with the `[B,288]` character vector gives `[B,352]`. The prediction head maps 352 → 192 → 1 logit per URL.

Fusion is useful if branches are complementary: the CNN learns character order while lexical features provide explicit global counts/ratios. It is not automatically superior. Validation evidence, ablation, held-out metrics, and latency decide.

## 10. Forward propagation and binary cross-entropy

Forward propagation applies the current parameters to a batch and returns logits `[B]`. `BCEWithLogitsLoss` combines a numerically stable sigmoid plus binary cross-entropy:

`L = -[y log σ(z) + (1-y) log(1-σ(z))]`.

Using logits directly avoids numerical problems caused by separately applying sigmoid then logarithms. During evaluation, sigmoid converts logits to scores.

## 11. Backpropagation and optimization

In `ModelTrainer._run_epoch`:

1. clear gradients;
2. forward the batch;
3. compute BCE loss;
4. call `loss.backward()` to apply the chain rule;
5. clip gradient norm when configured; and
6. call AdamW `step()`.

AdamW adapts learning rates per parameter and applies decoupled weight decay. `ReduceLROnPlateau` lowers learning rate after validation loss stalls. Training mode enables dropout; inference mode disables dropout and gradient tracking.

## 12. Regularization

- **Dropout:** randomly zeroes hidden activations during training so the network cannot rely on one path.
- **Weight decay:** discourages overly large parameters.
- **Early stopping/checkpointing:** retains the lowest validation-loss state and stops after no improvement.
- **LayerNorm:** stabilizes representation scale; it is normalization, not counted as one of the rubric’s required overfitting techniques.

Using several mechanisms does not prove they help; curves and controlled evidence are needed to claim impact.

## 13. Dataset and DataLoader

`URLDataset` validates aligned token, feature, and label arrays and returns tensor dictionaries. `create_data_loader` uses a seeded generator. Training shuffles batches; validation/test do not. Batching improves throughput and yields gradient estimates from subsets rather than one huge full-data update.

## 14. Model evaluation

- **Accuracy:** all correct / all examples; can hide class-specific harm.
- **Precision:** among phishing flags, fraction truly phishing.
- **Recall:** among phishing examples, fraction caught.
- **F1:** harmonic mean of precision/recall.
- **ROC-AUC:** probability a random positive ranks above a random negative across thresholds.
- **PR-AUC:** precision/recall ranking summary, focused on the positive class.
- **FPR:** legitimate examples incorrectly flagged / all legitimate.
- **FNR:** phishing examples missed / all phishing.
- **Latency:** synchronized inference time per example.

False negatives create direct exposure; false positives block legitimate work and create alert fatigue. `select_f1_threshold` uses validation only. The recommended model ranks validation PR-AUC, then F1, then lower latency.

## 15. Hyperparameter tuning versus ablation

**Tuning** varies numeric/configuration choices to select a better model: embedding size, filters, dropout, learning rate, and weight decay. The completed fast run held batch size at 256 so all three prespecified candidates shared data and update batch size; validation selected one.

**Ablation** answers causal design questions about components. The 2×2 study crosses CNN versus mean pooling and lexical off versus on. Holding other conditions fixed isolates whether character order and feature fusion matter. Test data is not the selection surface.

## 16. Error analysis and distribution shift

Aggregate metrics do not explain failure. LinkLens saves defanged high-confidence false positives/negatives, metrics by URL-length bin, reserved-domain unusual cases, and train/test distribution summaries. Look for patterns such as long paths truncated at 200, benign login vocabulary, shared hosting, IP literals, encoding, or unusually short phishing URLs.

Do not infer causality from a few examples. A sound discussion states what was observed, why it might matter, and what follow-up experiment could test it.

## 17. Explainability

Lexical logistic contributions are model-specific and signed. Neural character occlusion masks spans and observes score change; a large decrease suggests sensitivity to that span. Masking may create impossible strings, so occlusion is not a causal explanation and should be described alongside limitations.

## 18. Software design patterns

- Strategy: common classifier/predictor protocols.
- Factory: construction/restoration by configuration.
- Adapter: URL inputs translated into matrices or tensors.
- Facade: `PredictionService` simplifies UI calls.
- Dependency injection: tests replace models/validators/providers.
- Repository: trusted artifact/manifest loading.

These support SOLID goals: focused responsibilities, extension through new strategies/loaders, and dependence on protocols rather than concrete models.

## 19. Questions to practice

1. Why is a domain-grouped split stricter than a random row split?
2. How did the first allocator fail even though domain leakage was zero?
3. Why is phishing positive class `1`, and where is the source mapping inverted?
4. Which preprocessing objects are learned, and what data fits each one?
5. Derive the full-profile hybrid tensor width (288 + 64 = 352).
6. What patterns can TF-IDF learn that 20 lexical features cannot, and vice versa?
7. Why use `BCEWithLogitsLoss` instead of sigmoid plus BCE separately?
8. What happens to dropout in `eval()` mode?
9. Why prefer PR-AUC for model selection here?
10. How do false positives and false negatives differ operationally?
11. Why is the 2×2 architecture table an ablation, not tuning?
12. What can a logistic coefficient or occlusion result legitimately tell you?
13. Why must the app reuse training preprocessing artifacts?
14. What evidence is required before claiming deployment or a rubric item?

