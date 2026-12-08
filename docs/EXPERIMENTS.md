# Experimental Protocol

This protocol is binding for LinkLens experiments. Results are added only after the
corresponding commands complete and save machine-readable artifacts.

## Research question

Can a hybrid neural network combining learned character-level URL representations with
engineered lexical features improve phishing detection on previously unseen registrable
domains compared with traditional machine-learning approaches?

## Data controls

1. Download the official UCI PhiUSIIL archive only; never visit, resolve, or retrieve the
   URLs contained in the dataset.
2. Detect the raw URL and label columns, invert the source mapping so phishing is `1`,
   remove missing/malformed rows and exact duplicates, and remove every URL involved in a
   conflicting-label duplicate group.
3. Extract registrable domains with an offline public-suffix parser.
4. Create deterministic approximately 70/15/15 train/validation/test partitions by domain
   group. Assert pairwise group disjointness and record actual ratios/class balance.
5. Fit tokenizers, scalers, TF-IDF vocabularies, and every learned transform on training
   data only.
6. Use validation results for configuration, early stopping, and threshold selection.
   Evaluate the held-out test partition once after choices are frozen.

If a subset is required, it is sampled deterministically by domain group from the training
partition. Validation and test membership never changes between comparable experiments.

## Compared models

- Majority-class constant baseline.
- Logistic regression on engineered lexical features.
- Logistic regression on character n-gram TF-IDF.
- Custom character-level convolutional network.
- Hybrid character-CNN plus normalized lexical-feature branch.

## Systematic tuning

At least three configurations vary documented choices such as embedding dimension,
dropout, learning rate, and batch size. All configurations use the same training and
validation membership. The selection criterion is validation PR-AUC, with validation F1
and latency as secondary evidence; no test metric participates in selection.

## Controlled ablation

The study varies two independent methodological choices while holding split, seed,
tokenizer, maximum length, optimization budget, and evaluation procedure fixed:

1. lexical branch present versus disabled;
2. order-sensitive CNN encoder versus order-insensitive mean-pooled character embeddings.

This 2×2 design separates the contribution of feature fusion from character-order
sensitivity. It is an architecture study, not a hyperparameter sweep.

## Required outputs

- Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, and per-example latency.
- Model comparison and tuning tables.
- Confusion matrices, ROC curves, precision-recall curves, loss curves, class distribution,
  latency comparison, ablation summary, and error-analysis figures.
- Representative false positives and false negatives with URLs redacted or safely escaped.
- Performance by URL length, unfamiliar domain group, and malformed/unusual examples.
- JSON/CSV provenance containing seed, configuration, sample counts, class balance, and
  artifact paths.

## Security interpretation

False negatives allow phishing URLs to pass as legitimate and therefore create direct
security exposure. False positives interrupt benign activity and erode user trust. LinkLens
reports both rates and supports a validation-selected threshold so this tradeoff remains
visible rather than being hidden behind accuracy alone.

