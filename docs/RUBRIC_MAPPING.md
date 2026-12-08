# Evidence-Backed Rubric Mapping

The course requirements are authoritative. This page never treats planned work as earned
credit. Machine Learning selections are capped at 15 and category credit is capped at 73
points. Each row maps a distinct contribution so the same work is not double-counted.

## Provisional strongest 15 Machine Learning selections

| # | Exact rubric item | Pts | Distinct contribution | Required evidence | Status |
|---:|---|---:|---|---|---|
| 1 | Implemented preprocessing pipeline addressing at least two substantive data quality challenges with documented evidence of impact | 7 | Duplicate/conflict removal and malformed URL handling | Cleaning audit plus controlled data-quality comparison | In progress |
| 2 | Performed error analysis with visualization and discussion of failure cases | 7 | Failure-mode investigation | Saved FP/FN, URL-length and unusual-input analysis | Not started |
| 3 | Compared multiple model architectures or approaches quantitatively with controlled experimental setup | 7 | Five-model held-out comparison | Shared split/config and comparison table | Not started |
| 4 | Conducted ablation study systematically varying at least two independent design choices | 7 | Lexical-branch and encoder-order 2×2 study | Controlled ablation table/figure | Not started |
| 5 | Interpretable model design or explainability analysis | 7 | Logistic coefficients and neural character occlusion | Explanation outputs and limitations | Not started |
| 6 | Defined and trained a custom neural network architecture using PyTorch | 5 | Character CNN and fused hybrid network implementation | Source, shape tests, checkpoints, training record | In progress |
| 7 | Conducted systematic hyperparameter tuning using validation data | 5 | At least three neural configurations | Config files and validation-only comparison | Not started |
| 8 | Applied regularization techniques to prevent overfitting | 5 | Dropout, weight decay, and early stopping | Configuration, curves, selected checkpoint | In progress |
| 9 | Applied feature engineering | 5 | URL-derived lexical vector and learned character embeddings | Extractor/tokenizer source and tests | In progress |
| 10 | Completed project individually without a partner | 10 | Student authorship/coordination | Student confirmation and repository history | Confirmation required |
| 11 | Implemented proper train/validation/test split with documented split ratios | 3 | Registrable-domain grouped partition | Split manifest and disjointness test | In progress |
| 12 | Tracked and visualized training curves | 3 | Per-epoch train/validation history | Saved CSV/JSON and figure | Not started |
| 13 | Used appropriate data loading with batching and shuffling | 3 | Custom Dataset and train-only shuffled DataLoader | Source and tests | In progress |
| 14 | Created baseline model for comparison | 3 | Majority-class predictor | Held-out baseline result | In progress |
| 15 | Used at least three distinct and appropriate evaluation metrics | 3 | Security-oriented metric suite | Machine-readable evaluation output | In progress |

The provisional total exceeds 73, so the category cap—not unsupported extra claims—limits
the score. If solo status is not confirmed, replace item 10 with the strongest verified
alternate rather than assuming credit.

## Strong alternates (not simultaneously selected)

- Measured and reported inference time, throughput, or computational efficiency (3 pts).
- Implemented comprehensive text preprocessing and tokenization pipeline (3 pts).
- Documented a design decision between ML approaches using measured tradeoffs (3 pts).
- Deployed model as a functional web application with UI (10 pts), **only after public or
  otherwise course-acceptable deployment is actually verified**. Local execution alone is
  documented as a smoke test, not mislabeled as hosted deployment.

## Following Directions and Cohesion

README ordering, setup instructions, dependency declaration, attribution, video outlines,
and the self-assessment evidence list are tracked separately because they do not consume ML
selection slots. The student must still record and link both required videos, complete the
official self-assessment template and reflection, confirm contributions, and publish the
repository before submission.

