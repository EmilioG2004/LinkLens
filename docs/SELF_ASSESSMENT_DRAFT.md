# Self-Assessment Drafting Aid

**Do not submit this Markdown file in place of the official Canvas `.docx` template.** Use the template, select at most 15 Machine Learning items, and include the required reflection. Copy only evidence that is verified in the final repository.

## Proposed ML selection workflow

1. Open `docs/RUBRIC_MAPPING.md`.
2. Remove every row still marked pending.
3. Confirm solo status before including the 10-point item.
4. Choose at most 15 strongest remaining distinct contributions.
5. Check that no implementation is described under two rubric items.
6. Cite exact files plus measured CSV/JSON/figure evidence for every item requesting impact.
7. Remember that category credit is capped at 73 even if selected points sum higher.

## Evidence phrases to adapt after verification

- **Split:** “`data/processed/preprocessing_summary.json` documents 70.064%/14.923%/15.013% partitions and zero domain overlap; `tests/test_preprocessing.py` verifies disjointness and deterministic balance.”
- **Feature engineering:** “`src/preprocessing/features.py` implements 20 label-free lexical URL features; ordered output and edge behavior are tested.”
- **Custom neural network:** “`src/classifiers/neural.py` defines the character CNN and hybrid fusion architecture; `results/training_history.json` and checkpoint **[name]** show real-data training.”
- **Controlled comparison:** “`results/model_comparison.csv` compares **[models]** on identical held-out membership recorded in `experiment_metadata.json`.”
- **Tuning:** “`results/hyperparameter_tuning.csv` contains three prespecified validation-only configurations and identifies the selected trial.”
- **Ablation:** “`results/ablation_results.csv` crosses CNN/mean pooling and lexical off/on under a controlled seed/budget; `ablation_study.png` summarizes results.”
- **Error analysis:** “`error_analysis.csv`, `performance_by_url_length.csv`, edge/shift files, and **[figure]** document difficult input types and discuss why failures occur.”
- **Metrics:** “`metrics.json` reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, and latency with phishing positive.”

## Reflection prompts

Write in first person and be specific:

1. What did I design or decide, and why did the problem matter to me?
2. What was the hardest technical problem? Describe the domain-allocation failure/rework only if I personally reproduced and understood it.
3. What did the final evidence say about the hybrid hypothesis? What surprised me?
4. Which AI suggestions did I verify, reject, or revise?
5. How did I prevent leakage and unsafe network behavior?
6. What would I improve with more time/data?
7. What can I now explain or implement that I could not before?

## Final manual checklist

- [ ] Official template used.
- [ ] No more than 15 ML selections.
- [ ] No double-counting.
- [ ] Evidence/impact supplied where requested.
- [ ] Following Directions and Cohesion items selected separately without ML selection-limit confusion.
- [ ] Reflection completed in first person.
- [ ] Metrics, pass counts, video links, solo/partner status, and deployment claims independently verified.

