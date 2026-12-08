# Project Demo Script (3–5 Minutes, No Code)

Record this only after a meaningful experiment, trained-artifact app verification, and README metric update. Keep source-code windows closed. Replace every bracketed cue with the actual saved evidence; never read placeholder text aloud.

## Before recording

- [ ] Open `results/metrics.json` and `model_comparison.csv`; confirm the documented fast values below—or replace all of them consistently if a later full run becomes the final evidence.
- [ ] Confirm those values match the Model Performance page.
- [ ] Start `streamlit run src/app.py` with trained artifacts loaded.
- [ ] Test two reserved-domain inputs and one small batch CSV. Do not use a live suspicious URL.
- [ ] Hide browser bookmarks, notifications, paths/usernames, and unrelated tabs.
- [ ] Prepare a single motivation slide if desired; show no code.
- [ ] Aim for roughly 4 minutes and verify the exported video duration is 3–5 minutes.

## 0:00–0:35 — Why the problem matters

**Visual:** title/motivation slide or dashboard header.

“Phishing links try to persuade people to give up credentials or other sensitive information. A detector has two different failure costs: a false negative can leave someone exposed, while too many false positives block ordinary work and cause alert fatigue.

LinkLens is a research prototype that analyzes the text of a URL without visiting the site. My question was whether combining learned character patterns with explicit URL structure improves detection on domains the model never saw during training.”

## 0:35–1:05 — What is compared

**Visual:** Model Performance comparison table (no source files).

“I compared a majority baseline, logistic regression on 20 engineered URL features, character n-gram TF-IDF, a custom character convolutional network, and a hybrid network that fuses the CNN with those lexical features.

To make the comparison realistic, every registrable domain belongs to only one partition. The final data split contains 164,910 training, 35,124 validation, and 35,336 test URLs with no domain overlap. Phishing is consistently the positive class.”

## 1:05–2:05 — Live scanner

**Visual:** URL Scanner page.

Paste only reserved-domain strings, for example:

```text
https://www.example.com/products/help
https://account-security.example/verify/session?id=483920
```

“The first page validates a URL locally and never opens or resolves it. It reports the selected model, phishing score, decision threshold, risk band, inference latency, and observed lexical indicators. The score is not presented as a calibrated real-world probability, and a warning indicator is not proof of phishing.”

Click **Compare all trained models**.

“The comparison shows where approaches agree or disagree. That is useful because the interpretable lexical model and learned character models notice different aspects of the string.”

## 2:05–2:40 — Batch and explainability

**Visual:** Batch Analysis, then Explainability.

“For an analyst workflow, the batch page accepts a bounded CSV, summarizes classifications and score distribution, and exports results. The export neutralizes formula-like cells to reduce spreadsheet injection risk.

The explainability page exposes engineered values and, for logistic regression, signed contributions in model space. Character occlusion shows sensitivity to masked spans, but I label it carefully: sensitivity is not a causal explanation and masking may create unusual inputs.”

## 2:40–3:35 — Actual results

**Visual:** held-out table and two rows from the dataset shortcut audit.

“On this dataset, validation selected the character-pattern model. It classified 99.62 percent of held-out examples correctly. But a simple formatting rule got 99.58 percent on that same sample. Nearly every example could be separated by a formatting pattern the dataset happened to share.

Focus on the 21 phishing URLs that look like the dataset’s ordinary links. The recommended model caught five and the hybrid caught ten. On an independent sample, keeping the threshold chosen on the first dataset caused the recommended model to flag about 92 percent of benign URLs. That change is why an analyst should treat the score as a review signal.”

## 3:35–4:05 — Limits and close

**Visual:** dashboard limitations text.

“LinkLens is a dataset-based research prototype, not a substitute for browser reputation systems or human judgment. It uses URL strings only, truncates at 200 characters, may not match future campaigns or real-world base rates, and its scores are not calibrated probabilities.

The contribution is a reproducible, leakage-resistant comparison that connects traditional models, custom neural networks, controlled experiments, explanations, and a usable interface around one security question.”

## Final video check

- No source code appeared.
- Duration is 3–5 minutes.
- Every number matches a committed result artifact; if a full run replaced fast evidence, the script was updated everywhere.
- Reserved examples were used; no live suspicious link was opened.
- Both videos are included in `videos/`, and their README links open from a signed-out browser.

