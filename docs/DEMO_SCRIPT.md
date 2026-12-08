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

**Visual:** held-out table, ROC/PR figure, and ablation figure.

“On the fast run with 20,000 training, 5,000 validation, and 5,000 label-blind-sampled test URLs, validation selected character TF-IDF logistic regression. On test it achieved 0.9955 F1, 0.99872 PR-AUC, a 0.07 percent false-positive rate, a 0.81 percent false-negative rate, and 0.0169 milliseconds per example.

The hybrid had the best test PR-AUC at 0.99909 and zero false positives, while the character CNN had the best F1 at 0.9976. I did not change the recommendation after seeing test results because selection was already frozen from validation.

The ablation showed that CNN order mattered strongly without lexical features: character-only PR-AUC fell from 0.99857 with CNN to 0.94107 with mean pooling. Adding lexical features raised mean-pool PR-AUC to 0.99875 and CNN PR-AUC to 0.99876. So the held-out test supports the hybrid idea by a small margin over TF-IDF, but validation favored TF-IDF and the evidence is promising rather than a universal win.”

## 3:35–4:05 — Limits and close

**Visual:** dashboard limitations text.

“LinkLens is a dataset-based research prototype, not a substitute for browser reputation systems or human judgment. It uses URL strings only, truncates at 200 characters, may not match future campaigns or real-world base rates, and its scores are not calibrated probabilities.

The contribution is a reproducible, leakage-resistant comparison that connects traditional models, custom neural networks, controlled experiments, explanations, and a usable interface around one security question.”

## Final video check

- No source code appeared.
- Duration is 3–5 minutes.
- Every number matches a committed result artifact; if a full run replaced fast evidence, the script was updated everywhere.
- Reserved examples were used; no live suspicious link was opened.
- The final file/link opens from a signed-out or incognito browser if externally hosted.

