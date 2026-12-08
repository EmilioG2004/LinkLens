# LinkLens

LinkLens is an explainable phishing-URL detection platform that compares lexical,
character n-gram, character-CNN, and hybrid neural classifiers using domain-disjoint
evaluation. Its research question is whether fusing learned character representations
with engineered lexical features improves generalization to previously unseen domains.

## What it Does

LinkLens acquires the public UCI PhiUSIIL dataset without visiting suspicious sites,
cleans and partitions URLs by registrable domain to prevent leakage, trains several
comparable classifiers, evaluates their security-relevant tradeoffs, and exposes actual
trained-model predictions and experimental evidence through a Streamlit dashboard.

## Quick Start

Development is in progress. The reproducible command sequence is maintained in
[`SETUP.md`](SETUP.md) and will be finalized after the first verified experiment run.

## Video Links

- Project demo (3–5 minutes): **TO RECORD**
- Technical walkthrough (5–10 minutes): **TO RECORD**

## Evaluation

Verified metrics will be inserted from machine-readable experiment results; no metrics
are hardcoded or estimated.

## Individual Contributions

This is a solo project. AI-assisted work and the required human validation steps are
described transparently in [`ATTRIBUTION.md`](ATTRIBUTION.md).

