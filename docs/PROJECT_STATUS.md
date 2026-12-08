# Project Status

Last updated: 2026-12-08 (America/New_York)

## Current phase

Implementation and environment bootstrap are in progress. The repository began with only
the master specification and authoritative course requirements; all implementation must
therefore be built and verified.

## Binding decisions

- Course requirements override the master prompt for academic rules.
- Phishing is represented internally as positive class `1`; source labels are inverted.
- Splits are grouped by offline-derived registrable domain and must be disjoint.
- Learned preprocessing is fit on training data only.
- The held-out test split is reserved for final evaluation.
- Dashboard metrics must come from saved experiment outputs, never mock values.
- Rubric mapping will claim at most 15 ML items and will not double-count work.

## Prioritized execution plan

1. Build and test safe acquisition, cleaning, domain grouping, and deterministic splits.
2. Implement comparable baselines, custom CNN, hybrid model, and reusable training loop.
3. Run fast end-to-end experiments, then a meaningful real-data experiment and tuning.
4. Generate metrics, curves, ablations, error analysis, and latency evidence.
5. Integrate serialized artifacts into the Streamlit scanner and analysis pages.
6. Run tests, lint, app smoke checks, and reproducibility checks.
7. Finalize architecture, rubric mapping, study guide, scripts, attribution, and handoff.

## Evidence ledger

| Area | Status | Evidence |
|---|---|---|
| Specifications read | Complete | `LinkLens_Master_Prompt.md`, `LinkLens_Course_Requirements.md` |
| Compute audit | Complete | Apple M5 Pro, 24 GB RAM, PyTorch MPS available |
| Data pipeline | In progress | Assigned implementation workstream |
| ML core | In progress | Assigned implementation workstream |
| Application | In progress | Assigned implementation workstream |
| Real experiments | Not started | Awaiting integrated pipeline |
| Tests/lint | Not started | Awaiting first implementation merge |
| Submission docs | In progress | Root files and persistent status scaffolded |

## Risks and mitigations

- **Deadline / training time:** use a reproducible representative development subset first,
  then scale to the largest meaningful run that fits available time and compute.
- **MPS operator compatibility:** device auto-detection with transparent CPU fallback.
- **No fabricated deployment claim:** local Streamlit verification is documented separately
  from public hosting, which remains a manual student action unless actually completed.

