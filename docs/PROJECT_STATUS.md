# Project Status

Last updated: December 8, 2026 (America/New_York)

## Outcome in progress

The bundled fast-profile models are trained and usable together with a follow-up robustness audit. The audit identifies a PhiUSIIL formatting shortcut and measures how the frozen models perform on an independent PhreshPhish sample. The attribution records the student's project direction and Codex's implementation assistance. The student still needs to verify the personal reflection, record and link both videos, and submit the form.

## Binding decisions

- Course requirements are authoritative; Machine Learning self-assessment uses at most 15 selections and no double-counting.
- UCI source `0=phishing`, `1=legitimate`; LinkLens consistently uses `1=phishing`.
- Dataset acquisition accesses the official UCI archive and the pinned PhreshPhish dataset shards. Scoring treats each URL as text.
- Registrable-domain groups cannot cross partitions; learned transforms use training data.
- Validation selects thresholds/configurations. Test membership is sampled without labels for subset profiles, and test metrics are computed once after choices freeze.
- Scores are not presented as verified real-world probabilities.
- The dashboard reads saved measured evidence and does not display mock performance.
- Local Streamlit execution is not mislabeled as public deployment.
- Seeds and deterministic-mode requests are recorded; MPS embedding backward remains best-effort, with CPU documented as the stricter fallback.

## Verified evidence

| Area | State | Evidence |
|---|---|---|
| Environment | Verified | Fresh public clone, separate Python 3.12 environment, requirements install, and `pip check` passed |
| Acquisition | Verified | Official UCI ZIP; SHA-256/source manifest in `data/raw/download_manifest.json` |
| Cleaning | Verified | 235,795 input; 425 duplicates removed; 235,370 retained; no conflicts/missing/malformed in actual source |
| Grouped split | Verified | 70.064%/14.923%/15.013%; balanced 42.810%/42.606%/42.328% phishing; zero domain overlap |
| Tokenizer | Verified | 73-entry vocabulary, length 200, fitted on training only |
| Preprocessing tests | Verified | 7 passing focused tests after allocator regression fix |
| ML core | Verified implementation | Majority, lexical, TF-IDF, CNN, hybrid, trainer, metrics, persistence; 20 focused tests passed in the implementation checkpoint |
| Experiment framework | Fast run verified | 20k/5k/5k, MPS; comparison, tuning, 2×2 ablation, errors, figures, manifest |
| Independent robustness audit | Verified | 3,572 externally sourced URLs after overlap exclusion; TF-IDF AP 0.626 and external FPR 91.84% at its frozen threshold |
| Release isolation | Verified | Fresh download verified by SHA-256, 5,000 rows prepared, and five-model CPU smoke release published to separate roots |
| Application | Verified | Local server health `ok`; Streamlit AppTest exercised five loaded models, batch upload and CSV export, committed results, and both explanation modes |
| Quality gates | Verified at this handoff | 76 tests and 8 subtests passed from a fresh clone. Ruff lint and format checks passed. |
| Documentation | Verified | Top-level docs, rubric evidence links, and source attribution checked. Video placeholders remain. |

Rerun `python -m pytest -q`, Ruff check, and Ruff format check after any later change; the counts above describe this exact handoff state.

## Evaluation-driven iteration already completed

The first grouped allocator had no leakage but produced 41.01% phishing in train and 46.50% in validation/test because large phishing-only hosting domains were assigned greedily. The revised deterministic proportional search yields 42.81%/42.61%/42.33%, and a regression test covers that failure mode. This is the clearest current example of measurement changing the implementation.

## Immediate execution queue

1. Confirm solo or partner status and add any specific personal implementation work to the first-person attribution.
2. Record, verify, and link both videos, including the external test result in the discussion.
3. Complete the official self-assessment template and reflection, then submit the public repository URL on Gradescope.
4. The full profile remains an optional training-scale comparison.

## Known limitations and risks

- A 200-character cap can truncate long URLs.
- The independent sample shows substantial false-alert drift. PhiUSIIL formatting and both datasets’ class balances limit operational generalization.
- Shared hosting makes domain-group behavior different from ordinary private domains.
- Logistic explanations operate in standardized feature space; neural occlusion is sensitivity, not causality.
- Scores are not calibrated for real-world base rates.
- Offline suffix data may age.
- Apple MPS emitted a nondeterministic embedding-backward warning; exact retraining may vary slightly even with seed 42. Latency is hardware/device-specific.
- Local inference lacks public-host controls such as rate limiting and external monitoring; do not claim production deployment.

## Manual submission requirements

- [ ] Confirm solo status or document a partner’s individual contributions.
- [x] Document the student's confirmed project direction and Codex's implementation assistance in `ATTRIBUTION.md`.
- [ ] Run and review a meaningful experiment; approve the final model choice.
- [x] Capture application screenshots with actual artifacts (student should review them).
- [ ] Record a 3–5 minute non-code demo.
- [ ] Record a 5–10 minute technical walkthrough.
- [ ] Add direct working video links to README.
- [ ] Copy evidence into the official Canvas self-assessment template (maximum 15 ML items).
- [ ] Complete the required reflection.
- [ ] Make a private ED post if using the documented late-submission path, if still applicable.
- [x] Publish the repository.
- [ ] Submit its link on Gradescope.

