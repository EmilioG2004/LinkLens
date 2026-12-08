# Project Status

Last updated: December 8, 2026 (America/New_York)

## Outcome in progress

LinkLens has a complete repository architecture, verified full-data preprocessing, implemented traditional/neural model stacks, a completed fast-profile experiment with serialized artifacts, visibly verified four-page inference UI, committed screenshots, and green automated quality gates. It is **not submission-complete** until the student reviews the final artifact, completes attribution/reflection, and records/links both videos. A full-profile run remains optional but would strengthen the research claim.

## Binding decisions

- Course requirements are authoritative; Machine Learning self-assessment uses at most 15 selections and no double-counting.
- UCI source `0=phishing`, `1=legitimate`; LinkLens consistently uses `1=phishing`.
- Suspicious URLs are never resolved or visited. Only the official UCI ZIP is downloaded.
- Registrable-domain groups cannot cross partitions; learned transforms use training data.
- Validation selects thresholds/configurations. Test membership is sampled without labels for subset profiles, and test metrics are computed once after choices freeze.
- Scores are not presented as verified real-world probabilities.
- The dashboard reads saved measured evidence and does not display mock performance.
- Local Streamlit execution is not mislabeled as public deployment.
- Seeds and deterministic-mode requests are recorded; MPS embedding backward remains best-effort, with CPU documented as the stricter fallback.

## Verified evidence

| Area | State | Evidence |
|---|---|---|
| Environment | Verified | Python 3.12; Apple Silicon MPS detected; CPU fallback implemented |
| Acquisition | Verified | Official UCI ZIP; SHA-256/source manifest in `data/raw/download_manifest.json` |
| Cleaning | Verified | 235,795 input; 425 duplicates removed; 235,370 retained; no conflicts/missing/malformed in actual source |
| Grouped split | Verified | 70.064%/14.923%/15.013%; balanced 42.810%/42.606%/42.328% phishing; zero domain overlap |
| Tokenizer | Verified | 73-entry vocabulary, length 200, fitted on training only |
| Preprocessing tests | Verified | 7 passing focused tests after allocator regression fix |
| ML core | Verified implementation | Majority, lexical, TF-IDF, CNN, hybrid, trainer, metrics, persistence; 20 focused tests passed in the implementation checkpoint |
| Experiment framework | Fast run verified | 20k/5k/5k, MPS; comparison, tuning, 2×2 ablation, errors, figures, manifest |
| Application | Headless/artifact verification complete | All 5 models loaded without warnings; valid scores; recommended TF-IDF; health `ok`; AppTest 0 exceptions |
| Quality gates | Verified at this handoff | 53 tests + 6 subtests passed; Ruff lint and format checks passed across 68 files |
| Documentation | Complete draft | Required top-level docs, architecture/protocol/rubric/study/video materials; manual student/video fields remain |

Rerun `python -m pytest -q`, Ruff check, and Ruff format check after any later change; the counts above describe this exact handoff state.

## Evaluation-driven iteration already completed

The first grouped allocator had no leakage but produced 41.01% phishing in train and 46.50% in validation/test because large phishing-only hosting domains were assigned greedily. The revised deterministic proportional search yields 42.81%/42.61%/42.33%, and a regression test covers that failure mode. This is the clearest current example of measurement changing the implementation.

## Immediate execution queue

1. Run the full profile if time/compute permit; if so, replace fast metrics consistently.
2. Confirm solo/partner status and complete the first-person attribution section.
3. Record, verify, and link both videos; complete the official self-assessment template/reflection.
4. Publish only when the student authorizes and the repository is submission-ready.

## Known limitations and risks

- A 200-character cap can truncate long URLs.
- Domain-grouped data from one public dataset may not represent future phishing campaigns or deployment prevalence.
- Shared hosting makes domain-group behavior different from ordinary private domains.
- Logistic explanations operate in standardized feature space; neural occlusion is sensitivity, not causality.
- Scores are not calibrated for real-world base rates.
- Offline suffix data may age.
- Apple MPS emitted a nondeterministic embedding-backward warning; exact retraining may vary slightly even with seed 42. Latency is hardware/device-specific.
- Local inference lacks public-host controls such as rate limiting and external monitoring; do not claim production deployment.

## Manual submission requirements

- [ ] Confirm solo status or document a partner’s individual contributions.
- [ ] Complete the student section in `ATTRIBUTION.md` in first person.
- [ ] Run and review a meaningful experiment; approve the final model choice.
- [x] Capture application screenshots with actual artifacts (student should review them).
- [ ] Record a 3–5 minute non-code demo.
- [ ] Record a 5–10 minute technical walkthrough.
- [ ] Add direct working video links to README.
- [ ] Copy evidence into the official Canvas self-assessment template (maximum 15 ML items).
- [ ] Complete the required reflection.
- [ ] Make a private ED post if using the documented late-submission path, if still applicable.
- [ ] Publish the repository and submit its link on Gradescope.

