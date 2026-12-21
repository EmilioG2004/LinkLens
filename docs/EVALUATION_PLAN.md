# What LinkLens can measure

[Issue #20](https://github.com/EmilioG2004/LinkLens/issues/20) · [Reservation v1](../data/evaluation_reservation.json) · [Pilot scope](decisions/0001-edge-mail-pilot.md)

**M0 finding.** Proceed with URL scoring in shadow mode and exploratory hostname research. Independently reviewed messages and verified hostname labels are missing. Keep live ML warnings disabled. The existing TF-IDF model flagged 2,037 of 2,218 benign URLs in the [frozen external audit](../results/robustness_audit.json). That result measures a specific URL sample.

## Source inventory

| Source and permitted use | Label unit and mapping | Observation dates and role |
|---|---|---|
| [UCI PhiUSIIL 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) · CC BY 4.0 · [archive SHA-256](../data/raw/download_manifest.json) | Publisher URL labels. Source 1 legitimate → 0, source 0 phishing → 1. | No per-row date. Donation and download dates cannot establish order. Retain the original train and validation roles. The published test is historical. |
| [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish/blob/eca603e0ecd4f698f8d4d226c088659e72681239/README.md) · CC BY 4.0 · authors request anti-phishing research only · revision `eca603e0ecd4f698f8d4d226c088659e72681239` | Publisher webpage labels paired with URLs. Map `benign` → 0 and `phish` → 1. Use only the URL for inference. | Upstream has collection dates. The old 5,000-row sample spans 2025-09-08 through 2025-12-16. Its CSV lacks individual dates. Use the separate train split for development. |
| Hostnames parsed from those URLs · same research scope | Weak proxy only. Exclude hosts with conflicting labels and ambiguous shared services. Compare a simple rule against hostname TF-IDF. | A webpage observation does not verify a whole host. No independent host cohort. |
| Reviewed link-bearing messages and verified hostnames | Neither cohort is available. Record review criteria, rights, revision, date and target unit before admission. | No message template, campaign or host-time checks possible yet. Synthetic fixtures test extraction only. |
| Consented pilot events · [private pilot rules](THREAT_MODEL.md) | Unlabeled. Count workload, coverage, gaps and latency only. | No live cohort collected. Keep inputs in memory. Expire daily aggregates after 45 days. |

## Reproducing the historical inventory

With the [full prepared dataset](../SETUP.md#4-prepare-leakage-resistant-partitions) and [original external projection](../SETUP.md#6-verify-evaluation-artifacts) present, run `python -m data.audit_inventory` from the repository root. The [audit](../data/audit_inventory.py) verifies the archive and projection, checks the prepared rows and reports aggregate counts. It never downloads records, opens reserved shards, fits models or changes thresholds.

| Historical check | Result |
|---|---|
| Cleaned UCI | 235,370 rows after removing 425 duplicates. Train, validation and test contain 164,910, 35,124 and 35,336 rows with zero shared domain groups. The [published run](../results/experiment_metadata.json) used 20,000, 5,000 and 5,000 respectively. |
| Cross-source leakage | Of 5,000 external rows, 0 matched UCI literally, 11 matched after pairing bare roots with their slash forms and 1,428 shared 501 UCI domain groups. Domain exclusion left 2,218 benign and 1,354 phishing URLs across 2,783 groups. |
| Mixed evidence | UCI contains 461 repeated root pairs, including one with conflicting labels. Across both complete historical inputs, 178 rows on 65 of 224,089 hostnames carry mixed URL labels. Other hosts still need independent verification. |

## Reservation and ingestion rules

1. **Freeze history.** Preserve the [old exporter](../data/prepare_external_benchmark.py), sample and audit for regression. Reserve all 16 remaining test files by [pinned shard number](../data/evaluation_reservation.json). Quarantine all five previously sampled files, including rows outside the sample. Only the reservation is complete. Eligible counts, dates and disjointness require a future ingestion run.
2. **Map once.** The [UCI cleaner](../src/preprocessing/dataset.py) computes `1 - source_label`. The old external exporter already outputs internal labels and keeps only sample date bounds. For new records use an explicit source adapter. Preserve original URL, source, revision, shard, source label, internal label, label unit and per-row collection date privately. Reject unknown labels. Quarantine invalid dates from time tests. Never infer dates from a range.
3. **Separate development.** Keep UCI train and validation separate. From PhreshPhish train, remove domains present in any UCI partition or quarantined test shard. Assign each remaining domain group to validation when the SHA-256 digest of its UTF-8 name interpreted as a big-endian integer is divisible by five, otherwise to training. Fit transformations on training only. Freeze preprocessing, thresholds and warning policy before final scoring.
4. **Prevent leakage.** Use the [offline domain parser](../src/preprocessing/url_utils.py) with the pinned suffix list. Preserve inputs and pair only explicit bare HTTP(S) roots with their slash forms for grouping. Deduplicate exact inputs, quarantine conflicting equivalent inputs and keep related variants together. Exclude test groups touching any prepared UCI partition, quarantined shard or development record. Publish exclusion counts and require zero shared domains before scoring.
5. **Limit claims.** The new URL comparison measures unseen domains within PhreshPhish. A cross-source claim requires a separately held-out publisher. Test time transfer separately only where every development date precedes every test date. No chronology claim for undated UCI mixtures. For future mail data group messages connected by campaign, template or destination domain. Keep whole groups together and check overlap before evaluation.

## Outcomes to report separately

| Unit | Denominator and outcome | Current evidence |
|---|---|---|
| URL | Detected phishing URLs divided by all labeled phishing URLs. Count skips and abstentions as misses. Report false positives on benign URLs and coverage alongside recall. | Historical regression only. Fresh test reserved. |
| Message | 1,000 × legitimate link-bearing messages warned on divided by all reviewed legitimate link-bearing messages. Count each message once. Report phishing-message recall separately. | Unavailable |
| Host | 10,000 × distinct verified benign hosts flagged divided by all distinct verified benign hosts in the evaluation window. Count a repeated host once. | Unavailable |

Report denominators, excluded and skipped counts, and uncertainty by independent group. A missing denominator means unavailable. Preserve raw records privately and publish only aggregate evidence.
