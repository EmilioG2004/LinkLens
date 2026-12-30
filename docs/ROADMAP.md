# LinkLens Edge and Mail roadmap

**Private pilot plan · Spring 2027 · Baseline commit `b54e0da`**

The goal is to help someone decide whether to follow a link and give a network operator a way to investigate unusual DNS activity. A successful pilot runs both workflows on the homelab, measures what each can detect, and keeps mail and DNS usable through a scanner outage. Live ML warnings are a separate release decision.

## What fits before graduation

Budget **160 hours** for one developer. At 10 hours per week starting January 4, the first Gmail demo lands in early February, the combined pilot begins March 8, and the portfolio release lands April 25. The dates assume steady availability, access to two personal test accounts, and prompt decisions on data collection. A 20% effort increase moves completion to May 18. These are planning estimates, with no external review or hardware purchase assumed.

**Updated budget with the Pi virtualization trial** is 172–178 hands-on hours. M0.5 adds 12–18 hours and a supervised maintenance window. Its 24-hour observation can overlap other work. The dates below retain the original 160-hour targets. At 10 hours per week, doing every step in sequence adds about 1–2 weeks plus any wait for local access.

| Milestone | Target in 2027 | Effort | Demonstration required to finish |
|---|---|---:|---|
| M0 · Feasibility and scope | Jan 10 | 10 h | Score a reserved URL on ARM64, verify the Pi-hole data source and prove the link extraction and data plan are viable. |
| [M0.5 · Pi virtualization and isolation](https://github.com/EmilioG2004/LinkLens/milestone/3) | Maintenance window pending | 12–18 h | Verify two KVM boots, measure DNS and existing service impact, rehearse rollback and review a limited client trial. |
| [M1 · Private scoring service](https://github.com/EmilioG2004/LinkLens/milestone/2) | Jan 24 | 20 h | An authenticated batch matches the Python reference. Root disagreements cause abstention. A missing model yields an unavailable status. |
| M2 · Gmail Web | Feb 7 | 20 h | Open a test message, see the actual destination, check coverage and switch threads without stale results. |
| M3 · Pi-hole and domain model | Feb 25 | 25 h | Observe LAN and VPN queries, score hostnames separately and restart the collector without interrupting DNS. |
| M4 · Outlook Web and combined pilot | Mar 7 | 15 h | Both webmail adapters and the DNS collector work against the same private deployment. Begin the 30-day observation window the next day. |
| M5 · Model comparison | Apr 1 | 35 h | Publish the frozen evaluation, uncertainty and a decision on which warnings the evidence supports. |
| M6 · Failure drills and warning UX | Apr 18 | 25 h | Demonstrate an outage, model rollback, feedback and a click warning in a controlled test. |
| M7 · Portfolio release | Apr 25 | 10 h | Publish a reproducible deployment guide, a short demo and an anonymized report covering 30 days of operation. |

The 30-day pilot runs **March 8 through April 6** alongside M5 and M6. Report downtime and collection gaps. Start the data work in M0 so the research has time to mature. Once M1 defines the inputs and outputs, the DNS collector and the mail extension can be developed independently. Gmail comes first because it can use the current URL models immediately.

**If time is tight**, protect the first 75 hours through M3. That delivers a Gmail and Pi-hole demonstration of both workflows. At 8 hours per week, January 4 through April 25 gives 128 hours. A smaller plan can keep both providers by reserving the first 90 hours through M4, 20 hours for one focused ML comparison, 10 hours for outage and rollback tests, and 8 hours for the report. Defer the click interstitial, dedicated feedback UI and additional neural experiments. Keep the 30-day observation window and report any evidence gaps.

Dates assume hours spread evenly through each week, rounded up to whole days at each cumulative milestone. M7 can start while the pilot runs. Reserve at least the final two hours for analysis after day 30. At 12 hours per week, the 160-hour plan finishes April 7 and leaves 18 days before the April 25 target.

## Pilot decisions

[ADR 0001](decisions/0001-edge-mail-pilot.md) records the approved scope, alternatives and reasons to revisit them. The [threat model](THREAT_MODEL.md) defines permitted data flows, deletion and failure tests.

- **Approved for design.** Scan opened messages in Gmail Web, then Outlook Web. Skip suspected sensitive links locally. Score eligible URLs over private HTTPS and abstain if equivalent root spellings disagree. Observe completed DNS queries separately with a hostname model. Keep raw inputs in memory and expire aggregate metrics after 45 days.
- **Before M1.** Compare [Option C on the Pi](PI_KVM_PLAN.md) with the [other hosting options](DEPLOYMENT_PLAN.md). Measure DNS and existing application performance alongside the existing benchmark. Record the feasibility decision in [#24](https://github.com/EmilioG2004/LinkLens/issues/24).
- **Before collection.** With consent, test a restricted read-only Pi-hole database reader first. Evaluate a restricted local API broker if database permissions or lag are unsuitable. Use controlled fixtures whenever client isolation is uncertain.
- **Before M5 and M6.** Agree on a false-warning budget and minimum recall before evaluating fresh data. Review the evidence before enabling any live interruption. Keep automatic blocking, mailbox changes, link rewriting and Pi-hole policy edits outside the pilot.

## Starting point

Reuse the [prediction service](../src/services/prediction.py), [batch-capable adapters](../src/services/adapters.py), [threshold selector](../src/experiments/robustness_statistics.py), [immutable release layout](../src/experiments/release.py) and [Streamlit console](../src/ui/pages.py). The new work includes network serving, an extension, DNS collection, a hostname model, monitoring and deployment. The existing model artifacts support the initial integration without waiting for another training run.

The [external audit](EXPERIMENTS.md#independent-url-only-evaluation) found **2,037 false positives among 2,218 benign URLs** at the frozen TF-IDF threshold. That 91.84% rate applies to this external sample. An inbox has a different distribution. In shadow mode the system measures what it would have flagged while leaving live navigation and DNS decisions unchanged.

### An integration risk we can reproduce today

The JavaScript URL parser serializes both `https://www.example.com` and `https://www.example.com/` with a trailing slash. In a local, offline probe, all 20,159 benign PhiUSIIL validation rows were bare HTTPS roots and each pair produced the same JavaScript `URL.href`. Appending that single slash changed the bundled models' decisions at their original manifest thresholds.

| Frozen model | Flagged as stored | Flagged with root slash | Newly flagged |
|---|---:|---:|---:|
| Character TF-IDF | 18 | 2,229 | 2,211 |
| Character CNN | 6 | 18,843 | 18,837 |
| Hybrid | 12 | 13,520 | 13,508 |

This exploratory check uses the full benign validation subset, separate from the published 5,000-row test and the external audit. It measures sensitivity to representation. It cannot establish real-world accuracy. Treat the two root forms as a paired regression case and retain meaningful paths and queries. **Do not strip arbitrary trailing slashes from non-root paths.**

<details>
<summary>Reproduce the validation counts from the repository root</summary>

Use the [setup instructions](../SETUP.md) through dataset preparation and the bundled checkpoints. Run this in the project's Python environment. The output contains aggregate counts only.

```python
import pandas as pd
import torch
from src.services.bootstrap import load_url_predictors

torch.set_num_threads(1)
df = pd.read_csv("data/processed/validation.csv")
benign = df.loc[df.label == 0, "url"]
urls = benign[benign.str.fullmatch(r"https://www[.][A-Za-z0-9.-]+")].tolist()
bundle = load_url_predictors(".", use_pointer=False)
print(len(benign), len(urls), len(set(urls)), bundle.warnings)
for key in ("character_tfidf_logistic_regression", "character_cnn", "hybrid"):
    predict = bundle.models[key].predict_scores
    threshold = bundle.thresholds[key]

    def flags(xs):
        return [x >= threshold for i in range(0, len(xs), 256) for x in predict(xs[i : i + 256])]

    before = flags(urls)
    after = flags([u + "/" for u in urls])
    print(key, sum(before), sum(after), sum(not a and b for a, b in zip(before, after)))
```

For the serialization check, compare `new URL(u).href === new URL(u + "/").href` in JavaScript for each selected string. Neither check needs to contact the destination.

</details>

## Milestone checklists

### M0 · Prove the difficult assumptions

- [x] Record the [approved direction](decisions/0001-edge-mail-pilot.md) and write the [one-page threat model](THREAT_MODEL.md) with data boundaries and failure tests.
- [x] Establish a [native ARM64 baseline](ARM64_FEASIBILITY.md) for the bundled model and reject a silent fallback.
- [x] Verify the [Linux ARM64 runtime on the Pi](../results/pi_arm64_feasibility.json) and compare the score with the frozen reference.
- [ ] Review the [VM and Pi deployment options](DEPLOYMENT_PLAN.md). Measure idle and loaded memory, CPU, DNS p95 and failures against the same workload before choosing a shared host.
- [x] Compare [synthetic SQLite and API inputs](PIHOLE_FEASIBILITY.md) for consent, duplicate counts, visibility lag and restart behavior.
- [ ] Identify the installed [Pi-hole API](https://docs.pi-hole.net/api/) and verify access with controlled test queries. Consider a read-only view of the [query database](https://docs.pi-hole.net/database/query-database/) if it provides a narrower boundary. Record the actual write interval and any client masking. Use test fixtures until collection is approved.
- [x] Check [one synthetic message layout per provider](MAIL_FEASIBILITY.md) with no destination requests.
- [x] Record the [source inventory and evaluation plan](EVALUATION_PLAN.md). [Reserve fresh URL test shards](../data/evaluation_reservation.json) by rule. Independent hostname and message labels are missing.
- [ ] Review the findings from [#20](https://github.com/EmilioG2004/LinkLens/issues/20), [#21](https://github.com/EmilioG2004/LinkLens/issues/21), [#22](https://github.com/EmilioG2004/LinkLens/issues/22) and [#23](https://github.com/EmilioG2004/LinkLens/issues/23). Record whether to start M1, narrow the scope or pause in [#24](https://github.com/EmilioG2004/LinkLens/issues/24).

### M0.5 · Verify isolation on the Pi

The [KVM pilot plan](PI_KVM_PLAN.md) tracks the [host review](https://github.com/EmilioG2004/LinkLens/issues/31) and [offline build](https://github.com/EmilioG2004/LinkLens/issues/32) in parallel. The [rebuild instructions](../deploy/kvm/README.md) work without access to the Pi. Both issues precede the [supervised boot](https://github.com/EmilioG2004/LinkLens/issues/33). Use the current inference benchmark for the [offline rehearsal](https://github.com/EmilioG2004/LinkLens/issues/34) so M1 service development can proceed separately.

Measure [contention and recovery](https://github.com/EmilioG2004/LinkLens/issues/35) before exposing any client network. The [limited pilot](https://github.com/EmilioG2004/LinkLens/issues/36) needs separate approval and an independent LAN client. Report the evidence to #21, #23 and #24. Keep the household resolver unchanged.

### M1 · Build the shared service

[M1 on GitHub](https://github.com/EmilioG2004/LinkLens/milestone/2) has a 20-hour budget. The contract and runtime can be designed independently. The remaining work uses both. Keep service tests on synthetic inputs. The [host review](https://github.com/EmilioG2004/LinkLens/issues/24) still depends on [Pi measurements](https://github.com/EmilioG2004/LinkLens/issues/23).

| Issue | Hours | Depends on | Evidence required |
|---|---:|---|---|
| [#25 · Batch contract](https://github.com/EmilioG2004/LinkLens/issues/25) | 2 | — | Define a versioned request and response. Keep DNS hostnames separate from explicit HTTP(S) URLs. Preserve valid siblings in partial batches. |
| [#26 · Pinned scorer](https://github.com/EmilioG2004/LinkLens/issues/26) | 3 | — | Match the [frozen reference](ARM64_FEASIBILITY.md) and reject missing or invalid artifacts without [dashboard fallback](../src/services/repository.py). |
| [#27 · Root comparison and batch scoring](https://github.com/EmilioG2004/LinkLens/issues/27) | 3 | #25, #26 | Compare both [root spellings](MAIL_FEASIBILITY.md) internally. Abstain on disagreement. Return unavailable if either score fails. Preserve paths and queries. |
| [#28 · Authenticated FastAPI endpoint](https://github.com/EmilioG2004/LinkLens/issues/28) | 4 | #27 | Verify private HTTPS, per-client revocation, request size, concurrency, timeouts and rate limits. |
| [#29 · Privacy and network tests](https://github.com/EmilioG2004/LinkLens/issues/29) | 3 | #28 | Verify no raw data in responses, logs, traces or storage, including failures. Detect attempted DNS lookups and destination requests. |
| [#30 · ARM64 image and CI](https://github.com/EmilioG2004/LinkLens/issues/30) | 5 | #29 | Run the non-root image, verify liveness and readiness independently, exercise a missing-model failure and repeat the authenticated smoke test after recovery. |

**Decisions for owner review.** The proposed service loads only the pinned TF-IDF model to keep its runtime small. The existing dashboard retains all models for comparison. A revocable token per client over private HTTPS is simpler for the browser pilot. Mutual TLS offers device identity at the cost of certificate management. Record the runtime and authentication choices before implementing #26 and #28 respectively.

### M2 · Deliver the first user workflow

- [ ] Build a TypeScript Manifest V3 extension with a Gmail adapter. Enable site access only for the chosen webmail origin and the private API. [Content scripts](https://developer.chrome.com/docs/extensions/develop/concepts/content-scripts) can see the page DOM, so enforce opened-message scope in code. Exclude drafts, site navigation and collapsed messages. Validate events and keep credentials and API calls in the [service worker](https://developer.chrome.com/docs/extensions/develop/security-privacy/stay-secure).
- [ ] Collect actual clickable HTTP(S) targets. Compare displayed domains locally. Deduplicate requests, retain per-link placement and show checked, skipped and unknown counts. Parse recognized wrapper formats locally with bounded depth. Leave unresolved shorteners unknown. Never follow redirects or replace a provider's link.
- [ ] Check both original and unwrapped targets for reset, sign-in and private sharing secrets before any request. Show “Not scanned” for suspected sensitive links. Test that no part of a skipped URL reaches the API.
- [ ] Cover repeated links, long newsletter URLs, rapid thread switching, changed targets and the paired root forms. Explicitly handle the [2,048-character validator limit](../src/services/validation.py) and the [200-character neural input](../src/preprocessing/tokenizer.py). Show partial coverage when evidence is missing.
- [ ] Demonstrate a reserved-domain message with one matching link, one misleading label and one unsupported destination. Show the exact mismatch as an observation. Keep experimental scores out of user-facing warnings.

### M3 · Bring Edge online

- [ ] Build a passive collector with a bounded in-memory queue and duplicate protection. Keep it outside the DNS response path. Resume with a non-identifying cursor if the source provides one. Count duplicates, drops and restart gaps. Retain only approved aggregates from the event stream.
- [ ] Compare a simple hostname rule with character TF-IDF. For exploratory training, exclude mixed and ambiguous shared hosts from URL-derived labels. Require independent hostname labels before reporting host accuracy. Keep passive query frequency and first-seen context separate until tested.
- [ ] Generate independent, controlled lookups from a LAN device and a WireGuard client. Reconcile known queries against the source and dashboard. If masking prevents isolation of consenting clients, use fixtures for that path and report the coverage gap. A DNS query alone cannot demonstrate a click or compromise.
- [ ] Stop the collector and scorer. Confirm normal DNS operation and compare latency and failures against the M0 baseline. Move scoring off the Pi if it degrades DNS service.

### M4 · Start the combined pilot

- [ ] Add the Outlook Web adapter, including wrapped-link fixtures. Run the same extraction suite against both providers and check each with a dedicated test account. Verify that scanning an email produces no scanner-initiated DNS lookup for its destinations.
- [ ] Show both inputs on one Streamlit operations page. Keep message counts, URL counts and DNS events separate. Test the private service from home and over WireGuard, then put the Mac to sleep to check which components remain available.
- [ ] Record the build, model and policy IDs, start time, heartbeat and reporting window. Begin 30 days of observation with consent. Keep changes versioned during the pilot so each model's observation time is clear.

### M5 · Test whether the models earn a warning

**Research question.** At a fixed false-warning budget, how much phishing recall survives a change of data source, collection date and browser URL representation? How much signal is lost when only the hostname is available?

- [ ] Follow the [evaluation plan](EVALUATION_PLAN.md). Keep the prior audit frozen for regression and use the separate PhreshPhish train split for development. Verify source-specific mappings and preserve per-row dates. Measure transfer to unseen domains within PhreshPhish on the [reserved test shards](../data/evaluation_reservation.json).
- [ ] Deduplicate across sources. Separate train, validation and fresh evaluation groups by registrable domain. Hold out a later time window and an independent source as distinct tests when available. Group repeated email templates and campaigns. Publish overlap checks, exclusions and any test that lacks adequate data.
- [ ] On identical records compare the original TF-IDF baseline, a retrained model with consistent root formatting and a CNN or hybrid challenger. Vary training source mix and formatting separately. Report the root-pair flip rate alongside recall so a constant classifier cannot win. Compare full URLs with hostname-only inputs on matched examples as an information-loss study.
- [ ] Fit calibration and choose thresholds on development data separate from final evaluation. Freeze the policy, including how multiple links produce a message warning. Compare precision, recall, average precision, false alerts, reliability, coverage and abstention under the same conditions. Quantify uncertainty by independent groups. Track prediction drift separately from verified errors.

| Evidence | Use it to decide | Keep the claim specific |
|---|---|---|
| Labeled URLs and paired variants | Which URL model transfers best at a fixed alert budget? | Report per-link errors, root-pair flips and performance on long or wrapped links. |
| Independently reviewed link-bearing messages | How often would a legitimate email interrupt someone? | Count each message once, including newsletters. Report false warnings per 1,000 benign messages and recall on link-bearing phishing messages. A phishing message can contain benign links. |
| Labeled hostnames | Does the domain model add value beyond simple rules? | Report recall and false alerts per 10,000 verified benign hosts. Mark weak-label experiments explicitly. |
| Unlabeled pilot traffic | What is the actual operational burden? | Report events, alerts per day, coverage, pauses and user overrides. Do not infer accuracy from a lack of complaints. |

**Proposed release test for interruptive Mail warnings.** Agree the budget in advance. An illustrative target is a one-sided 95% upper bound of at most one false warning per 1,000 legitimate link-bearing messages and at least 60% observed recall on independently labeled phishing messages with links. Count unscanned and abstained positives as misses and report recall uncertainty. At zero observed errors, even 3,000 independent benign messages only just meet that false-warning bound, using `1 - 0.05^(1/3000)`. Repeated templates reduce the effective evidence. A small personal pilot may never supply enough labels. Use the controlled demonstration and keep live ML warnings disabled if evidence is insufficient. A second attempt needs a fresh evaluation set.

### M6 · Exercise failure and recovery

- [ ] Compare a candidate model against the current version on the same approved fixtures and, if approved, transient inputs in memory. Monitor score distributions, unavailable results, resource usage and queue lag. Document how to pause scoring and roll back the model, preprocessing and policy together. Verify the active release after rollback.
- [ ] Disconnect WireGuard and stop the API for 15 minutes. Verify that DNS keeps working, Mail reports “Scan unavailable,” the queue stays bounded, and resumed processing accounts for duplicates and losses. Test restoration of aggregate data and expiry of old records.
- [ ] Implement the click warning behind a disabled-by-default switch. On controlled examples, recheck changed targets and explain the specific evidence. Provide an exit and preserve provider protections. Keep optional feedback separate from verified labels. Only enable real interruptions after M5 and an explicit decision.

### M7 · Make the work independently verifiable

- [ ] Rebuild from a clean checkout, verify the tests and document required host settings, private access, deployment, rollback and known limitations. Publish sanitized fixtures, experiment manifests and aggregate results. Exclude personal data, domains observed at home, secrets and raw emails.
- [ ] Report message-open-to-results p50/p95 separately from model execution time. Include provider, link count, skipped fraction, LAN versus VPN, Pi memory and CPU, DNS latency with scoring off/on, uptime denominator, backlog, drop counts and measured recovery time.
- [ ] Record a three-minute walkthrough. Start with the slash-induced verdict change, show a test message in each provider, show an independent DNS event, take down scoring, then recover it. Finish with the evidence behind the warning decision.
- [ ] Prepare two résumé bullets from measured results. One should quantify the ML tradeoff at a stated alert budget. The other should quantify actual volume and reliability over the observed pilot duration.

## After the pilot

Choose a follow-up based on the pilot results. Budget these separately from the 160-hour plan.

| If the evidence points to… | Next milestone | Completion test |
|---|---|---|
| Too many unknown or false alerts | Acquire a second reviewed email corpus, test an improved model and repeat the release test. | A fresh evaluation supports an explicit warn or abstain decision. |
| Missing coverage when the VPN is down | Benchmark in-browser inference against the private API. | Compare decision parity, memory, offline coverage and bytes transmitted. |
| A need for forensic investigation | Design an opt-in case record with redaction, expiry, model provenance and auditable access. | Replay a consented case and verify expiry. |
| A need for scanning on arrival | Review one provider's mailbox integration, consent and retention model before development. [Gmail notifications](https://developers.google.com/workspace/gmail/api/guides/push) and [Microsoft Graph](https://learn.microsoft.com/en-us/graph/outlook-change-notifications-overview) each require subscription management. | Demonstrate recovery from missed notifications and revoke access cleanly in a test account. |
| A measurable capacity or availability problem | Compare one alternative deployment, such as AWS, with the Pi using sanitized workloads. | Publish latency, cost, downtime and data exposure under the same workload. |

Native mobile add-ins, store publication and automatic DNS enforcement would each need their own scope and security review.
