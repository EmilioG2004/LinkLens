# ADR 0001 · Scope of the private Edge and Mail pilot

**Accepted direction · December 19, 2026 · [Issue #24](https://github.com/EmilioG2004/LinkLens/issues/24)**

**M1 readiness is pending.** This record defines the pilot design. The [current application](../ARCHITECTURE.md) still runs locally and scores URL strings offline.

## What the owner chose

The pilot should help someone inspect an email link and measure unusual DNS activity without making either mail or DNS depend on the scanner. The [threat model](../THREAT_MODEL.md) defines the data boundaries and failure tests.

| Choice | Benefit | Cost and reason to revisit |
|---|---|---|
| Scan opened messages in Gmail Web and Outlook Web through a Chromium extension. | Compare displayed and actual destinations in context, without ongoing mailbox API access. | Webmail layouts can change. Reconsider provider APIs if unopened mail or native apps become essential. |
| Score eligible HTTP(S) URL strings through an authenticated private HTTPS API over the LAN or WireGuard. | Reuse the Python models and update them centrally. Inference still never visits a submitted destination. | The service sees submitted strings and depends on connectivity. Revisit browser inference if offline use or keeping all URLs on the device becomes essential. |
| Benchmark the Pi 5 alongside DNS before choosing a host. | A viable Pi deployment could run while the laptop sleeps. | If Linux ARM64 dependencies fail or scoring harms DNS, review the Ubuntu VM fallback and its laptop uptime dependency with the owner. |
| Compare both spellings of an eligible HTTP(S) root without a query or fragment. Abstain when the [two model decisions differ](../MAIL_FEASIBILITY.md). | Handles browser serialization consistently while preserving meaningful non-root inputs. | One extra score per root. Revisit if a new model demonstrates consistent behavior across spellings. |
| Test a restricted read-only Pi-hole database reader first. Observe completed lookups asynchronously using a separate hostname model. | Avoids storing an administrative API credential in LinkLens. | Check scope, freshness, privacy exclusions and masking. If unsuitable, assess a restricted local API broker. Use fixtures wherever consenting traffic cannot be isolated. |
| Skip suspected [reset tokens](https://cheatsheetseries.owasp.org/cheatsheets/Forgot_Password_Cheat_Sheet.html#url-tokens), sign-in links and private sharing keys locally. Show “Not scanned.” | Recognized secrets stay off the API. The user can see the coverage gap. | Detection is imperfect. If too many links are skipped, evaluate redaction separately because it changes model inputs. Sending complete sensitive links would expose secrets to the service. |
| Keep live inputs in memory. Expire daily aggregate pilot metrics after 45 days. | Covers the 30-day pilot and two weeks of review. Limits exposure of private links and browsing history. | Shorter retention leaves less review time. Individual events cannot be replayed. Use synthetic fixtures. Identifiable retention needs separate consent and review. |

**Shadow mode** means measuring potential alerts without changing clicks, messages or DNS answers. A DNS query cannot establish that someone followed an email link. Keep the two streams separate. Neither user feedback nor routine traffic establishes ground truth.

## Implications for the current code

- The [validator](../../src/services/validation.py) accepts bare hosts. Require explicit HTTP(S) URLs at the Mail boundary and reject URL syntax at the hostname boundary.
- The [dashboard contracts](../../src/services/contracts.py) include raw URLs and highlighted substrings. Build a small response from allowed fields. Keep per-event [prediction logs](../../src/services/prediction.py), exception chains and request bodies out of persistent [logging](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html#data-to-exclude).
- The [dashboard loader](../../src/services/repository.py) can substitute the first available model, potentially the [majority baseline](../../models/checkpoints/manifest.json). Require the approved model, preprocessing and threshold together. Report unavailable if no healthy approved release is loaded.

## Decisions still requiring review

- **Before M1**, use the Pi measurements to select the scoring host. **Before M3**, use the access comparison to choose the read-only source. Obtain consent before any live collection.
- **Before M5 and M6**, agree the false-warning budget and minimum recall before opening a fresh test set. Review results with the owner before enabling any interruption. Automatic enforcement is outside the pilot.

## Evidence required for M1

The [evaluation plan](../EVALUATION_PLAN.md) records the December 20 choices for #20. Using PhreshPhish training data adds URL variety and makes the new holdout a within-source test. Hostname proxies allow an early comparison against a rule. Independent host and message labels remain necessary for accuracy claims.

| Check | Current evidence | Remaining work |
|---|---|---|
| [#20 · Labels](https://github.com/EmilioG2004/LinkLens/issues/20) | M0 inventory complete. [16 test shards reserved by rule](../../data/evaluation_reservation.json). The [external URL audit](../../results/robustness_audit.json) flagged 2,037 of 2,218 benign URLs. | Shadow scoring only. Before M5, verify fresh group membership and secure independent host and message labels or report those outcomes as unavailable. |
| [#21 · DNS access](https://github.com/EmilioG2004/LinkLens/issues/21) | Both [synthetic sources](../PIHOLE_FEASIBILITY.md) recovered six distinct markers and rejected all three masked VPN markers. No running resolver was found on the Pi. | Review the [deployment plan](../DEPLOYMENT_PLAN.md). Verify privacy and permissions, LAN and VPN coverage, lag, masking and DNS continuity after approval. |
| [#22 · Extraction](https://github.com/EmilioG2004/LinkLens/issues/22) | Both [synthetic webmail layouts](../MAIL_FEASIBILITY.md) yielded five expected placements each and zero page requests. Three models changed decisions on equivalent root spellings. | Verify live markup with opted-in accounts during provider integration. Keep warnings disabled. |
| [#23 · Hosting](https://github.com/EmilioG2004/LinkLens/issues/23) | Both [native ARM64 runs](../ARM64_FEASIBILITY.md) matched the TF-IDF score. Warm p95 was 0.227 ms on macOS and 0.998 ms on the Pi. | Compare DNS latency and failures, memory and CPU with scoring off and on before selecting a shared deployment host. |

Keep #24 open until the four findings or documented blockers are reviewed. Then record an explicit M1 decision, any reduced scope and the evidence behind it. A successful feasibility review does not authorize live collection or warnings.
