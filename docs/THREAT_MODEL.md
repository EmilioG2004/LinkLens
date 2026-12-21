# Edge and Mail pilot threat model

[ADR 0001](decisions/0001-edge-mail-pilot.md) · [Issue #24](https://github.com/EmilioG2004/LinkLens/issues/24) · Proposed controls and acceptance tests

```text
Mail    Open message → local checks → extension worker → private HTTPS API → URL model
        Extension panel ← item ID, coverage, reason codes, model and policy versions ← API
Edge    Test device → Pi-hole → DNS answer independent of LinkLens
                         └─ completed query → read-only collector → hostname model
Metrics Mail and Edge → separate daily aggregates → private dashboard
```

## Data boundaries

Use fixtures until approved. Isolate opted-in accounts and devices at the source. If isolation fails, stop collection. On withdrawal, cancel pending work and clear transient data. Provider and [Pi-hole records](https://docs.pi-hole.net/database/query-database/) have separate retention policies.

- **Mail.** Compare displayed text locally. Send only eligible HTTP(S) URLs and temporary item IDs in the request body. Keep headers, message text and account IDs local. Never resolve targets or follow redirects.
- **Edge.** Use client identity only for consent. Keep query time, type and status local. Score only hostnames. Never correlate with Mail.
- **Deletion.** Bound queues in memory. Release inputs and IDs on completion, timeout or cancellation. Expire daily counts and latency histograms by source, version and outcome after 45 days, including backups. Purge expired buckets on restore.

## Controls and acceptance tests

| Threat | Control | Test before rollout |
|---|---|---|
| Hostile markup | Show plain text tied to the current message and target. | Swap links and threads mid-scan. Verify no stale result, injected HTML or destination request. |
| Sensitive links | Skip suspected reset, sign-in and sharing secrets locally. Show “Not scanned.” | Seed fake tokens in paths, queries, fragments and wrappers. Verify no transmission or leakage in logs, traces, errors or backups. |
| Compromised client | Isolate [worker credentials](https://developer.chrome.com/docs/extensions/develop/security-privacy/stay-secure). Authenticate, validate and rate-limit requests. | Reject forged or oversized batches. Scoring credentials cannot read or change DNS settings or history. |
| Wrong or absent model | Pin approved releases by input type. Otherwise report unavailable. | Remove the selected model and swap input types. Verify no substitute verdict. |
| Unstable root scores | Compare both equivalent root forms internally. Abstain on disagreement. | Run the [reserved root pair](MAIL_FEASIBILITY.md) in both spellings. Verify one abstention per item and no misleading warning. |
| VPN or API outage | Show “Scan unavailable.” Preserve navigation and provider warnings. Count drops. | Disconnect VPN and stop scoring. Verify local DNS answers, usable mail and visible gaps. |
| Excess collection | Enforce consent and expiry. | Exclude a nonparticipant, revoke mid-scan and restore expired data. Verify exclusion, cancellation and deletion. |

**Residual risk.** A compromised endpoint can see inputs. Unrecognized secrets may reach the API. Skips and failures never mean safe. M0 permits no live ML warnings, mailbox changes or automatic blocking.
