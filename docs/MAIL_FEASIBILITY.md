# Opened-message link extraction

[#22](https://github.com/EmilioG2004/LinkLens/issues/22) · [Offline probe](../data/mail_probe.py) · [Browser logic](../data/mail_fixtures/extract.js) · [Tests](../tests/test_mail_probe.py)

**Pilot scope.** Limit scanning to opened Gmail and Outlook Web messages. Both synthetic layouts passed in Chrome 159.0.8154.108. Test the real markup separately on opted-in accounts before relying on these results. No mailbox, extension or live provider was involved.

## What the browser found

| Synthetic layout | Visible links | Eligible / expected | Unique destinations | Missed | Unrelated | Display mismatch | Page requests |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Gmail thread](../data/mail_fixtures/gmail.html) | 8 | 5 / 5 | 3 | 0 | 0 | 1 | 0 |
| [Outlook reading pane](../data/mail_fixtures/outlook.html) | 8 | 5 / 5 | 3 | 0 | 0 | 1 | 0 |

Both layouts included navigation, a toolbar or header, collapsed content and a hidden link. The probe excluded all four controls per layout. Of eight visible links in each open message, it skipped one email address and one suspected secret and left one short link unresolved. Skipped records contain only status. An unknown or skipped link carries no safety verdict.

The five eligible placements retained their visible labels locally. Home and Site map led to the same root. Two invoice links shared a destination, but only the one displaying a different domain triggered the mismatch check. The invoice path, trailing slash, query order and fragment survived. Each provider had one synthetic wrapper with a known, explicitly encoded guide destination. The probe decoded it locally without following a redirect. The wrapper hostnames and layout markers are test conventions.

## Same destination, different model decisions

The raw anchor values were `https://www.example.com` and `https://www.example.com/`. Chrome serialized both to the second spelling. The probe compared each original string separately with the [frozen thresholds](../models/checkpoints/manifest.json).

| Model | Threshold | Bare score | Slash score | Flagged, bare → slash |
|---|---:|---:|---:|---|
| Majority | 0.500000 | 0.428100 | 0.428100 | No → No |
| Lexical logistic regression | 0.510223 | 0.006458 | 0.334806 | No → No |
| Character TF-IDF | 0.204333 | 0.021276 | 0.261813 | No → Yes |
| Character CNN | 0.143156 | 0.003395 | 0.996670 | No → Yes |
| Hybrid | 0.253200 | 0.002744 | 0.989767 | No → Yes |

This is a representation regression test. See the [larger validation probe](ROADMAP.md#an-integration-risk-we-can-reproduce-today) for its scope.

**Approved M1 policy.** For an eligible HTTP(S) root with no query or fragment, derive the bare and single-slash spellings from one submitted target. Score each form internally in shadow mode. Report one abstention on disagreement and one unavailable result if either score fails. Preserve non-root paths, queries and fragments exactly. This costs one extra score on roots and limits coverage. Scoring only the serialized form would cost less but could change the decision solely because of formatting.

## Reproduce

Use the [project environment](../SETUP.md) with Google Chrome installed. Playwright is an optional browser test dependency. The first command installs it if needed.

```bash
python -m pip install playwright==1.56.0
python -m data.mail_probe
python -m pytest -q tests/test_mail_probe.py
```

The probe starts a fresh offline Chrome context, disables service workers, blocks hostname resolution and aborts intercepted requests. A separate page first confirms the monitor sees one deliberately blocked fetch to a reserved control name. The counters then reset. A request from either fixture fails the run. The measurement covers browser page requests during the probe. It does not measure system DNS or background traffic.

Provider markup changes, nested messages, link rewrites and real sensitive-link formats still need opt-in validation. These fixtures establish extraction behavior for specific cases. They cannot measure phishing accuracy or the frequency of false warnings.
