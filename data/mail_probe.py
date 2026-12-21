"""Run the two synthetic webmail layouts in a fresh offline Chrome context.

AI attribution: OpenAI Codex assisted with the fixtures, probe and checks.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

FIXTURES = Path(__file__).with_name("mail_fixtures")
ROOT = "https://www.example.com"
INVOICE = "https://billing.example.net/pay/?id=17&view=full#total"
GUIDE = "https://example.org/guide/?a=1&b=2"
EXPECTED = [
    ("Home", ROOT + "/", False),
    ("Site map", ROOT + "/", False),
    ("accounts.example.com", INVOICE, True),
    ("View invoice", INVOICE, False),
    ("Guide", GUIDE, False),
]


def summarize(rows: list[dict]) -> dict:
    """Check each placement, including duplicate targets with different visible text."""
    eligible = [r for r in rows if r["status"] == "eligible"]
    placements = [(r["label"], r["target"], r["mismatch"]) for r in eligible]
    expected, actual = Counter(EXPECTED), Counter(placements)
    skipped = [r for r in rows if r["status"] != "eligible"]
    if skipped != [{"status": state} for state in ("unsupported", "unknown", "sensitive")]:
        raise ValueError("Unexpected skipped placements or private fields in skipped output")
    if placements != EXPECTED:
        raise ValueError(
            f"Placement mismatch. Missing {(expected - actual).total()}, "
            f"unrelated {(actual - expected).total()}. Check order if both are zero."
        )
    roots = [(r["raw"], r["serialized"]) for r in eligible[:2]]
    if roots != [(ROOT, ROOT + "/"), (ROOT + "/", ROOT + "/")]:
        raise ValueError("Root URL serialization changed")
    if any(r["raw"] != r["serialized"] for r in eligible[2:]):
        raise ValueError("Path, query, fragment or wrapper changed")
    return {
        "counts": dict(Counter(r["status"] for r in rows)),
        "unique_targets": len({r["target"] for r in eligible}),
        "mismatches": sum(r["mismatch"] for r in eligible),
        "missing": (expected - actual).total(),
        "unrelated": (actual - expected).total(),
        "root_pairs": roots,
    }


def browser_probe() -> dict:
    """No mailbox, Chrome profile, external resources or link navigation is needed."""
    from playwright.sync_api import sync_playwright

    script = (FIXTURES / "extract.js").read_text(encoding="utf-8")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="chrome",
            args=["--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND"],
        )
        try:
            report = {"browser_version": browser.version}
            with browser.new_context(offline=True, service_workers="block") as context:
                requests = []
                context.on("request", lambda request: requests.append(request.resource_type))
                context.route("**/*", lambda route: route.abort())
                # Positive control in a separate page. This deliberately blocked fetch
                # targets a reserved name absent from both layouts.
                control = context.new_page()
                control.evaluate("fetch('https://guard.invalid/').catch(() => {})")
                control.close()
                if requests != ["fetch"]:
                    raise RuntimeError("Request monitor failed its positive control")
                requests.clear()
                for provider in ("gmail", "outlook"):
                    page = context.new_page()
                    page.set_content((FIXTURES / f"{provider}.html").read_text(encoding="utf-8"))
                    rows = page.evaluate(script, provider)
                    page.close()
                    if requests:
                        raise RuntimeError(f"Unexpected request during {provider} extraction")
                    report[provider] = {**summarize(rows), "page_requests": len(requests)}
            return report
        finally:
            browser.close()


def frozen_decisions() -> dict:
    """Score only the two fixed reserved spellings, never arbitrary DOM content."""
    from src.services.bootstrap import load_url_predictors

    bundle = load_url_predictors(FIXTURES.parents[1], use_pointer=False)
    if bundle.warnings or bundle.recommended_model != "character_tfidf_logistic_regression":
        raise ValueError("Expected the complete frozen model bundle")
    decisions = {}
    for name, predictor in bundle.models.items():
        threshold = bundle.thresholds[name]
        scores = predictor.predict_scores([ROOT, ROOT + "/"])
        flags = [bool(score >= threshold) for score in scores]
        decisions[name] = {
            "threshold": threshold,
            "scores": [float(score) for score in scores],
            "flagged": flags,
            "disagreement": flags[0] != flags[1],
        }
    return decisions


if __name__ == "__main__":
    import torch

    torch.set_num_threads(1)
    print(json.dumps({**browser_probe(), "frozen": frozen_decisions()}, indent=2, allow_nan=False))
