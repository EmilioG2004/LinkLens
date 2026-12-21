"""Check coverage, representation drift and the offline browser guard.

AI attribution: OpenAI Codex assisted with these regression tests.
"""

import json
import socket

import pytest

from data import mail_probe as mail


def test_frozen_root_comparison_offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Scoring a reserved string attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    # Importing urllib3 may bind a loopback socket to check IPv6 support.
    for method in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, method, deny)
    result = mail.frozen_decisions()
    assert {name for name, row in result.items() if row["disagreement"]} == {
        "character_tfidf_logistic_regression",
        "character_cnn",
        "hybrid",
    }
    assert result["character_tfidf_logistic_regression"]["flagged"] == [False, True]
    assert result["lexical_logistic_regression"]["flagged"] == [False, False]
    assert result["majority_baseline"]["flagged"] == [False, False]


def test_reserved_mail_layouts():
    pytest.importorskip("playwright.sync_api", reason="Optional Mail browser test dependency")
    report = mail.browser_probe()
    for provider in ("gmail", "outlook"):
        row = report[provider]
        assert row["counts"] == {"eligible": 5, "unknown": 1, "sensitive": 1, "unsupported": 1}
        assert row["unique_targets"] == 3
        assert row["mismatches"] == 1
        assert row["missing"] == row["unrelated"] == row["page_requests"] == 0
        assert row["root_pairs"] == [
            (mail.ROOT, mail.ROOT + "/"),
            (mail.ROOT + "/", mail.ROOT + "/"),
        ]
    assert "fixture-only" not in json.dumps(report)
