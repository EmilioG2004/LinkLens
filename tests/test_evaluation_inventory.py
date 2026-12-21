"""Synthetic checks for the pilot inventory. AI assistance by OpenAI Codex."""

import json
from pathlib import Path

import pandas as pd
import pytest

from data.audit_inventory import check_reservation, overlap_counts
from data.prepare_external_benchmark import REPOSITORY, REVISION, TEST_SHARDS
from src.preprocessing import parse_url


def _frame(rows):
    frame = pd.DataFrame(rows, columns=["url", "label"])
    frame["domain_group"] = frame.url.map(lambda url: parse_url(url).domain_group)
    return frame


def test_overlap_distinguishes_roots_hosts_and_domains_without_echoing_inputs():
    uci = _frame(
        [
            ("https://www.example.com", 0),
            ("https://www.example.com/", 1),
            ("https://example.org", 0),
            ("https://example.net/path", 0),
        ]
    )
    external = _frame(
        [
            ("https://other.example.com/private-marker", 1),
            ("https://example.org/", 1),
            ("https://example.net/path/", 0),
        ]
    )
    before = external.copy()
    counts = overlap_counts(uci, external)

    assert counts == {
        "external_exact_matches": 0,
        "external_matches_after_root_pairing": 1,
        "external_shared_domain_rows": 3,
        "shared_domain_groups": 3,
        "uci_repeated_root_groups": 1,
        "uci_conflicting_root_groups": 1,
        "distinct_hosts": 4,
        "mixed_hosts": 2,
        "rows_on_mixed_hosts": 4,
    }
    pd.testing.assert_frame_equal(external, before)


def test_reservation_covers_pinned_test_split_once_and_excludes_frozen_shards():
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "data/evaluation_reservation.json").read_text())
    published = {"repository": REPOSITORY, "revision": REVISION, "shards": TEST_SHARDS}
    check_reservation(plan, published)
    assert len(plan["reserved_test_shards"]) == 16
    assert plan["development"].startswith("data/train-")
    with pytest.raises(ValueError, match="source"):
        check_reservation({**plan, "revision": "main"}, published)
    reserved = plan["reserved_test_shards"]
    for invalid in (reserved[1:], reserved + [0], [0, *reserved[1:]], reserved + [reserved[0]]):
        with pytest.raises(ValueError, match="disjoint"):
            check_reservation({**plan, "reserved_test_shards": invalid}, published)
