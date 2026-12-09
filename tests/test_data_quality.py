"""Reproduce data-quality treatment invariants with reserved examples.

AI assistance attribution: OpenAI Codex helped write these regression tests.
"""

import pandas as pd
import pytest

from src.experiments.data_quality import domain_label_weights, format_masked_text


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.example.org/", "example.org"),
        ("http://example.org", "example.org"),
        ("//www.example.org/?query=#", "example.org?query=#"),
        (
            "HTTPS://user:pass@www.Example.org:8443/a//b/?query=#fragment",
            "user:pass@Example.org:8443/a//b/?query=#fragment",
        ),
        ("https://www2.example.org/path/", "www2.example.org/path/"),
        ("https://www.example.org./", "example.org."),
    ],
)
def test_format_masking_preserves_text_other_than_targeted_cues(url: str, expected: str) -> None:
    assert format_masked_text(url) == expected


def test_domain_weighting_equalizes_domains_without_shifting_class_totals() -> None:
    frame = pd.DataFrame(
        {
            "url": [f"https://example.org/{row}" for row in range(8)],
            "label": [0, 0, 0, 1, 1, 1, 1, 1],
            "domain_group": ["a", "a", "b", "a", "c", "c", "c", "c"],
        }
    )
    weighted = frame.assign(weight=domain_label_weights(frame))
    assert weighted.groupby("label")["weight"].sum().to_dict() == pytest.approx({0: 3, 1: 5})
    assert weighted.groupby(["label", "domain_group"])["weight"].sum().to_dict() == pytest.approx(
        {(0, "a"): 1.5, (0, "b"): 1.5, (1, "a"): 2.5, (1, "c"): 2.5}
    )
