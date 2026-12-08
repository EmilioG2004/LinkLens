"""Deterministic lexical features computed solely from raw URL strings.

AI attribution: This file was generated with OpenAI Codex. No feature uses
page contents, DNS, reputation services, or the target label.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from urllib.parse import parse_qsl

import numpy as np

from .url_utils import parse_url

_SUSPICIOUS_KEYWORDS = (
    "account",
    "bank",
    "confirm",
    "credential",
    "login",
    "password",
    "secure",
    "signin",
    "update",
    "verify",
    "wallet",
)
_PERCENT_ENCODING_RE = re.compile(r"%[0-9a-fA-F]{2}")


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in Counter(text).values())


class URLFeatureExtractor:
    """Transform URLs into an ordered numerical lexical representation."""

    feature_names: tuple[str, ...] = (
        "url_length",
        "hostname_length",
        "path_length",
        "query_length",
        "num_subdomains",
        "num_digits",
        "num_letters",
        "num_special_characters",
        "path_depth",
        "character_entropy",
        "digit_to_letter_ratio",
        "has_ip_address",
        "suspicious_keyword_count",
        "num_hyphens",
        "num_query_parameters",
        "has_percent_encoding",
        "uses_https",
        "num_at_signs",
        "has_explicit_port",
        "hostname_entropy",
    )

    def transform_one(self, url: str) -> dict[str, float]:
        """Return named features for one validated URL."""

        parsed = parse_url(url)
        text = parsed.normalized
        lower = text.lower()
        parts = parsed.parts
        hostname = parsed.hostname
        digits = sum(character.isdigit() for character in text)
        letters = sum(character.isalpha() for character in text)
        specials = len(text) - digits - letters
        host_labels = [label for label in hostname.split(".") if label]
        domain_labels = (
            []
            if parsed.is_ip_address
            else [label for label in parsed.domain_group.split(".") if label]
        )
        subdomain_count = max(0, len(host_labels) - len(domain_labels))
        path_depth = len([segment for segment in parts.path.split("/") if segment])
        try:
            explicit_port = float(parts.port is not None)
        except ValueError:
            explicit_port = 0.0

        values = {
            "url_length": float(len(text)),
            "hostname_length": float(len(hostname)),
            "path_length": float(len(parts.path)),
            "query_length": float(len(parts.query)),
            "num_subdomains": float(subdomain_count),
            "num_digits": float(digits),
            "num_letters": float(letters),
            "num_special_characters": float(specials),
            "path_depth": float(path_depth),
            "character_entropy": _entropy(text),
            "digit_to_letter_ratio": float(digits / max(letters, 1)),
            "has_ip_address": float(parsed.is_ip_address),
            "suspicious_keyword_count": float(
                sum(lower.count(keyword) for keyword in _SUSPICIOUS_KEYWORDS)
            ),
            "num_hyphens": float(text.count("-")),
            "num_query_parameters": float(len(parse_qsl(parts.query, keep_blank_values=True))),
            "has_percent_encoding": float(bool(_PERCENT_ENCODING_RE.search(text))),
            "uses_https": float(parts.scheme.lower() == "https"),
            "num_at_signs": float(text.count("@")),
            "has_explicit_port": explicit_port,
            "hostname_entropy": _entropy(hostname),
        }
        return {name: values[name] for name in self.feature_names}

    def transform(self, urls: Iterable[str]) -> np.ndarray:
        """Return a ``(n_urls, n_features)`` float32 feature matrix."""

        rows = [list(self.transform_one(url).values()) for url in urls]
        if not rows:
            return np.empty((0, len(self.feature_names)), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self) -> np.ndarray:
        """Expose ordered names using the familiar scikit-learn convention."""

        return np.asarray(self.feature_names, dtype=object)
