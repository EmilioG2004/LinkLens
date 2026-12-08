"""Pure URL parsing helpers that never perform DNS or network requests.

AI attribution: This file was generated with OpenAI Codex. The implementation
uses Python's standard-library parser and ``tldextract`` in explicitly offline
mode; see ``ATTRIBUTION.md`` for the project-level disclosure.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import SplitResult, urlsplit

_WHITESPACE_RE = re.compile(r"\s")
_HTTP_SCHEMES = frozenset({"http", "https"})


@dataclass(frozen=True)
class ParsedURL:
    """A locally parsed URL and the grouping key used for dataset splitting."""

    original: str
    normalized: str
    parts: SplitResult
    hostname: str
    domain_group: str
    is_ip_address: bool


def _text_url(value: object) -> str:
    """Return a stripped URL string or raise a clear validation error."""

    if not isinstance(value, str):
        raise ValueError("URL must be a string")
    text = value.strip()
    if not text:
        raise ValueError("URL must not be empty")
    if "\x00" in text:
        raise ValueError("URL must not contain NUL bytes")
    return text


def _parseable_form(text: str) -> str:
    """Add a temporary scheme for parsing without changing model input text."""

    if text.startswith("//"):
        return f"http:{text}"
    candidate = urlsplit(text)
    if candidate.scheme:
        return text
    return f"http://{text}"


@lru_cache(maxsize=1)
def _offline_suffix_extractor():
    """Construct a public-suffix extractor that is forbidden from networking."""

    try:
        import tldextract
    except ImportError as exc:  # pragma: no cover - dependency error is actionable
        raise RuntimeError(
            "tldextract is required for offline registrable-domain extraction"
        ) from exc
    return tldextract.TLDExtract(
        suffix_list_urls=(),
        include_psl_private_domains=False,
    )


def registrable_domain(hostname: str) -> tuple[str, bool]:
    """Return an offline registrable-domain group and whether the host is an IP.

    IP literals are retained as individual groups. Hosts without a recognized
    public suffix (for example ``localhost``) fall back to the complete host so
    they cannot leak between dataset partitions.
    """

    host = hostname.strip().rstrip(".").lower()
    if not host:
        raise ValueError("hostname must not be empty")
    try:
        ip_value = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip_value = None
    if ip_value is not None:
        return f"ip:{ip_value.compressed}", True

    extracted = _offline_suffix_extractor()(host)
    registered = extracted.top_domain_under_public_suffix
    return (registered or host), False


def parse_url(value: object, *, require_http_scheme: bool = False) -> ParsedURL:
    """Parse one URL locally and derive its leakage-prevention domain group.

    Schemeless URLs are accepted because they are common in the source dataset.
    When a scheme is explicitly present, only HTTP(S) is accepted; schemes such
    as ``javascript:`` and ``file:`` are rejected.
    """

    text = _text_url(value)
    parseable = _parseable_form(text)
    try:
        parts = urlsplit(parseable)
        hostname = parts.hostname
        _ = parts.port  # Access validates malformed ports.
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed URL: {exc}") from exc

    if not hostname:
        raise ValueError("URL does not contain a hostname")
    if len(hostname) > 253 or _WHITESPACE_RE.search(hostname):
        raise ValueError("URL contains an invalid hostname")
    if parts.username and _WHITESPACE_RE.search(parts.username):
        raise ValueError("URL contains invalid user information")

    explicit_scheme = urlsplit(text).scheme.lower()
    if explicit_scheme and explicit_scheme not in _HTTP_SCHEMES:
        raise ValueError("only HTTP and HTTPS URLs are supported")
    if require_http_scheme and explicit_scheme not in _HTTP_SCHEMES:
        raise ValueError("URL must include an http:// or https:// scheme")

    group, is_ip = registrable_domain(hostname)
    return ParsedURL(
        original=value,
        normalized=text,
        parts=parts,
        hostname=hostname.lower(),
        domain_group=group,
        is_ip_address=is_ip,
    )


def is_valid_url(value: object, *, require_http_scheme: bool = False) -> bool:
    """Return whether ``value`` can be handled by the local URL pipeline."""

    try:
        parse_url(value, require_http_scheme=require_http_scheme)
    except (ValueError, RuntimeError):
        return False
    return True
