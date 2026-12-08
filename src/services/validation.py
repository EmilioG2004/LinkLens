"""Offline URL input validation; this module never resolves or visits URLs.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .contracts import InputValidationError

_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s")
_EXPLICIT_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_DANGEROUS_PREFIX = re.compile(r"^(?:javascript|data|file|mailto|ftp):", re.I)
_HOST_LABEL = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True, slots=True)
class URLValidator:
    """Validate a URL without changing the model's training representation."""

    max_length: int = 2048
    allowed_schemes: tuple[str, ...] = ("http", "https")
    default_scheme: str = "https"

    def validate(self, value: str) -> str:
        """Return the stripped original URL or raise :class:`InputValidationError`.

        Scheme-less hostnames are accepted for usability. A temporary scheme is
        used only for local parsing, then discarded so inference sees exactly the
        same representation as training. No DNS, HTTP, reputation, or browser
        request is ever made.
        """

        if not isinstance(value, str):
            raise InputValidationError("URL must be text.")
        candidate = value.strip()
        if not candidate:
            raise InputValidationError("URL is required.")
        if len(candidate) > self.max_length:
            raise InputValidationError(f"URL exceeds the {self.max_length}-character limit.")
        if _CONTROL_CHARACTER.search(candidate) or _WHITESPACE.search(candidate):
            raise InputValidationError("URL cannot contain whitespace or control characters.")
        if _DANGEROUS_PREFIX.match(candidate):
            raise InputValidationError("Only HTTP and HTTPS URLs are supported.")
        parse_candidate = candidate
        if not _EXPLICIT_SCHEME.match(parse_candidate):
            parse_candidate = f"{self.default_scheme}://{parse_candidate}"

        try:
            parsed = urlsplit(parse_candidate)
            hostname = parsed.hostname
            _ = parsed.port  # Access validates malformed/non-numeric ports.
        except (ValueError, UnicodeError) as exc:
            raise InputValidationError("URL has an invalid host or port.") from exc

        if parsed.scheme.casefold() not in self.allowed_schemes:
            raise InputValidationError("Only HTTP and HTTPS URLs are supported.")
        if not hostname:
            raise InputValidationError("URL must include a hostname.")
        if _WHITESPACE.search(hostname) or _CONTROL_CHARACTER.search(hostname):
            raise InputValidationError("URL hostname is malformed.")
        try:
            ascii_hostname = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise InputValidationError("URL hostname is malformed.") from exc
        labels = ascii_hostname.rstrip(".").split(".")
        if len(ascii_hostname) > 253 or any(len(label) > 63 or not label for label in labels):
            raise InputValidationError("URL hostname is malformed.")
        if ":" in ascii_hostname:
            try:
                ipaddress.ip_address(ascii_hostname)
            except ValueError as exc:
                raise InputValidationError("URL hostname is malformed.") from exc
        elif any(not _HOST_LABEL.fullmatch(label) for label in labels):
            raise InputValidationError("URL hostname is malformed.")
        return candidate
