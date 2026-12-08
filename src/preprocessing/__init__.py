"""Reusable, leakage-resistant URL preprocessing components for LinkLens.

AI attribution: This module was generated with OpenAI Codex and must remain
listed in the repository's ``ATTRIBUTION.md``.
"""

from .dataset import (
    CleaningReport,
    DatasetManager,
    PreparationResult,
    clean_phiusiil_frame,
    clean_phiusiil_frame_with_report,
    discover_schema,
)
from .features import URLFeatureExtractor
from .splitter import DatasetSplits, DatasetSplitter, SplitConfig
from .tokenizer import CharacterTokenizer
from .url_utils import ParsedURL, is_valid_url, parse_url, registrable_domain

__all__ = [
    "CharacterTokenizer",
    "CleaningReport",
    "DatasetManager",
    "DatasetSplits",
    "DatasetSplitter",
    "ParsedURL",
    "PreparationResult",
    "SplitConfig",
    "URLFeatureExtractor",
    "clean_phiusiil_frame",
    "clean_phiusiil_frame_with_report",
    "discover_schema",
    "is_valid_url",
    "parse_url",
    "registrable_domain",
]
