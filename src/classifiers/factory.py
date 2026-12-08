"""Factory for constructing classifier strategies from configuration.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .neural import (
    CharacterCNN,
    CharacterCNNConfig,
    CharacterEncoderConfig,
    HybridClassifier,
    HybridConfig,
)
from .traditional import LexicalLogisticClassifier, MajorityClassifier, TfidfClassifier


class ModelFactory:
    """Centralize concrete model construction behind stable configuration names."""

    @staticmethod
    def create(model_type: str, parameters: Mapping[str, Any] | None = None) -> Any:
        params = dict(parameters or {})
        normalized = model_type.strip().lower()
        if normalized == "majority":
            return MajorityClassifier()
        if normalized == "lexical_logistic":
            return LexicalLogisticClassifier(**params)
        if normalized == "tfidf_logistic":
            return TfidfClassifier(**params)
        if normalized == "character_cnn":
            encoder = CharacterEncoderConfig(**params.pop("encoder"))
            return CharacterCNN(CharacterCNNConfig(encoder=encoder, **params))
        if normalized == "hybrid":
            encoder = CharacterEncoderConfig(**params.pop("encoder"))
            return HybridClassifier(HybridConfig(encoder=encoder, **params))
        raise ValueError(f"unknown model_type: {model_type!r}")
