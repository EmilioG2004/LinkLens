"""Classifier strategies and neural architectures for LinkLens."""

from .base import ClassifierProtocol
from .factory import ModelFactory
from .neural import (
    CharacterCNN,
    CharacterCNNConfig,
    CharacterEncoder,
    CharacterEncoderConfig,
    HybridClassifier,
    HybridConfig,
)
from .traditional import LexicalLogisticClassifier, MajorityClassifier, TfidfClassifier

__all__ = [
    "CharacterCNN",
    "CharacterCNNConfig",
    "CharacterEncoder",
    "CharacterEncoderConfig",
    "ClassifierProtocol",
    "HybridClassifier",
    "HybridConfig",
    "LexicalLogisticClassifier",
    "MajorityClassifier",
    "ModelFactory",
    "TfidfClassifier",
]
