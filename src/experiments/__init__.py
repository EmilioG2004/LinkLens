"""Configuration-driven LinkLens experiment orchestration.

AI assistance attribution: this package was generated with OpenAI Codex
assistance and is disclosed in ``ATTRIBUTION.md``.
"""

from .config import ExperimentConfig, ExperimentProfile
from .runner import ExperimentRunner, ExperimentRunResult

__all__ = [
    "ExperimentConfig",
    "ExperimentProfile",
    "ExperimentRunResult",
    "ExperimentRunner",
]
