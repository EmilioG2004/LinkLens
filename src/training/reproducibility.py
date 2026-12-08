"""Randomness controls used by reproducible experiments.

AI attribution: this module was generated with assistance from OpenAI Codex.
The project author remains responsible for reviewing, testing, and explaining it.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_reproducible_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch without assuming a CUDA device."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def detect_device(preferred: str | None = None) -> torch.device:
    """Select CUDA, Apple MPS, or CPU with a reliable fallback."""

    if preferred is not None:
        normalized = preferred.strip().lower()
        if normalized == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if (
            normalized == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        if normalized == "cpu":
            return torch.device("cpu")
        if normalized not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("preferred device must be auto, cuda, mps, or cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
