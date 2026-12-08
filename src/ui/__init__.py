"""Streamlit presentation package for LinkLens.

AI attribution: this package was generated with OpenAI Codex assistance and
must be reviewed and understood by the submitting student before submission.
"""

from .artifacts import ResultCatalog, flatten_metric_payload, score_histogram
from .pages import render_batch, render_explainability, render_performance, render_scanner
from .theme import apply_theme, render_header

__all__ = [
    "ResultCatalog",
    "apply_theme",
    "flatten_metric_payload",
    "render_batch",
    "render_explainability",
    "render_header",
    "render_performance",
    "render_scanner",
    "score_histogram",
]
