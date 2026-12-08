"""Read-only catalog of actual experiment artifacts for the dashboard.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class ResultCatalog:
    """Safely expose saved CSV, JSON, and figure artifacts to presentation code."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def load_csv(self, relative_path: str) -> list[dict[str, str]]:
        """Return CSV rows, or an empty list when an artifact is absent."""

        path = self._safe_path(relative_path)
        if not path.is_file():
            return []
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
        except (OSError, csv.Error, UnicodeError):
            return []

    def load_json(self, relative_path: str) -> Any | None:
        """Return decoded JSON, or ``None`` when unavailable/malformed."""

        path = self._safe_path(relative_path)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            return None

    def figures(self) -> tuple[Path, ...]:
        """Return actual saved dashboard-safe image files in stable order."""

        figure_root = self.root / "figures"
        if not figure_root.is_dir():
            return ()
        supported = {".png", ".jpg", ".jpeg", ".svg"}
        return tuple(
            path
            for path in sorted(figure_root.iterdir())
            if path.is_file() and path.suffix.casefold() in supported
        )

    def _safe_path(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("Result path escapes the result directory.") from exc
        return path


def flatten_metric_payload(payload: Any) -> list[dict[str, Any]]:
    """Convert common metrics JSON layouts to displayable model rows."""

    if not isinstance(payload, dict):
        return []
    candidates = payload.get("models", payload)
    if not isinstance(candidates, dict):
        return []
    rows: list[dict[str, Any]] = []
    for model_name, metrics in candidates.items():
        if not isinstance(metrics, dict):
            continue
        scalar_metrics = {
            str(key): value
            for key, value in metrics.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        if scalar_metrics:
            rows.append({"model": model_name, **scalar_metrics})
    return rows


def score_histogram(scores: list[float], bins: int = 10) -> list[dict[str, Any]]:
    """Build dependency-free score bins for Streamlit charting."""

    if bins < 1:
        raise ValueError("bins must be positive")
    counts = [0] * bins
    for score in scores:
        bounded = min(max(float(score), 0.0), 1.0)
        index = min(int(bounded * bins), bins - 1)
        counts[index] += 1
    return [
        {
            "score_range": f"{index / bins:.1f}–{(index + 1) / bins:.1f}",
            "count": count,
        }
        for index, count in enumerate(counts)
    ]
