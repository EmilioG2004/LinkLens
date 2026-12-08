"""Repository abstraction for trusted, locally trained model artifacts.

AI attribution: this module was generated with OpenAI Codex assistance and must
be reviewed and understood by the submitting student before submission.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ArtifactLoader = Callable[[Path, Mapping[str, Any]], Any]


def _load_joblib(path: Path, _: Mapping[str, Any]) -> Any:
    """Load a trusted local joblib artifact lazily."""

    import joblib  # Imported only when a repository actually contains an artifact.

    return joblib.load(path)


@dataclass(frozen=True, slots=True)
class LoadedModelSet:
    """Models plus metadata required to construct a prediction facade."""

    models: Mapping[str, Any]
    thresholds: Mapping[str, float]
    recommended_model: str | None
    warnings: tuple[str, ...] = ()


class ModelRepository:
    """Load explicitly declared local artifacts through pluggable loaders.

    The manifest lives at ``models/checkpoints/manifest.json`` and uses this
    minimal schema::

        {"recommended_model": "tfidf", "models": [
          {"name": "tfidf", "artifact": "tfidf.joblib",
           "format": "joblib", "threshold": 0.5}
        ]}

    Joblib/pickle files must only come from this project's trusted training run.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        loaders: Mapping[str, ArtifactLoader] | None = None,
        discover_joblib: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.manifest_path = self.root / "manifest.json"
        self._loaders: dict[str, ArtifactLoader] = {"joblib": _load_joblib}
        self._loaders.update(loaders or {})
        self._discover_joblib = discover_joblib

    def load(self) -> LoadedModelSet:
        """Load available models, reporting artifact problems without fabrication."""

        warnings: list[str] = []
        if self.manifest_path.exists():
            try:
                payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return LoadedModelSet({}, {}, None, (f"Invalid model manifest: {exc}",))
            entries = payload.get("models", [])
            recommended = payload.get("recommended_model")
            if not isinstance(entries, list):
                return LoadedModelSet({}, {}, None, ("Model manifest 'models' must be a list.",))
        elif self._discover_joblib and self.root.exists():
            entries = [
                {"name": path.stem, "artifact": path.name, "format": "joblib"}
                for path in sorted(self.root.glob("*.joblib"))
            ]
            recommended = None
            if entries:
                warnings.append(
                    "No manifest found; discovered joblib artifacts without validated metadata."
                )
            else:
                return LoadedModelSet(
                    {}, {}, None, ("No model manifest or trained artifacts were found.",)
                )
        else:
            return LoadedModelSet(
                {}, {}, None, ("No model manifest or trained artifacts were found.",)
            )

        models: dict[str, Any] = {}
        thresholds: dict[str, float] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                warnings.append("Skipped malformed model manifest entry.")
                continue
            name = str(entry.get("name", "")).strip()
            artifact = str(entry.get("artifact", "")).strip()
            artifact_format = str(entry.get("format", "joblib")).strip()
            if not name or not artifact or name in models:
                warnings.append("Skipped incomplete or duplicate model manifest entry.")
                continue
            loader = self._loaders.get(artifact_format)
            if loader is None:
                warnings.append(f"Skipped {name}: unsupported artifact format '{artifact_format}'.")
                continue
            try:
                path = self._resolve_artifact(artifact)
                if not path.is_file():
                    raise FileNotFoundError(path.name)
                model = loader(path, entry)
                threshold = float(entry.get("threshold", getattr(model, "threshold", 0.5)))
                if not 0.0 <= threshold <= 1.0:
                    raise ValueError("threshold is outside [0, 1]")
            except Exception as exc:
                warnings.append(f"Could not load {name}: {exc}")
                continue
            models[name] = model
            thresholds[name] = threshold

        if recommended not in models:
            if recommended is not None:
                warnings.append("Recommended model was unavailable; using the first loaded model.")
            recommended = next(iter(models), None)
        return LoadedModelSet(models, thresholds, recommended, tuple(warnings))

    def _resolve_artifact(self, artifact: str) -> Path:
        path = (self.root / artifact).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("artifact path escapes the checkpoint directory") from exc
        return path
