"""Immutable experiment generations, atomic publication, and provenance.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import save_json

from .config import ExperimentConfig
from .data import ExperimentFrames

_GENERATION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_PROVENANCE_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "matplotlib",
    "seaborn",
    "joblib",
    "tldextract",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _config_fingerprint(config: ExperimentConfig) -> str:
    payload = config.to_dict().copy()
    payload["generation_id"] = None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def generation_id(config: ExperimentConfig) -> str:
    """Return an explicit ID or a timestamped configuration fingerprint."""

    if config.generation_id is not None:
        value = config.generation_id
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        value = f"{timestamp}-{_config_fingerprint(config)}"
    if not _GENERATION_RE.fullmatch(value):
        raise ValueError(
            "generation_id must start with an alphanumeric character and contain "
            "only letters, numbers, '.', '_', or '-' (maximum 128 characters)"
        )
    return value


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def membership_sha256(frame: pd.DataFrame) -> str:
    """Hash selected identities/order without inspecting held-out labels."""

    digest = hashlib.sha256()
    for row in frame[["url", "domain_group"]].itertuples(index=False, name=None):
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def experiment_provenance(
    config: ExperimentConfig,
    frames: ExperimentFrames,
) -> dict[str, Any]:
    """Capture environment, prepared inputs, and exact selected memberships."""

    packages: dict[str, str | None] = {}
    for package in _PROVENANCE_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    prepared_files: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        path = config.data_directory / f"{split}.csv"
        prepared_files[split] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    summary_path = config.data_directory / "preprocessing_summary.json"
    if summary_path.is_file():
        prepared_files["preprocessing_summary"] = {
            "path": str(summary_path),
            "bytes": summary_path.stat().st_size,
            "sha256": file_sha256(summary_path),
        }
    return {
        "captured_at_utc": _utc_now(),
        "python": {
            "version": sys.version,
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "packages": packages,
        "prepared_files": prepared_files,
        "selected_membership": {
            name: {
                "rows": len(frame),
                "domain_groups": int(frame["domain_group"].nunique()),
                "sha256": membership_sha256(frame),
            }
            for name, frame in frames.items()
        },
    }


@dataclass(frozen=True, slots=True)
class ReleaseLayout:
    """Paths for one staged generation and its immutable published locations."""

    generation_id: str
    created_at_utc: str
    result_root: Path
    checkpoint_root: Path
    staged_results: Path
    staged_checkpoints: Path
    final_results: Path
    final_checkpoints: Path

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> ReleaseLayout:
        identifier = generation_id(config)
        result_root = config.output_directory.resolve()
        checkpoint_root = config.checkpoint_directory.resolve()
        return cls(
            generation_id=identifier,
            created_at_utc=_utc_now(),
            result_root=result_root,
            checkpoint_root=checkpoint_root,
            staged_results=result_root / ".staging" / f"results-{identifier}",
            staged_checkpoints=checkpoint_root / ".staging" / f"checkpoints-{identifier}",
            final_results=result_root / "runs" / identifier,
            final_checkpoints=checkpoint_root / "releases" / identifier,
        )

    @property
    def pointer_path(self) -> Path:
        return self.checkpoint_root / "current.json"

    def prepare(self) -> None:
        """Create empty staging directories without touching any published release."""

        self.result_root.mkdir(parents=True, exist_ok=True)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        conflicts = (
            self.staged_results,
            self.staged_checkpoints,
            self.final_results,
            self.final_checkpoints,
        )
        existing = [str(path) for path in conflicts if path.exists()]
        if existing:
            raise FileExistsError(
                "generation is immutable and one or more paths already exist: "
                + ", ".join(existing)
            )
        self.staged_results.mkdir(parents=True)
        self.staged_checkpoints.mkdir(parents=True)

    def record_failure(self, exc: BaseException) -> None:
        """Leave an auditable failed staging generation; never update current.json."""

        payload = {
            "schema_version": 1,
            "generation_id": self.generation_id,
            "created_at_utc": self.created_at_utc,
            "failed_at_utc": _utc_now(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "published": False,
        }
        # Publication moves the two staging directories separately. If a move or
        # pointer write fails, keep the marker with every surviving generation
        # directory while leaving the old current.json untouched.
        for directory in (
            self.staged_results,
            self.staged_checkpoints,
            self.final_results,
            self.final_checkpoints,
        ):
            if directory.is_dir():
                with suppress(OSError):
                    save_json(payload, directory / "failure.json")

    def publish(self) -> dict[str, Any]:
        """Finalize both immutable directories, then atomically advance one pointer."""

        manifest = self.staged_checkpoints / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError("staged generation is missing manifest.json")
        self.final_results.parent.mkdir(parents=True, exist_ok=True)
        self.final_checkpoints.parent.mkdir(parents=True, exist_ok=True)
        os.replace(self.staged_results, self.final_results)
        os.replace(self.staged_checkpoints, self.final_checkpoints)
        result_relative = os.path.relpath(self.final_results, self.checkpoint_root)
        pointer = {
            "schema_version": 1,
            "generation_id": self.generation_id,
            "created_at_utc": self.created_at_utc,
            "published_at_utc": _utc_now(),
            "manifest": (Path("releases") / self.generation_id / "manifest.json").as_posix(),
            "results": Path(result_relative).as_posix(),
        }
        save_json(pointer, self.pointer_path)
        return pointer
