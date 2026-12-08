"""Leakage-resistant experiment data loading and deterministic subsetting.

AI assistance attribution: this module was generated with OpenAI Codex
assistance and must be reviewed by the submitting student.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = frozenset({"url", "label", "domain_group"})


@dataclass(frozen=True, slots=True)
class ExperimentFrames:
    """The immutable membership used by every model in one experiment."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def assert_valid(self, *, check_test_labels: bool = True) -> None:
        """Reject schema, label, emptiness, and cross-split domain leakage errors."""

        groups: dict[str, set[str]] = {}
        for name, frame in self.items():
            missing = REQUIRED_COLUMNS - set(frame.columns)
            if missing:
                raise ValueError(f"{name} is missing columns: {sorted(missing)}")
            if frame.empty:
                raise ValueError(f"{name} split is empty")
            if name != "test" or check_test_labels:
                if not set(frame["label"].unique()) <= {0, 1}:
                    raise ValueError(f"{name} labels must be binary")
                if frame["label"].nunique() != 2:
                    raise ValueError(f"{name} must contain both classes")
            groups[name] = set(frame["domain_group"].astype(str))
        if groups["train"] & groups["validation"]:
            raise ValueError("train and validation domain groups overlap")
        if groups["train"] & groups["test"]:
            raise ValueError("train and test domain groups overlap")
        if groups["validation"] & groups["test"]:
            raise ValueError("validation and test domain groups overlap")

    def items(self) -> tuple[tuple[str, pd.DataFrame], ...]:
        return (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        )

    def summary(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"domain_overlap": False}
        for name, frame in self.items():
            payload[name] = {
                "rows": int(len(frame)),
                "domain_groups": int(frame["domain_group"].nunique()),
                "phishing_rows": int(frame["label"].sum()),
                "legitimate_rows": int(len(frame) - frame["label"].sum()),
                "phishing_rate": float(frame["label"].mean()),
            }
        return payload


def stratified_subset(frame: pd.DataFrame, limit: int | None, *, seed: int) -> pd.DataFrame:
    """Sample a deterministic class-stratified subset without changing split identity."""

    if limit is None or limit >= len(frame):
        return frame.copy().reset_index(drop=True)
    if limit <= 1:
        raise ValueError("subset limit must permit both classes")
    counts = frame["label"].value_counts().sort_index()
    if set(counts.index) != {0, 1}:
        raise ValueError("stratified subsets require both binary classes")
    proportions = counts / counts.sum()
    allocation = np.floor(proportions * limit).astype(int)
    allocation[0] = max(1, int(allocation.get(0, 0)))
    allocation[1] = max(1, int(allocation.get(1, 0)))
    while int(allocation.sum()) < limit:
        label = int((proportions * limit - allocation).idxmax())
        allocation[label] += 1
    while int(allocation.sum()) > limit:
        candidates = [label for label in (0, 1) if allocation[label] > 1]
        allocation[candidates[-1]] -= 1

    pieces = [
        frame.loc[frame["label"] == label].sample(
            n=min(int(allocation[label]), int(counts[label])),
            random_state=seed + label,
            replace=False,
        )
        for label in (0, 1)
    ]
    subset = pd.concat(pieces, ignore_index=True)
    if len(subset) < limit:
        remaining = frame.drop(index=pd.Index(np.concatenate([piece.index for piece in pieces])))
        subset = pd.concat(
            [subset, remaining.sample(n=limit - len(subset), random_state=seed + 11)],
            ignore_index=True,
        )
    return subset.sample(frac=1.0, random_state=seed + 23).reset_index(drop=True)


def deterministic_subset(frame: pd.DataFrame, limit: int | None, *, seed: int) -> pd.DataFrame:
    """Sample rows reproducibly without inspecting labels (used for held-out test)."""

    if limit is None or limit >= len(frame):
        return frame.copy().reset_index(drop=True)
    if limit <= 0:
        raise ValueError("subset limit must be positive")
    return frame.sample(n=limit, random_state=seed, replace=False).reset_index(drop=True)


def load_experiment_frames(
    directory: str | Path,
    *,
    train_limit: int | None,
    validation_limit: int | None,
    test_limit: int | None,
    seed: int,
) -> ExperimentFrames:
    """Load persisted splits and freeze one shared membership for every model."""

    root = Path(directory)
    paths = {
        "train": root / "train.csv",
        "validation": root / "validation.csv",
        "test": root / "test.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"prepared split files are missing: {missing}")
    frames = ExperimentFrames(
        train=stratified_subset(pd.read_csv(paths["train"]), train_limit, seed=seed),
        validation=stratified_subset(
            pd.read_csv(paths["validation"]), validation_limit, seed=seed + 100
        ),
        # Test membership must not depend on held-out labels. A seeded row sample
        # preserves the upstream domain-disjoint partition without label peeking.
        test=deterministic_subset(pd.read_csv(paths["test"]), test_limit, seed=seed + 200),
    )
    frames.assert_valid(check_test_labels=False)
    return frames
