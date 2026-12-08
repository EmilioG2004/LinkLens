"""Deterministic, registrable-domain-grouped dataset splitting.

AI attribution: This file was generated with OpenAI Codex. Its repeated greedy
search balances rows and both classes while making domain leakage impossible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    search_trials: int = 12

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(ratio <= 0 for ratio in ratios):
            raise ValueError("all split ratios must be positive")
        if not np.isclose(sum(ratios), 1.0):
            raise ValueError("split ratios must sum to 1.0")
        if self.search_trials <= 0:
            raise ValueError("search_trials must be positive")


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def assert_domain_disjoint(self) -> None:
        groups = {
            "train": set(self.train["domain_group"]),
            "validation": set(self.validation["domain_group"]),
            "test": set(self.test["domain_group"]),
        }
        if groups["train"] & groups["validation"]:
            raise AssertionError("train and validation domains overlap")
        if groups["train"] & groups["test"]:
            raise AssertionError("train and test domains overlap")
        if groups["validation"] & groups["test"]:
            raise AssertionError("validation and test domains overlap")

    def summary(self) -> dict[str, Any]:
        total = len(self.train) + len(self.validation) + len(self.test)
        payload: dict[str, Any] = {"total_rows": total, "domain_overlap": False}
        for name, frame in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            positive = int(frame["label"].sum())
            payload[name] = {
                "rows": int(len(frame)),
                "ratio": float(len(frame) / total) if total else 0.0,
                "domain_groups": int(frame["domain_group"].nunique()),
                "phishing_rows": positive,
                "legitimate_rows": int(len(frame) - positive),
                "phishing_rate": float(positive / len(frame)) if len(frame) else 0.0,
            }
        return payload


class DatasetSplitter:
    """Assign complete domain groups to balanced train/validation/test splits."""

    _NAMES = ("train", "validation", "test")

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config or SplitConfig()

    def split(self, frame: pd.DataFrame) -> DatasetSplits:
        required = {"url", "label", "domain_group"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"dataset is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError("cannot split an empty dataset")
        labels = set(frame["label"].unique())
        if not labels <= {0, 1}:
            raise ValueError("labels must use internal binary mapping {0, 1}")

        group_stats = (
            frame.groupby("domain_group", sort=True)["label"]
            .agg(rows="size", positives="sum")
            .reset_index()
        )
        if len(group_stats) < 3:
            raise ValueError("at least three registrable-domain groups are required")
        assignments = self._best_assignment(group_stats)
        partition = frame["domain_group"].map(assignments)
        if partition.isna().any():
            raise AssertionError("not every domain group received a partition")

        splits = DatasetSplits(
            train=frame.loc[partition == "train"]
            .sample(frac=1.0, random_state=self.config.random_seed)
            .reset_index(drop=True),
            validation=frame.loc[partition == "validation"]
            .sample(frac=1.0, random_state=self.config.random_seed + 1)
            .reset_index(drop=True),
            test=frame.loc[partition == "test"]
            .sample(frac=1.0, random_state=self.config.random_seed + 2)
            .reset_index(drop=True),
        )
        if any(part.empty for part in (splits.train, splits.validation, splits.test)):
            raise AssertionError("group assignment produced an empty partition")
        splits.assert_domain_disjoint()
        return splits

    def _best_assignment(self, stats: pd.DataFrame) -> dict[str, str]:
        ratios = np.asarray(
            [
                self.config.train_ratio,
                self.config.validation_ratio,
                self.config.test_ratio,
            ],
            dtype=np.float64,
        )
        totals = np.asarray([stats["rows"].sum(), stats["positives"].sum()], dtype=np.float64)
        totals = np.concatenate([totals, [totals[0] - totals[1]]])
        targets = ratios[:, None] * totals[None, :]
        best_score = float("inf")
        best_assignment: dict[str, str] | None = None

        for trial in range(self.config.search_trials):
            rng = np.random.default_rng(self.config.random_seed + trial)
            working = stats.copy()
            working["jitter"] = rng.random(len(working))
            working = working.sort_values(
                ["rows", "jitter"], ascending=[False, True], kind="stable"
            )
            observed = np.zeros((3, 3), dtype=np.float64)
            assignment: dict[str, str] = {}

            rows = list(working.itertuples(index=False))
            for position, group in enumerate(rows):
                vector = np.asarray(
                    [group.rows, group.positives, group.rows - group.positives],
                    dtype=np.float64,
                )
                empty = [index for index in range(3) if observed[index, 0] == 0]
                remaining = len(rows) - position
                candidates = empty if remaining <= len(empty) else list(range(3))
                candidate_scores: list[tuple[float, float, int]] = []
                for index in candidates:
                    proposed = observed.copy()
                    proposed[index] += vector
                    normalized_error = (proposed - targets) / np.maximum(targets, 1.0)
                    score = float(
                        np.square(normalized_error[:, 0]).sum()
                        + 0.5 * np.square(normalized_error[:, 1:]).sum()
                    )
                    candidate_scores.append((score, float(rng.random()), index))
                selected = min(candidate_scores)[2]
                observed[selected] += vector
                assignment[str(group.domain_group)] = self._NAMES[selected]

            final_error = (observed - targets) / np.maximum(targets, 1.0)
            final_score = float(
                np.square(final_error[:, 0]).sum() + 0.5 * np.square(final_error[:, 1:]).sum()
            )
            if final_score < best_score:
                best_score = final_score
                best_assignment = assignment

        if best_assignment is None:  # pragma: no cover - guarded by config validation
            raise AssertionError("split search did not produce an assignment")
        return best_assignment
