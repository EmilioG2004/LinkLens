#!/usr/bin/env python3
"""Clean PhiUSIIL and create reproducible domain-grouped data partitions.

AI attribution: This script was generated with OpenAI Codex and delegates all
substantive preprocessing to reusable modules under ``src/preprocessing``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import DatasetManager, DatasetSplitter, SplitConfig  # noqa: E402


def _discover_csv(raw_directory: Path) -> Path:
    candidates = sorted(raw_directory.rglob("*.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one CSV below {raw_directory}, found {len(candidates)}; "
            "pass --input explicitly"
        )
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--raw-directory", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer-max-length", type=int, default=200)
    args = parser.parse_args()

    source = args.input or _discover_csv(args.raw_directory)
    config = SplitConfig(random_seed=args.seed)
    manager = DatasetManager(
        DatasetSplitter(config), tokenizer_max_length=args.tokenizer_max_length
    )
    result = manager.prepare(source, args.output, max_rows=args.max_rows)
    print(
        f"Prepared {sum(len(part) for part in (result.splits.train, result.splits.validation, result.splits.test))} rows"
    )
    print(f"Summary: {result.summary_path}")


if __name__ == "__main__":
    main()
