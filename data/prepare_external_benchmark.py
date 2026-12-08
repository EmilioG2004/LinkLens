"""Project URL strings and labels from a pinned PhreshPhish test export.

AI attribution: OpenAI Codex implemented this URL-only data preparation step.
Only dataset shard URLs are accessed. Dataset rows are never contacted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPOSITORY = "phreshphish/phreshphish"
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"
TEST_SHARDS = (0, 5, 10, 15, 20)
SAMPLE_SIZE = 5_000
SEED = 42


def read_columns(shard: int) -> pd.DataFrame:
    from fsspec import open as remote_open

    path = f"data/test-{shard:03}.parquet"
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{path}?download=true"
    with remote_open(url, "rb", block_size=128 * 1024, cache_type="none") as source:
        parquet = pq.ParquetFile(source)
        return parquet.read(columns=["url", "label", "date"]).to_pandas()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/phreshphish_urls.csv"))
    args = parser.parse_args()
    output = args.output
    provenance = output.with_suffix(".source.json")
    if output.exists() or provenance.exists():
        parser.error("Choose a new output name. The existing benchmark export is preserved.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        frame = pd.concat(pool.map(read_columns, TEST_SHARDS), ignore_index=True)
    sample = frame.sample(n=min(SAMPLE_SIZE, len(frame)), random_state=SEED).copy()
    labels = sample["label"].map({"benign": 0, "phish": 1})
    if labels.isna().any():
        raise ValueError("Unexpected class labels in the upstream test export.")
    sample["label"] = labels.astype(int)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as csv_file:
        sample[["url", "label"]].to_csv(csv_file, index=False)
    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "split": "test",
        "projection": ["url", "label", "date"],
        "shards": list(TEST_SHARDS),
        "seed": SEED,
        "label_mapping": {"benign": 0, "phish": 1},
        "eligible_rows": len(frame),
        "sample_rows": len(sample),
        "collection_dates": [str(sample["date"].min()), str(sample["date"].max())],
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    with provenance.open("x", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
        manifest_file.write("\n")
    print(f"Saved {len(sample):,} URL and label pairs from the pinned test export.")


if __name__ == "__main__":
    main()
