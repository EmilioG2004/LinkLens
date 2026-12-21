# Data

LinkLens uses the [UCI PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil-phishing-url-dataset) (UCI dataset 967, DOI `10.24432/C5B90W`). UCI lists the dataset under CC BY 4.0. The repository does not need to contain the large raw archive; acquisition and preparation are reproducible.

```bash
python data/download_dataset.py
python data/prepare_dataset.py
```

For a faster development experiment, use a fixed-seed subset:

```bash
python data/prepare_dataset.py --max-rows 20000 --seed 42
```

The download script contacts only the official UCI archive. It never visits, resolves, or retrieves the suspicious URLs contained in the dataset. It records the archive SHA-256 and source in `data/raw/download_manifest.json`.

Preparation performs the following auditable steps:

1. Detect the raw URL and label columns.
2. Preserve the documented source mapping (`1 = legitimate`, `0 = phishing`) while converting to LinkLens's internal mapping (`1 = phishing`).
3. Remove missing/malformed URLs, invalid labels, exact duplicates, and every occurrence of an exact URL with conflicting labels.
4. Derive registrable domains with an offline public-suffix parser.
5. assign whole domain groups to approximately 70% train, 15% validation, and 15% test partitions while balancing both classes.
6. Verify that domain groups are disjoint.
7. Fit the character vocabulary only on training URLs.

The generated `data/processed/preprocessing_summary.json` is the machine-readable record of cleaning counts, class distributions, actual ratios, seed, grouping validation, and label semantics.

## Independent URL-only benchmark

`prepare_external_benchmark.py` samples 5,000 rows without using class labels for selection from five pinned PhreshPhish test shards. The script reads the URL, label, and date columns via HTTP range requests to the dataset host. The local CSV contains only URLs and binary labels, and its adjacent source manifest records revision, shards, seed, dates, and SHA-256. The external audit scores URL strings locally and excludes overlapping registrable domains from all prepared PhiUSIIL partitions. See the reproduction steps in [SETUP.md](../SETUP.md) and the [PhreshPhish dataset card](https://huggingface.co/datasets/phreshphish/phreshphish).

## Pilot evaluation

Run `python -m data.audit_inventory` with both historical datasets prepared. It checks provenance, label conversion, domain overlap and the [test shard reservation](evaluation_reservation.json) offline. The [evaluation plan](../docs/EVALUATION_PLAN.md) explains which claims the available labels support.
