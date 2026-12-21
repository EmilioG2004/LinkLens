"""Recheck historical label and overlap evidence offline without opening reserved shards.

AI attribution: OpenAI Codex assisted with this aggregate-only inventory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from data.download_dataset import ARCHIVE_NAME, ARCHIVE_SHA256, sha256
from src.experiments.data import load_experiment_frames
from src.experiments.robustness_data import load_external_holdout, load_external_provenance
from src.preprocessing import clean_phiusiil_frame, parse_url


def _root_keys(urls: pd.Series) -> pd.Series:
    """Pair explicit bare roots with their slash form without changing model inputs."""
    bare = urls.str.fullmatch(r"https?://[^/?#]+", case=False)
    return urls.mask(bare, urls + "/")


def overlap_counts(uci: pd.DataFrame, external: pd.DataFrame) -> dict[str, int]:
    """Count overlap at different levels before applying the historical domain filter."""
    combined = pd.concat([uci, external], ignore_index=True)
    hosts = combined.url.map(lambda url: parse_url(url).hostname.rstrip("."))
    labels_per_host = combined.groupby(hosts).label.nunique()
    mixed = labels_per_host[labels_per_host > 1].index
    uci_roots = _root_keys(uci.url)
    root_groups = uci.groupby(uci_roots).label
    overlap = external.domain_group.isin(uci.domain_group)
    return {
        "external_exact_matches": int(external.url.isin(uci.url).sum()),
        "external_matches_after_root_pairing": int(_root_keys(external.url).isin(uci_roots).sum()),
        "external_shared_domain_rows": int(overlap.sum()),
        "shared_domain_groups": int(external.loc[overlap, "domain_group"].nunique()),
        "uci_repeated_root_groups": int((root_groups.size() > 1).sum()),
        "uci_conflicting_root_groups": int((root_groups.nunique() > 1).sum()),
        "distinct_hosts": len(labels_per_host),
        "mixed_hosts": len(mixed),
        "rows_on_mixed_hosts": int(hosts.isin(mixed).sum()),
    }


def check_reservation(plan: dict, provenance: dict) -> None:
    """At the pinned revision the publisher lists 21 test files, numbered 000–020."""
    for key in ("repository", "revision"):
        if plan[key] != provenance[key]:
            raise ValueError("Reservation and frozen source differ")
    old = plan["quarantined_test_shards"]
    reserved = plan["reserved_test_shards"]
    if sorted(old) != sorted(provenance["shards"]) or sorted(old + reserved) != list(range(21)):
        raise ValueError("Test shards must be exhaustive, disjoint and preserve the old exclusion")


def audit(root: Path) -> dict:
    """Verify the full prepared splits and published external cohort, without rescoring."""
    data = root / "data"
    raw = data / "raw"
    archive = raw / ARCHIVE_NAME
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected UCI revision")
    uci = clean_phiusiil_frame(pd.read_csv(archive, usecols=["URL", "label"]))
    frames = load_experiment_frames(
        data / "processed", train_limit=None, validation_limit=None, test_limit=None, seed=42
    )
    frames.assert_valid()
    prepared = pd.concat([frame for _, frame in frames.items()], ignore_index=True)
    expected = uci.set_index("url").sort_index()
    observed = prepared.astype({"label": uci.label.dtype}).set_index("url").sort_index()
    if not expected.equals(observed):
        raise ValueError("Prepared rows differ from cleaned UCI archive")

    frozen = json.loads((root / "results/robustness_audit.json").read_text())["external_holdout"]
    csv = raw / "phreshphish_urls.csv"
    source = load_external_provenance(csv.with_suffix(".source.json"), external_csv=csv)
    if source != frozen["provenance"]:
        raise ValueError("External projection differs from frozen benchmark")
    plan = json.loads((data / "evaluation_reservation.json").read_text())
    check_reservation(plan, source)
    external, _ = load_external_holdout(csv, excluded_domain_groups=set())
    _, cohort = load_external_holdout(csv, excluded_domain_groups=set(uci.domain_group))
    if cohort != frozen["cohort"]:
        raise ValueError("External cohort differs from published audit")
    return {
        "prepared": frames.summary(),
        "historical_overlap": overlap_counts(uci, external),
        "frozen_external_cohort": cohort,
        "reserved_test_shard_count": len(plan["reserved_test_shards"]),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[1]), indent=2))
