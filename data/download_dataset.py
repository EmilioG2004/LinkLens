#!/usr/bin/env python3
"""Download the UCI PhiUSIIL archive without accessing any listed URLs.

AI attribution: This script was generated with OpenAI Codex. It contacts only
the official UCI archive URL and never visits, resolves, or retrieves any URL
contained inside the phishing dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
)
ARCHIVE_NAME = "phiusiil_phishing_url_dataset.zip"
ARCHIVE_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(path: Path, expected_sha256: str) -> None:
    if not zipfile.is_zipfile(path):
        raise ValueError("PhiUSIIL archive is not a valid ZIP file.")
    if sha256(path) != expected_sha256:
        raise ValueError("PhiUSIIL archive SHA-256 differs from the expected release.")


def download(
    destination: Path, *, force: bool = False, expected_sha256: str = ARCHIVE_SHA256
) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / ARCHIVE_NAME
    if archive.exists() and not force:
        _verify_archive(archive, expected_sha256)
        return archive
    request = Request(DATASET_URL, headers={"User-Agent": "LinkLens/1.0 academic-project"})
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, temporary)
        _verify_archive(temporary_path, expected_sha256)
        temporary_path.replace(archive)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return archive


def safe_extract(archive: Path, destination: Path) -> list[str]:
    """Extract a ZIP after rejecting absolute paths and path traversal."""

    destination = destination.resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"unsafe archive member: {member.filename}")
            if not member.is_dir():
                extracted.append(member.filename)
        bundle.extractall(destination)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument(
        "--expected-sha256",
        default=ARCHIVE_SHA256,
        help="Use an independently verified digest for an intentional dataset revision.",
    )
    args = parser.parse_args()

    archive = download(args.output, force=args.force, expected_sha256=args.expected_sha256)
    members = [] if args.no_extract else safe_extract(archive, args.output)
    manifest = {
        "dataset": "PhiUSIIL Phishing URL Dataset",
        "uci_dataset_id": 967,
        "source_url": DATASET_URL,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "sha256": sha256(archive),
        "extracted_members": members,
    }
    manifest_path = args.output / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Archive: {archive}")
    print(f"SHA-256: {manifest['sha256']}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
