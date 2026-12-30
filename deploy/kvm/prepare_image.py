"""Verify a pinned Ubuntu ARM64 image and build a fresh, unbooted qcow2 overlay.

AI attribution: OpenAI Codex assisted with the provisioning CLI and tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

RELEASE = "https://cloud-images.ubuntu.com/releases/noble/release-20261213"
SIGNER = "D2EB44626FDDC30B513D5BB71A5D6C4C7DB87C81"
KEY_URL = f"https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x{SIGNER}"
BASE = "ubuntu-24.04-server-cloudimg-arm64.img"
BASE_SHA256 = "ea34206e23c020547e9545654f3ac9369bfd6e02b5d29e0686b143a14cbe73a7"
BASE_BYTES = 604539392
OVERLAY = "guest.qcow2"
DISK_BYTES = 20 * 2**30


def _run(directory: Path, *args: str) -> str:
    return subprocess.run(
        args,
        cwd=directory,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    ).stdout


def _fetch(directory: Path, name: str, source: Path | None) -> None:
    if source is not None:
        if not (source / name).is_file() or (source / name).is_symlink():
            raise ValueError(f"Expected a regular file for {name}")
        shutil.copyfile(source / name, directory / name)
        return
    url = KEY_URL if name == "cloud.asc" else f"{RELEASE}/{name}"
    _run(
        directory,
        "curl",
        "--disable",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--retry",
        "2",
        "--output",
        name,
        url,
    )


def verify_manifest(directory: Path) -> None:
    """Require a valid signature by the pinned key before reading any digest."""
    with tempfile.TemporaryDirectory() as keyring:
        gpg = (
            "gpg",
            "--no-options",
            "--batch",
            "--no-autostart",
            "--homedir",
            keyring,
            "--no-auto-key-retrieve",
        )
        _run(directory, *gpg, "--import", "cloud.asc")
        status = _run(
            directory, *gpg, "--status-fd", "1", "--verify", "SHA256SUMS.gpg", "SHA256SUMS"
        )
    signers = []
    for line in status.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0] != "[GNUPG:]":
            continue
        if fields[1] in {"EXPSIG", "EXPKEYSIG", "REVKEYSIG", "BADSIG", "ERRSIG"}:
            raise ValueError("Invalid or expired manifest signature or key")
        if fields[1] == "VALIDSIG" and len(fields) >= 3:
            signers.append(fields[2])
    if signers != [SIGNER]:
        raise ValueError("Expected exactly one signature from the pinned cloud image signer")

    lines = (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    entries = [line for line in lines if line.endswith((f" *{BASE}", f"  {BASE}"))]
    if entries != [f"{BASE_SHA256} *{BASE}"]:
        raise ValueError("Signed manifest does not match the single pinned ARM64 image entry")


def verify_base(base: Path) -> None:
    with base.open("rb") as stream:
        if (
            base.stat().st_size != BASE_BYTES
            or hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA256
        ):
            raise ValueError("The base image failed the pinned size or SHA-256 check")


def _inspect(directory: Path, name: str) -> dict:
    details = json.loads(_run(directory, "qemu-img", "info", "--output=json", "-f", "qcow2", name))
    if details.get("format") != "qcow2" or details.get("dirty-flag"):
        raise ValueError(f"Unexpected disk format or dirty state for {name}")
    _run(directory, "qemu-img", "check", "-f", "qcow2", name)
    return details


def prepare(output: Path, source: Path | None) -> None:
    # Only clean up a directory that this call created. Never reuse a guest disk.
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        for name in ("cloud.asc", "SHA256SUMS.gpg", "SHA256SUMS"):
            _fetch(output, name, source)
        verify_manifest(output)
        _fetch(output, BASE, source)
        base = output / BASE
        base.chmod(0o400)
        verify_base(base)
        if "backing-filename" in _inspect(output, BASE):
            raise ValueError("Base image must be self-contained")
        _run(
            output,
            "qemu-img",
            "create",
            "-f",
            "qcow2",
            "-F",
            "qcow2",
            "-b",
            BASE,
            OVERLAY,
            str(DISK_BYTES),
        )
        overlay = _inspect(output, OVERLAY)
        if (
            overlay.get("virtual-size") != DISK_BYTES
            or overlay.get("backing-filename") != BASE
            or overlay.get("backing-filename-format") != "qcow2"
        ):
            raise ValueError("Unexpected overlay size or backing chain")
        verify_base(base)
    except (OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt):
        shutil.rmtree(output)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="New private build directory")
    parser.add_argument(
        "--source", type=Path, help="Reuse local signed inputs without network access"
    )
    args = parser.parse_args()
    try:
        prepare(args.output, args.source)
    except subprocess.CalledProcessError as exc:
        parser.error(f"{exc.cmd[0]} failed ({exc.returncode}): {exc.stderr.strip()}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(f"Verified {BASE_SHA256}  {BASE}")
    print(f"Checked {args.output / OVERLAY} (20 GiB virtual capacity)")


if __name__ == "__main__":
    main()
