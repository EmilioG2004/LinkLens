"""Offline checks for the ARM64 disk builder. AI assistance by OpenAI Codex."""

import hashlib
import json
import stat
import subprocess

import pytest

from deploy.kvm import prepare_image as image


@pytest.fixture
def source(tmp_path, monkeypatch):
    # Exercise all checks on small fixtures, without downloading or executing guest software.
    data = b"fixture"
    monkeypatch.setattr(image, "BASE_BYTES", len(data))
    monkeypatch.setattr(image, "BASE_SHA256", hashlib.sha256(data).hexdigest())
    folder = tmp_path / "inputs"
    folder.mkdir()
    (folder / image.BASE).write_bytes(data)
    (folder / "SHA256SUMS").write_text(f"{image.BASE_SHA256} *{image.BASE}\n")
    (folder / "SHA256SUMS.gpg").touch()
    (folder / "cloud.asc").touch()
    return folder


@pytest.fixture
def tools(monkeypatch):
    state = {
        "calls": [],
        "signature": f"[GNUPG:] VALIDSIG {image.SIGNER} 2026-12-14",
        "base": {"format": "qcow2"},
        "overlay": {
            "format": "qcow2",
            "virtual-size": image.DISK_BYTES,
            "backing-filename": image.BASE,
            "backing-filename-format": "qcow2",
        },
    }

    def run(folder, program, *args):
        state["calls"].append((program, *args))
        if program == "gpg":
            assert "--no-auto-key-retrieve" in args and "--homedir" in args
            if "--import" in args:
                return ""
            assert args[-3:] == ("--verify", "SHA256SUMS.gpg", "SHA256SUMS")
            return state["signature"]
        assert program == "qemu-img"
        if args[0] == "info":
            return json.dumps(state["base" if args[-1] == image.BASE else "overlay"])
        if args[0] == "create":
            assert args[1:] == (
                "-f",
                "qcow2",
                "-F",
                "qcow2",
                "-b",
                image.BASE,
                image.OVERLAY,
                str(20 * 2**30),
            )
            (folder / image.OVERLAY).write_bytes(b"fresh")
        else:
            assert args[0] == "check"
        return ""

    monkeypatch.setattr(image, "_run", run)
    return state


def test_build_checks_both_disks_and_never_reuses_guest(source, tmp_path, tools):
    output = tmp_path / "new"
    image.prepare(output, source)
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert stat.S_IMODE((output / image.BASE).stat().st_mode) == 0o400
    assert [args[-1] for args in tools["calls"] if args[1] == "check"] == [
        image.BASE,
        image.OVERLAY,
    ]
    (output / image.OVERLAY).write_bytes(b"active guest")
    with pytest.raises(FileExistsError):
        image.prepare(output, source)
    assert (output / image.OVERLAY).read_bytes() == b"active guest"


@pytest.mark.parametrize(
    "fault",
    [
        "wrong signer",
        "expired",
        "absent",
        "digest",
        "duplicate",
        "wrong architecture",
        "truncated",
        "tampered",
        "symlink",
    ],
)
def test_reject_before_disk_tool_and_clean_up(source, tmp_path, tools, fault):
    manifest = source / "SHA256SUMS"
    base = source / image.BASE
    if fault == "wrong signer":
        tools["signature"] = "[GNUPG:] VALIDSIG AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    elif fault == "expired":
        tools["signature"] += "\n[GNUPG:] EXPKEYSIG"
    elif fault == "absent":
        tools["signature"] = ""
    elif fault == "digest":
        manifest.write_text(f"{'a' * 64} *{image.BASE}\n")
    elif fault == "duplicate":
        manifest.write_text(manifest.read_text() * 2)
    elif fault == "wrong architecture":
        manifest.write_text(manifest.read_text().replace("arm64", "amd64"))
    elif fault == "truncated":
        base.write_bytes(b"x")
    elif fault == "tampered":
        base.write_bytes(b"Fixture")
    else:
        base.unlink()
        base.symlink_to(manifest)
    with pytest.raises(ValueError):
        image.prepare(tmp_path / "new", source)
    assert not (tmp_path / "new").exists()
    assert all(call[0] == "gpg" for call in tools["calls"])


@pytest.mark.parametrize(
    ("disk", "change"),
    [
        ("base", {"backing-filename": "foreign.img"}),
        ("base", {"dirty-flag": True}),
        ("overlay", {"virtual-size": 1}),
        ("overlay", {"backing-filename": "/absolute/" + image.BASE}),
        ("overlay", {"backing-filename-format": "raw"}),
    ],
)
def test_invalid_disk_chain_leaves_no_build(source, tmp_path, tools, disk, change):
    tools[disk].update(change)
    with pytest.raises(ValueError):
        image.prepare(tmp_path / "new", source)
    assert not (tmp_path / "new").exists()


def test_gpg_failure_propagates_before_reading_image(source, tmp_path, monkeypatch):
    def reject(directory, program, *args):
        assert program == "gpg"
        raise subprocess.CalledProcessError(1, program)

    monkeypatch.setattr(image, "_run", reject)
    with pytest.raises(subprocess.CalledProcessError):
        image.prepare(tmp_path / "new", source)
    assert not (tmp_path / "new").exists()
