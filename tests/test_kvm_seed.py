"""Offline seed and simulated guest checks. AI assistance by OpenAI Codex."""

import hashlib
import subprocess
import sys
from contextlib import closing
from io import BytesIO

import pytest

from deploy.kvm import build_seed


@pytest.fixture
def user_data():
    yaml = pytest.importorskip("yaml")
    raw = (build_seed.SEED / "user-data").read_text()
    assert raw.startswith("#cloud-config\n")
    return yaml.safe_load(raw)


def test_disposable_instance_without_accounts_keys_or_package_work(user_data):
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load((build_seed.SEED / "meta-data").read_text()) == {
        "instance-id": "iid-linklens-boot-v1",
        "local-hostname": "linklens-lab",
    }
    assert yaml.safe_load((build_seed.SEED / "network-config").read_text()) == {
        "version": 2,
        "ethernets": {},
    }
    assert user_data == {
        "users": [],
        "disable_root": True,
        "ssh_pwauth": False,
        "ssh_deletekeys": True,
        "ssh_genkeytypes": [],
        "ssh_publish_hostkeys": {"enabled": False},
        "package_update": False,
        "package_upgrade": False,
        "package_reboot_if_required": False,
        "runcmd": user_data["runcmd"],
    }


@pytest.mark.parametrize(
    ("arch", "interfaces", "ready"),
    [
        ("aarch64", ["lo"], True),
        ("x86_64", ["lo"], False),
        ("aarch64", ["lo", "eth0"], False),
        ("aarch64", ["eth0"], False),
        ("aarch64", [], False),
    ],
)
def test_first_boot_marker_requires_arm64_and_loopback_only(
    user_data, tmp_path, arch, interfaces, ready
):
    (script,) = user_data["runcmd"]
    for name in interfaces:
        (tmp_path / name).touch()
    # Substitute only the simulated guest environment. Never write to the host console.
    script = script.replace("$(uname -m)", arch).replace("/sys/class/net/", "./")
    script = script.replace("/dev/console", "./console")
    result = subprocess.run(["/bin/sh", "-c", script], cwd=tmp_path, check=False)
    assert (result.returncode == 0) is ready
    console = tmp_path / "console"
    if ready:
        assert console.read_text() == "LINKLENS_SEED_V1_ARM64_READY\n"
    else:
        assert not console.exists()


def test_cidata_is_reproducible_and_contains_only_the_three_nocloud_files(tmp_path, monkeypatch):
    pycdlib = pytest.importorskip("pycdlib")
    names = {"meta-data", "user-data", "network-config"}
    data = build_seed.build_iso()
    assert hashlib.sha256(data).hexdigest() == (
        "13d132f4aa6ea51f7ef052c199a60133a13a9a67551156f51ed26d7f16f7b517"
    )
    for name in names:
        (tmp_path / name).write_bytes((build_seed.SEED / name).read_bytes())
    (tmp_path / "unrelated").write_text("must stay out of the ISO")
    monkeypatch.setattr(build_seed, "SEED", tmp_path)
    assert build_seed.build_iso() == data
    with closing(pycdlib.PyCdlib()) as iso:
        iso.open_fp(BytesIO(data))
        assert iso.pvd.volume_identifier.rstrip() == b"CIDATA"
        ((root, dirs, files),) = iso.walk(rr_path="/")
        assert (root, dirs, set(files)) == ("/", [], names)
        for name in names:
            contents = BytesIO()
            iso.get_file_from_iso_fp(contents, rr_path=f"/{name}")
            assert contents.getvalue() == (tmp_path / name).read_bytes()


def test_cli_exclusive_create_and_checksum(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pycdlib")
    output = tmp_path / "seed.iso"
    monkeypatch.setattr(sys, "argv", ["build_seed", "--output", str(output)])
    build_seed.main()
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert capsys.readouterr().out == f"{digest}  {output}\n"
    output.write_bytes(b"existing image")
    with pytest.raises(SystemExit, match="2"):
        build_seed.main()
    assert output.read_bytes() == b"existing image"


def test_rejects_symlinked_seed_file(tmp_path, monkeypatch):
    pytest.importorskip("pycdlib")
    (tmp_path / "meta-data").symlink_to(build_seed.SEED / "meta-data")
    monkeypatch.setattr(build_seed, "SEED", tmp_path)
    with pytest.raises(ValueError, match="meta-data"):
        build_seed.build_iso()
