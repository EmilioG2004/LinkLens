"""Synthetic host snapshots for the read-only KVM pilot preflight.

AI attribution: OpenAI Codex assisted with these tests.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deploy.kvm import preflight


@pytest.fixture
def host(monkeypatch):
    state = {
        "/proc/meminfo": "MemAvailable: 5242880 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB",
        "/sys/fs/cgroup/cgroup.controllers": "cpu io memory",
        "/sys/class/thermal/thermal_zone0/temp": "49500",
        "flags": "throttled=0x10000",  # historical warning only
        "disk": 42 * 1024,
        "kvm": True,
        "api": 12,
        "missing": None,
        "machine": "aarch64",
    }
    ticks = iter(["cpu 100 0 10 30 15 0 0 0 1 4", "cpu 150 0 20 60 25 0 0 0 55 2"])
    swaps = iter(["pswpin 8\npswpout 10", "pswpin 10\npswpout 11"])

    def read(path):
        if path == "/proc/stat":
            return next(ticks)
        if path == "/proc/vmstat":
            return next(swaps)
        return state[path]

    def command(*args):
        if args == ("/usr/bin/vcgencmd", "get_throttled"):
            return state["flags"]
        assert args[:-1] == ("/usr/bin/dpkg-query", "-W", "-f=${Status}")
        return "" if args[-1] == state["missing"] else "install ok installed"

    fake_os = SimpleNamespace(
        uname=lambda: SimpleNamespace(sysname="Linux", machine=state["machine"]),
        getuid=lambda: 1000,
        geteuid=lambda: 1000,
        sched_getaffinity=lambda _: {0, 1, 2, 3},
        access=lambda *_: True,
        R_OK=4,
        W_OK=2,
    )
    clock = SimpleNamespace(monotonic=iter([1, 2]).__next__, sleep=lambda _: None)
    monkeypatch.setattr(preflight, "os", fake_os)
    monkeypatch.setattr(preflight, "time", clock)
    monkeypatch.setattr(preflight, "_read", read)
    monkeypatch.setattr(preflight, "_command", command)
    monkeypatch.setattr(preflight, "_storage_free", lambda _: state["disk"])
    monkeypatch.setattr(Path, "is_char_device", lambda _: state["kvm"])
    monkeypatch.setattr(preflight, "_kvm_api", lambda: state["api"])
    monkeypatch.setattr(sys, "argv", ["-", "--storage", "/private/sensitive"])
    return state


def test_thresholds_allow_manual_review_only(host, capsys):
    assert preflight.main() == 0
    output = capsys.readouterr()
    assert not output.err and "/private" not in output.out
    report = json.loads(output.out)
    assert report["status"] == "review_required"
    assert any("service account" in item for item in report["manual_checks"])
    assert not report["blockers"]
    checks = report["checks"]
    assert checks["temperature_c"] == 49.5
    assert checks["power_or_thermal_warning_now"] is False
    assert checks["swap_free_mib"] == 1 and checks["swap_total_mib"] == 2
    assert checks["activity"] == {
        "sample_seconds": 1,
        "io_wait_percent": 10,
        "swap_in_pages_per_second": 2,
        "swap_out_pages_per_second": 1,
    }


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("machine", "x86_64", "ARM64"),
        ("api", 11, "KVM API"),
        ("kvm", False, "KVM API"),
        ("/sys/fs/cgroup/cgroup.controllers", "memory", "cpu control"),
        ("/sys/fs/cgroup/cgroup.controllers", "cpu", "memory control"),
        ("/proc/meminfo", "MemAvailable: 5242879 kB", "host reserve"),
        ("disk", 42 * 1024 - 1, "42 GiB"),
        ("disk", None, "42 GiB"),
        ("missing", "qemu-utils", "Debian QEMU"),
        ("flags", "throttled=0x4", "thermal warning"),
        ("flags", "unexpected output", "thermal warning"),
        ("/sys/class/thermal/thermal_zone0/temp", "", "temperature"),
    ],
)
def test_probe_blockers(host, key, value, reason, capsys):
    host[key] = value
    assert preflight.main() == 2
    output = capsys.readouterr()
    assert not output.err and "unexpected output" not in output.out
    report = json.loads(output.out)
    assert report["status"] == "blocked"
    assert len(report["blockers"]) == 1
    assert reason in report["blockers"][0]


@pytest.mark.parametrize("uid_method", ["getuid", "geteuid"])
def test_root_caller_cannot_prove_kvm_access(host, monkeypatch, uid_method):
    monkeypatch.setattr(preflight.os, uid_method, lambda: 0)
    monkeypatch.setattr(preflight, "_kvm_api", lambda: pytest.fail("unexpected device access"))
    report = preflight.collect(Path("/private"))
    assert report["status"] == "blocked"
    assert "non-root" in report["blockers"][0]
    assert report["checks"]["non_root_caller"] is False
    assert report["checks"]["kvm_access"] is False
    assert report["checks"]["kvm_api"] is None


def test_counter_reset_is_inconclusive(host, monkeypatch):
    samples = iter([(0, 0, 100, 0), (100, 10, 0, 0)])
    monkeypatch.setattr(preflight, "_sample", samples.__next__)
    report = preflight.collect(Path("/private"))
    assert report["checks"]["activity"] is None
    assert report["status"] == "blocked"


def test_unavailable_command_hides_diagnostics(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise OSError("private details")

    monkeypatch.setattr(preflight.subprocess, "run", fail)
    assert preflight._command("/usr/bin/vcgencmd", "get_throttled") == ""
    assert capsys.readouterr() == ("", "")
