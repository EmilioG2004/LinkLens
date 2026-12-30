"""Read-only Linux KVM pilot preflight, including when piped to python3 -.

AI attribution: OpenAI Codex assisted with the preflight and its synthetic tests.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

GUEST_DISK_GIB = 20
FREE_DISK_RESERVE_GIB = 20
BASE_AND_METADATA_GIB = 2
MIN_DISK_GIB = GUEST_DISK_GIB + FREE_DISK_RESERVE_GIB + BASE_AND_METADATA_GIB
QEMU_MAX_MIB = 3072
FREE_RAM_RESERVE_MIB = 2048
PACKAGES = ("qemu-system-arm", "qemu-utils", "qemu-efi-aarch64")


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _command(*args: str) -> str:
    """Run only fixed local queries. Never return subprocess diagnostics."""
    try:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, timeout=3, check=True
        )
        return result.stdout.decode("ascii").strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def _kvm_api() -> int | None:
    import fcntl

    try:
        with open("/dev/kvm", "rb", buffering=0) as device:
            return fcntl.ioctl(device, 0xAE00, 0)  # KVM_GET_API_VERSION, no VM created
    except OSError:
        return None


def _counters(path: str) -> dict[str, int]:
    result = {}
    for line in _read(path).splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            result[parts[0].rstrip(":")] = int(parts[1])
    return result


def _sample() -> tuple[int, int, int, int] | None:
    # The first eight aggregate CPU fields exclude the already-accounted guest ticks.
    cpu = _read("/proc/stat").partition("\n")[0].split()
    swaps = _counters("/proc/vmstat")
    if len(cpu) < 9 or cpu[0] != "cpu" or not all(v.isdigit() for v in cpu[1:9]):
        return None
    if not {"pswpin", "pswpout"} <= swaps.keys():
        return None
    return sum(map(int, cpu[1:9])), int(cpu[5]), swaps["pswpin"], swaps["pswpout"]


def _activity() -> dict | None:
    before = _sample()
    start = time.monotonic()
    time.sleep(1)
    after = _sample()
    elapsed = time.monotonic() - start
    if not before or not after or elapsed <= 0:
        return None
    ticks, wait, incoming, outgoing = [b - a for a, b in zip(before, after, strict=True)]
    if ticks <= 0 or not 0 <= wait <= ticks or min(incoming, outgoing) < 0:
        return None
    return {
        "sample_seconds": round(elapsed, 3),
        "io_wait_percent": round(100 * wait / ticks, 2),
        "swap_in_pages_per_second": round(incoming / elapsed, 2),
        "swap_out_pages_per_second": round(outgoing / elapsed, 2),
    }


def _storage_free(storage: Path) -> int | None:
    try:
        return shutil.disk_usage(storage).free // (2**20) if storage.is_dir() else None
    except OSError:
        return None


def collect(storage: Path) -> dict:
    host = os.uname()
    cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    controllers = _read("/sys/fs/cgroup/cgroup.controllers").split()
    mem = _counters("/proc/meminfo")
    available = mem["MemAvailable"] // 1024 if "MemAvailable" in mem else None
    free = _storage_free(storage)
    temperature = _read("/sys/class/thermal/thermal_zone0/temp")
    flags = _command("/usr/bin/vcgencmd", "get_throttled")
    try:
        throttle = (
            int(flags.removeprefix("throttled="), 16) if flags.startswith("throttled=0x") else None
        )
    except ValueError:
        throttle = None
    try:
        kvm_device = Path("/dev/kvm").is_char_device()
    except OSError:
        kvm_device = False
    non_root = os.getuid() != 0 and os.geteuid() != 0
    kvm_access = non_root and kvm_device and os.access("/dev/kvm", os.R_OK | os.W_OK)
    packages = {
        name: _command("/usr/bin/dpkg-query", "-W", "-f=${Status}", name) == "install ok installed"
        for name in PACKAGES
    }
    checks = {
        "linux_arm64": host.sysname == "Linux" and host.machine in {"arm64", "aarch64"},
        "logical_cpus_available": cpu_count,
        "non_root_caller": non_root,
        "kvm_device": kvm_device,
        "kvm_access": kvm_access,
        "kvm_api": _kvm_api() if kvm_access else None,
        "cgroup_v2_cpu": "cpu" in controllers,
        "cgroup_v2_memory": "memory" in controllers,
        "ram_available_mib": available,
        "swap_total_mib": mem["SwapTotal"] // 1024 if "SwapTotal" in mem else None,
        "swap_free_mib": mem["SwapFree"] // 1024 if "SwapFree" in mem else None,
        "disk_free_mib": free,
        "temperature_c": int(temperature) / 1000 if temperature.isdigit() else None,
        "power_or_thermal_warning_now": bool(throttle & 0xF) if throttle is not None else None,
        "packages": packages,
        "activity": _activity(),
    }
    blockers = []
    if not checks["linux_arm64"] or (cpu_count or 0) < 2:
        blockers.append("Verify a Linux ARM64 host with at least two available logical CPUs.")
    if not non_root:
        blockers.append("Repeat the KVM check as a non-root caller.")
    elif not kvm_access or checks["kvm_api"] != 12:
        blockers.append("Verify KVM API 12 and access from the intended unprivileged account.")
    for resource in ("cpu", "memory"):
        if not checks[f"cgroup_v2_{resource}"]:
            blockers.append(f"Review unavailable cgroup v2 {resource} control before shared use.")
    if (available or 0) < QEMU_MAX_MIB + FREE_RAM_RESERVE_MIB:
        blockers.append("Verify capacity for a 3 GiB service ceiling plus 2 GiB host reserve.")
    if (free or 0) < MIN_DISK_GIB * 1024:
        blockers.append(f"Verify a storage directory with at least {MIN_DISK_GIB} GiB available.")
    if checks["power_or_thermal_warning_now"] is not False or checks["temperature_c"] is None:
        blockers.append("Verify current host temperature and clear any power or thermal warning.")
    if not all(packages.values()):
        blockers.append("Review missing or unverified Debian QEMU packages before installation.")
    if checks["activity"] is None:
        blockers.append("Repeat the I/O wait and swap activity sample.")
    return {
        "status": "blocked" if blockers else "review_required",
        "checks": checks,
        "blockers": blockers,
        "manual_checks": [
            "Recheck KVM access and API version as the intended unprivileged service account.",
            "Record application health, restart counts, latency and a database-backed read.",
            "Review sustained pressure, effective service limits and space for images, logs and backups.",
            "Verify restoration, alternate access, owner approval and stop conditions.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage", type=Path, default=Path("/var/lib"), help="Existing VM storage directory"
    )
    report = collect(parser.parse_args().storage)
    print(json.dumps(report, indent=2))
    return 2 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
