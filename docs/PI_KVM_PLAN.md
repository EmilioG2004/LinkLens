# Option C · A KVM guest on the Raspberry Pi 5

**[M0.5](https://github.com/EmilioG2004/LinkLens/milestone/3) is in progress.** Can one always-on ARM64 guest run the LinkLens scorer and a test resolver without degrading the existing API or PostgreSQL? The owner selected offline preparation and a supervised maintenance window for the first boot. Client access and persistent operation need separate review. No VM has been deployed.

The Pi returned [KVM API version 12](https://docs.kernel.org/virt/kvm/api.html) during the earlier host check. That confirms access to the kernel interface. We still need to boot a guest and verify hardware acceleration. The [native benchmark](ARM64_FEASIBILITY.md) supplies the comparison point. It measured 0.998 ms p95 across 600 warm requests and 414.11 MiB peak process RSS with the full model bundle. There was no local resolver for a paired DNS test.

## Current evidence · 2026-12-30

The [read-only snapshot](../results/pi_kvm_preflight.json) returned **blocked**. Both the API and PostgreSQL reported healthy with zero restarts. A third container was running with the same cumulative restart count of four at both checks. This baseline uses container state only. Database-backed read latency and sustained host pressure remain unknown.

| Check | Observation | Implication |
|---|---|---|
| KVM | API 12 accessible as a non-root caller | Repeat as the dedicated account once it exists. |
| Host capacity | 7,376 MiB available RAM and 100,722 MiB free in the candidate storage filesystem | Passes the initial capacity screen. Storage limits and recovery space still need review. |
| Activity | 50.15 °C, no current power or thermal flags, no swap activity or I/O wait during a one-second sample | Repeat during normal load before drawing conclusions. |
| Controllers and packages | CPU available, memory unavailable. The three proposed QEMU packages were unconfirmed by the package check. | Defer guest startup until memory enforcement works and the package transaction is reviewed. |
| [Offline guest build](../deploy/kvm/README.md) | Signed base verified, 20 GiB overlay checked, seed reproduced and fresh virtual disks compared | Keep generated media local. Guest boot and acceleration still require a live trial. |

### Maintenance and recovery review

1. Check the current backup and restoration procedure for the existing services. Confirm local access with a working console or another way to restore the boot media independently of the VPN. Agree on downtime and the stop conditions below. Recheck normal service health and restart counts.
2. Verify the active boot file and kernel version locally. The running kernel included `cgroup_disable=memory` while the inspected boot file had neither an explicit disable nor an enable. [Raspberry Pi firmware can modify the command line](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-the-kernel-command-line). Keep the original file and recovery instructions available off the Pi.
3. **Proposed change for the window only.** On a supported [Raspberry Pi kernel](https://github.com/raspberrypi/linux/issues/6980), review appending `cgroup_enable=memory` to the active single-line command line. Preserve every other setting. Reboot with local recovery available. Check the effective memory controller and verify the existing workloads before installing anything. If the system fails to return or health regresses, restore the saved boot file locally and recheck after reboot.
4. If memory control remains unavailable, stop and review the host choice. Otherwise review package additions, removals and restarts before installation. Verify effective CPU and memory limits for the dedicated service before admitting any guest workload. Require a separate approved application probe before the contention test.

## Proposed layout

```text
Raspberry Pi 5 · existing Debian host
├── Existing application, database and tunnel · unchanged
└── Dedicated unprivileged QEMU process · KVM acceleration
    └── Ubuntu Server ARM64 guest
        ├── Pi-hole · test DNS and its own data volume
        ├── Read-only observer · later, after consent and source checks
        └── LinkLens · separate private HTTPS scorer and model files
```

Use **one guest** initially to keep the OS overhead low and test contention directly. Two guests would allow separate kernel upgrades and reboots but would consume more memory and still share the Pi. A single guest failure takes down both pilot services. The host and household must retain their existing DNS path.

| Resource | Proposed starting value | Verification |
|---|---|---|
| CPU | 2 vCPUs, with a host service quota of 150% | The quota allows 1.5 CPU cores of time across QEMU threads. Check actual host CPU and request latency under load. |
| Memory | 2 GiB fixed guest RAM, no ballooning | Budget overhead separately. Trial a 2.5 GiB soft limit and a 3 GiB hard limit on the entire QEMU service once enforceable. Verify effective limits and pressure before persistent use. |
| Storage | 20 GiB qcow2 guest disk on dedicated storage or a bounded directory | Account for the base image, overlay, logs and backups. Preserve at least 20 GiB free on any filesystem shared with existing services. Do not share application volumes. |
| Networking | No virtual NIC on first boot, private serial console | Confirm the guest has only loopback. No new host listeners, DNS service, bridge, route or DHCP changes. |
| Guest services | Separate Compose projects, volumes and credentials | Start Pi-hole at 0.5 CPU and 512 MiB. Trial one scoring worker at 1 CPU and 768 MiB. Verify remaining guest headroom and adjust only after measurement. |

**Memory is the first decision.** Guest RAM excludes QEMU and other host overhead. The guest can enforce its own container limits independently of the host. Check both layers. If the host memory controller is disabled, [systemd memory limits](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html) cannot provide the intended protection. Prefer a planned maintenance window with local recovery access before sustained load. If downtime is unacceptable, use the [Mac VM alternative](DEPLOYMENT_PLAN.md) or another device. Do not change boot settings through the only remote connection.

## Work sequence

Estimates cover **12–18 hands-on hours** in addition to M1 service implementation. They exclude maintenance scheduling, a 24-hour observation period and obtaining an independent LAN test client.

The [host review](https://github.com/EmilioG2004/LinkLens/issues/31) and [offline build](https://github.com/EmilioG2004/LinkLens/issues/32) can proceed independently. Both precede the [boot proof](https://github.com/EmilioG2004/LinkLens/issues/33), [offline service trial](https://github.com/EmilioG2004/LinkLens/issues/34), [contention and recovery test](https://github.com/EmilioG2004/LinkLens/issues/35) and [limited client pilot](https://github.com/EmilioG2004/LinkLens/issues/36).

| Phase | Work | Exit condition |
|---|---|---|
| 1 · Baseline, 1–2 h | Capture normal host health, available memory, swap activity, storage, I/O wait, thermal state, application latency and a database-backed read. Verify backups, restoration steps and alternate access. | Owner accepts the workload and stop conditions. Record any required maintenance separately. |
| 2 · Reproducible image, 2–3 h | Prepare a verified [Ubuntu 24.04 LTS ARM64 cloud image](https://cloud-images.ubuntu.com/releases/24.04/release/) with a read-only base, separate writable overlay and private UEFI variables. Seed [cloud-init NoCloud](https://cloudinit.readthedocs.io/en/latest/reference/datasources/nocloud.html) locally. Include a serial boot report. Keep credentials outside version control. | Record the image digest, seed version and steps to rebuild the disk off the Pi. |
| 3 · Boot proof, 2–3 h | Review the package transaction. Use Debian's [ARM system emulator](https://packages.debian.org/trixie/qemu-system-arm), [ARM UEFI](https://packages.debian.org/trixie/qemu-efi-aarch64) and QEMU disk tools. Start manually under a dedicated account with KVM access and a private monitor socket. | Boot twice, verify [`info kvm`](https://www.qemu.org/docs/master/system/monitor.html) reports enabled, and demonstrate clean shutdown. Time a rebuild and verify guest readiness. Stop if software emulation is used. |
| 4 · Offline service trial, 2–3 h | Prebuild Docker dependencies and ARM64 artifacts off the Pi. Import them via read-only media. Start only the test resolver and benchmark harness. Add the private service once [M1](https://github.com/EmilioG2004/LinkLens/milestone/2) is ready. | Confirm model identity, score parity, independent DNS answers and no guest egress. Record a bootstrap blocker if Pi-hole needs external initialization. |
| 5 · Contention and recovery, 3–4 h | Run the comparison below. Stop the scorer and observer individually. Shut down the guest and recheck existing services. | Publish aggregate results for [#23](https://github.com/EmilioG2004/LinkLens/issues/23). Rehearse rollback and restore from a known-good guest image. |
| 6 · Limited network pilot, 2–3 h | After owner review, allow explicit queries from a test client only. Measure VPN visibility and obtain independent LAN verification separately. | Record evidence and gaps in [#21](https://github.com/EmilioG2004/LinkLens/issues/21). Review the 24-hour observation and hosting decision in [#24](https://github.com/EmilioG2004/LinkLens/issues/24) before enabling automatic startup. |

### Boot and network boundaries

Use QEMU's [ARM `virt` machine](https://www.qemu.org/docs/master/system/arm/virt.html), KVM only, host CPU type, VirtIO storage, a serial console and [`-nic none`](https://www.qemu.org/docs/master/system/invocation.html) for the first boot. Never attach physical host disks, the Docker socket, application data or database secrets. Avoid creating a default virtualization network or moving the host's management address onto a new bridge.

The [existing Compose template](../deploy/dns-pilot/compose.plan.yaml) has its own network disabled. Send test queries **inside the resolver container**. A successful answer there is a local control. It says nothing about a real LAN client. No guest or host port forwarding is needed for that check.

For the later client trial, consider a dedicated guest address via a direct Ethernet virtual interface such as [macvtap](https://wiki.libvirt.org/TroubleshootMacvtapHostFail.html). Verify upstream support for another MAC address and retain the serial console because direct host-to-guest communication can fail in this mode. Keep the existing uplink configuration. If this is unsuitable, pause for a routing design review.

Use a separate reviewed guest network configuration for the client trial. Limit TCP and UDP DNS to approved sources, restrict authenticated HTTPS to pilot clients and keep administration off the client network. Test denials as well as successful requests, including IPv6 where enabled. Check [Docker forwarding rules](https://docs.docker.com/engine/network/packet-filtering-firewalls/) inside the guest. Keep inference isolated from DNS history and outbound destinations. If the gateway or NAT masks clients, stop collection on that path. Follow the [consent and retention rules](THREAT_MODEL.md).

## Acceptance and rollback

1. Compare **guest off → idle guest → DNS only → DNS plus scoring → DNS only → guest off**. Use the same low-rate, approved read-only application check throughout. Track failures and restarts alongside p95. Keep host measurements separate from guest measurements.
2. Inside the guest, repeat the [600-call reference run](ARM64_FEASIBILITY.md) with the same six inputs and matching artifact hashes. Require score agreement within 1e-7. Report warm model p95 separately from authenticated API latency.
3. Warm the same local DNS record before each DNS phase. Run three off/on/off cycles, 30 queries per phase at two per second. Sustain 10 synthetic scoring requests per second through each middle phase. Verify overlap. Report counts, p50, p95 and failures per phase. These small trials screen for contention. Record the longer observation separately.
4. **Proposed stop conditions.** Halt on a DNS failure, incorrect answer, application health failure, database-backed read failure, unexpected restart, thermal throttling or memory exhaustion. Also halt if host available memory falls below 2 GiB for 30 seconds. Pause for review if two consecutive comparisons show application p95 rising by more than the larger of 10% or 5 ms, or DNS p95 by more than the larger of 20% or 1 ms. Agree on these trial limits before testing. Missing samples or unrelated traffic spikes make a comparison inconclusive.
5. **Rollback.** Stop the load. Restore any opted-in client to its prior resolver and verify DNS before stopping the VM. Shut down only the guest, disable its automatic startup if enabled and remove only pilot-specific network changes. Recheck host access, health, latency and database-backed reads. Preserve the approved base and rebuild inputs. Never roll back the host database as part of a guest recovery.

**Portfolio evidence.** Keep a sanitized provisioning manifest, the VM rebuild time, a native-versus-guest comparison, the DNS and application latency deltas, and measured recovery time. Distinguish a tested rollback from a planned one. Keep actual client identifiers, raw DNS records, credentials and local network details out of the repository.
