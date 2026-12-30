# Where to run the LinkLens pilot

**Options for owner review.** The [Option C plan](PI_KVM_PLAN.md) evaluates an always-on KVM guest on the Pi. The Mac VM below is the alternative for a rehearsal without Pi maintenance. Keep existing Pi workloads in place. Neither plan approves a persistent service, host configuration change or DNS cutover.

## What the measurements support

The [Pi 5 benchmark](ARM64_FEASIBILITY.md) loaded the repository's full bundle and verified the TF-IDF reference on Linux ARM64. One warm loop measured 0.998 ms p95 across 600 requests and 414.11 MiB peak process RSS. The paired DNS test is still missing. These measurements exclude HTTPS, concurrent production traffic and VM overhead.

## Implementation choices

| Placement | Good for | Cost and failure behavior |
|---|---|---|
| Ubuntu VM on the Mac, containers inside the VM | Reproducible setup, testing isolation, rehearsing upgrades and outage drills without changing the Pi | Laptop sleep stops the guest. Use synthetic queries and keep it out of the household DNS path. |
| Separate Compose project on the Pi | Low overhead and continuous service with no extra hardware | Shares kernel, storage and memory pressure with existing services. Require enforceable resource limits. A host reboot affects every workload. |
| [Option C · ARM64 VM on the Pi using KVM and QEMU](PI_KVM_PLAN.md) | A separate guest kernel, fixed guest RAM and independent guest updates on an always-on host | Consumes scarce RAM for a second OS. The hypervisor process, storage and network still depend on the same Pi. Verify guest boot, storage limits and failure recovery before adoption. |
| Separate always-on host | Independent maintenance, physical resource isolation and continuous availability | Extra hardware, patching and backups. Consider only if uptime or resource measurements justify it. |

[Containers share a kernel](https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/). A VM adds a guest OS and its own kernel. Both can be used together. The VM sets the machine boundary and Docker packages a repeatable application. [Multipass](https://documentation.ubuntu.com/multipass/latest/explanation/driver/) is one option for a Mac. On Linux, the [KVM API](https://docs.kernel.org/virt/kvm/api.html) provides the virtualization interface and [QEMU](https://www.qemu.org/docs/master/system/target-arm.html) can provide virtual ARM hardware. A successful KVM version check alone does not demonstrate a working guest.

## Stage 1 · Rehearse inside a disposable VM on the Mac

1. Reuse a suitable lab guest if available and isolated. Otherwise propose a new ARM64 Ubuntu LTS guest with **2 vCPUs, 4 GiB RAM and 24 GiB disk** as starting values. Record the image release and provisioning inputs. Use cloud-init to reproduce the guest, inject secrets separately and verify recovery by rebuilding from scratch.
2. Start with private guest networking and no public port forwarding. Keep the existing application, database, tunnel, host resolver, router, DHCP and WireGuard settings unchanged. Never join existing Compose networks, mount the Docker socket in a service or give the scorer credentials for DNS administration.
3. Render the [offline DNS rehearsal template](../deploy/dns-pilot/compose.plan.yaml). It uses a separate project and volume, no published ports, no automatic restart and [container loopback only](https://docs.docker.com/engine/network/drivers/none/). It requests 0.5 CPU, 512 MiB of RAM, no extra swap and 128 processes. These are proposed starting ceilings. Test whether they are sufficient before any pilot use.
4. Before starting a service, verify a trusted ARM64 image digest, a separate [Pi-hole secret file](https://docs.pi-hole.net/docker/configuration/), current backups and [working CPU and memory limits](https://docs.docker.com/engine/containers/resource_constraints/). Confirm applied limits inside the running guest as well. Stop if any control is ineffective. Keep the host unchanged if it needs a reboot to support limits.
5. With separate approval for installation, exercise local records from inside the resolver container. An offline first boot may lack upstream connectivity or blocklist data. Record bootstrap failures. A controlled guest-only network for initialization would need its own review. Never silently grant host networking or change household DNS to make a test pass.
6. Run the M1 service separately with a pinned model, test credentials, private HTTPS and outbound requests denied. Give it no persistent raw payload storage. Keep only the hostname scorer eligible for future DNS inputs. Measure its memory in the guest before selecting its limit.

### Check the template without starting anything

Run from the repository root with Docker Compose. The placeholder digest and empty secret source are for validation only.

```bash
PIHOLE_DIGEST="sha256:$(printf '%064d' 0)" PIHOLE_SECRET_FILE=/dev/null \
  docker compose --env-file /dev/null -p linklens-dns-pilot \
  -f deploy/dns-pilot/compose.plan.yaml config --quiet
```

The configuration has been rendered with Compose on ARM64. No image was pulled and no container was started. Rendering does not establish runtime health, networking or memory enforcement.

## Stage 2 · Measure the tradeoffs

| Experiment | Evidence and stop conditions |
|---|---|
| Scoring parity | Run the same six reserved inputs and 600 warm calls. Record model identity, Python and package versions, p50/p95, CPU time and process RSS. Compare direct scores within 1e-7. Record end-to-end API latency separately. |
| DNS independence | With the reader closed, warm one controlled local record. Collect 30 verified responses at two per second per phase with scoring off, on and off again. Use the same name, type and cache conditions. Sustain bounded scoring through the entire middle phase. Record actual overlap, DNS p95, failure count, CPU, free RAM and any throttling. |
| Failure recovery | Stop the scorer, then the collector independently. Verify DNS still answers and Mail displays unavailable. Pause the guest to exercise a total lab outage, confirm normal host DNS remains usable and time recovery. Verify health, restart counts and a fresh authenticated prediction after resuming. |
| Access and privacy | Keep the [SQLite-first trial](PIHOLE_FEASIBILITY.md) local and read-only. Test only controlled markers after consent. Distinguish local, VPN and independent LAN coverage. A guest or Pi self-query cannot prove LAN isolation. |

Stop on a DNS failure, unexpected response, sustained latency regression, resource pressure, thermal throttling, existing application health change or unexpected restart. Agree on numerical deployment limits before moving to a shared host. A clean lab run establishes a candidate for further tests. It cannot establish Pi co-location safety.

## Stage 3 · Review an always-on deployment

- Keep host selection open until [#23](https://github.com/EmilioG2004/LinkLens/issues/23) has a local DNS comparison and the owner has reviewed it. If using the Pi, confirm memory and swap controls, establish baseline application health and latency, verify recovery access and schedule any required reboot in advance. Repeat the workload on the target host. A reboot entails downtime.
- Require a new review before adding any network listener. Explicitly limit DNS to approved test clients on both TCP and UDP. Keep administration private. Test firewall behavior for [Docker-published ports](https://docs.docker.com/engine/network/port-publishing/) and deny access from unrelated clients. Keep the application independent of DNS and prohibit automatic blocking.
- Start with a single opted-in client using explicit test queries. Retain the prior resolver as the recovery path. Complete [#21](https://github.com/EmilioG2004/LinkLens/issues/21) with real VPN and independent LAN observations before claiming coverage. No household-wide cutover is part of M1.

**Rollback.** Stop the synthetic workload first. If an opted-in client was changed, restore its prior resolver and verify it works before stopping DNS. Stop only the new project using its explicit project name and Compose file. Preserve its volume for inspection within the approved retention policy. Never prune shared Docker resources or stop unrelated services. Recheck application health, database connectivity through the application, DNS and restart counts. Record any gap and recovery time.

**Portfolio evidence.** Save sanitized provisioning instructions, test commands, workload definitions and a comparison table. Report the measured VM rebuild time, inference latency, DNS impact and recovery time only after running those tests.
