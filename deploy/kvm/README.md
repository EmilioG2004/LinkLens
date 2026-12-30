# Offline provisioning for the Pi KVM pilot

This directory covers [host inventory](https://github.com/EmilioG2004/LinkLens/issues/31) and the [unbooted guest](https://github.com/EmilioG2004/LinkLens/issues/32). The [pilot plan](../../docs/PI_KVM_PLAN.md) covers the maintenance window and later service trials. There is no launcher, guest network or autostart here.

## Read-only host inventory

From the repository root, use an existing SSH alias with a verified host key and an unprivileged account. Substitute the actual existing storage directory if different. The script uses Python 3.10+ on Linux and takes one second of activity samples.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$PI_SSH_ALIAS" \
  'python3 - --storage /var/lib' < deploy/kvm/preflight.py
```

Exit 2 with JSON status `blocked` means at least one check failed or could not be verified. Exit 0 means `review_required`. An SSH error or a missing report leaves the result unknown. The probe checks KVM access for the caller. Repeat it as the eventual service account and validate limits on the running service during the supervised trial.

The screening thresholds are 5 GiB available RAM (3 GiB service ceiling plus 2 GiB host reserve) and 42 GiB free disk (20 GiB overlay, 2 GiB base and metadata allowance, 20 GiB reserve). Account for concurrent overlays, logs, backups and growth separately. The probe checks controller availability. A single sample cannot show sustained pressure.

For each approved existing container, use its local name in a shell on the host. Record only its role, status and restart count. Keep the names, raw inspection data and boot arguments private.

```bash
docker inspect --format '{{if .State.Health}}health={{.State.Health.Status}}{{else}}state={{.State.Status}}{{end}} restarts={{.RestartCount}}' "$CONTAINER"
```

## Build on a workstation

Use Python 3.11+ in an activated virtual environment, GnuPG 2, `qemu-img` with qcow2 support, and `curl` for the initial download. No administrative privileges or running hypervisor are required. Use a private directory on a local filesystem. The output directory must be new.

```bash
python -m pip install -r deploy/kvm/requirements-seed.txt
python -m deploy.kvm.prepare_image --output deploy/kvm/build/first
python -m deploy.kvm.build_seed --output deploy/kvm/build/first/seed.iso
```

[Canonical's verification instructions](https://ubuntu.com/docs/public-images/public-images-how-to/verify-image-checksum/) identify the cloud image signer. The builder uses a temporary GPG home, requires a valid detached signature by that fingerprint and checks the signed filename and digest against the source pin. It validates the downloaded bytes before calling [qemu-img](https://www.qemu.org/docs/master/tools/qemu-img.html), checks both disks and rechecks the base afterward. If the pin is unavailable, use a verified local cache or review a new release and its signing key before updating the pins.

The output includes the public key, signed checksums, read-only base, writable `guest.qcow2` and [NoCloud](https://docs.cloud-init.io/en/latest/reference/datasources/nocloud.html) seed. Keep the base and overlay together. The overlay references the base by relative filename. Its 20 GiB capacity is virtual and does not guarantee filesystem growth inside the guest. Keep generated files in ignored `deploy/kvm/build/`. Never add credentials to the tracked seed.

### Check an offline rebuild

With dependencies installed, reuse only the four public input files from the first build. The second build verifies the inputs again and creates a fresh overlay. Compare the two **before booting either**.

```bash
python -m deploy.kvm.prepare_image --source deploy/kvm/build/first --output deploy/kvm/build/second
python -m deploy.kvm.build_seed --output deploy/kvm/build/second/seed.iso
cmp deploy/kvm/build/first/seed.iso deploy/kvm/build/second/seed.iso
qemu-img compare -f qcow2 -F qcow2 deploy/kvm/build/first/guest.qcow2 deploy/kvm/build/second/guest.qcow2
python -m pytest -q tests/test_kvm_*.py
```

## Build evidence · 2026-12-30

| Item | Verified value |
|---|---|
| Base | [Ubuntu 24.04 ARM64, release 20261213](https://cloud-images.ubuntu.com/releases/noble/release-20261213/) · 604,539,392 bytes |
| Signing key | `D2EB44626FDDC30B513D5BB71A5D6C4C7DB87C81` |
| Base SHA-256 | `ea34206e23c020547e9545654f3ac9369bfd6e02b5d29e0686b143a14cbe73a7` |
| Seed v1 | ISO 9660 `CIDATA` · 57,344 bytes |
| Seed SHA-256 | `13d132f4aa6ea51f7ef052c199a60133a13a9a67551156f51ed26d7f16f7b517` |
| Workstation tools | Python 3.12.2, GnuPG 2.5.24, qemu-img 11.2.0, pycdlib 1.23.0 |

Online and cached builds passed disk checks. The seed bytes matched and `qemu-img compare` reported identical guest-visible disk contents. Altering the signed manifest caused GPG verification to fail and the builder removed its incomplete output. Guest boot, KVM acceleration and time to readiness remain unmeasured.

## Handoff to the supervised boot trial

1. After [host review](https://github.com/EmilioG2004/LinkLens/issues/31), verify the transferred media and use the firmware descriptor from the installed [Debian ARM UEFI package](https://packages.debian.org/trixie/all/qemu-efi-aarch64/filelist). Record package version and hashes. Keep its code image read-only. Copy the matching variables template to a new private file owned by the guest service account, mode `0600`. Use that copy as writable firmware state. Never share it between instances.
2. For each of the two trials, use a fresh overlay, variables file and empty serial log. Attach the seed read-only, require KVM and `-nic none`, and use a private serial console. The seed contains no login credentials or application payload.
3. The seed runs once per instance. Require `LINKLENS_SEED_V1_ARM64_READY` from that boot. It checks ARM64 and loopback-only networking. Verify acceleration separately with `info kvm` and check clean shutdown, host service health and resource usage as specified in [#33](https://github.com/EmilioG2004/LinkLens/issues/33).
