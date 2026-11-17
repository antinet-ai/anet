# 0068 Site operating system layer

| Field | Value |
|---|---|
| Status | Draft |
| Implements | A decision on the operating system that runs under anet on machines Antinet supplies to a site, with LF Edge EVE (EVE-OS) as the first candidate assessed |
| Affects | Nothing in the engine yet. If a candidate is adopted: the release process (specs/0054), the service packaging (specs/0053), `docs/install.md`, `security/threat-model.md` |
| Approved by | |

## Problem and outcome

A plant, a rig, a vessel or a defence site that buys Antinet directly gets a machine, not a library. Its people say: "The box sits on a network with no way out. Our IT won't look after another Linux server, nobody from you can come on board to patch it, and our security team wants proof that nobody changed it." Today Antinet signs and rolls back its own models and engine releases (specs/0002, specs/0054), but everything under the engine, the operating system, its kernel, its disk encryption and its boot chain, is whatever the site installed. Nothing patches it, nothing proves it is untampered, and nothing rolls it back.

Outcome: a site machine is installed from removable media, patched from signed media carried in, rolled back automatically when an update fails, and shown untampered, with no connection leaving the site and nobody from Antinet on site. The engine keeps its 2 GB on the 8 GB floor machine.

## Intent

Choose, by evidence, the operating system layer Antinet ships on the machines it supplies, and state what Antinet must build around it. Machines a vendor or a site already runs keep their own operating system; this spec does not change how anet installs there.

## Context

Every fact about EVE below was read from its source at commit `c82bcfeb` (2026-11-17), its LTS release `17.0.1-lts` (2026-11-06) and the LF Edge API repository, unless it says otherwise. Nothing was run.

1. **What EVE is.** A Linux-based edge operating system, maintained under LF Edge, that runs workloads as VMs or as OCI containers on KVM, or on a Kubernetes variant ("EVE-K"), on amd64, arm64 and riscv64. It needs hardware virtualization (VT-x and VT-d on Intel) and is installed from a USB, SD or network-boot installer (`docs/DEPLOYMENT.md`).
2. **Trust features.** Measured boot with TPM 2.0 and remote attestation; the device key in the TPM; application storage encrypted with fscrypt or ZFS under a key sealed to the TPM's PCR values; configuration accepted only with a signature chaining to controller roots in the CONFIG partition; A/B base-image updates with fallback (`docs/SECURITY-ARCHITECTURE.md`, `docs/SECURITY-HARDWARE.md`). Without a working TPM, EVE does no encryption at rest and keeps the device key in a file (`docs/SECURITY-HARDWARE.md`).
3. **EVE is run by a controller.** Configuration, applications and base-image updates come from a controller over the EVE API. The open-source controller, Adam, describes itself as a reference implementation "not built or tested to withstand penetration attacks"; production controllers are commercial (Adam README).
4. **Running without the controller.** Applications keep running with no time limit, the last configuration is replayed at boot, and the vault unseals locally while the boot measurements are unchanged. New applications, base-image updates and credential rotation wait for the controller. By default the device reboots after seven days without its controller (`timer.reboot.no.network`), and logs that cannot be uploaded are capped at 2 GB or 10% of `/persist` with the oldest deleted (`docs/DISCONNECTED-OPERATION.md`).
5. **Air-gap mode.** `airgap.mode` plus a Local Operator Console (LOC): a "miniature controller", run as an edge application, that hands devices configuration the real controller signed, plus device and application commands. The LOC API has no authentication token and no attestation or key-escrow endpoint (`OPERATOR_CONSOLE.md` in the API repository). EVE ships the device side only; no LOC server is published. A Local Profile Server (LPS) adds local commands over plain HTTP with a pre-shared token (`docs/LPS.md`).
6. **Disk encryption after an update.** A base-image update changes the PCR values, so the TPM no longer unseals the vault key. The device then needs the controller that escrowed its encrypted backup key to verify an attestation and send that key back. No other controller holds a copy (`docs/SECURITY-ARCHITECTURE.md`). On an air-gapped site, an EVE update therefore leaves encrypted application storage sealed unless the escrowing controller is reachable on site.
7. **Memory.** EVE's own services are capped at 800 MiB by default (`memory.max` of the `eve` cgroup, 640 MiB low). A workload run as a VM adds 370 MiB plus 2.5% of the VM's memory plus 3 MiB per virtual CPU; a workload run as a host container (`VmMode = NOHYPER`) adds no VM overhead but has no VM boundary (`docs/MEMORY-SETTINGS.md`, `docs/SECURITY-ARCHITECTURE.md`). Computed, not measured: on the 8 GB floor, EVE plus anet in a 2.5 GiB VM takes about 3.8 GiB, leaving about 4.2 GiB for other workloads.
8. **Accelerators.** PCI devices, GPUs among them, can be passed to a VM through VFIO; Intel integrated GPUs have documented support; Jetson GPUs reach host containers through CDI (`docs/HARDWARE-MODEL.md`, `docs/INTEL-IGPU-PASSTHROUGH.md`). Nothing in the docs covers an NPU. Passing an Intel NPU through as a generic PCI device is plausible but unverified.
9. **Support period.** An EVE LTS line gets security fixes for 24 months (`docs/RELEASE-SUPPORT.md`). AGENTS.md section 2 requires five years per Antinet release.
10. **Evidence it already keeps.** OpenSSF Best Practices badge, OpenSSF Scorecard, reproducible images, an SBOM and a vulnerability process (README, `docs/SBOM-AND-SOURCES.md`, `docs/VULNERABILITY-HANDLING.md`, `docs/EVE-IMAGE-REPRODUCIBILITY.md`).

## Scope

In: the operating system on machines Antinet supplies to a site, its install, update, rollback, encryption, attestation and management on an air-gapped site; what anet needs from it.

Out: machines a vendor or a site already owns (anet installs on their operating system as today); the vision tier's own hardware (specs/0030); building or forking an operating system before this decision is made.

## Requirements

Whichever candidate is chosen must meet these. They are written for the site OS layer, not for EVE.

| ID | Requirement |
|---|---|
| SOS-1 | The site OS layer SHALL be installed, configured, updated and rolled back with no network connection that leaves the site. |
| SOS-2 | WHEN an operating system update is applied, the site OS layer SHALL accept it only with a signature from a key the site trusts, and SHALL return to the previous image IF the new one fails to boot or to report healthy. |
| SOS-3 | WHEN a signed operating system update has been applied on an air-gapped site, encrypted site storage SHALL unlock with no party outside the site. |
| SOS-4 | The site OS layer SHALL measure its boot chain into a TPM 2.0, and an on-site verifier SHALL be able to check that measurement. |
| SOS-5 | IF a machine has no working TPM 2.0, THEN the site OS layer SHALL refuse to install. |
| SOS-6 | Every management channel of the site OS layer SHALL authenticate its peer and SHALL encrypt its traffic. |
| SOS-7 | WHILE the site OS layer runs on the 8 GB floor machine, anet SHALL have its 2 GB engine budget and the site OS layer SHALL hold no more than 1.5 GiB. |
| SOS-8 | WHERE a machine has a GPU or NPU, anet SHALL be able to use it from inside the site OS layer. |
| SOS-9 | Every operating system release Antinet ships SHALL get security fixes for five years. |
| SOS-10 | Every Antinet release that includes the site OS layer SHALL list its components in the release SBOM (specs/0006). |
| SOS-11 | Every operating system update, rollback and configuration change SHALL be recorded in a tamper-evident log that can be exported. |
| SOS-12 | WHILE the site has no connection, the site OS layer SHALL NOT reboot or delete logs because a remote controller is unreachable. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| SOS-1 | Install a machine from USB with its network cable out; apply an update from carried-in media; roll it back | Not run. EVE: install from USB is documented; updates need a controller-signed configuration served on site (Context 3, 5) |
| SOS-2 | Apply a signed update, then one with a broken image; check fallback | Not run. EVE documents A/B fallback (Context 2) |
| SOS-3 | Update the OS on an air-gapped machine with encrypted storage; check it unlocks | Not run. EVE fails as read unless the escrowing controller runs on site (Context 6) |
| SOS-4 | Read the measurement log and verify a quote on site | Not run. EVE attests to its controller only (Context 2, 5) |
| SOS-5 | Install on a machine with the TPM off | Not run. EVE installs and reports data at rest as disabled (Context 2): fails as read |
| SOS-6 | Inspect each channel | Not run. EVE: the LOC has no token and the LPS uses plain HTTP (Context 5): fails as read |
| SOS-7 | Measure on the floor machine with anet loaded | Not run. Computed about 1.2 GiB for EVE with anet in a VM (Context 7) |
| SOS-8 | Run a model on an Intel GPU and an Intel NPU from inside the layer | Not run. GPU documented, NPU unknown (Context 8) |
| SOS-9 | Support terms | EVE: 24 months (Context 9): fails unless Antinet or a supplier carries the rest |
| SOS-10 | Release SBOM | Not run. EVE publishes an SBOM (Context 10) |
| SOS-11 | Inspect the logs | Not run |
| SOS-12 | Leave a machine without its controller for eight days | Not run. EVE reboots after seven days by default and deletes old logs past the cap (Context 4); both are settings |

## Design

### EVE against the requirements, as read

Fits without work: signed, measured, A/B updates (SOS-2), GPU passthrough (SOS-8 in part), an SBOM (SOS-10), and a device that keeps running indefinitely without its controller (SOS-12 once two settings change). Memory fits by computation (SOS-7).

Gaps, and what closing each would take:

1. **No controller fit for an air-gapped site (SOS-1, SOS-3, SOS-4).** EVE expects a controller. For an air-gapped site Antinet would have to run one on site, in the same building, that signs configuration, holds key escrow, verifies attestation and serves update images from local storage. The open-source controller is a reference build that says it is not hardened. Options: harden it, write our own against the published API, or buy a commercial controller that installs on premises. This is the largest piece of work and decides the whole choice.
2. **Disk encryption after updates (SOS-3).** Follows from gap 1: without an on-site escrowing controller, every OS update on an air-gapped site seals the application storage.
3. **Unauthenticated local channels (SOS-6).** The LOC has no token and the LPS is plain HTTP. Configuration is still signed, but commands (reboot, purge an application) are not. An on-site controller of our own would replace the LOC path, which closes this.
4. **TPM optional (SOS-5).** EVE runs without one. Antinet's installer would have to refuse such machines.
5. **24-month support (SOS-9).** Antinet or a commercial supplier would have to backport fixes for another three years per line, or the five-year rule would have to apply only to the engine. That second choice is a change to AGENTS.md and is the owner's to make.
6. **NPU unknown (SOS-8).** A run on a machine with an Intel NPU is needed.

### Where it would sit

anet would run as one EVE application: a VM by default (the VM is the security boundary between anet and other workloads on the box), or a host container where an accelerator only reaches host containers. The site home, model store and records would live on EVE's encrypted volume. anet's own signing, logs, roles and records stay as they are: EVE signs and attests the operating system, anet signs and logs models and decisions. The two chains stay separate.

### Alternatives not yet assessed

A minimal Linux image Antinet builds itself with A/B updates and TPM-sealed encryption, and the other immutable edge operating systems. Each would be judged against the same requirements. This spec recommends none of them yet.

### Reversible and not

Reading, a lab run and a pilot box are reversible. Shipping EVE to a site is costly to reverse, because a site's encrypted storage and device identity are tied to the controller that onboarded it (Context 6).

## Risks and open questions

1. **Controller decision (owner).** Build our own on-site controller, harden the open one, or buy one. Nothing else matters until this is settled.
2. **Five-year support (owner).** Do sites get five years on the OS layer too, and who pays for the backports?
3. **Lab run (owed).** Every row in Verification is "not run". The run needs an x86-64 machine with VT-x, VT-d and a TPM 2.0; QEMU with a software TPM covers some of it. This Mac cannot run it (no KVM).
4. **NPU passthrough** is unknown until it is tried.
5. **Who backs it (not checked).** Whether most EVE work comes from the company that sells a commercial controller has not been checked. If one company carries the project and stops, Antinet carries the operating system alone.

## Status log

- 2026-11-18: Draft. EVE read from source at `c82bcfeb`; nothing run.
