# 0106 Signed CUDA releases

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-2, HWC-3 and HWC-5 for the NVIDIA workstation GPU, NVIDIA data-center GPU and Jetson rows (wave 1); specs/0085's "next spec" and specs/0102's CUDA release; TODO.md "Hardware coverage (specs/0080)", item "NVIDIA GPUs and data-center GPUs" (owed: signed CUDA releases, install and update, CUDA libraries and the minimum driver in the SBOM) |
| Affects | `engine/crates/anet-cli` (engine variants, the release role, a `jetpack6` feature), `engine/crates/anet-explain` (the driver check), `engine/crates/anet-sbom` (CUDA components), `engine/scripts/release.sh`, new `engine/scripts/cuda-settings.sh`, `engine/scripts/build-cuda`, `.github/workflows/release.yml`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("continue, finish everything left for wave one") |

## Problem and outcome

specs/0085 and specs/0102 build `anet` with llama.cpp's CUDA backend, but no site can install it: releases carry only the CPU and Vulkan build. A CUDA site that ran `anet update` would also be moved back to a build without CUDA, since every Linux release of a platform has the same role. And nothing tells a site which NVIDIA driver a CUDA build needs: with a driver older than the build's CUDA, llama.cpp cannot start its CUDA backend, and the operator sees only a slow model.

Outcome:
- The release process signs CUDA builds as their own releases, and a CUDA engine installs and updates only to CUDA releases of its own variant, while a CPU engine never takes a CUDA one.
- The SBOM of a CUDA release lists the CUDA runtime and cuBLAS linked into it and the minimum driver.
- A CUDA engine whose site driver is older than the build's CUDA refuses GPU loads with an error naming both versions, rather than running on another device.

## Intent

Ship the CUDA builds as signed releases that keep a site on its variant, and state and check the driver they need.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** every wave-1 item is finished; checks that need hardware or room not at hand go to TODO.md.
- **Read from source, 2026-11-25:**
  - `anet-cli/src/release/mod.rs` names a release's role `engine-<platform>` and refuses a release whose role differs from the running build's; installs and updates both go through `check_release`.
  - `engine/scripts/release.sh` builds, signs and archives one release for the build machine's platform with role `engine-<platform>`.
  - The CUDA builds link the CUDA runtime and cuBLAS statically and need only `libcuda.so.1` (specs/0085 CUD-4, specs/0102 JET-3).
  - `cuDriverGetVersion` of the driver API reports the newest CUDA the installed driver supports as `1000 * major + 10 * minor`.
- **Cited (NVIDIA CUDA compatibility guide):** an application built with CUDA 13.x runs on any driver that supports CUDA 13.0 or later (minor-version compatibility), provided it carries real kernels for the GPU; CUDA 13.0 needs driver 580 or later on Linux. JetPack 6 (Jetson Linux 36.4) ships the CUDA 12.6 driver.
- **Measured (specs/0085):** each CUDA executable is about 800 MB with static cuBLAS, and four builds gave four digests.

## Scope

In scope:
- Engine variants `cpu`, `cuda` and `cuda-jetpack6`, and their release roles.
- The `--cuda <variant>` path of `release.sh` with the pinned toolkit and architectures shared with `build-cuda`.
- CUDA components and the minimum driver in the SBOM.
- The driver check before a GPU load.
- The CUDA release jobs in the release workflow.

Out of scope:
- Windows CUDA releases, which need cuBLAS as DLLs beside the executable (specs/0085 status log); they wait for the Windows pass.
- Making the CUDA build reproducible; its cause is investigated on the build machine (owed, below).
- Shrinking the executables (one executable for both roles, or cuBLAS as a shared library): a later spec once the release sizes are measured.

## Requirements

| ID | Requirement |
|---|---|
| CRL-1 | `anet-cli` SHALL know its engine variant at build time: `cpu` without the `cuda` feature, `cuda` with it, and `cuda-jetpack6` with its `jetpack6` feature, which implies `cuda`. |
| CRL-2 | The release role SHALL be `engine-<platform>` for `cpu` (unchanged) and `engine-<platform>-<variant>` otherwise. WHEN a release is installed or offered as an update, `anet` SHALL refuse it unless its role is the running build's, naming both roles. |
| CRL-3 | `engine/scripts/cuda-settings.sh` SHALL hold, per variant, the CUDA compiler version and the architecture list, read by both `build-cuda` and `release.sh`. |
| CRL-4 | `release.sh --cuda <cuda|cuda-jetpack6>` SHALL run only on Linux, SHALL refuse a CUDA compiler whose version is not the variant's, SHALL build `anet` and `anet-worker` with the variant's features and architectures, SHALL fail if either needs a CUDA library other than `libcuda.so.1`, and SHALL sign the release with the variant's role and archive it as `anet-<n>-<platform>-<variant>`. |
| CRL-5 | WHEN given `--cuda-toolkit <version> --cuda-driver-minimum <cuda version>`, `anet-sbom` SHALL add the CUDA runtime and cuBLAS as statically linked library components of that version and a `device-driver` component stating the minimum CUDA version the site's driver must support. |
| CRL-6 | WHERE the engine is a CUDA build, before a model is loaded on a CUDA device, `anet-explain` SHALL read the driver's CUDA version with `cuDriverGetVersion` and SHALL refuse the load, naming the driver's and the required version, if it is below the variant's minimum: 13.0 for `cuda`, 12.6 for `cuda-jetpack6`. |
| CRL-7 | `.github/workflows/release.yml` SHALL build the `cuda` release for Linux x86-64 and arm64 and the `cuda-jetpack6` release for Linux arm64 in the CUDA build images, signed and published like the other releases. |
| CRL-8 | `security/threat-model.md` SHALL show the driver row of the CUDA build as controlled by CRL-5 and CRL-6. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CRL-1 | Unit test of the variant of a build without features; the CUDA builds name theirs. | |
| CRL-2 | Release tests: a CPU engine refuses a `-cuda` release and a CUDA role is formed. | |
| CRL-3 | `bash -n`; both scripts read the file. | |
| CRL-4 | `bash -n`; the compiler-version refusal run on this Mac. | |
| CRL-5 | `anet-sbom` unit tests of the components. | |
| CRL-6 | Unit test of the comparison; the CUDA build compiles the driver call. | |
| CRL-7 | Review of the workflow. | |
| CRL-8 | Review. | |
| Owed | A CUDA release built, signed and installed on the build machine, its archive size recorded; an update between two CUDA releases; a CPU engine refusing it; the driver refusal on a machine with an old driver; the cause of the non-reproducible CUDA build. | TODO.md "Not yet verified" |

## Design

**A variant in the role.** The role is what an install and an update already check, so putting the variant there keeps a site on its build with no new mechanism, and old CPU engines keep their roles unchanged. A wildcard anchor (`engine-*`) already lets the release key sign the new roles.

**The driver check in the engine.** The CUDA build already links the driver, so asking it for its version costs one call. Refusing the load, not falling back, follows the rule against silent fallbacks: a site that chose the GPU learns why it cannot have it.

**Static cuBLAS kept.** The shipped shape stays what specs/0085 proved, so the release carries no CUDA library the driver-only check would have to make an exception for. The size is measured with the first release and decided in a later spec.

**Alternatives considered:**
- *One role for all variants and a variant field in the manifest.* Rejected: it needs a manifest change every installed engine would have to read.
- *Checking the driver at install.* Rejected: drivers change after install; the load is where it matters.

## Risks and open questions

- **Release size:** two executables of about 800 MB each.
- **No NVIDIA GPU or CUDA build room here:** every run is owed.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
