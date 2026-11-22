# 0082 Hailo accelerators: runtime import and offline build

| Field | Value |
|---|---|
| Status | Implemented (revision 2) |
| Implements | specs/0080 HWC-11 and HWC-5 for the plug-in accelerator class, wave 1: Hailo-8, Hailo-8L and Hailo-10H; TODO.md "Hardware coverage (specs/0080)", item "Plug-in accelerators" |
| Affects | New top-level `accelerators/` (revision 2: `npu-card/line-5`, `npu-card/line-4`, `npu-card/names.json`, `third-party.lock`, `scripts/fetch-third-party`, `docker/build.Dockerfile`, `scripts/build-npu-card`); `.gitignore`; `security/threat-model.md`; `TODO.md` |
| Approved by | Revision 1: Ibrahim Rayamah, 2026-11-21, by delegation ("start work, start cloning … and do the todos too"). Revision 2: Ibrahim Rayamah, 2026-11-22 ("every cloned thing becomes ours officially, we change the names, everything, and make it ours") |

## Problem and outcome

A factory that bought a Hailo M.2 card for its industrial PC, or an OnLogic or CODESYS box that ships with one, cannot use it with Antinet. Hailo's own runtime is the only software that drives the card, and Antinet has no copy of it, no build of it and no way to load a model onto it.

This spec is the first of two:
- **This spec:** the runtime comes into the repository as the plug-in accelerator class's sub-engine, and builds from the repository and pinned sources alone, with no network, for Linux arm64 and x86-64.
- **The next spec:** turns it into a capped worker of `anet` that loads only verified, signed model files and runs every model family the matrix marks for Hailo.

Outcome:
- `accelerators/hailo/` holds both Hailo runtime lines as Antinet's own code.
- One command builds the runtime library for each line and each platform in a pinned image with the network cut off.
- Every external source is pinned by digest.

## Intent

Bring Hailo's runtime into Antinet as the plug-in accelerator sub-engine and build it reproducibly offline.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-21:**
  - One sub-engine per vendor in this class (no credible open multi-vendor runtime exists), and the vendor's own card runtime is the specialist to fork (research of that day, TODO.md).
  - Axelera is dropped.
- **Read from source, 2026-11-21:**
  - The card runtime is MIT-licensed C++ (235 stars, the vendor's own repository). Two lines are maintained:
    - Tag v5.5.0 (commit e7727f74, 630 source files): Hailo-10H and Hailo-15, with the language and vision-language model API.
    - Tag v4.24.0 (commit 63adffec, 537 source files): Hailo-8 and Hailo-8L.
  - What is not in either repository:
    - the device firmware, a binary under Hailo's firmware licence;
    - the kernel driver, GPL-2.0 in the vendor's driver repository;
    - the model compiler (Dataflow Compiler), closed.
  - Configure-time fetching: CMake's FetchContent pulls each external into the runtime's `external/` folder inside the source tree.
    - Building only the runtime library (`HAILO_BUILD_TOOLS=OFF`) needs 10 externals for 5.5.0 (CLI11, DotWriter, Eigen, nlohmann/json, minja, protobuf, readerwriterqueue, spdlog, tl-expected, xxHash) and 8 for 4.24.0 (no minja, no tl-expected).
    - Each is pinned upstream by a commit.
  - On Hailo-10H, the host library talks over PCIe to a server inside Hailo's firmware image. Their protocol and its service names live in this source.
- **Measured 2026-11-21 in Docker on this Mac** (Ubuntu 24.04 arm64, GCC 13, with network): the 5.5.0 runtime library and the 4.24.0 runtime library build. No device is attached.

## Scope

In scope:
- The import of both lines.
- The lock file and fetch script for their externals.
- The pinned build image and the offline build of the runtime library for Linux arm64 and x86-64.
- The threat model entry.

Out of scope, for the next spec:
- The worker under `anet`, signed model bundles (`.hef`), loading from verified buffers, the language-model loader edit, the model families on device, and the device runs.

Out of scope, not ours to build:
- The kernel driver and the firmware. They are pinned artifacts recorded in the SBOM when a release ships them.
- Windows.
- The Python bindings, GStreamer plug-ins, the GenAI and Ollama-style servers, the GUI tools and the examples.

## Requirements

| ID | Requirement |
|---|---|
| HLO-1 | Withdrawn 2026-11-22 and replaced by HLO-6: the import kept the vendor's names. Was: The card runtime v5.5.0 (commit e7727f74) and v4.24.0 (commit 63adffec) SHALL be imported whole under `accelerators/hailo/runtime-5` and `accelerators/hailo/runtime-4`, apart from their CI files and the repository images. |
| HLO-2 | `accelerators/third-party.lock` SHALL pin every external the two runtime libraries need, each by URL and SHA-256 of a source archive of the commit the upstream build names. `accelerators/scripts/fetch-third-party` SHALL download and check each into `vendor/accelerators/<line>/<name>-src`. IF a digest differs, THEN it SHALL stop and remove what it wrote. |
| HLO-3 | The build SHALL take each external from `vendor/accelerators` with CMake's network access turned off (`FETCHCONTENT_FULLY_DISCONNECTED`), and SHALL fail, naming the missing external, when one has not been fetched. |
| HLO-4 | Withdrawn 2026-11-22 and replaced by HLO-7, for the renamed paths. Was: `accelerators/scripts/build-hailo <line> <platform>` SHALL build the runtime library of `runtime-5` or `runtime-4` for `linux-aarch64` or `linux-x86_64`, inside the image of `accelerators/docker/build.Dockerfile` pinned by digest, run with `--network none`. It SHALL write the library and a SHA-256 of it to an output folder. |
| HLO-5 | `security/threat-model.md` SHALL list the Hailo runtime as imported code that reaches a device over PCIe, with the firmware and the kernel driver as pinned vendor binaries outside the repository. |
| HLO-6 | The card runtime v5.5.0 (commit e7727f74) and v4.24.0 (commit 63adffec) SHALL be imported whole under `accelerators/npu-card/line-5` and `accelerators/npu-card/line-4`, apart from their CI files and the repository image, renamed as Antinet's: every identifier, file name, folder, library, namespace, macro, environment variable and document SHALL use Antinet's names (`anet_accel_rt`, `anet_accel`, `AnetAccel`), with no spelling of the vendor's or the runtime's name, as checked by `vision/scripts/check-names --names accelerators/npu-card/names.json accelerators/npu-card`. The only strings kept are those a closed driver or firmware must see unchanged, each allowed in the name check: the kernel driver's device-node prefix and its `/dev`, `/sys/class` and `/proc/device-tree` paths. |
| HLO-7 | `accelerators/scripts/build-npu-card <line-5|line-4> <platform>` SHALL build the renamed runtime library (`libanet_accel_rt`) for `linux-aarch64` or `linux-x86_64`, inside the image of `accelerators/docker/build.Dockerfile` pinned by per-platform digest, run with `--network none`, and write the library and its SHA-256 to an output folder. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| HLO-1 | `diff -r` of each import against its tag shows only the excluded files. | Run 2026-11-21: `diff -rq` of each import against its tag shows only the repository image (excluded) and the runtime's `CMakeLists.txt`, where `HAILO_EXTERNAL_DIR` became a cache path so the build can point at the fetched sources (HLO-3). |
| HLO-2 | `fetch-third-party` fills `vendor/accelerators`; a lock entry with a changed digest stops it. | Run 2026-11-21: `accelerators/scripts/fetch-third-party` filled `vendor/accelerators/hailo-5` (10 items) and `hailo-4` (8 items), every archive matching its lock digest; the 4.x line pins different commits of CLI11 and of the nlohmann/json copy, and the lock follows each line's own pins. A lock entry with its digest changed to zeros stopped with "SHA-256 mismatch" and left nothing installed. |
| HLO-3 | A build with one external removed fails naming it. | Run 2026-11-21: with `vendor/accelerators/hailo-4/xxhash-src` moved aside, `build-hailo runtime-4 linux-x86_64` stopped before Docker with "not fetched: hailo-4-xxhash". Every build runs CMake with `FETCHCONTENT_FULLY_DISCONNECTED=ON`. |
| HLO-4 | The four builds (two lines, two platforms) with `--network none`; their digests are recorded. | Run 2026-11-21 on this Mac (Docker Desktop, arm64 host, x86-64 under emulation), each with `--network none`, GCC 13.3 on Ubuntu 24.04 pinned by per-platform manifest digest: the 5.5.0 runtime library linux-aarch64 37c3372c…, linux-x86_64 2e63a1c3…; the 4.24.0 runtime library linux-aarch64 1fa504ff…, linux-x86_64 5c1367a4…. The two arm64 builds were run twice and gave the same digests. Found on the way: the legacy Docker builder ignores `--platform` when the base is named by its multi-platform index and builds the host's architecture, so the base is now pinned by each platform's manifest digest. |
| HLO-5 | Review. | Done 2026-11-21: `security/threat-model.md` section "The Hailo accelerator sub-engine (specs/0082)". |
| HLO-6 | The name check passes on the import and finds the upstream tags; the kept strings are listed. | Run 2026-11-22: `vision/scripts/check-names --names accelerators/npu-card/names.json accelerators/npu-card` reports 0 files; the same digests find 834 files in the upstream 5.5.0 tag. The kept strings, allowed in `names.json`: `/sys/class/hailo1x`, `/sys/class/hailo1x_integrated`, `/sys/class/hailo_chardev`, `/dev/hailo_pci_ep`, `/dev/hailo_integrated_nnc`, `/dev/ffs-hailo`, `/dev/dma_heap/hailo_media_buf`, `/proc/device-tree/hailo_pci_ep_driver` and the device-node prefix `"hailo"`. `strings` on the built libraries finds the vendor's name only in those paths. The upstream READMEs, acknowledgements and documentation are left out of the import. |
| HLO-7 | The four builds with `--network none`. | Run 2026-11-22 on this Mac (Docker Desktop, x86-64 under emulation), each with `--network none`: `libanet_accel_rt.so.5.5.0` linux-aarch64 71e98530…, linux-x86_64 afc3f158…; `libanet_accel_rt.so.4.24.0` linux-aarch64 666c1a9c…, linux-x86_64 90b35da3…. |

## Design

**Revision 1 kept the vendor's names (withdrawn in revision 2).** `vision/` renamed the codebase it took in but kept the names of the vendor SDKs it uses (the Sophgo and Rockchip libraries). The card runtime is in that position: it is the vendor's own device SDK.
- On Hailo-10H, its host library speaks a protocol to a server inside Hailo's firmware, and the names in that protocol are strings in this source. Renaming them cannot be checked without a device, and a wrong rename would only show as a card that stops answering.
- Revision 1 therefore kept the runtime's upstream names. Ibrahim Rayamah overruled this on 2026-11-22: a cloned codebase becomes Antinet's in full.

**Revision 2: renamed, with the driver's strings kept.** Every name is Antinet's. What must not change is what crosses into closed code: the paths the GPL kernel driver creates (`/sys/class/hailo1x`, `/sys/class/hailo1x_integrated`, `/sys/class/hailo_chardev`, `/dev/hailo_pci_ep`, `/dev/hailo_integrated_nnc`, `/dev/ffs-hailo`, `/dev/dma_heap/hailo_media_buf`, `/proc/device-tree/hailo_pci_ep_driver`) and its device-node prefix `"hailo"`. Those are kept byte for byte and allowed in the name check, as `micro/` keeps `TFL3` and `.tflite`. The host-to-card protocol carries numeric message and opcode values, not names, so renaming identifiers leaves it unchanged; a device run will confirm this (next spec). The `.hef` extension is the compiled model's file format, kept like `.tflite`.

**Why two lines.** Hailo-8/8L (on the market since 2020 and in industrial boxes now) is supported only by the 4.x line, and Hailo-10H only by 5.x. Both are wave 1.

**Offline build.** The upstream build downloads its externals into the source tree. Here the lock file fetches them once, by digest, into `vendor/accelerators`. The build points FetchContent at those folders with downloads switched off, as `micro/` does with its third-party sources.

**Alternatives considered:**
- *Only the 5.x line.* Rejected: it drops Hailo-8, which is in industrial boxes today.
- *Using Hailo's prebuilt packages.* Rejected: HWC-11 asks for the source as ours, and the prebuilt packages could not take the edits the next spec needs (loading from verified buffers).

## Risks and open questions

- **No device here:** nothing in this spec proves the library drives a card. The next spec's device runs need a Hailo-8 and a Hailo-10H board.
- **Upstream releases** are one squashed commit each, so a fix is taken by comparing the new tag with this import by hand.

## Status log

- 2026-11-22: Revision 2 implemented: the renamed import builds offline for both lines and platforms (HLO-6, HLO-7). HLO-2, HLO-3 and HLO-5 evidence carries over, with the lock's lines and items renamed `npu-card-5` and `npu-card-4`.
- 2026-11-22: Revision 2, by Ibrahim Rayamah's instruction: the import is renamed as Antinet's in full (HLO-6, HLO-7 replace HLO-1, HLO-4), with only the driver's strings kept.
- 2026-11-21: Implemented. The runtime is not yet reachable from `anet`; the worker, signed `.hef` bundles and the device runs are the next spec.
- 2026-11-21: Drafted and approved by delegation.
