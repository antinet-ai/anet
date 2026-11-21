# 0082 Hailo accelerators: runtime import and offline build

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-11 and HWC-5 for the plug-in accelerator class, wave 1: Hailo-8, Hailo-8L and Hailo-10H; TODO.md "Hardware coverage (specs/0080)", item "Plug-in accelerators" |
| Affects | New top-level `accelerators/` (`hailo/runtime-5`, `hailo/runtime-4`, `third-party.lock`, `scripts/fetch-third-party`, `docker/build.Dockerfile`, `scripts/build-hailo`); `.gitignore`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-21, by delegation ("start work, start cloning … and do the todos too") |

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
  - One sub-engine per vendor in this class (no credible open multi-vendor runtime exists), and HailoRT is the specialist to fork (research of that day, TODO.md).
  - Axelera is dropped.
- **Read from source, 2026-11-21:**
  - `hailo-ai/hailort` is MIT-licensed C++ (235 stars, Hailo's own repository). Two lines are maintained:
    - Tag v5.5.0 (commit e7727f74, 630 source files): Hailo-10H and Hailo-15, with the language and vision-language model API.
    - Tag v4.24.0 (commit 63adffec, 537 source files): Hailo-8 and Hailo-8L.
  - What is not in either repository:
    - the device firmware, a binary under Hailo's firmware licence;
    - the kernel driver, GPL-2.0 in `hailo-ai/hailort-drivers`;
    - the model compiler (Dataflow Compiler), closed.
  - Configure-time fetching: CMake's FetchContent pulls each external into `hailort/external/` inside the source tree.
    - Building only the runtime library (`HAILO_BUILD_TOOLS=OFF`) needs 10 externals for 5.5.0 (CLI11, DotWriter, Eigen, nlohmann/json, minja, protobuf, readerwriterqueue, spdlog, tl-expected, xxHash) and 8 for 4.24.0 (no minja, no tl-expected).
    - Each is pinned upstream by a commit.
  - On Hailo-10H, the host library talks over PCIe to a server inside Hailo's firmware image. Their protocol and its service names live in this source.
- **Measured 2026-11-21 in Docker on this Mac** (Ubuntu 24.04 arm64, GCC 13, with network): `libhailort.so.5.5.0` and `libhailort.so.4.24.0` build. No device is attached.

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
| HLO-1 | HailoRT v5.5.0 (commit e7727f74) and v4.24.0 (commit 63adffec) SHALL be imported whole under `accelerators/hailo/runtime-5` and `accelerators/hailo/runtime-4`, apart from their CI files and the repository images. |
| HLO-2 | `accelerators/third-party.lock` SHALL pin every external the two runtime libraries need, each by URL and SHA-256 of a source archive of the commit the upstream build names. `accelerators/scripts/fetch-third-party` SHALL download and check each into `vendor/accelerators/<line>/<name>-src`. IF a digest differs, THEN it SHALL stop and remove what it wrote. |
| HLO-3 | The build SHALL take each external from `vendor/accelerators` with CMake's network access turned off (`FETCHCONTENT_FULLY_DISCONNECTED`), and SHALL fail, naming the missing external, when one has not been fetched. |
| HLO-4 | `accelerators/scripts/build-hailo <line> <platform>` SHALL build the runtime library of `runtime-5` or `runtime-4` for `linux-aarch64` or `linux-x86_64`, inside the image of `accelerators/docker/build.Dockerfile` pinned by digest, run with `--network none`. It SHALL write the library and a SHA-256 of it to an output folder. |
| HLO-5 | `security/threat-model.md` SHALL list the Hailo runtime as imported code that reaches a device over PCIe, with the firmware and the kernel driver as pinned vendor binaries outside the repository. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| HLO-1 | `diff -r` of each import against its tag shows only the excluded files. | Owed. |
| HLO-2 | `fetch-third-party` fills `vendor/accelerators`; a lock entry with a changed digest stops it. | Owed. |
| HLO-3 | A build with one external removed fails naming it. | Owed. |
| HLO-4 | The four builds (two lines, two platforms) with `--network none`; their digests are recorded. | Owed. |
| HLO-5 | Review. | Owed. |

## Design

**The vendor's names are kept.** `vision/` renamed the codebase it took in but kept the names of the vendor SDKs it uses (the Sophgo and Rockchip libraries). HailoRT is in that position: it is the vendor's own device SDK.
- On Hailo-10H, its host library speaks a protocol to a server inside Hailo's firmware, and the names in that protocol are strings in this source. Renaming them cannot be checked without a device, and a wrong rename would only show as a card that stops answering.
- So the import keeps HailoRT's names. Antinet's names are on everything it adds around the runtime: the worker, the bundle roles and the build scripts.
- This choice can be reversed once a device run can prove a rename safe.

**Why two lines.** Hailo-8/8L (on the market since 2020 and in industrial boxes now) is supported only by the 4.x line, and Hailo-10H only by 5.x. Both are wave 1.

**Offline build.** The upstream build downloads its externals into the source tree. Here the lock file fetches them once, by digest, into `vendor/accelerators`. The build points FetchContent at those folders with downloads switched off, as `micro/` does with its third-party sources.

**Alternatives considered:**
- *Only the 5.x line.* Rejected: it drops Hailo-8, which is in industrial boxes today.
- *Renaming the runtime.* Rejected for now; see above.
- *Using Hailo's prebuilt packages.* Rejected: HWC-11 asks for the source as ours, and the prebuilt packages could not take the edits the next spec needs (loading from verified buffers).

## Risks and open questions

- **No device here:** nothing in this spec proves the library drives a card. The next spec's device runs need a Hailo-8 and a Hailo-10H board.
- **Upstream releases** are one squashed commit each, so a fix is taken by comparing the new tag with this import by hand.

## Status log

- 2026-11-21: Drafted and approved by delegation.
