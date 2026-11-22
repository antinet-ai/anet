# 0084 AMD NPU language models: runtime import, rename and offline build

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the AMD Ryzen AI NPU row (wave 1), language and vision-language models; TODO.md "Hardware coverage (specs/0080)", item "AMD Ryzen AI NPU" |
| Affects | New `engine/npu-lm/` (the imported runtime, its engine kit, kernel sources, launch library, Python binding and weight converter, renamed), `engine/npu-lm/third-party.lock`, `engine/npu-lm/tokenizers-Cargo.lock`, `engine/npu-lm/names.json`, `engine/npu-lm/docker/build.Dockerfile`, `engine/npu-lm/scripts/fetch-third-party`, `engine/npu-lm/scripts/build-npu-lm`, `engine/npu-lm/scripts/convert-test`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-22 ("we need all as long as we can rename to ours, test and build … continue") |

## Problem and outcome

AMD Ryzen AI processors (Strix, Krackan, Gorgon) carry an XDNA 2 NPU beside the CPU and GPU, and industrial PCs built on them are on sale. Antinet runs nothing on that NPU. AMD's specialist for language models on it is an open runtime with its own engine library, NPU kernel sources and a weight converter (research of 2026-11-21, TODO.md). Antinet has no copy of it.

This spec is the first of two:
- **This spec:** the runtime, its engine kit, kernel sources and converter come into `engine/` (the computer sub-engine, HWC-11) renamed as Antinet's. The NPU engine libraries and the runtime's NPU-free unit tests build offline from pinned sources for Linux x86-64, and the converter turns the engine's GGUF test model into the NPU weight format.
- **The next spec:** removes the runtime's model downloader and update check, builds the kernels from source with the pinned kernel toolchain, and makes the runtime a language-model backend of `anet` that loads signed models.

Outcome:
- `engine/npu-lm/` holds the runtime as Antinet's code.
- One command builds the engine libraries offline.
- The converter writes NPU weights from a GGUF model, the same bytes on every run.

## Intent

Bring the AMD NPU language-model runtime into Antinet under Antinet's names and prove it builds and converts.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: this runtime is the AMD NPU specialist (TODO.md).
  - 2026-11-22: every cloned codebase is renamed as Antinet's in full; whether a target can be run here is no reason to skip it.
- **Read from source, 2026-11-22** (main branch, commit 8c7ce608 of 2026-11-21; the last release lacks the engine kit):
  - **Layout:** `src/` is the runtime (command line, server, model code, tokenizer and grammar glue, about 600 C++ files). The engine kit has the NPU engine libraries (`FLM_DLL`, 422 C++ files, one library per model family), the kernel sources (built with AMD's AIE compiler and Peano), a launch library, a Python binding and the GGUF-to-Q4NX weight converter.
  - **Prebuilt binaries:** the tree carries 615 MB of prebuilt engine libraries and Windows DLLs (`src/lib`) and 84 MB of prebuilt kernels (`src/xclbins`). Antinet builds from source and leaves them out.
  - **Network code:** the runtime's command line and server include a model downloader (Hugging Face and ModelScope, over curl) and an update check against the upstream releases.
  - **Engines:** x86-64 Linux only; built with g++ and AVX-512 flags against XRT's headers and `libxrt_coreutil`, with Boost.
  - **XRT:** Ubuntu 26.04 ships XRT 2.21.75 (`libxrt-dev`), the same version the runtime's portable build fetches.
  - **Fetched at configure time:** tokenizers-cpp acbdc5a2 (with sentencepiece 11051e3b and msgpack 092bc69b, and the Rust `tokenizers` crate 0.21 with no lock file), xgrammar 97787376 (with dlpack bbd2f4d3), libjpeg-turbo 3.2.0, libwebp 1.6.0, opus 1.6.1, libogg 1.3.6 and libvorbis 1.3.7.
  - **Model-file strings:** the weight format has no magic bytes carrying the project's name; model configs carry a minimum-version key, which the rename turns into Antinet's own key, since Antinet converts its own models.
  - **Converter:** Python with numpy, gguf, mpmath, safetensors and torch, pinned in the kit's requirements; it reads GGUF and writes `model.q4nx` and the tokenizer as `tokenizer.json`.

## Scope

In scope:
- The renamed import.
- The lock file, the tokenizer crates' lock and the fetch script.
- The offline build of every NPU engine library and of the runtime's unit tests that need neither an NPU nor a model file, for `linux-x86_64`.
- A converter run on the engine's GGUF test model.
- The name check.
- The threat model entry.

Out of scope, for the next spec:
- Removing the downloader and the update check, and building the runtime's command line and server.
- The kernels, built from source with the pinned AIE compiler and Peano.
- The backend inside `anet` and loading signed models.
- NPU runs: there is no Ryzen AI machine here, so they are owed to TODO.md.

Not built:
- The Windows paths (installers, DLL import libraries) and the second NPU runtime (HRX), kept renamed.

## Requirements

| ID | Requirement |
|---|---|
| NLI-1 | The tree at commit 8c7ce608 SHALL be imported under `engine/npu-lm/` and renamed as Antinet's, leaving out the CI files, documentation, Markdown documents, notices, the binary licence, Windows installers and DLLs, Debian packaging, the prebuilt engine libraries and kernels, and the test-bench media. <br>• The project's names become `AnetNpuLm`, `anet_npu_lm` and `ANET_NPU_LM`; the kit's folders become `dev-kit/engines`, `dev-kit/kernels`, `dev-kit/q4nx_converter`, `dev-kit/python_binding` and `dev-kit/aie2p-launchlib`. <br>• Model downloads from the upstream organization's repositories point at `https://models.invalid/` (a name reserved never to resolve), the JSON schema identifiers become `urn:anet-npu-lm:schemas:`, and every other link to the upstream project's sites is removed. <br>• No spelling of the project's name SHALL remain, as checked by `vision/scripts/check-names --names engine/npu-lm/names.json engine/npu-lm`. <br>• No string is kept. |
| NLI-2 | `engine/npu-lm/third-party.lock` SHALL pin every external listed under Context by URL and SHA-256, and `engine/npu-lm/tokenizers-Cargo.lock` SHALL pin every Rust crate of the tokenizer library with its registry checksum. `engine/npu-lm/scripts/fetch-third-party` SHALL install the externals into `vendor/npu-lm/` with the micro tier's fetcher, refusing any digest that differs, and vendor the crates with `cargo vendor --locked`, which refuses any crate whose checksum differs. |
| NLI-3 | `engine/npu-lm/docker/build.Dockerfile` SHALL build the image from Ubuntu 26.04 by its amd64 digest with XRT, Boost, GCC, CMake, the DRM and UUID headers and Rust at pinned package versions. `engine/npu-lm/scripts/build-npu-lm <output>` SHALL, in that image with `--network none`, build every engine library of `dev-kit/engines` and the runtime's NPU-free unit tests, run the tests, and write the libraries and their SHA-256 to the output folder. IF an external is missing, THEN it SHALL stop before Docker and name it. IF any engine fails to build or any test fails, THEN it SHALL fail naming it. |
| NLI-4 | `engine/npu-lm/scripts/convert-test` SHALL run the converter in a locked Python environment on the engine's Qwen3-0.6B GGUF test model, twice, and fail unless both runs write the same non-empty `model.q4nx` and `tokenizer.json`. |
| NLI-5 | `security/threat-model.md` SHALL list the imported runtime as a reader of model files (GGUF, Q4NX, tokenizer files) and the kernels as code the NPU executes, neither reached by `anet` until the next spec, and SHALL record that the downloader and update check are not built. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NLI-1 | The name check passes on `engine/npu-lm` and finds the upstream commit. | Run 2026-11-22: `vision/scripts/check-names --names engine/npu-lm/names.json engine/npu-lm` reports 0 files; the same digests find 1,813 files in the upstream commit. 5,367 files imported. Found on the way and fixed: removing the upstream model links emptied the catalog's `url` fields and the schema identifiers, which the runtime's catalog checks reject, so model links now point at `models.invalid` and schema identifiers at Antinet's URN; the renamed backend id now sorts before `core`, so `src/test/model_backend/test_model_backend.cpp` expects that order. No string is kept. |
| NLI-2 | The fetch fills `vendor/npu-lm`; a changed digest is refused. | Run 2026-11-22: `engine/npu-lm/scripts/fetch-third-party` installed the ten externals into `vendor/npu-lm` (the five codec digests match the ones the upstream build pins) and vendored the tokenizer's 80 crates (tokenizers 0.21.4). A lock entry for libogg with its digest set to zeros was refused ("SHA-256 mismatch") and nothing was installed; a crate lock with one checksum changed (ahash 0.8.12) stopped `cargo vendor --locked` with exit 101 ("unable to verify that `ahash v0.8.12` is the same as when the lockfile was generated"). |
| NLI-3 | The build with `--network none`; a missing external stops the script, naming it. | Run 2026-11-22 on this Mac (Docker Desktop, x86-64 under emulation), `--network none`: all 36 engine libraries of `dev-kit/engines` built, with the same SHA-256 digests in two builds (for example `libqwen3_npu.so` e5ecd765…, `libllama_npu.so` d59dd6bc…, `libq4_npu_eXpress.so` 6e877dd3…), and the 11 NPU-free unit tests passed (top_k, sampler with 38 cases, http_guard, prefix_slot_cache, prompt_reuse, raw_rgb8, chat_tools, chat_continue, ignore_eos, model_backend, model_list_platform). With `vendor/npu-lm/dlpack` moved aside the script stopped with "not fetched: dlpack". Found on the way: the image needs the UUID and DRM headers, the Makefiles name `g++-13` (GCC 15 builds them through `MAKEFLAGS`), and the engines link the AIE binary utilities that Ubuntu's XRT package ships. Two of the runtime's tests do not build alone, upstream as here (`log_privacy` needs curl's headers; `model_extension_contracts` fails in the chat sources' CMake); recorded in TODO.md. |
| NLI-4 | `convert-test` passes. | Run 2026-11-22 on this Mac (uv, Python 3.12, torch 2.13.0): `engine/npu-lm/scripts/convert-test` converted Qwen3-0.6B Q4_K_M twice; `model.q4nx` 724,191,088 bytes (15515b98…) and `tokenizer.json` 7,035,965 bytes (65b6f2f3…), identical in both runs. |
| NLI-5 | Review. | Done 2026-11-22: `security/threat-model.md` section "The AMD NPU language-model runtime (specs/0084)". |

## Design

**x86-64 only.** The NPU sits only in AMD's x86-64 processors, and the engines are written with AVX-512 intrinsics, so there is no arm64 build to make.

**Ubuntu 26.04 for XRT.** It is the first Ubuntu release with XRT in the archive, at the version the runtime's own portable build pins, so no third-party package source is needed. The kernel toolchain of the next spec pins its own image.

**Engine libraries before the runtime.** The engine libraries are the code that drives the NPU and carries no network code. The runtime's command line and server do, so they wait for the next spec, which removes that code before anything of the runtime is built.

**The converter on GGUF.** The converter reads GGUF directly, so the engine's own test model proves it with no network and no other format.

## Risks and open questions

- **NPU unproven here:** no engine, kernel or model can run without a Ryzen AI machine. That run is owed.
- **Emulated build:** the engines build under x86-64 emulation on this Mac, slowly; a native x86-64 build machine is the release path.

## Status log

- 2026-11-22: Implemented. The image gained the UUID and DRM headers and Rust; upstream model links point at `models.invalid` and schema identifiers at Antinet's URN so the catalog checks still hold. Owed (TODO.md): the downloader and update check removal, the runtime build, the kernels from source, the backend inside `anet`, the NPU run on a Ryzen AI machine.
- 2026-11-22: Drafted and approved by Ibrahim Rayamah's instruction of that day.
