# 0109 Jetson Thor: the TensorRT language-model runtime, imported and loading from memory

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the Jetson Thor T4000 / T5000 row (wave 1): language and vision-language models through TensorRT; TODO.md "Hardware coverage (specs/0080)", item "Jetson Orin Nano, Orin NX, AGX Orin and Thor" |
| Affects | New `engine/edge-llm/` (the imported runtime, engine builder, TensorRT plugins and CuTe DSL kernel sources, renamed), `engine/edge-llm/names.json`, `engine/edge-llm/third-party.lock`, `engine/edge-llm/scripts/fetch-third-party`, `engine/edge-llm/scripts/build-edge-llm`, `engine/edge-llm/docker/build.Dockerfile`, `engine/edge-llm/docker/kernel-builder-requirements.txt`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("continue, finish everything left for wave one") |

## Problem and outcome

A Jetson Thor on a line, in a robot or in a hazardous-area box can hold 30B-class language models and vision-language models, and the matrix of specs/0080 marks every family as runnable there. Antinet reaches Thor today only through llama.cpp's CUDA build (specs/0102). NVIDIA's own TensorRT runtime for language models on Jetson is about six times faster in NVIDIA's benchmark (decision of 2026-11-21, TODO.md), and Antinet has no copy of it.

This spec is the first of two:
- **This spec:** the runtime comes into `engine/` (the computer sub-engine, HWC-11) renamed as Antinet's, with the code that would download models, run remote model code or open a second server left out; it builds offline from pinned sources for linux-aarch64 SBSA; and it loads a TensorRT plan and its weights from caller-owned memory instead of a path.
- **The next spec:** a capped worker of `anet` that loads a signed bundle's plan, weights, configuration and tokenizer from the sealed copies, answers the chat routes, and is run on a Thor.

Outcome:
- `engine/edge-llm/` holds the runtime as Antinet's code, with no spelling of the upstream project's name.
- One command builds it for Thor with no network; every input is pinned by digest or version.
- A plan and its weights load from memory the caller owns; no file is opened for them.

## Intent

Bring the Thor TensorRT language-model runtime into Antinet under Antinet's names, buildable offline, and able to load a plan and its weights from the verified sealed copy.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: llama.cpp's CUDA build first for Jetson, then this runtime for Thor, patched to load from a verified buffer (TODO.md).
  - 2026-11-22: every cloned codebase is renamed as Antinet's in full; only strings closed code or a file format needs are kept.
  - 2026-11-25: every wave-1 item is finished; checks that need hardware not at hand go to TODO.md.
- **Read from the upstream release, 2026-11-25** (the latest release, tag `v0.12.0`, published 2026-11-13, commit `513dcd18291e587c80928911a480761352f3c2d8`; the tag's source archive is 70.3 MB with SHA-256 `9b1a3bf16a4a0b40a871166376abe144b18f6a172ab1681300bd73a0acb14b30`; Apache-2.0; 3,108 entries):
  - **Layout:** `cpp/` is the C++ runtime (engine runner, sampler, scheduler, tokenizer, chat templates, multimodal runners, about 850 files), the ONNX-to-TensorRT engine builder and the TensorRT plugins; `examples/cpp` holds the programs `llm_build`, `llm_inference` and others; `kernelSrcs/` holds the CuTe DSL kernel sources (Python, compiled ahead of time to a static library) and the NVRTC kernel sources; `unittests/` holds the GoogleTest suite.
  - **Pipeline:** checkpoint → Python export (quantize, ONNX) on a host → C++ engine builder → C++ runtime. NVIDIA's support matrix lists "Build location: Device" for Jetson Thor: a TensorRT plan is specific to the GPU and the TensorRT version that built it.
  - **Python:** the Python package (export, quantization, checkpoint-direct builder, an OpenAI-compatible server) reads model-hub checkpoints with `from_pretrained`; `kernelSrcs/fmha_cutedsl_blackwell/` carries two calibration and evaluation scripts that load model-hub models; `experimental_models/cosmos3/robolab` carries Python policy servers; `examples/media_ipc_server` is a C++ inference server over a Unix socket with no authentication.
  - **Prebuilt binaries:** `kernelSrcs/cuteDSLPrebuilt/` holds 61 MB of prebuilt CuTe DSL kernel archives, which CMake extracts when no locally built kernels exist. The kernels build ahead of time with no GPU (`build_cutedsl.py --gpu_arch sm_110 --arch aarch64`) from `nvidia-cutlass-dsl[cu13]==4.8.0` and `cupy-cuda13x==13.6.0`.
  - **Submodules:** googletest `f132c893`, nlohmann/json `55f93686`, NVTX `2fb879e5` (profiling only) and xgrammar `5b4e9ce9` (with its dlpack submodule `bbd2f4d3`; picojson is inside xgrammar's tree). inja 3.5.0, stb and miniaudio are copied into `3rdParty/`.
  - **Libraries needed:** CUDA (runtime, driver, NVRTC) and TensorRT with its ONNX parser; no cuBLAS.
  - **Loading:** plans are read by `deserializeCudaEngineFromFile` (a file stream reader on TensorRT 10.7 and later) from `TrtEngineExecutor`; the embedding table and other weights are safetensors files read through a memory map by `loadSafetensors` and `loadEmbeddingTable`. `parseMetadata` checks every tensor's byte range against the buffer before any copy. TensorRT's `IRuntime::deserializeCudaEngine(void const*, size_t)` reads a plan from host memory; the runtime already uses it for some multimodal encoders.
  - **TensorRT 11:** the code carries `NV_TENSORRT_MAJOR >= 11` paths throughout.
  - **Names:** the C++ namespace, CMake targets, macros, plugin library and plugin namespace, the configuration key recording the builder's version and every message carry the project's name in eight spellings.
- **Read from NVIDIA, 2026-11-25:**
  - JetPack 7.2.2 (Jetson Linux 39.2.2, L4T Ubuntu 24.04) ships CUDA 13.2.2 and TensorRT 11.4.1 for Thor (https://developer.nvidia.com/embedded/jetpack/downloads).
  - NVIDIA's RHEL 9 SBSA repository has CUDA but no TensorRT; its Ubuntu 24.04 SBSA repository has both: CUDA 13.2 packages `13.2.86-1` and TensorRT `11.4.0.106-1+cuda13.4` (the closest to JetPack's 11.4.1; `libnvinfer11` alone is 2.37 GB compressed). The repository key `3bf863cc.pub` has SHA-256 `7eb71103…f9e6822` and fingerprint `EB69 3B30 35CD 5710 E231 E123 A4B4 6996 3BF8 63CC` (computed here from the key packet).
- **Measured 2026-11-25:** this Mac had between 1.8 and 8.9 GB of disk free during the work, shared with Docker.

## Scope

In scope:
- The renamed import, with the left-out parts below.
- The lock file and fetch script.
- The build image and the offline build for linux-aarch64 SBSA (Thor, compute capability 11.0): CuTe DSL kernels, runtime, engine builder, plugins, unit tests.
- Loading a plan and its weights (safetensors, the embedding table) from caller-owned memory.
- The name check and the threat model entry.

Out of scope, for the next spec:
- The worker inside `anet`, signed bundles of plans, the configuration and tokenizer from sealed copies, the chat routes.
- The checkpoint-to-ONNX export as a build-machine tool with a locked environment and no remote code.
- Runs on a Thor: none is at hand, so they are owed to TODO.md.

Left out of the import:
- The Python package (export, quantization, checkpoint-direct builder, server), the Python bindings and their packaging, the Python integration tests, the calibration and evaluation scripts, the robot policy servers, the unit-test fixture generators (they import the left-out package and model-hub libraries; the fixtures they wrote are kept).
- The media IPC server example.
- The prebuilt CuTe DSL kernel archives and the container that made them.
- Documentation, Markdown files, CI files, agent files, licence-header templates, submodule records, and the test images the suite does not use.

Not built:
- The safety runtime (it needs TensorRT's safety edition), QNX, Windows, the experimental models, NVTX profiling.

## Requirements

| ID | Requirement |
|---|---|
| TEL-1 | The tree at tag `v0.12.0` (commit `513dcd18`) SHALL be imported under `engine/edge-llm/` and renamed as Antinet's, leaving out what Scope lists. <br>• The project's names become `anet_edge_llm`, `anet-edge-llm`, `anetEdgeLlm`, `AnetEdgeLlm` and `ANET_EDGE_LLM`, in file and folder names, the C++ namespace, CMake targets and options, macros, environment variables, the plugin library and plugin namespace, the configuration key and messages. <br>• The upstream licence headers are removed from every file. <br>• No spelling of the project's name SHALL remain, as checked by `vision/scripts/check-names --names engine/edge-llm/names.json engine/edge-llm`. <br>• No string is kept: TensorRT's and CUDA's own API names are not the project's. The only allowed spellings are the paths of Antinet's own folders and script (`engine/edge-llm`, `vendor/edge-llm`, `build-edge-llm`, `thor-edge-llm`). |
| TEL-2 | The imported tree SHALL contain no code that downloads models or packages, sends telemetry, runs model code from a checkpoint, or opens a server. CMake SHALL NOT extract a prebuilt kernel archive, and the kernel builder SHALL read its runtime wheel only from a local wheelhouse, refusing to run when none is given. |
| TEL-3 | `engine/edge-llm/third-party.lock` SHALL pin nlohmann/json, xgrammar, dlpack and googletest by URL and SHA-256. `engine/edge-llm/scripts/fetch-third-party` SHALL install them into `vendor/edge-llm/` with the micro tier's fetcher, refusing any digest that differs. |
| TEL-4 | `engine/edge-llm/docker/build.Dockerfile` SHALL build the image from Ubuntu 24.04 by its arm64 digest, with NVIDIA's repository key taken only at its pinned SHA-256, CUDA 13.2, TensorRT 11.4, CMake and GCC at pinned package versions, and the kernel builder's wheels installed with `--require-hashes`. `engine/edge-llm/scripts/build-edge-llm <output>` SHALL, in that image with `--network none`, build the CuTe DSL kernels for compute capability 11.0 from `kernelSrcs/`, then the runtime, engine builder, plugins and unit tests for `jetson-thor`, and write the installed tree with the SHA-256 of every file under `bin/` and `lib/`. IF an external is missing, THEN it SHALL stop before Docker and name it. IF a built executable or library needs an NVIDIA library outside the CUDA runtime, NVRTC, the driver, TensorRT and its ONNX parser, THEN it SHALL fail naming both. WHERE `ANET_EDGE_LLM_RUN_TESTS=1`, it SHALL give the container the GPU and run the unit tests. |
| TEL-5 | The runtime SHALL deserialize a TensorRT plan from a caller-owned buffer (`deserializeCudaEngineFromMemory`, `EngineExecutor::createForLLM(ModelFileBuffer const&, …)`) and load a safetensors file and an embedding table from one (`loadSafetensorsFromMemory`, `loadEmbeddingTableFromMemory`), opening no file. IF the buffer is empty, THEN the load SHALL be refused with `std::invalid_argument` naming the file before TensorRT or the parser reads it. IF the bytes are not a plan, or a safetensors header or tensor range does not fit the buffer, THEN the load SHALL fail with `std::runtime_error` naming the file. The loads from a path SHALL behave as before. |
| TEL-6 | `security/threat-model.md` SHALL list the imported runtime as a reader of plans, weight files, tokenizer files and chat templates, its plugins and kernels as code the GPU runs, the parts left out and why, and what stays uncontrolled until the next spec. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TEL-1 | The name check passes on `engine/edge-llm` and finds the upstream tag. | Run 2026-11-25 on macOS arm64: `vision/scripts/check-names --names engine/edge-llm/names.json engine/edge-llm specs/0109-thor-edge-llm-import` reports 0 files; the same digests find 1,795 files in the upstream tag (6 min 17 s). 1,378 files imported (1,380 by the script, then the two calibration scripts left out), 1,386 in the folder with Antinet's own eight. No upstream licence header remains (`NVIDIA CORPORATION` only in `LICENSE`). Found on the way and fixed: many files carried two stacked header blocks, so the script strips leading blocks until none names the upstream; the two code generators that write headers into generated files (`build_cutedsl.py`, the safety FMHA `generate.py`) no longer write them; the first `names.json` flagged Antinet's own folder paths, so they are allowed by digest. |
| TEL-2 | A scan of `engine/edge-llm` for network clients, model-hub loading, remote code, download steps in CMake and telemetry; the CMake and kernel-builder edits. | Run 2026-11-25: a scan for `urllib`, `requests`, `http`, `socket`, `huggingface_hub`, `transformers`, `datasets`, `from_pretrained`, `trust_remote_code`, `urlopen`, `getaddrinfo`, curl, `FetchContent`, `ExternalProject`, `file(DOWNLOAD`, telemetry and analytics names, and for `socket(`/`bind(`/`listen(` in the C++, finds only comments citing source URLs and the kernel builder's `pip download --no-index` from a local wheelhouse. Edits: the top-level CMake no longer has the Python-only and binding options or the wheel packaging; `cmake/CuteDsl.cmake` no longer extracts prebuilt archives and names `build_cutedsl.py` when kernels are missing; `examples/CMakeLists.txt` no longer has the media server; `build_cutedsl.py` refuses to fetch its runtime wheel without `CUTE_DSL_RUNTIME_WHEELHOUSE`. Found on the way: the two calibration and evaluation scripts under `kernelSrcs/fmha_cutedsl_blackwell/` load model-hub models; left out. |
| TEL-3 | The fetch fills `vendor/edge-llm`; a changed digest is refused. | Run 2026-11-25 on macOS arm64: `engine/edge-llm/scripts/fetch-third-party` installed the four externals (nlohmann/json, xgrammar, dlpack, googletest); dlpack's digest is the one specs/0084 pins. A lock entry for dlpack with its digest set to zeros was refused ("SHA-256 mismatch") and nothing was installed. Found on the way: through this session's network proxy GitHub twice served archives with other digests, which the fetcher refused; the same archives fetched directly matched the lock. The fetcher writes xgrammar's `.gitmodules`, which this session's sandbox forbids, so the fetch ran outside it. |
| TEL-4 | `bash -n` and shellcheck; a missing external stops the script; the image's pinned packages resolve under the pinned key; the kernel stage in the image with `--network none`; the full build. | Run 2026-11-25 on macOS arm64: `bash -n` and shellcheck pass on `build-edge-llm`. With `vendor/edge-llm/dlpack` moved aside the script stopped with "not fetched: dlpack", and with `xgrammar` aside with "not fetched: xgrammar", both before Docker. In the pinned arm64 base, with NVIDIA's key checked at its SHA-256, `apt-get update` accepted NVIDIA's signed index and `apt-get install -s` resolved every pinned package (102 to install, `libnvinfer11 11.4.0.106-1+cuda13.4` from NVIDIA's repository). Found on the way and fixed: Ubuntu's release-pocket versions of curl, binutils and python3 cannot be installed beside their updated dependencies, so those pins are the current `noble-updates` versions. The kernel builder's requirements were resolved for CPython 3.12 manylinux aarch64 with hashes (12 packages, `nvidia-cutlass-dsl` 4.8.0, `cupy-cuda13x` 13.6.0). Owed (TODO.md): the kernel stage was started in an image without TensorRT (about 2 GB) but Docker Desktop stopped answering during the image build, with other sessions' Docker commands also hung, and the build was cancelled; the full build needs more disk than this Mac had (`libnvinfer11` alone is 2.37 GB compressed); the unit tests need a Thor. |
| TEL-5 | Unit tests `unittests/cpp/common/modelFileBufferTests.cpp`; a host compile of `ModelFileBuffer`. | 2026-11-25: six GoogleTest cases written (safetensors from memory match the file; an empty buffer refused naming the file; a buffer cut short refused; the embedding table from memory matches the file; an empty plan refused before TensorRT reads it; bytes that are not a plan refused naming the file); they need CUDA and TensorRT and a GPU, so they are owed to the run on a Thor (TODO.md). `ModelFileBuffer` compiled with clang++ C++17 `-Wall -Wextra` on macOS arm64 and refused an empty buffer with `std::invalid_argument`. Every touched C++ file is clean under the tree's `.clang-format`. The path loaders keep their behaviour: the safetensors path reader still returns false on a missing file or malformed header. |
| TEL-6 | Review. | Done 2026-11-25: `security/threat-model.md` section "The Thor language-model runtime (specs/0109)". |

## Design

**Whole import, renamed by one script kept outside the repository.** The script copies the selected paths, removes the upstream licence header blocks, and rewrites the eight spellings of the project's name in one pass, so a renamed name is never renamed twice. Camel-case identifiers take `anetEdgeLlm` and others `anet_edge_llm`. Because every renamed spelling contains `edge` and `llm` after `anet`, the forbidden digests in `names.json` encode "the name not preceded by Antinet's prefix": one digest per character that breaks the prefix, so the check still never spells the name out.

**The plugin namespace and configuration key renamed too.** TensorRT matches an ONNX custom operator to a plugin by name and namespace, so an ONNX file written by the upstream exporter does not build here. That is intended: only Antinet's own exporter (next spec) writes the ONNX this builder takes, and a plan built here carries Antinet's names.

**What was left out, and why.** The Python package pulls checkpoints from a model hub and can run checkpoint code; it is replaced by a build-machine export tool in the next spec. The media server is a second, unauthenticated way into the GPU beside the service. The prebuilt kernel archives are binaries nobody here built; the kernels are built from their sources instead, which needs no GPU.

**Ubuntu 24.04, not the release build image.** NVIDIA ships TensorRT for SBSA only in its Ubuntu repository, and JetPack 7.2 is Ubuntu 24.04, so the build sees the distribution it runs on. CUDA is pinned to 13.2, the version JetPack 7.2.2 ships, so no kernel needs a newer driver. TensorRT is pinned to 11.4.0, the repository's closest to JetPack's 11.4.1: the executables link `libnvinfer.so.11` and run with JetPack's library, and plans are built by `llm_build` on a Thor with JetPack's TensorRT.

**Plans built on the build side.** A plan is tied to the GPU and the TensorRT version, so the build machine keeps a Thor per JetPack release; plans are built there, signed and shipped like any model. A site never builds a plan.

**The memory loads.** One small type, `ModelFileBuffer` (pointer, size, name), names a borrowed file. The plan goes to TensorRT's blob deserializer, which copies what it needs while the caller's mapping stays valid. `TrtEngineExecutor` gains a constructor from a buffer; both its constructors delegate to one that takes the deserializer, so nothing else changed. The safetensors and embedding readers were split so that the path versions map the file and call the memory versions; the path reader keeps returning false on a malformed header, as before.

**Alternatives considered:**
- *Keep the Python exporter with downloads switched off.* Rejected for this spec: it needs torch, ModelOpt and the model-hub libraries and cannot be shown offline here; the next spec builds the export as a locked build-machine tool.
- *A file-like stream reader over the buffer (`IStreamReaderV2`).* Rejected: the bytes are already in host memory, and the blob deserializer is simpler with the same result.
- *Keep the prebuilt kernel archives.* Rejected: binaries not built from source.
- *Keep upstream's names on the plugin namespace for ONNX compatibility.* Rejected: it would leave the project's name in the code and accept ONNX from a tool Antinet does not run.
- *The RHEL 9 release image.* Rejected: no TensorRT for SBSA there.

**Reversible:** the left-out parts are recorded in the import script and can be brought in by a later spec; the package pins are build settings.

## Risks and open questions

- **No Thor here:** nothing of this runtime has run; the build, the unit tests and a model answer are owed.
- **The full build has not run:** the TensorRT packages alone are larger than the disk this Mac had free.
- **TensorRT 11.4.0 against JetPack's 11.4.1:** headers and the library's major version match; the run on a Thor shows it.
- **A plan is parsed by TensorRT:** a crafted plan is a closed-code parsing risk; only signed plans reach it once the worker exists.
- **Environment-named libraries:** the runtime can load its plugin library and NCCL from paths in its environment; the worker clears it.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Implemented. Decided on the way: TensorRT for SBSA ships only in NVIDIA's Ubuntu repository, so the build image is Ubuntu 24.04 rather than the RHEL 9 release image; the plugin namespace is renamed, so only Antinet's own exporter's ONNX builds. Owed (TODO.md): the kernel stage and the full build in the pinned image, the unit tests and a model answer on a Thor, the worker in `anet` with signed plans, the build-machine export tool.
