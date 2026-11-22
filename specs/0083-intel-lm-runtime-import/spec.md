# 0083 Intel language models: runtime import, rename and offline build

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the Intel iGPU/Arc and Core Ultra NPU rows (wave 1), language and vision-language models; TODO.md "Hardware coverage (specs/0080)", item "Intel iGPU, Arc and Core Ultra NPU" |
| Affects | New `engine/lm/` (the imported language-model runtime and its tokenizer library, renamed), `engine/lm/third-party.lock`, `engine/lm/scripts/fetch-third-party`, `engine/lm/scripts/build-lm`, `engine/lm/scripts/smoke-test`, `engine/lm/names.json`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-22 ("we need all as long as we can rename to ours, test and build … continue") |

## Problem and outcome

Most industrial PCs bought since 2024 carry an Intel Core Ultra processor, with an NPU and an Arc iGPU beside the CPU. Antinet runs language models on those machines only on the CPU, or on the iGPU through Vulkan. The NPU runs none, and the iGPU path misses Intel's own kernels. Intel's specialist for language models on its GPUs and NPUs is the OpenVINO language-model runtime with its tokenizer library (research of 2026-11-21, TODO.md). Antinet has no copy of it.

This spec is the first of two:
- **This spec:** the runtime and its tokenizer library come into `engine/` (the computer sub-engine, HWC-11) renamed as Antinet's, build offline from pinned sources for Linux arm64 and x86-64 against the OpenVINO 2026.4.1 runtime Antinet already ships, and answer a prompt on the CPU.
- **The next spec:** makes it a language-model backend of `anet`, loading signed models from verified memory on the CPU, GPU and NPU.

Outcome:
- `engine/lm/` holds the runtime as Antinet's code.
- One command builds it offline for each platform.
- A smoke test loads a GGUF language model and answers on the CPU.

## Intent

Bring the Intel language-model runtime into Antinet under Antinet's names and prove it builds and answers.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: OpenVINO's language-model runtime is the Intel specialist (TODO.md).
  - 2026-11-22: every cloned codebase is renamed as Antinet's in full; only strings closed code or a file format needs are kept; whether a target can be run here is no reason to skip it.
- **Read from source, 2026-11-22:**
  - **Versions:** the runtime's tag 2026.4.1.0 (commit ab01d177) matches the OpenVINO 2026.4.1 runtime Antinet ships. Its tokenizer library is a submodule at commit 9bfda529.
  - **Size:** about 520 C/C++ files in `src/cpp`, `src/c` and the tokenizer library's `src`.
  - **Namespaces:** the runtime's C++ namespace is `ov::genai`, nested in OpenVINO's `ov`, and much of its code names OpenVINO types unqualified. Its C API prefix is `ov_genai_`.
  - **Model-file keys:** it writes and reads two keys in a tokenizer model's metadata: `openvino_genai_version` and `openvino_tokenizers_version`.
  - **Fetched at configure time:** nlohmann/json 3.11.3, minja 3e4c61c6, safetensors.h 974a85d7, gguf-tools bac796ad, xgrammar v0.1.31 (with its dlpack submodule; googletest and cpptrace are switched off), sentencepiece 0.2.1 and PCRE2 10.48.
  - **GGUF:** it reads GGUF files directly: llama, qwen2 and qwen3 by default.
- **Measured 2026-11-22 in Docker** (Ubuntu 24.04 arm64, GCC 13, with network): the runtime, its C API and the tokenizer library build against the 2026.4.1 Linux arm64 archive.

## Scope

In scope:
- The renamed import.
- The lock file and fetch script.
- The offline build for `linux-aarch64` and `linux-x86_64`.
- A CPU smoke test through the renamed C API.
- The name check.
- The threat model entry.

Out of scope, for the next spec:
- The backend inside `anet`.
- Loading signed models from verified memory.
- The GPU and NPU runs: there is no Intel machine here, so they are owed to TODO.md.
- Ahead-of-time NPU blobs.
- The build-machine converter for OpenVINO IR models.

Not built:
- The Python and JavaScript bindings, the samples, the tools and the tests of the imported tree (kept, renamed).
- Windows.

## Requirements

| ID | Requirement |
|---|---|
| LMI-1 | The runtime at tag 2026.4.1.0 (commit ab01d177), with its tokenizer library at commit 9bfda529 inside it, SHALL be imported under `engine/lm/` and renamed as Antinet's, leaving out the CI files, documentation site, READMEs and other upstream documents. <br>• The runtime becomes `anet_lm` and its tokenizer library `anet_lm_tokenizers`. <br>• The C++ namespace `ov::genai` becomes `ov::anet_lm`; it stays nested in OpenVINO's own `ov`, a dependency that keeps its name. <br>• The C API prefix `ov_genai_` becomes `anet_lm_`. <br>• No other spelling of either project's name SHALL remain, as checked by `vision/scripts/check-names --names engine/lm/names.json engine/lm`. <br>• The only kept strings are the two model-metadata keys `openvino_genai_version` and `openvino_tokenizers_version`, which tokenizer model files carry. |
| LMI-2 | `engine/lm/third-party.lock` SHALL pin every external the build fetches, plus xgrammar's dlpack, by URL and SHA-256. `engine/lm/scripts/fetch-third-party` SHALL install them into `vendor/lm/` with the micro tier's fetcher, refusing any digest that differs. |
| LMI-3 | `engine/lm/scripts/build-lm <linux-aarch64|linux-x86_64> <output>` SHALL build the runtime library, its C library and the tokenizer library in the pinned build image with `--network none`, against the OpenVINO 2026.4.1 archive of the platform, with CMake's downloads switched off. It SHALL write the three libraries and their SHA-256 to the output folder. IF an external or the archive is missing, THEN it SHALL stop before Docker and name it. |
| LMI-4 | `engine/lm/scripts/smoke-test <platform>` SHALL build a C program against the renamed C API that loads a GGUF language model on the CPU and asks it one question, run it with `--network none`, and fail unless the answer is non-empty text. |
| LMI-5 | `security/threat-model.md` SHALL list the imported runtime as a reader of model files (GGUF, OpenVINO IR, tokenizer models) that `anet` does not reach until the next spec. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| LMI-1 | The name check passes on `engine/lm` and finds the upstream tag; the kept strings are allowed in `names.json`. | Run 2026-11-22: `vision/scripts/check-names --names engine/lm/names.json engine/lm` reports 0 files; the same digests find 1,020 files in the upstream tag. 1,182 files imported; the documentation site, READMEs, CI files, the third-party notices file and `.gitmodules` are left out. Kept: `openvino_genai_version`, `openvino_tokenizers_version`. |
| LMI-2 | The fetch fills `vendor/lm`; a changed digest is refused. | Run 2026-11-22: `engine/lm/scripts/fetch-third-party` installed the eight externals into `vendor/lm`; the five with digests published upstream matched them. A lock entry for minja with its digest set to zeros was refused ("SHA-256 mismatch") and nothing was installed. |
| LMI-3 | Both platforms build with `--network none`; a missing external stops the script, naming it. | Run 2026-11-22 on this Mac (Docker Desktop, x86-64 under emulation), `--network none`, four jobs (twelve ran out of the 8 GB the build machine has): linux-aarch64 `libanet_lm.so.2026.4.1.0` 3cbd7985…, `libanet_lm_c.so.2026.4.1.0` 52ad56ed…, `libanet_lm_tokenizers.so` b49485a8…, the same digests in three builds; linux-x86_64 52813b40…, 1aa0e954…, a37f202d…, the same in two builds. With `vendor/lm/pcre2` moved aside the script stopped with "not fetched: pcre2". The x86-64 archive is OpenVINO's `openvino_toolkit_ubuntu22_2026.4.1.22982.07f9c262b05_x86_64.tgz`, checked against Intel's published SHA-256 (e2541afe…). |
| LMI-4 | The smoke test on `linux-aarch64` with Qwen3-0.6B (Q4_K_M, the engine's test model). `linux-x86_64` under emulation. | Run 2026-11-22: `smoke-test linux-aarch64` and `smoke-test linux-x86_64` with the engine's Qwen3-0.6B Q4_K_M: both answered "Okay, the user is asking for the capital of France in one word. … The capital is Paris" and exited 0. Found on the way and recorded in TODO.md: the GGUF reader opens the model read-write, so the test reads a copy; on arm64 the CPU plugin cannot build the matrix multiply at its default f16 precision, so the test runs in f32 with dynamic quantization off. A C++ probe with the same settings had SmolLM2-135M (f16 GGUF) answer "The capital of France is Paris." |
| LMI-5 | Review. | Done 2026-11-22: `security/threat-model.md` section "The Intel language-model runtime (specs/0083)". |

## Design

**Why `ov::anet_lm` and not a namespace of our own.** The runtime's code sits inside OpenVINO's `ov` namespace and names OpenVINO's types unqualified. Moving it out of `ov` would mean qualifying thousands of references by hand, with nothing gained. OpenVINO is a dependency, like the runtime libraries `vision/` links, and keeps its name. Only the runtime's own name changes.

**The kept keys.** Tokenizer model files written by the standard converter carry the two metadata keys, and the runtime checks them. Renaming them would make every standard tokenizer model look foreign. They are a file format's strings, like `.tflite` in `micro/`.

**Smoke test on GGUF.** The runtime reads GGUF itself, so the engine's own test model proves the CPU path with no conversion step and no network.

**Build image.** The accelerator tier's build image (`accelerators/docker/build.Dockerfile`, pinned per-platform digests) has the same toolchain this needs, so it is reused rather than duplicated.

## Risks and open questions

- **GPU and NPU unproven here:** the GPU and NPU paths, and the NPU's ahead-of-time blobs, cannot run here. They are owed to an Intel Core Ultra machine.
- **Rename versus Python converter:** the rename must leave the tokenizer library's operator names intact, since tokenizer models name them. The name check and the smoke test, which builds a tokenizer from the GGUF, will show whether it does.

## Status log

- 2026-11-22: Implemented. The GPU and NPU runs and the backend inside `anet` are the next spec; the two findings are in TODO.md.
- 2026-11-22: Drafted and approved by Ibrahim Rayamah's instruction of that day.
