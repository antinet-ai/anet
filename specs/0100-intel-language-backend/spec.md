# 0100 Intel language models inside anet

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the Intel iGPU/Arc and Core Ultra NPU rows (LLM-S, LLM-M); the next spec named by specs/0083 |
| Affects | New `tools/anet-convert-lm` (the build machine's converter to OpenVINO IR); new crate `engine/crates/anet-language-protocol` (the language-worker protocol, moved out of `anet-npu-card`); new crate `engine/crates/anet-lm-worker` (the worker over the `engine/lm` runtime) and `engine/lm/scripts/build-lm-worker`; `engine/crates/anet-npu-card`, `engine/crates/anet-serve` (language models on the Intel worker, `--lm-worker`), `engine/crates/anet-trust` (the device setting), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-24 ("do these"; the choice between GGUF and OpenVINO IR bundles was put to him and delegated, and the stricter option is taken under his standing rule) |

## Problem and outcome

A plant buys industrial PCs with Intel Core Ultra processors: a CPU, an Arc iGPU and an NPU in one package. Antinet answers with language models there only on the CPU, or on the iGPU through Vulkan, missing Intel's own kernels and leaving the NPU idle. specs/0083 brought Intel's language-model runtime into `engine/lm/` and showed it answering on the CPU from a GGUF file, outside `anet`.

Outcome: a signed bundle of a language model in OpenVINO IR, converted on the build machine, answers the chat routes through a capped worker that loads it from the verified sealed copies on the device the site names (CPU or Intel GPU); the NPU is refused by name until its models are compiled ahead of time on the build machine.

## Intent

Make the Intel runtime a language-model backend of `anet`, on the same footing as the NPU card: signed bundles, sealed copies, a capped worker, the engine's budget and records, the chat routes.

## Context

- **The choice put to the user, 2026-11-24:** give the backend the GGUF bundles sites have, or OpenVINO IR bundles converted on the build machine. He delegated it ("do these"). Taken here: IR, for these facts:
  - **Read from source (`engine/lm`, tag 2026.4.1.0):** the runtime's C++ API builds a pipeline from a model string and a weights tensor, and a tokenizer from the tokenizer's and detokenizer's model strings and weights tensors: loading from memory needs no change to the runtime. Its GGUF reader opens files by path (read-write, specs/0083 finding), reads only llama, qwen2 and qwen3, and turns the file into an OpenVINO graph at load, which is a model conversion on the site.
  - **AGENTS.md hardware rules:** vendor model compilers run on the build machine, never on a site. The NPU needs static shapes and a compiled blob per driver version (TODO.md, specs/0080): a build-machine step is needed for the NPU whichever format the CPU and GPU take.
  - IR is the format the exporter writes for every architecture it supports, vision-language and speech models included, so later families add no reader.
- **Read from source (`anet-serve`, `anet-npu-card`):** the card's language path is a worker protocol (load a language model from sealed copies, generate with streamed pieces, counts, tool calls), a process started per model in its own cgroup and handed sealed copies, and a chat model behind the engine's budget and routes. Nothing in the protocol is specific to the card but the frame and speech kinds, which other runtimes also have.
- **Read from source (`anet-trust`):** a bundle lists several files, each with its digest, and a verified bundle holds a sealed copy of each.
- **Measured here:** this Mac is arm64 with no Intel GPU or NPU; Linux arm64 runs in Docker. The runtime answered on the CPU there in f32 (specs/0083).

## Scope

In scope:
- `tools/anet-convert-lm`: a local Hugging Face checkpoint to IR (model, tokenizer, detokenizer, configuration), offline, without remote code, int4, int8 or f16 weights, with an agreement check against the checkpoint;
- the language-worker protocol as a crate of its own, shared by the card and the Intel worker, gaining a load from several sealed files;
- the Intel worker: loads a bundle's IR from sealed copies through the runtime's memory constructors, answers chat with the model's template, streams pieces with counts;
- the service: `--lm-worker <file> --lm-cgroup <dir>`; a language-model bundle whose entry is `.xml` runs on it, on the site's `serve.device` (`cpu` or `gpu`), capped, under the engine's budget, recorded with its device and the worker's SHA-256; listing with an estimate from the IR's configuration;
- the build of the worker for Linux arm64 and x86-64.

Out of scope:
- the NPU: refused naming the ahead-of-time compile, which is the next spec;
- tools, response formats, media and token counts on the Intel worker: refused naming it, as on the card at specs/0094 (later specs);
- GGUF on the Intel runtime;
- Windows;
- the runs on Intel hardware (owed: an Arc iGPU and a Core Ultra machine).

## Requirements

| ID | Requirement |
|---|---|
| ILM-1 | `tools/anet-convert-lm <checkpoint> <out> --weights int4|int8|f16` SHALL convert a local checkpoint to IR with pinned exporter and tokenizer-converter versions, with the network off and remote code refused, writing the model, tokenizer and detokenizer IR and the configuration; IF the checkpoint names code to run or an architecture the exporter does not take, THEN it SHALL stop naming it. |
| ILM-2 | WHEN the converter finishes, it SHALL check the IR against the checkpoint on fixed prompts (greedy next tokens; top-1 agreement at least 0.99 for f16, 0.9 for int8 and int4) and write the figures beside the output; below the bound it SHALL fail. |
| ILM-3 | The language-worker protocol SHALL be its own crate, used by the card worker unchanged in behaviour, with a load that names several sealed files (version 7). |
| ILM-4 | WHERE a language-model bundle's entry is an IR `.xml`, the service SHALL list it with an estimate of twice its weights plus its key-value cache at the site's context size from its configuration, and SHALL load it through the Intel worker started per model in its own cgroup capped at that estimate, handed the sealed copies of the bundle's files, recording the load with the device and the worker's SHA-256; IF the service was started without `--lm-worker`, THEN the request SHALL be refused naming the option. |
| ILM-5 | The Intel worker SHALL build the tokenizer and the pipeline from the sealed copies' memory and SHALL NOT open a model file by path; IF a file the IR needs is missing from the bundle, THEN the load SHALL be refused naming it. |
| ILM-6 | The Intel worker SHALL answer a chat conversation with the model's own chat template, streaming pieces, and report the prompt's and the answer's token counts and the end (stop or length). |
| ILM-7 | IF the site's device is `npu`, or a request carries tools, a response format or media, or asks for a count without generating, THEN the request SHALL be refused naming the Intel worker and the missing piece, before the worker is asked. |
| ILM-8 | `engine/lm/scripts/build-lm-worker <platform> <out>` SHALL build the worker offline for `linux-aarch64` and `linux-x86_64` against the runtime of specs/0083 and write it with its libraries and their SHA-256. |
| ILM-9 | `security/threat-model.md` SHALL record the converter, the worker and the new path; the workspace tests SHALL run with every test setting. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| ILM-1 | Convert Qwen3-0.6B here (int4 and f16); a checkpoint naming remote code is refused. | 2026-11-24, macOS arm64 (the build machine's role): `convert_lm.py` converted Qwen3-0.6B (local checkpoint) to IR at f16, int8 and int4 with transformers 5.5.4, optimum-intel 2.2.0, nncf 3.4.0, OpenVINO and its tokenizer converter 2026.4.1, writing the model, tokenizer, detokenizer, configuration and chat template (f16 1.1 GB, int8 603 MB). `test_convert_lm.py` (5 passed): a checkpoint or tokenizer naming its own code is refused, a folder without a configuration and a non-empty output are refused, and the isolated environment is offline with the exporter's telemetry declined (without that, its telemetry library counts a missing consent file as consent). Found: OpenVINO's code generator needs executable memory, so the conversion cannot run under the macOS sandbox (TODO finding of 2026-11-21). |
| ILM-2 | The agreement figures of both conversions. | 2026-11-24: greedy next token at every prefix of 8 prompts (77 positions) against the f32 checkpoint: f16 77 of 77 (1.0, passes); int8 65 of 77 (0.844) and int4 48 of 77 (0.623) with the exporter's default weight compression, both below this spec's floors, so the tool refused them. The floors stand until Ibrahim Rayamah decides them: they were set in this spec before any measurement. |
| ILM-3 | The card's tests pass unchanged on Linux arm64 (stub worker); protocol round trips. | Owed. |
| ILM-4 | Linux tests with a stub worker: listing, a load recorded, the cap, the refusal without the option. | Owed. |
| ILM-5 | The real worker on Linux arm64 in Docker loads the converted Qwen3-0.6B from sealed copies with the model directory absent; a bundle missing the detokenizer is refused naming it. | Owed. |
| ILM-6 | The real worker answers on the three chat routes, whole and streamed, on the CPU. GPU owed on Intel hardware. | Owed. |
| ILM-7 | Stub tests of each refusal. | Owed. |
| ILM-8 | Both platforms build offline; digests recorded. | Owed. |
| ILM-9 | Review; `cargo test --workspace` with the test settings. | Owed. |

## Design

**IR, converted on the build machine.** See Context. The GGUF route would put a model converter on every site and stop at three architectures; the IR route moves the conversion to where AGENTS.md wants every vendor compiler, and the NPU's own ahead-of-time step will sit in the same tool.

**One protocol for every language worker.** The card's protocol already says what a language worker says; a second protocol would duplicate the service's process, sealing, capping and streaming code. Moving it to its own crate keeps the card's behaviour and lets the service drive either worker through the same chat model.

**The site's device, not the bundle's.** The same IR runs on the CPU and the GPU, so the bundle stays device-free and the site picks with the setting it already has.

**Reversible.** The IR path is additive; a later spec can add the GGUF reader behind the same worker if a site needs it.

## Risks and open questions

- **No Intel GPU or NPU here:** the GPU answer is owed on Intel hardware; until then only the CPU path is shown.
- **arm64 precision:** the CPU plugin needs f32 inference on arm64 (specs/0083 finding); the worker sets it there.
- **Converter size:** the exporter needs PyTorch on the build machine (about 1 GB of environment); it never ships.

## Status log

- 2026-11-24: Converter built and run (ILM-1, ILM-2). int8 and int4 fall below the floors of ILM-2 with the exporter's defaults on a 0.6B model; the floors are put to Ibrahim Rayamah. Stopped here for this session: the protocol move, the worker, its build and the service path remain.

- 2026-11-24: Drafted and approved by Ibrahim Rayamah's instruction of that day ("do these"), with the IR option taken under his rule for delegated choices.
