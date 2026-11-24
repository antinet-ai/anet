# 0100 Intel language models inside anet

| Field | Value |
|---|---|
| Status | Implemented |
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
| ILM-1 | `tools/anet-convert-lm <checkpoint> <out> --weights int4|int8|f16 --name <name>` SHALL convert a local checkpoint to IR with pinned exporter and tokenizer-converter versions, with the network off and remote code refused, writing the model (as `<name>.xml` and `<name>.bin`, the name the service lists it by), tokenizer and detokenizer IR and the configuration; IF the checkpoint names code to run or an architecture the exporter does not take, THEN it SHALL stop naming it. |
| ILM-2 | WHEN the converter finishes, it SHALL check the IR against the checkpoint on fixed prompts (greedy next tokens; top-1 agreement at least 0.99 for f16, 0.9 for int8 and int4) and write the figures beside the output; below the bound it SHALL fail. |
| ILM-3 | The language-worker protocol SHALL be its own crate, used by the card worker unchanged in behaviour, with a load that names several sealed files (version 7). |
| ILM-4 | WHERE a language-model bundle's entry is an IR `.xml`, the service SHALL list it with an estimate of twice its weights plus its key-value cache at the site's context size from its configuration, and SHALL load it through the Intel worker started per model in its own cgroup capped at that estimate, handed the sealed copies of the bundle's files, recording the load with the device and the worker's SHA-256; IF the service was started without `--lm-worker`, THEN the request SHALL be refused naming the option. |
| ILM-5 | The Intel worker SHALL build the tokenizer and the pipeline from the sealed copies' memory and SHALL NOT open a model file by path; IF a file the IR needs is missing from the bundle, THEN the load SHALL be refused naming it. |
| ILM-6 | The Intel worker SHALL answer a chat conversation with the model's own chat template, streaming pieces, and report the prompt's and the answer's token counts and the end (stop or length). |
| ILM-7 | IF a request carries tools, a response format or media, or asks for a count without generating, THEN the request SHALL be refused naming the Intel worker and the missing piece, before the worker is asked; IF the runtime lists no device of the site's setting, THEN the load SHALL be refused naming it. The site's `serve.device` has no NPU value, so the NPU cannot be asked for until its ahead-of-time spec. |
| ILM-8 | `engine/lm/scripts/build-lm-worker <platform> <out>` SHALL build the runtime of specs/0083 offline from the pinned externals and the worker against it, in the release build image (glibc 2.34), for `linux-aarch64` and `linux-x86_64`, with the crates from their locked digests as in a release build, and write the worker with the runtime's and OpenVINO's libraries and plugins beside it and their SHA-256. |
| ILM-9 | `security/threat-model.md` SHALL record the converter, the worker and the new path; the workspace tests SHALL run with every test setting. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| ILM-1 | Convert Qwen3-0.6B here (int4 and f16); a checkpoint naming remote code is refused. | 2026-11-24, macOS arm64 (the build machine's role): `convert_lm.py` converted Qwen3-0.6B (local checkpoint) to IR at f16, int8 and int4 with transformers 5.5.4, optimum-intel 2.2.0, nncf 3.4.0, OpenVINO and its tokenizer converter 2026.4.1, writing the model, tokenizer, detokenizer, configuration and chat template (f16 1.1 GB, int8 603 MB). `test_convert_lm.py` (5 passed): a checkpoint or tokenizer naming its own code is refused, a folder without a configuration and a non-empty output are refused, and the isolated environment is offline with the exporter's telemetry declined (without that, its telemetry library counts a missing consent file as consent). Found: OpenVINO's code generator needs executable memory, so the conversion cannot run under the macOS sandbox (TODO finding of 2026-11-21). Rerun with `--name qwen3-0.6b` (f16): the model's files are `qwen3-0.6b.xml` and `.bin`, 12 files in all; `test_convert_lm.py` 11 passed (names refused: empty, a path, `openvino_` prefixes, spaces, a leading dash). |
| ILM-2 | The agreement figures of both conversions. | 2026-11-24: greedy next token at every prefix of 8 prompts (77 positions) against the f32 checkpoint: f16 77 of 77 (1.0, passes); int8 65 of 77 (0.844) and int4 48 of 77 (0.623) with the exporter's default weight compression, both below this spec's floors, so the tool refused them. The floors were set in this spec before any measurement; Ibrahim Rayamah left the question open, and under his rule for delegated choices the strict floors stand: Qwen3-0.6B ships at f16 (1.0). Data-aware compression on the build machine is the route to int4 within the floor (TODO.md). |
| ILM-3 | The card's tests pass unchanged on Linux arm64 (stub worker); protocol round trips. | 2026-11-24: the protocol is `anet-worker-protocol` (version 7: `LanguageModelFiles` with `SealedFile`s and the thread count, `Started` naming the runtime and its devices, `no-device`), round trips pass (7 tests); the sealed-file mapping moved to `anet-worker-channel::sealed`, and a packet carries up to 16 descriptors (it carried 2, which the IR bundle's 12 files exceeded; the channel's tests cover 16 and refuse 17). Linux arm64 in Docker, stub worker: `card_chat` 4, `card_tools` 1, `card_media` 5 and `npu_card`'s worker-death test pass unchanged in behaviour. Passed. |
| ILM-4 | Linux tests with a stub worker: listing, a load recorded, the cap, the refusal without the option. | 2026-11-24, Linux arm64 in Docker with the stub worker (`tests/intel_chat.rs`): `ir_models_are_listed_and_refused_without_the_worker` (listed at twice the weights plus the cache at the site's context, refused naming `--lm-worker`), `the_intel_worker_answers_on_the_chat_routes` (every one of the bundle's 8 files handed as a sealed descriptor, device `CPU`, the engine's threads; `model_loaded` with the device `cpu` and the worker's SHA-256). Passed. The estimate's arithmetic: `lm_worker::tests` (macOS). Passed. |
| ILM-5 | The real worker on Linux arm64 in Docker loads the converted Qwen3-0.6B from sealed copies with the model directory absent; a bundle missing the detokenizer is refused naming it. | 2026-11-24, Debian 12 arm64 in Docker (the C++ runtime the worker needs), real worker: `the_real_worker_answers_from_a_converted_model` imports the converter's Qwen3-0.6B (f16, 12 files) as a signed bundle and the worker builds it from the sealed copies (the store's folder is not mounted into the worker's view: it opens no path); a bundle without `openvino_detokenizer.xml` is answered 503 naming it. Passed. File selection: `files::tests` (3). Passed. |
| ILM-6 | The real worker answers on the three chat routes, whole and streamed, on the CPU. GPU owed on Intel hardware. | 2026-11-24, same run: "What is the capital of France? Answer in one word." with thinking off is answered with text containing "Paris" through `/v1/chat/completions`, whole (prompt and completion counts reported) and streamed, on the CPU in f32. Passed. GPU owed on an Intel Arc or Core Ultra machine (TODO.md). |
| ILM-7 | Stub tests of each refusal. | 2026-11-24, stub worker: `what_the_intel_worker_cannot_do_is_refused_before_it_is_asked` (tools and an image refused 400 naming "the Intel language worker", a token count refused naming it, the worker asked nothing), `a_device_the_worker_lacks_is_refused_naming_it` (site device `gpu`, the worker lists only the CPU: 503 "The Intel language worker refused the model (no-device)"). Passed. |
| ILM-8 | Both platforms build offline; digests recorded. | 2026-11-24: `build-lm-worker linux-aarch64` (native) and `linux-x86_64` (Docker emulation) build the runtime offline from the pinned externals with Ninja and the worker against it, on Debian 12 (`engine/lm/docker/worker-build.Dockerfile`, Rust 1.99.1 pinned per platform by digest, CMake from bookworm-backports): `anet-lm-worker` ad807cab… (arm64, the same in two builds) and 5487af0d… (x86-64, beside OpenVINO's Intel CPU, GPU and NPU plugins). The script checks that nothing in the folder needs a glibc above 2.34, that the runtime carries no search path, and that every library the worker needs is beside it. Found and changed from this spec's text: OpenVINO's 2026.4.1 archives need GCC 12's C++ runtime (GLIBCXX_3.4.30), which the release image of specs/0079 lacks and which cannot ship beside the worker (Debian 12's needs glibc 2.36), so the worker runs on hosts with that C++ runtime (Debian 12, Ubuntu 22.04, RHEL 10 or later) and builds on Debian 12, not in the release image; GCC's link-time optimisation fails under make's job server in x86-64 emulation, so the build uses Ninja. Passed. An answer from the x86-64 worker is owed on an x86-64 machine (TODO.md). |
| ILM-9 | Review; `cargo test --workspace` with the test settings. | 2026-11-24: `security/threat-model.md` section "Language models on the Intel worker (specs/0100)" (reviewed). `cargo deny check` passes (no new licence; `anet-lm-worker` adds no crate outside the workspace's). `cargo test --workspace --no-fail-fast` on macOS arm64 with every test setting: 835 passed, 1 failed, 12 ignored in 92 binaries; the failure, `anet-cli` `the_socket_opens_to_one_group_only`, passed three times alone and is a race in the test (recorded in TODO.md). Clippy with `-D warnings` on the touched crates passes on macOS and Linux arm64, the worker with its runtime feature included. Passed. |

## Design

**IR, converted on the build machine.** See Context. The GGUF route would put a model converter on every site and stop at three architectures; the IR route moves the conversion to where AGENTS.md wants every vendor compiler, and the NPU's own ahead-of-time step will sit in the same tool.

**One protocol for every language worker.** The card's protocol already says what a language worker says; a second protocol would duplicate the service's process, sealing, capping and streaming code. Moving it to its own crate keeps the card's behaviour and lets the service drive either worker through the same chat model.

**One worker process type in the service.** The card's process code (start with the environment cleared and no new privileges, cap, greet, hand sealed copies, ask) takes a launch description (executable, cgroup, CPU, environment, the name used in messages), and the card's chat model takes a launcher that is either worker; refusals name where the model runs. The sealed-file mapping both workers need moves into `anet-worker-channel`.

**Each answer from an empty context.** The Intel runtime's pipeline is built per model and every answer starts fresh: no conversation is continued, so nothing of one caller's context reaches another, at the cost of reading the whole conversation each time.

**The site's device, not the bundle's.** The same IR runs on the CPU and the GPU, so the bundle stays device-free and the site picks with the setting it already has.

**Reversible.** The IR path is additive; a later spec can add the GGUF reader behind the same worker if a site needs it.

## Risks and open questions

- **No Intel GPU or NPU here:** the GPU answer is owed on Intel hardware; until then only the CPU path is shown.
- **arm64 precision:** the CPU plugin needs f32 inference on arm64 (specs/0083 finding); the worker sets it there.
- **Converter size:** the exporter needs PyTorch on the build machine (about 1 GB of environment); it never ships.

## Status log

- 2026-11-24: Converter built and run (ILM-1, ILM-2). int8 and int4 fall below the floors of ILM-2 with the exporter's defaults on a 0.6B model; the floors are put to Ibrahim Rayamah. 

- 2026-11-24: Drafted and approved by Ibrahim Rayamah's instruction of that day ("do these"), with the IR option taken under his rule for delegated choices.
- 2026-11-24: Implemented; evidence above. ILM-1, ILM-7 and ILM-8 were corrected while building (the converter's `--name`; the site setting has no NPU value; the Debian 12 build and the C++ runtime floor). Owed: the GPU answer on Intel hardware, an x86-64 answer, tools and media on the worker, the NPU's ahead-of-time spec.
