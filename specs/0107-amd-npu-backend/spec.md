# 0107 AMD NPU language models as a backend of anet

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-2, HWC-3 and HWC-11 for the AMD Ryzen AI NPU row (wave 1), language models; specs/0084's "next spec"; TODO.md "Hardware coverage (specs/0080)", item "AMD Ryzen AI NPU" |
| Affects | `engine/npu-lm/` (the downloader and update check removed, a library build of the runtime), `engine/crates/anet-worker-channel` (a sealed file's descriptor), `engine/crates/anet-lm-worker` (a second backend: `anet-npu-lm-worker`), `engine/crates/anet-serve` and `engine/crates/anet-cli` (`--npu-lm-worker`), new `engine/npu-lm/scripts/build-npu-lm-worker`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("continue, finish everything left for wave one") |

## Problem and outcome

specs/0084 brought AMD's NPU language-model runtime into `engine/npu-lm/` and built its engine libraries, but `anet` cannot use it: a site with a Ryzen AI industrial PC still runs language models on the CPU while the NPU sits idle. The imported runtime also still carries a model downloader and an update check that reach the internet.

Outcome:
- The runtime's downloader and update check are gone from the tree and from every build.
- `anet serve --npu-lm-worker <file> --npu-lm-cgroup <dir>` serves a signed language-model bundle in the runtime's NPU format through a worker capped in its own cgroup, behind the same chat routes as every other model.
- The worker reads only the sealed copies of the verified bundle's files.

## Intent

Make the AMD NPU runtime a language-model backend of `anet` that loads only signed, sealed models and never reaches the network.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** every wave-1 item is finished; checks that need hardware or room not at hand go to TODO.md.
- **Read from source, 2026-11-25:**
  - **Runtime API** (`engine/npu-lm/src/include/AutoModel/automodel.hpp`, `all_models.hpp`): `get_auto_model(tag, model_list, device, backend, power_mode)` picks a model class; `load_model(folder, model_info, context_length, preemption, backend)` reads the model's files from a folder (`model.q4nx`, `config.json`, `tokenizer.json` and the kernels); `insert(meta, input)` takes the request's messages and tools as JSON and `generate(meta, limit, stream)` writes the answer to a `std::ostream` as it comes.
  - **Network code:** `src/pull/` (the downloader over curl), `src/include/update.hpp` and the update check in the command line; the library target `anet_npu_lm_core` holds neither.
  - **The Intel worker** (`anet-lm-worker`, specs/0100) already speaks `anet-worker-protocol` v7 (`LanguageModelFiles`, `Generate`, `Prompted`, `Piece`, `Generated`) and the service's chat models talk to it through `npu_card::chat`.
  - **Sealed files** reach a worker as sealed in-memory files (`anet-worker-channel::sealed`); on Linux each is also reachable as `/proc/self/fd/<n>`, which resolves to the same sealed file.
- **Measured (specs/0084):** the engine libraries build offline for Linux x86-64 in about 13 minutes under emulation; the kernels need AMD's AIE compiler and Peano, whose toolchain image did not fit this Mac's disk.

## Scope

In scope:
- Removing the downloader and update check.
- A library build of the runtime with no command line, server or downloader.
- The worker `anet-npu-lm-worker`, as a second backend of `anet-lm-worker`, and its build script.
- The service's `--npu-lm-worker` and the routing of NPU-format bundles to it.
- The threat model entry.

Out of scope:
- Building the NPU kernels from source (owed: the toolchain image needs more disk than this Mac has).
- Running on a Ryzen AI machine (none here).
- Vision, speech and tools on this worker (the chat routes refuse them naming the worker, as for the Intel worker).

## Requirements

| ID | Requirement |
|---|---|
| NAB-1 | `engine/npu-lm/` SHALL hold no model downloader and no update check: `src/pull/` and the update check SHALL be removed, and no build target SHALL compile code that opens a network connection. |
| NAB-2 | `engine/npu-lm/src/CMakeLists.txt` SHALL take `ANET_NPU_LM_LIBRARY_ONLY`, which builds the runtime's model code as a static library without the command line, the server or `main`. |
| NAB-3 | `anet-worker-channel`'s sealed mapping SHALL expose the descriptor of its sealed file, so a worker can name the file by `/proc/self/fd/<n>`. |
| NAB-4 | `anet-npu-lm-worker` SHALL take a language model as sealed files whose entry is `model.q4nx`, SHALL require `config.json`, `tokenizer.json` and `model_info.json` among them, SHALL give the runtime a private folder (mode 0700) holding only links to the sealed files' `/proc/self/fd` names, and SHALL remove the folder once the model is loaded. IF a file the runtime needs is missing, THEN it SHALL refuse naming it. |
| NAB-5 | The worker SHALL answer one chat request at a time from an empty context, sending the prompt's count and each piece as it comes, as the Intel worker does (specs/0100 ILM-6). |
| NAB-6 | `anet serve --npu-lm-worker <file> --npu-lm-cgroup <dir>` SHALL serve a language-model bundle whose entry ends in `.q4nx` in that worker, capped in a cgroup of its own, and SHALL refuse such a bundle naming the option when the service was started without it. The load SHALL reserve twice the weights and the key-value cache from `config.json` at the site's context size. |
| NAB-7 | `engine/npu-lm/scripts/build-npu-lm-worker` SHALL build the worker against the library build of NAB-2 in the runtime's pinned image with `--network none`. |
| NAB-8 | `security/threat-model.md` SHALL show the downloader and update check as removed and the worker's model reads as limited to sealed copies. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NAB-1 | `grep` of the tree for the downloader and update check; the build. | |
| NAB-2 | The library build in the runtime's image. | |
| NAB-3 | Unit test. | |
| NAB-4 | Unit tests of the file selection and the link folder; the worker build. | |
| NAB-5 | Review against the Intel worker; the worker build. | |
| NAB-6 | Unit tests of the routing and estimate; the service tests. | |
| NAB-7 | The script run. | |
| NAB-8 | Review. | |
| Owed | The kernels built from source; a chat answer from Qwen3-0.6B converted to Q4NX on a Ryzen AI (XDNA 2) machine; the worker's memory measured. | TODO.md "Not yet verified" |

## Design

**One worker crate, two backends.** The protocol handling, sealed mapping and answer streaming are the same for the Intel and AMD runtimes; only opening a model and generating differ. `anet-lm-worker` gets a backend trait, the Intel bridge becomes one backend and the AMD bridge the other, each built into its own executable by a feature, so the code that talks to the service is written once.

**A folder of links, not a patched loader.** The runtime reads its model by file name from a folder in many places (weights, config, tokenizer, kernels). Links to `/proc/self/fd/<n>` make each name resolve to the sealed copy the service verified, with no change to the runtime's readers; the folder lives only while the model loads, in the worker's private temporary directory.

**Alternatives considered:**
- *Load every file from memory inside the runtime.* Rejected for now: dozens of readers to change in imported code, for the same guarantee the links give.
- *A separate worker crate.* Rejected: it would copy the protocol code of `anet-lm-worker`.

**Reversible:** the backend is a feature; the routing is by entry extension.

## Risks and open questions

- **No kernels and no NPU here:** the worker cannot run end to end until both are owed.
- **The runtime's own threads and buffers** are not yet measured; the cgroup caps them.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
