# 0107 AMD NPU language models as a backend of anet

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-2, HWC-3 and HWC-11 for the AMD Ryzen AI NPU row (wave 1), language models; specs/0084's "next spec"; TODO.md "Hardware coverage (specs/0080)", item "AMD Ryzen AI NPU" |
| Affects | `engine/npu-lm/` (the downloader and update check removed, the library build of the runtime with the worker's bridge, offline codec archives, the tests of removed code trimmed), `engine/crates/anet-worker-channel` (a sealed file's descriptor), `engine/crates/anet-lm-worker` (a second backend: `anet-npu-lm-worker`), `engine/crates/anet-serve` and `engine/crates/anet-cli` (`--npu-lm-worker`), new `engine/npu-lm/scripts/build-npu-lm-worker` and `engine/npu-lm/docker/worker-build.Dockerfile`, `security/threat-model.md`, `TODO.md` |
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
- The runtime built only as a library, with no command line, server or downloader, and the worker's bridge built from it.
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
| NAB-2 | `engine/npu-lm/src/CMakeLists.txt` SHALL build the runtime's model code only as a static library, with no command line, server or `main`; SHALL take `ANET_NPU_LM_WORKER_BRIDGE`, the folder of the worker's bridge, which builds `libanet_npu_lm_bridge.so` from the bridge and that library; and SHALL take `ANET_NPU_LM_ARCHIVE_DIR`, a folder of verified source archives the codec projects read instead of their upstream URLs. |
| NAB-3 | `anet-worker-channel`'s sealed mapping SHALL expose the descriptor of its sealed file, so a worker can name the file by `/proc/self/fd/<n>`. |
| NAB-4 | `anet-npu-lm-worker` SHALL take a language model as sealed files whose entry is `<name>.q4nx`, linked for the runtime as `model.q4nx`; SHALL require `config.json`, `tokenizer.json`, `model_info.json` and at least one NPU kernel (`.xclbin`) among them, the kernels signed in the bundle with the model; SHALL give the runtime a private folder (mode 0700) holding only links to the sealed files' `/proc/self/fd` names; and SHALL remove the folder once the model is loaded. IF a file the runtime needs is missing, THEN it SHALL refuse naming it. |
| NAB-5 | The worker SHALL answer one chat request at a time from an empty context, sending the prompt's count and each piece as it comes, as the Intel worker does (specs/0100 ILM-6). |
| NAB-6 | `anet serve --npu-lm-worker <file> --npu-lm-cgroup <dir>` SHALL serve a language-model bundle whose entry ends in `.q4nx` in that worker, capped in a cgroup of its own, and SHALL refuse such a bundle naming the option when the service was started without it. The load SHALL reserve twice the weights and the key-value cache from `config.json` at the site's context size. |
| NAB-7 | `engine/npu-lm/scripts/build-npu-lm-worker` SHALL build the worker against the library build of NAB-2 in the runtime's pinned image, with Rust's standalone toolchain added at the workspace's version, and with `--network none`: the toolchain (checked against its published SHA-256) and the crates (checked against `Cargo.lock`) are fetched before the run. |
| NAB-8 | `security/threat-model.md` SHALL show the downloader and update check as removed and the worker's model reads as limited to sealed copies. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NAB-1 | `grep` of the tree for the downloader and update check; the build. | 2026-11-25, macOS arm64: `src/pull/`, `src/server/` and `src/include/update.hpp` absent; a `grep` of `engine/npu-lm` for curl calls and includes, `CURLOPT`, the downloader and the update check finds nothing outside the catalog's data (`model_list.json` URLs, which the worker refuses as outside paths, NAB-4). The runtime's `log_privacy` tests, now asserting no network client in the sources, built and passed alone (2 of 2). The build: owed (TODO.md). |
| NAB-2 | The library build in the runtime's image. | Owed (TODO.md): Docker returned a 500 after the disk filled, and the emulated x86-64 build needs more disk than this Mac had. |
| NAB-3 | Unit test. | 2026-11-25, Linux arm64 in Docker: `anet-worker-channel` 7 of 7 passed, the descriptor test among them; clippy `-D warnings` clean. |
| NAB-4 | Unit tests of the file selection and the link folder; the worker build. | 2026-11-25, Linux arm64 in Docker: `anet-lm-worker` 11 of 11 passed without the runtime features (the AMD file selection, catalog entry and link folder tests among them); clippy `-D warnings` clean for `anet-lm-worker`, `anet-worker-channel`, `anet-worker-protocol`, `anet-npu-card`. The worker build: owed (TODO.md). |
| NAB-5 | Review against the Intel worker; the worker build. | 2026-11-25, review: both executables run the one protocol loop of `src/worker.rs` over the `Backend` trait (`src/backend.rs`); each chat request starts from an empty context and sends the prompt's count and each piece. The worker build: owed (TODO.md). |
| NAB-6 | Unit tests of the routing and estimate; the service tests. | 2026-11-25, macOS arm64: `anet-serve` `lm_worker` unit tests 3 of 3 passed; `anet-cli` 21 of 21 unit tests (the `--npu-lm-worker` options among them), and its `cli`, `service` and `setup` tests (1, 3, 5) passed outside the sandbox, which refuses binding the socket. The stub-worker service tests `tests/npu_lm_chat.rs` (Linux): owed (TODO.md). |
| NAB-7 | The script run. | 2026-11-25: `bash -n` and shellcheck clean. The run: owed (TODO.md). |
| NAB-8 | Review. | 2026-11-25: `security/threat-model.md` shows the downloader and update check as removed (specs/0084 section) and the worker's reads as limited to the sealed copies (section "Language models on the AMD NPU worker"). |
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
- 2026-11-25: Requirement text corrected before its code was finished, under the same instruction, where the work showed it wrong:
  - NAB-4: the entry is `<name>.q4nx`, linked as `model.q4nx`; requiring the entry itself to be named `model.q4nx` would give every AMD model the same served name.
  - NAB-4: the kernels (`.xclbin`) are required in the signed bundle; the runtime runs nothing without them and they are device code, so they are verified like the weights.
  - NAB-2: no `ANET_NPU_LM_LIBRARY_ONLY` option; the server and command line were removed with the downloader, so the library is the only target. The bridge target and the archive folder named in its place.
  - NAB-7: the runtime image's own cargo (1.93) is older than the workspace's rust-version (1.95), so the script adds Rust's standalone toolchain to that image.
- 2026-11-25: Code written; evidence filled from the checks run. Stays Approved: the library and worker builds and the Linux service tests can run here once Docker and the disk allow, and are owed in TODO.md with the hardware checks.
