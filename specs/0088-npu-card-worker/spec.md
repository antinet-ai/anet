# 0088 NPU cards: decision models on the card through a capped worker of `anet`

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-4, HWC-5 and HWC-11 for the plug-in accelerator rows Hailo-8/8L and Hailo-10H (wave 1), families MLP, CNN, RNN, BNN and encoders; TODO.md "Hardware coverage (specs/0080)", item "Plug-in accelerators", the step after specs/0082 |
| Affects | New crate `engine/crates/anet-npu-card` (protocol, worker executable `anet-npu-card`, C++ bridge to the card runtime); `engine/crates/anet-decide` (the `.hef` entry format, the `npu-card` device, a decision model served by another process); `engine/crates/anet-trust` (`TaskDevice::NpuCard`); `engine/crates/anet-serve` (the worker's start, cap and handover, `--npu-card-worker`); new `accelerators/scripts/build-npu-card-worker`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23, by delegation ("finish your duties, there are many stuff to do"; "we need all as long as we can rename to ours, test and build") |

## Problem and outcome

A factory with a Hailo M.2 or PCIe card in its industrial PC, or a box that ships with one, cannot run any model on that card through Antinet. specs/0082 brought the card runtime into `accelerators/npu-card/` and builds its library offline, but nothing in `anet` can start it, hand it a model or ask it a question. The card's models stay on the vendor's own tools, outside Antinet's signing, logging and caps.

This spec is the first of two:
- **This spec:** decision models compiled for the card (`.hef`) run on it as decision tasks of `anet`, through a capped worker that loads only verified, signed model files from sealed memory.
- **The next spec:** language and vision-language models on Hailo-10H. Its language-model loader takes a file path only (read 2026-11-23), so it needs a loader edit of its own.

Outcome:
- A site with a card sets a decision task's device to `npu-card` and imports a signed bundle whose entry is a `.hef`. The task then answers from the card, with every load and decision logged like any other.
- One command builds the worker for each runtime line (Hailo-8/8L on line 4, Hailo-10H on line 5) and each Linux platform.
- On a machine without a card, the worker starts, reads the compiled model from sealed memory and refuses the load with the reason named.

## Intent

Make the card a device of `anet`'s decision tasks, through a capped worker process that reads models only from verified sealed memory.

## Context

- **Decided by Ibrahim Rayamah:**
  - 2026-11-21: one sub-engine per vendor in this class, the vendor's card runtime forked (TODO.md).
  - 2026-11-22: every cloned thing becomes Antinet's, renamed; whether a target can run here is no reason to skip it.
- **Read from source, 2026-11-23:**
  - **Both runtime lines** (`accelerators/npu-card/line-4`, `line-5`) have the same C++ inference API: `VDevice::create()`, `VDevice::create_infer_model(const MemoryView hef_buffer, name)`, `InferModel::configure()`, `ConfiguredInferModel::run(bindings, timeout)`, and `InferModel::InferStream::set_format_type` for float32 user buffers, which the runtime quantizes and dequantizes on the host. `Hef::create(const MemoryView&)` parses a compiled model without a card and lists its inputs and outputs.
  - **The C API** has the older configure and stream calls, which line 5 does not document for Hailo-10H. The C++ inference API is the one both lines document for both cards.
  - **The genai loaders** (`LLMParams`, `VLMParams`, `Speech2TextParams`) take a path only: out of scope here.
  - **`anet-decide`:** `DecisionModel` is a concrete type that sends requests to its own worker thread. Its backends are OpenVINO (IR, ONNX) and the engine's tree library. `Device` is `Cpu`, `Gpu` or `Npu`, mapped to OpenVINO names. `EntryFormat::from_entry_name` picks the format from the entry's extension. Inputs and outputs are `NamedTensor` values checked against the model's ports.
  - **Workers in `anet-serve`:** the language-model worker (specs/0028), the vision worker (specs/0031) and the typed runner (specs/0047) each have their own supervisor and protocol. They share `anet-worker-channel` (16-byte frame header, JSON body plus binary parts, descriptors over `SCM_RIGHTS`), `worker::cap::apply` (cgroup on Linux) and sealed in-memory copies of verified bundle files (`VerifiedBundle`).
  - **Build images:** the card runtime builds in Ubuntu 24.04 (specs/0082, glibc 2.39). `anet` releases build in AlmaLinux 9 (specs/0079, glibc 2.34, GCC 14, Rust 1.98, CMake).
  - **Names:** the runtime is renamed to `libanet_accel_rt`, with the kernel driver's paths kept (specs/0082 revision 2).
- **Read from the vendor's public model store, 2026-11-23:** ResNet-18 compiled for Hailo-8 (store v2.18.0, 11,517,253 bytes, SHA-256 49d77f78…) and for Hailo-10H (store v5.5.0, 8,383,232 bytes, SHA-256 73c940c9…). Both files start with the magic `\x01HEF`, versions 2 and 3. They are test inputs only and are not committed (`models/` stays out of git).

## Scope

In scope:
- The worker executable and its C++ bridge, built against each runtime line.
- The protocol between `anet` and the worker.
- The `.hef` format and the `npu-card` device in `anet-decide` and the task settings.
- The worker's start, cap, handover and supervision in `anet-serve`.
- The build script, the threat-model entry and the TODO entries.

Out of scope:
- Language and vision-language models on Hailo-10H (the next spec).
- Trees on the card (the matrix marks them ✗ on Hailo-8, and ◐ through tensor ops on Hailo-10H, which no vendor confirms).
- The model compiler, which is closed and runs on the build machine (HWC-5). This spec runs models it already compiled.
- The kernel driver and firmware, which the site installs from the vendor. Their versions in the SBOM belong to the release spec that ships the worker.
- Windows.
- The run on a card: there is none here, so it is owed to TODO.md.

## Requirements

| ID | Requirement |
|---|---|
| NPC-1 | The crate `anet-npu-card` SHALL define the worker protocol, version 1, as serde types that refuse unknown fields, carried over `anet-worker-channel`. Service to worker: `Hello`, `Model` (with one sealed descriptor), `Infer` (inputs as binary parts), `Shutdown`. Worker to service: `Started` (protocol version, runtime line, the cards found with their architecture), `Loaded` (the model's inputs and outputs with shape and element type, its architecture), `Refused` (a reason code and a message), `Inferred` (outputs as binary parts), `Failed`. |
| NPC-2 | WHERE its `runtime` feature is on, the crate SHALL build the executable `anet-npu-card`, linked to one runtime line's `libanet_accel_rt` through a C++ bridge that uses the runtime's buffer-loading inference API. WHERE the feature is off, the crate SHALL build without the runtime and the executable SHALL not exist. |
| NPC-3 | The worker SHALL take a compiled model only as a descriptor of sealed memory, checking all four seals and the size the service named, and SHALL refuse anything else before the runtime reads it. |
| NPC-4 | WHEN the worker receives a model, it SHALL parse it from memory and, IF the bytes are not a compiled model, THEN it SHALL refuse with the code `not-a-compiled-model`. IF no card is present, THEN it SHALL refuse with `no-card`. IF the model's architecture does not match the card's, THEN it SHALL refuse with `wrong-architecture`, naming both. |
| NPC-5 | WHEN the worker answers an `Infer`, it SHALL feed and read every stream as float32 user buffers, so the runtime does the quantization, and SHALL refuse an input whose name, element count or type does not match the model's. |
| NPC-6 | `anet-decide` SHALL accept a `.hef` entry only on the device `npu-card`, and SHALL refuse a `.hef` on any other device and any other entry format on `npu-card`, naming both. A decision model on `npu-card` SHALL keep the existing tensor contract (`NamedTensor`, every input once, outputs in port order). |
| NPC-7 | The task settings SHALL accept the device `npu-card` (`TaskDevice::NpuCard`). |
| NPC-8 | WHEN a task on `npu-card` loads, `anet serve` SHALL start the executable named by `--npu-card-worker`, with the environment cleared, no new privileges, and its memory and CPU capped in its own control group. It SHALL check the worker's `Started` before handing it the verified `.hef` as a sealed descriptor. IF `--npu-card-worker` is not given, THEN the load SHALL be refused naming the option. |
| NPC-9 | Every load and every refused load on `npu-card` SHALL write the security event `anet-decide` writes for other devices, with the device `npu-card`, the card's architecture, the model's digest and version, and the worker executable's SHA-256 as the runtime. |
| NPC-10 | IF the worker exits or breaks the protocol, THEN the decision in flight and every later one on that model SHALL fail with a typed error naming the worker, and the task SHALL be loadable again. |
| NPC-11 | `accelerators/scripts/build-npu-card-worker <line-4|line-5> <linux-aarch64|linux-x86_64> <output>` SHALL build the runtime library and `anet-npu-card` in the release build image (glibc 2.34), from the repository, the pinned externals and the locked crates, and write both with their SHA-256. |
| NPC-12 | `security/threat-model.md` SHALL list the worker as a trust boundary: the compiled model and the runtime run outside `anet`'s process, under its cap, and the kernel driver and firmware are site software. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NPC-1 | Unit tests of the protocol: a round trip of each message, an unknown field refused. | 2026-11-23: `cargo test -p anet-npu-card` passed 6 of 6 on macOS arm64 and on Linux arm64 (`every_message_comes_back_as_sent`, `refusal_codes_are_written_as_named`, `an_unknown_field_is_refused`, and the three stream checks). |
| NPC-2 | `cargo check -p anet-npu-card` on this Mac (feature off); `build-npu-card-worker` for both lines on `linux-aarch64` (feature on). | 2026-11-23: the crate builds and its tests pass on macOS arm64 with the feature off, where no worker executable exists. `build-npu-card-worker` built `anet-npu-card` against line 4 (needs `libanet_accel_rt.so.4.24.0`) and line 5 (needs `libanet_accel_rt.so.5.5.0`) for `linux-aarch64`, each with RUNPATH `$ORIGIN` and no compiler warnings. `cargo clippy -p anet-npu-card --features runtime --all-targets -D warnings` clean on Linux arm64 against line 4. |
| NPC-3 | A worker test with an unsealed descriptor and one whose size differs. | 2026-11-23: `the_worker_takes_only_a_sealed_file_of_the_named_size` passed against the line-4 and line-5 workers on Linux arm64: a plain file is refused `not-sealed`, a sealed copy named one byte larger is refused `not-sealed` naming the sizes, and the same sealed copy at its true size reaches the card check (`no-card`). |
| NPC-4 | The built worker of each line in Docker, with no card: the matching test model is refused `no-card`; random bytes are refused `not-a-compiled-model`. | 2026-11-23, Linux arm64 in Docker, no card: the line-4 worker with ResNet-18 for Hailo-8 (49d77f78…) and the line-5 worker with ResNet-18 for Hailo-10H (73c940c9…) each parsed the model from sealed memory and refused it `no-card`, naming the architectures it was compiled for (`a_compiled_model_without_a_card_is_refused_and_recorded`); 4,096 bytes of 0x5a were refused `not-a-compiled-model` after the runtime reported "Unsupported hef version" (`bytes_that_are_not_a_compiled_model_are_refused`). The `wrong-architecture` refusal needs a card: owed. |
| NPC-5 | Unit test of the input check in the bridge's caller. The run on a card is owed. | 2026-11-23: `streams::tests::each_mismatch_is_named` and `matching_tensors_pass` (count, name, order, size); the bridge also refuses any buffer that is not one whole frame of the configured model before the runtime reads it. The float32 run on a card is owed. |
| NPC-6 | `anet-decide` unit tests of the format and device pairs. | 2026-11-23, macOS arm64: `cargo test -p anet-decide --lib npu_card` passed 6 of 6: `a_hef_entry_is_its_own_format`, `a_compiled_model_loads_on_the_card_and_answers_through_its_process` (the contract is checked before the process is asked), `a_refusal_of_the_process_is_named`, `a_compiled_model_on_another_device_is_refused` (CPU, GPU, NPU, through both loaders), `the_card_takes_only_compiled_models` (a tree model on `npu-card`, through both loaders), `an_allowance_below_two_files_is_refused_before_the_process_starts`. |
| NPC-7 | `anet-trust` settings round trip. | 2026-11-23: `a_task_without_a_device_means_the_cpu` now also reads and writes `"npu-card"`; passed on macOS arm64. |
| NPC-8 | `anet-serve` Linux test with the real worker under a delegated cgroup: the task on `npu-card` reaches the worker and is refused `no-card`; the load without `--npu-card-worker` is refused naming it. | 2026-11-23, Linux arm64 in a privileged container with a delegated cgroup: `tests/npu_card.rs` started each line's real worker through `CardWorkers` (environment cleared but for the runtime's log switch, no new privileges, a group of its own with `memory.max` and `cpu.max`) and was refused `no-card`. On macOS arm64, `tests/decisions.rs` `a_card_model_without_the_card_worker_is_refused` (a `.hef` bundle for the sensor task on `npu-card`, the service started without the option) is answered 404 `task_not_ready` naming `--npu-card-worker`, with no OpenVINO runtime loaded. |
| NPC-9 | The same test reads the refused load's security event. | 2026-11-23: `a_compiled_model_without_a_card_is_refused_and_recorded` read the `model_load_refused` event carrying the bundle digest, the device `npu-card` and the `no-card` refusal; `a_worker_that_dies_…` reads two `model_loaded` events. |
| NPC-10 | `anet-serve` test with a worker that exits after `Started`. | 2026-11-23, Linux arm64: `a_worker_that_dies_fails_its_decisions_and_the_model_loads_again` (a stub worker that exits at its first inference) passed: that decision and the next fail with the worker named and "must be loaded again", and the model then loads again. |
| NPC-11 | The build script on `linux-aarch64` for both lines; `linux-x86_64` under emulation. | 2026-11-23: `build-npu-card-worker` built both lines for `linux-aarch64` (line 4: `anet-npu-card` 33f05277…, twice the same; line 5: 029a429a…) and, under emulation, for `linux-x86_64` (line 4: 7c842c30…, `libanet_accel_rt.so.4.24.0`; line 5: 1bf9c04c…, `libanet_accel_rt.so.5.5.0`), about 7 minutes each. |
| NPC-12 | Review. | 2026-11-23: `security/threat-model.md` section "The NPU card worker (specs/0088)", and the specs/0082 row on unsigned models now controlled. |

## Design

**A Rust worker with a C++ bridge.** The worker is Rust, so it reuses `anet-worker-channel`'s framing, the descriptor checks and the protocol types `anet-serve` uses, with no second implementation of the channel in C++. The runtime's documented API for both cards is C++, so a small C++ file (`bridge.cc`, built by the crate's build script with the `cc` crate) wraps it in a C interface: open a model from a buffer, describe its streams, run once, close. The alternative, the runtime's C API, is smaller to bind but uses calls that line 5 does not document for Hailo-10H. A C++ worker like `vision/` was the other alternative; it would repeat the channel code that the Rust crate shares.

**One crate, two lines.** The bridge compiles against the headers and library of the line the build script names. The line is a build fact, reported in `Started`, so a worker built for line 4 on a Hailo-10H machine reports no usable card.

**Sealed memory, never a path.** The service hands the worker the same sealed in-memory copy it verified, as the typed runner and the vision worker are handed theirs. The worker maps it and passes the runtime a `MemoryView` of the mapping, which the runtime copies.

**A decision model served by another process.** `DecisionModel` keeps its worker thread. On `npu-card`, that thread owns the link to the worker process instead of an OpenVINO model. `anet-decide` stays free of process code: it defines what a model served elsewhere must do (describe ports, infer), and `anet-serve` gives it the process. The tensor contract does not change, so tasks and the pipeline need no change.

**Float32 at the boundary.** Compiled models take quantized integers. The runtime quantizes float32 user buffers with the scales stored in the model, so tasks feed the same float32 tensors on every device. Feeding the integers directly would save host work but move the scales into every task.

**Built in the release image.** The worker runs on sites where `anet` runs, so it builds with `anet`'s glibc floor (2.34) instead of specs/0082's Ubuntu image (2.39). specs/0082's offline library build stays as the check that the import builds alone.

**Reversible choices.** The protocol is versioned. The bridge's C interface is internal to the crate. The device name `npu-card` names the class, not a vendor.

## Risks and open questions

- **No card here:** nothing in this spec proves a model runs on a card. The runs on a Hailo-8 and a Hailo-10H are owed.
- **Hailo-10H transport:** line 5 may reach a Hailo-10H through a service on the card rather than directly. Only a run on the card shows whether the worker needs more from the site.
- **Memory:** the worker's cap is the compiled model's size twice (the sealed copy and the runtime's copy) plus a fixed allowance, to be measured on a card.
- **Fuzzing:** the runtime parses the compiled model, which is signed and verified first. A fuzz target for that parser is not in this spec.

## Status log

- 2026-11-23: Drafted and approved under Ibrahim Rayamah's instruction of that day.
- 2026-11-23: Decisions made while building:
  - **The cgroup directory:** NPC-8 caps each worker in a group of its own, so `anet serve` takes `--npu-card-cgroup <dir>` with `--npu-card-worker`, each refused without the other. The CPU cap is one core.
  - **One environment variable:** the card runtime writes a log file into its working directory unless `ANET_ACCEL_RT_LOGGER_PATH` is `NONE`, so the worker starts with that one variable and in `/`. The runtime's messages go to standard error, which the service passes on. Seen in the first Linux run, where the read-only working directory made the runtime print "Failed checking path . access permissions".
  - **Shared code:** the sealed-descriptor check moved into `anet-worker-channel` (`sealed::check_sealed`), used by the language-model worker and the card worker; `forbid_new_privileges` moved from the vision supervisor into `worker`, used by both.
  - **The runtime build on AlmaLinux:** the runtime's nested protobuf build installs its CMake files under `lib64` on RHEL-family systems, where the runtime looks under `lib`; both lines' `cmake/external/protobuf.cmake` now pass `-DCMAKE_INSTALL_LIBDIR=lib`. CMake 4 in the release image also needs `CMAKE_POLICY_VERSION_MINIMUM=3.5` for the pinned externals.
  - **Reproducible:** two builds of the line-4 worker gave the same `anet-npu-card` digest (33f05277…).
- 2026-11-23: The workspace check of specs/README.md for a new crate: `cargo test --workspace --no-fail-fast` with every test setting on macOS arm64 (debug info and incremental builds off for disk), 83 test binaries, 805 passed, 0 failed, 11 ignored, in 42 minutes.
- 2026-11-23: Implemented. The runs on a Hailo-8 and a Hailo-10H are owed to TODO.md.
