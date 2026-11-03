# 0005 Decision runtime

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The System 1 decision models of the project description (alarm decisions and sensor patterns on OpenVINO), the rule in AGENTS.md section 2 that every model file and runtime is signed and verified before it is loaded, and the capping rule of specs/0004 for a second runtime |
| Affects | New crates `anet-decide` and `anet-host`; `anet-trust` (`manifest.rs`, `bundle.rs`, `store.rs`, `security_log.rs`, `errors.rs`, `lib.rs`); `anet-explain` (`budget.rs`, `llm.rs`, `errors.rs`, `lib.rs`, `chat.rs`, `Cargo.toml`); `engine/Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

Decision models in OpenVINO's IR format load through the same signed model store as the explanation model, run on the CPU through an OpenVINO runtime that is itself a signed bundle verified before any of its code executes, answer within the engine's memory and thread budget, and never load a library or a model from a path the engine did not verify.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

### OpenVINO

- Read from the vendored OpenVINO source at commit 14b84dc2 (2026-10-31), `docs/articles_en/about-openvino/release-notes-openvino.rst`, section "Discontinued in 2026": "CPU plugin now requires support for the AVX2 instruction set as a minimum system requirement. The SSE instruction set will no longer be supported." This matches the engine's CPU floor (specs/0001), which already requires AVX2. The newest release listed is 2026.4 of 16 September 2026; the archive install pages name 2026.4.1 (build 22982.07f9c262b05) and the Homebrew formula ships 2026.4.1.
- Read from the same source, `system-requirements.rst`: the CPU plugin supports Windows 10 and 11, Ubuntu 22.04, 24.04 and 26.04, RHEL 8 and 9, macOS 12.6 and above on ARM64, and Ubuntu 22.04 on ARM64. There is no Android package. The NPU plugin needs Intel Core Ultra hardware and its driver and is not covered by this spec.
- Read from the same source, `src/inference/src/cpp/core.cpp` and `src/inference/src/dev/core_impl.cpp`: a `Core` created with a registry path reads that `plugins.xml` and registers each `<plugin name=... location=...>`. A bare file name in `location` is resolved next to the registry file when such a file exists (`get_plugin_path` with the registry path); an absolute path is used as it is. A `Core` created without a path looks for `plugins.xml` in `openvino-<version>/` under, and then directly in, the directory of `libopenvino` itself, found through `dladdr` or `GetModuleHandleEx` (`get_ov_lib_path`).
- Read from the same source, `src/frontends/common/src/manager.cpp` and `plugin_loader.cpp`: the IR reader is a separate frontend library (`libopenvino_ir_frontend`), and the frontend manager finds frontends by listing the directory of `libopenvino` for files named `<prefix>openvino_<name>_frontend<suffix>`. A `libopenvino` loaded from a path that is not a listable directory of real files, such as `/proc/self/fd/N`, cannot read IR at all. Loading the runtime from sealed in-memory copies, as the store does for model files on Linux, is therefore impossible, and the runtime loads from the stored files instead (DEC-4).
- Read from the same source, `src/bindings/c/include/openvino/c/ov_core.h`: `ov_core_read_model_from_memory_buffer` reads a model from an XML string and a weights tensor and documents that the created model shares the weights tensor, so the tensor must outlive the model. There is no C API call that registers a plugin, so the registry file is the only way to name a plugin by path.
- Cited, the `add_abc_initializers.xml` test model in `src/core/tests/models/ir`: an IR file names its weights by `offset` and `size` into the `.bin` file, so a model is two files that must match.

### The `openvino` crate

- Read from `intel/openvino-rs` at tag v0.11.1 (released 2026-10-09, Apache-2.0): the crates are `openvino` (safe API), `openvino-sys` (bindings generated from the OpenVINO submodule at commit e213a147 of 2026-09-23, which is 2026.4) and `openvino-finder`. With the `runtime-linking` feature nothing is linked at build time; `openvino_sys::library::load_from(path)` opens the C API library with `libloading` and binds every function, and it is a no-op once any library is loaded, so a process has exactly one OpenVINO runtime and the first `load_from` decides which. `openvino_sys::library::load()` searches environment variables and system directories through `openvino-finder`; the engine never calls it.
- Read from the same source: `Core::new` calls `library::load()` (the search), while `Core::new_with_config(registry)` does not load anything and expects the library to be loaded. `Core::read_model_from_buffer(xml, Some(&weights))`, `Core::set_property(device, key, value)` and `Core::compile_model(&model, device)` wrap the C API. `Core`, `CompiledModel`, `InferRequest` and `Tensor` are `Send` and not `Sync`. `RwPropertyKey` has `InferenceNumThreads`, `HintEnableCpuPinning` and `NumStreams`.
- Read from `libloading` 0.8.9: on Windows `Library::new` calls `LoadLibraryExW` with flags 0, so the dependencies of a library are searched in the standard order, which does not include the directory of the library being loaded. The engine therefore loads every library of the runtime itself in dependency order, so each later library finds its dependencies already loaded, by `SONAME` on Linux, install name on macOS and module name on Windows.

### Our code

- Read from our code: `VerifiedBundle` gives a loader the entry path and, on Windows, the pinned handle of the entry; on Linux every path names a sealed in-memory copy and nothing exposes the stored path. `ModelRole` has `Explanation`, `AlarmDecision` and `SensorPattern`. `SecurityEventKind` has `ModelLoaded` and `ModelLoadRefused` with a `role` field. `EngineBudget`, `MemoryReservation`, `enter_idle_class` and `ensure_supported_cpu` live in `anet-explain`, which also pulls in llama.cpp, so a second runtime cannot share them without compiling llama.cpp.
- Read from our code: the chat worker of specs/0004 enters the idle class before creating its context, and on Linux the compute threads it creates inherit `SCHED_IDLE` (CAP-7). OpenVINO's CPU plugin runs on TBB worker threads that TBB creates the first time an arena is used, so the thread that first uses OpenVINO decides what those threads inherit.

### Packages measured here

- Measured on 2026-11-03 with `curl -I`: the macOS ARM64 archive `openvino_toolkit_macos_12_6_2026.4.1.22982.07f9c262b05_arm64.tgz` is 44,412,254 bytes and the Ubuntu 22.04 x86-64 archive `openvino_toolkit_ubuntu22_2026.4.1.22982.07f9c262b05_x86_64.tgz` is 118,927,925 bytes, both under `https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.4.1/`. Ubuntu 22.04 builds against glibc 2.35, and the Linux test container is Debian 12 with glibc 2.36, so that archive runs there. The crates are 22,689, 45,192 and 7,885 bytes.

## Scope

In scope:

- A signed runtime bundle holding the OpenVINO shared libraries, its plugin registry and a descriptor, verified by the store and loaded in a fixed order from the verified files, once per process.
- Signed decision model bundles in IR format (an XML file and its weights), read into memory through the verified bundle and compiled for the CPU.
- Named float and integer input and output tensors, run one request at a time on a worker that is in the idle class and limited to the budget's threads.
- Memory and thread accounting against the budget of specs/0004, shared with the explanation runtime through a new crate.

Out of scope, recorded in TODO.md as goals because they cannot be verified here:

- Running anything on Windows: the pinned handles must admit `LoadLibrary` (a handle that shares only reading admits read and execute opens by Windows' sharing rules, which is read from the kernel's documented behaviour and not tested), and the module list after a load must be read.
- The GPU and NPU devices, which no machine here has.
- Adapter bundles (`BundleKind::Adapter`) for decision models, which wait for the training spec.
- Memory factors measured on Laya and TSPulse rather than the test model.
- The exact input and output contract of Laya and TSPulse, deferred with model evaluation.
- Android, where OpenVINO ships no package; the crate compiles there and every runtime load fails with the loader's error.

## Requirements

Written in EARS form. These terms are used:

- **The runtime bundle** is a bundle of role `InferenceRuntime` and kind `Base` whose entry is `runtime.json`, a descriptor listing `load_order` (library file names, last of which is the C API library), `plugins_registry` (the registry file name) and `openvino_version`.
- **A decision bundle** is a bundle of role `AlarmDecision` or `SensorPattern` and kind `Base` whose entry ends in `.xml` and whose listed files include the same name ending in `.bin`.
- **The runtime reservation** is the sum of the runtime bundle's listed file sizes.
- **The model reservation** is the entry's size plus twice the weights file's size.
- **The idle class** is as defined in specs/0004.

| ID | Requirement |
|---|---|
| DEC-1 | WHEN the runtime is loaded, the engine SHALL verify the runtime bundle through the store, read the descriptor from the verified entry, and load the libraries of `load_order` by the verified paths in that order, and IF any library fails to load, THEN no model SHALL be loadable in that process. |
| DEC-2 | IF a runtime load is attempted in a process after one already reached the C API library, THEN the engine SHALL refuse it, naming the digest of the earlier attempt, whether or not the digest is the same and whether or not the earlier attempt succeeded. |
| DEC-3 | WHEN the runtime is loaded on x86, the engine SHALL run the CPU floor check of specs/0001 before any OpenVINO code runs, and IF it fails, THEN the load SHALL be refused with the missing instruction sets. |
| DEC-4 | WHERE the engine runs on Linux, the runtime bundle's files SHALL be hashed through open descriptors that stay open, and after the runtime and a model are loaded, every mapped file named `libopenvino*` or `libtbb*` SHALL be inside the bundle directory, and every library of `load_order` SHALL be mapped from the device and inode of its descriptor. |
| DEC-5 | WHERE the engine runs on macOS, after the runtime and a model are loaded, every loaded image named `libopenvino*` or `libtbb*` SHALL be inside the bundle directory. |
| DEC-6 | WHEN a decision model is loaded, the engine SHALL read the entry and the weights into memory through the verified bundle, hashing each read against the manifest, and SHALL create the model from those buffers, never from a path. |
| DEC-7 | IF a bundle given to the runtime loader or the model loader has a role or kind other than the one expected, or a decision bundle lacks the weights file, THEN the engine SHALL refuse it before any OpenVINO code runs on it. |
| DEC-8 | WHEN the runtime is loaded, the engine SHALL take the runtime reservation from the budget before the first library is opened and SHALL keep it for the life of the process, and WHEN a decision model is loaded, the engine SHALL take the model reservation before the entry is read and SHALL release it when the model is dropped; IF a reservation would exceed the budget, THEN the load SHALL be refused naming the requested, reserved and budgeted bytes. |
| DEC-9 | The runtime reservation plus the model reservation SHALL be at least the resident memory the process gains from loading the runtime, loading the test model and completing a first inference. |
| DEC-10 | IF a decision model is asked for more threads than the budget allows, THEN the engine SHALL refuse the load naming both counts, and otherwise the compiled model SHALL report exactly the requested thread count and CPU pinning off. |
| DEC-11 | WHEN a decision model is loaded, its worker SHALL enter the idle class before it creates the OpenVINO core, and IF that fails, THEN no inference SHALL run; WHERE the engine runs on Linux, every thread the runtime creates for that model SHALL run under `SCHED_IDLE`. |
| DEC-12 | WHEN an inference is requested, the engine SHALL refuse it before running if an input is missing, unknown, of the wrong element type or of the wrong shape, naming the tensor, and otherwise SHALL return every output with its name, element type and shape. |
| DEC-13 | WHEN the runtime or a decision model is loaded or refused, the engine SHALL record it in the security log with the bundle digest, and IF the recording fails, THEN the runtime or model SHALL NOT be handed out. |
| DEC-14 | The explanation runtime SHALL behave as it did before this change, with the budget, idle class and CPU floor check taken from the shared crate. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| DEC-1 | A test signs a runtime bundle built from the OpenVINO archive, imports it, loads the runtime and reads the OpenVINO version through the C API. A second test breaks `load_order` by naming a file that is not a library and checks the refusal. | Not yet run. |
| DEC-2 | A test loads the runtime once and asks again with the same and a different digest. | Not yet run. |
| DEC-3 | The check is the one specs/0001 verified under Rosetta 2, now called from the shared crate. Its place before any OpenVINO call is shown by reading `DecisionRuntime::load`, and a test under Rosetta 2 checks that the refusal leaves the process with no runtime attempt recorded. | Not yet run. |
| DEC-4 | On Linux in Docker, after loading the runtime and the test model, a test reads `/proc/self/maps`, lists every mapping named `libopenvino*` or `libtbb*`, and compares each path with the bundle directory and the `load_order` mappings' device and inode with `fstat` of the kept descriptors. | Not yet run. |
| DEC-5 | On macOS, the same test reads the image list with `_dyld_image_count` and `_dyld_get_image_name`. | Not yet run. |
| DEC-6 | A test corrupts the stored weights file after import and checks that the load is refused. An `anet-trust` test on macOS, where files are read from the stored path, changes a file between verification and `read_file` and checks the hash mismatch; on Linux the same test checks that `read_file` returns the verified bytes whatever the stored file now holds. Reading the model loader shows the buffer API is its only input. | Not yet run. |
| DEC-7 | Tests hand the explanation test bundle to the runtime loader, the runtime bundle to the model loader, and a decision bundle without a weights file, and check each refusal. | Not yet run. |
| DEC-8 | Tests load under a budget one byte short of each reservation and check the refusal and its sizes, then under the exact budget and check the bytes reserved and, for the model, returned on drop. | Not yet run. |
| DEC-9 | On Linux in Docker, a child test process reads `/proc/self/statm` before loading the runtime and after a first inference and checks the growth against the reservations. | Not yet run. |
| DEC-10 | A test asks for one thread more than the budget and checks the error, then loads within the budget and reads `InferenceNumThreads` and `HintEnableCpuPinning` from the compiled model. | Not yet run. |
| DEC-11 | On Linux in Docker, the child process of DEC-9 reads the policy of every thread from `/proc/self/task/*/stat` after its inference and finds every thread but its main thread under `SCHED_IDLE`. On macOS and Linux the inference runs only if the worker entered the class. | Not yet run. |
| DEC-12 | Tests send a missing, an unknown, a wrongly typed and a wrongly shaped input and check each error, then a correct input and check the output name, type, shape and values against the arithmetic of the test model. | Not yet run. |
| DEC-13 | Tests verify the log after each load. A test breaks the log before a model load and checks that no model is returned; a child test process does the same for the runtime, since a runtime attempt is final for its process (DEC-2). | Not yet run. |
| DEC-14 | The existing `anet-explain` tests pass unchanged. | Not yet run. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the test suites on macOS and on Linux in Docker with the OpenVINO 2026.4.1 archives. | Not yet run. |

## Design

- **Crate `anet-host`.** `EngineBudget`, `MemoryReservation`, `enter_idle_class` and the CPU floor check (`ensure_supported_cpu`, `UnsupportedCpuError` and the compile-time guard) move here from `anet-explain`, which depends on it and re-exports `EngineBudget` and `MemoryReservation` so its API does not change. `BudgetError` moves with the budget.
- **Crate `anet-decide`.** Depends on `openvino` and `openvino-sys` 0.11.1 with `runtime-linking`, `anet-trust` and `anet-host`. `DecisionRuntime::load(bundle, &budget)` is the only way to load OpenVINO. Before it binds the C API library it records the bundle digest in a process-wide `OnceLock`, because `openvino-sys` keeps the first library bound for the life of the process; a later attempt finds the record and is refused (DEC-2). The verified bundle, the library handles and the runtime reservation live in the same record, so a load that fails after binding leaves the process without a runtime and nothing can load a model (DEC-1). `DecisionModel::load(&runtime, bundle, threads)` starts a worker thread that enters the idle class, creates a `Core` from the bundle's registry file, sets `InferenceNumThreads` and `HintEnableCpuPinning` on the CPU device, reads the model from the two buffers, compiles it and creates one `InferRequest`; the worker owns all of them because none is `Sync`. `infer` sends the inputs over a channel and waits for the outputs. Dropping the model ends the worker and returns the reservation.
- **Runtime bundle layout.** The vendor's signing tool signs a flat directory holding the shared libraries from the OpenVINO archive, the `plugins.xml` with bare file names, and `runtime.json`. The engine reads `runtime.json` through the verified bundle and loads `load_order` by the verified paths, so dependency order is explicit and nothing depends on the libraries' own search paths. The registry's bare names resolve next to the registry file, which is the same directory. On Linux and Android the store verifies a runtime bundle in place, hashing each file through a descriptor it keeps open, because the dynamic loader must list `libopenvino`'s directory (Context); the descriptors give the device and inode that DEC-4 checks against `/proc/self/maps`.
- **Model bundle reads.** `VerifiedBundle::read_file(name)` reads a listed file into memory through the sealed copy on Linux, the pinned handle on Windows and the stored path elsewhere, hashing as it reads and refusing a mismatch with the manifest entry, so every platform gets the same guarantee for in-memory reads. The weights are copied into a `Tensor` of `U8` that lives as long as the model, as OpenVINO requires.
- **Tensors.** `TensorValue` carries `F32`, `I32` or `I64` data with a shape. Inputs are matched by name against the compiled model's input ports; the element type and the shape are compared before the request runs. Outputs are read back after `infer` with their port names.
- **Memory.** The runtime reservation is the file sizes because the libraries are mapped from those files. The model reservation counts the entry buffer once and the weights twice: the engine's copy and the copy the CPU plugin keeps after compiling. DEC-9 checks both on the test model; TODO.md records the re-measurement on real models.
- **Security log.** `SecurityEventKind` gains `RuntimeLoaded` and `RuntimeLoadRefused`; decision models use `ModelLoaded` and `ModelLoadRefused` with their role, as the explanation runtime does.
- **Test model.** A hand-written IR version 11 model with two `f32` inputs of shape `[1,4]`, an `Add`, a `Multiply` by a constant read from the `.bin` file, and one output, so a test can check the arithmetic and that the weights file was honoured.

Alternatives considered:

- **Loading the runtime from sealed in-memory copies on Linux, as model files are.** Rejected because OpenVINO finds its IR frontend by listing the directory of `libopenvino`, which a `/proc/self/fd` path does not give (Context). The in-place verification keeps the descriptors and checks the mappings instead.
- **Letting `openvino-finder` locate an installed OpenVINO.** Rejected: it searches environment variables, the library path and system directories, so an attacker who controls any of those controls which code runs. The engine loads only the verified files.
- **Reading models by path with `read_model_from_file`.** Rejected: the buffer API lets the engine hash the bytes it hands over, on every platform.
- **One worker for all decision models.** Rejected: each model keeps its own `Core` and request on its own worker, so a slow model does not delay another, and the thread limit applies per compiled model.
- **A library-level `load()` with the registry found by OpenVINO's defaults.** Rejected: the registry path is given explicitly so a stray `plugins.xml` next to the libraries can never be picked up.

## Risks and open questions

- OpenVINO's CPU plugin may keep more or less than one extra copy of the weights after compiling; the factor of two is checked on the test model only (DEC-9) and must be re-measured on Laya and TSPulse.
- TBB may create worker threads from a thread other than the model's worker in some paths; DEC-11 is checked on Linux and the test lists every thread of the process.
- On Windows, `LoadLibrary` of a file the store holds open with read-only sharing rests on the documented sharing rules and is not tested here.
- The sealed-copy guarantee of specs/0002 does not extend to the runtime on Linux; the store directory's permissions and the mapping check are what hold between hashing and loading.
- The `openvino` crate panics on an OpenVINO device or element type it does not know; the engine only asks for `CPU` and the three element types it supports.

## Status log

- 2026-11-03: Draft written from the vendored OpenVINO source, the `openvino-rs` v0.11.1 source, the `libloading` source and our code.
- 2026-11-03: Reviewed and approved by delegation from Ibrahim Rayamah. The review found that a runtime attempt is final for its process once the C API is bound, so DEC-2 covers failed attempts and the runtime tests that must fail run in child processes; that a corrupted stored file is caught at verification on Linux and at read on macOS, so DEC-6 is checked both ways; and that the thread check must run in the child process of DEC-9 because other tests share the process. The strictest verifiable options were taken: no library search of any kind, in-place hashing with a mapping check on Linux, hashed in-memory model reads on every platform, one runtime attempt per process, and the idle class for every decision worker.
