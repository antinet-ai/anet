# 0025 Decision devices: GPU and NPU for decision models

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md "GPU and NPU devices" under the decision runtime goals and the hardware floor's rule that an NPU or iGPU is used when present and never required (decided 2026-11-02); AGENTS.md section 2 (secure defaults, nothing loaded that was not verified), section 3 (every decision logged with its model version, here with the device and precision it ran on) |
| Affects | `anet-decide` (`package.rs`: the devices a bundle carries; `model.rs`, `openvino.rs`, `errors.rs`: the device a model compiles for, the availability check, the properties per device; `tests.rs`); `anet-sign` (`runtime --devices`); `anet-trust` (`TaskSettings.device`); `anet-serve` (`decisions.rs` passes the task's device; `GET /v1/tasks` lists it); `anet-pipeline` and `anet-sensors` tests; `anet-coverage` (`decide --device`); specs/0005 (DEC-10, DEC-11 scoped to the CPU), specs/0007 (PKG-2 replaced), specs/0013 (SEN-4 scoped to the CPU); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-08, by the instruction to finish implementing the specs left, with the design as drafted |

## Problem and outcome

The hardware floor is a 4-core CPU the vendor's own software already uses, and every decision model Antinet runs today runs on that CPU: a Whisper-tiny encoder takes 260 ms of four cores per inference (specs/0024 records), and a vision classifier at a line's rate would take a core for itself. Most industrial PCs sold since 2023 carry an Intel iGPU, and the Core Ultra ones an NPU, both idle. A vendor cannot offer "runs on the NPU" because the runtime compiles for `CPU` and nothing else, the signed runtime bundle holds the CPU plugin only, and no setting names a device.

The outcome: a site sets, per task, whether its model runs on `cpu`, `gpu` or `npu`; the vendor's runtime bundle for Linux x86-64 and Windows carries the plugins the vendor chose to ship; the engine compiles the task's model for the device the site named and refuses, naming the device and the ones present, when it is absent, never falling back to the CPU in silence; every load and every record says which device and which precision the model ran under; and the memory, thread-class and timing checks that need an Intel machine are listed as owed and run there, not assumed.

## Intent

Make the device a per-task site setting that the decision runtime honours or refuses, with the plugins carried in the signed runtime bundle, and record device and precision wherever the model version is recorded.

## Context

Each fact says whether it was measured, read from source, read from our code, cited or decided. All were checked on 2026-11-08.

### OpenVINO 2026.4.1

- Read from the Linux Ubuntu 22.04 x86-64 and Windows x86-64 archive listings of 2026.4.1 (downloaded and listed by the research of 2026-11-08): beside the CPU plugin, `runtime/lib/intel64` (Linux) and `runtime/bin/intel64/Release` (Windows) hold the GPU plugin `libopenvino_intel_gpu_plugin.so` / `openvino_intel_gpu_plugin.dll` with its kernel tuning cache `cache.json` (8.8 MB), and the NPU plugin `libopenvino_intel_npu_plugin.so` / `openvino_intel_npu_plugin.dll` with the compiler-in-plugin libraries `libopenvino_intel_npu_compiler.so` (143 MB), `libopenvino_intel_npu_compiler_loader.so` and `libopenvino_intel_npu_vm_runtime.so` (and the `.dll` of each), plus `runtime/npu_compiler_version.txt`. The macOS arm64 archive and the Linux arm64 archive (measured here) hold neither plugin: `cmake/features.cmake` at the tag enables the NPU plugin for `X86_64` on Windows, Linux and Android only, and the GPU plugin needs an Intel GPU driver that macOS has no package for.
- Read from the Linux plugin's `DT_NEEDED` and the Windows plugin's imports (the same research): the GPU plugin needs the system's OpenCL loader (`libOpenCL.so.1`, `OpenCL.dll`), which the archive does not ship, and the Intel compute runtime behind it; the NPU plugin links only `libopenvino` and TBB and opens the Level Zero loader (`libze_loader.so.1`, `ze_loader.dll`) itself at first use (`src/common/zero_loader/src/zero.api.cpp` at the tag), which the archive does not ship either; the NPU driver (`intel/linux-npu-driver` 1.38 on Ubuntu 24.04 and 26.04, Intel NPU driver 32.0.100.5540 on Windows 11) provides it. So a GPU or NPU model runs code from two places: the signed bundle and the operating system's driver stack.
- Read from `docs/articles_en` at the tag (the same research): the NPU runs Core Ultra Series 1, 2 and 3 and Core Series 3 processors on Windows 11 and Ubuntu 22.04 and 24.04; its computation precision is f16 with f32, f16 and u8 accepted at the interface; dynamic shapes are a preview needing Lunar Lake or later, so a static model is the rule, which specs/0024 FMT-7 already makes; batching needs batch on axis 0. The GPU plugin runs Intel integrated and discrete GPUs on Windows and Linux at f32, f16, u8 and i8, with f16 its default inference precision (`src/plugins/intel_gpu/src/runtime/execution_config.cpp` line 432 at the vendored commit); dynamic shapes are partial. Alder Lake-N (the N100 class of the floor) has a product entry in the Intel compute runtime, so its iGPU is supported in principle; the N150 is not named anywhere found.
- Read from the vendored source: the GPU plugin's supported properties (`src/plugins/intel_gpu/src/plugin/plugin.cpp` lines 815 to 874) include `INFERENCE_PRECISION_HINT` and `ENABLE_CPU_PINNING` as read-write and not `INFERENCE_NUM_THREADS`; the NPU plugin's options (`src/plugins/intel_npu/src/al/include/intel_npu/config/options.hpp` line 51) include `INFERENCE_PRECISION_HINT`. A property a plugin does not support fails the compile call, so the engine must pass each device the properties it takes.
- Read from the C API (`ov_core.h` line 387, bound by `openvino-sys` 0.11.1 as `ov_core_get_available_devices` and `ov_available_devices_free`): a core lists the devices its registered plugins find at that moment, so the engine can refuse a device before compiling rather than parse a compile error.
- Read from specs/0005 Context: a `Core` created on the bundle's registry registers exactly the plugins `plugins.xml` names; the compile-time plugin list of `libopenvino` is overridden by the registry. A plugin's own dependencies (the OpenCL loader, the Level Zero loader) are found by the system loader in the usual places, outside the bundle, and the image check of DEC-4 and DEC-5 covers `libopenvino*` and `libtbb*` names only.

### Our code

- Read from our code: `compile_for_cpu` (`anet-decide/src/openvino.rs`) names `CPU` and `set_up` (`model.rs`) passes `INFERENCE_NUM_THREADS`, `ENABLE_CPU_PINNING` `NO` and `INFERENCE_PRECISION_HINT` `f32`, reading all three back and refusing a mismatch (DEC-10, SEN-4); the worker enters the idle class before creating the core so TBB's threads inherit it on Linux (DEC-11); the worker measures the process's private memory growth over compile and warm-up against the allowance (SEN-15). None of this names a device.
- Read from our code: `write_runtime_bundle` (`package.rs`) copies six files (specs/0024 FMT-9) and writes `plugins.xml` naming `CPU` only (PKG-2); `anet-sign runtime` takes an archive, a platform, an output and a key. The runtime reservation is the sum of the bundle's files (DEC-8), so a bundle carrying the 143 MB NPU compiler reserves it on every site that imports the bundle.
- Read from our code: `TaskSettings` (`anet-trust/src/access/sessions.rs`) is `threshold`, `model_allowance_bytes` and `config` with `deny_unknown_fields`; `ServeSettings.device` (`ServeDevice`, `cpu` or `gpu`) names the device for language models only (SRV-16). `anet-serve/src/decisions.rs` loads a task's model with the budget's thread count and the task's allowance; `GET /v1/tasks` lists each task with its threshold.
- Read from our code: `anet-coverage decide` (specs/0024) loads every model on the CPU and records load time, inference time, measured memory and determinism.
- Read from specs/0024 records: on this Mac at four threads, the Whisper-tiny encoder takes 262 ms per inference, EfficientNet-Lite4 43 ms, all-MiniLM-L6-v2 20 ms.

### Decided

- Decided 2026-11-02 (memory): an NPU or iGPU is used when present, never required; the floor is the CPU.
- Decided by the author, to be confirmed on review: the device is a per-task site setting, since one factory machine may run a vision task on the NPU and a text task on the CPU; the vendor chooses which plugins a bundle carries, since the plugins are large and the reservation counts them; no fallback from an absent device to the CPU, since a site that set `npu` and silently got the CPU would see different numbers and a different load without knowing.

## Scope

In scope: the device per task in settings; the packager's device list and the registry; the engine's availability check, per-device properties and read-backs; device and precision in the security log, in `GET /v1/tasks` and in the coverage records; the `--device` option of `anet-coverage decide`; the synthetic-archive tests and the refusal test that run here; the threat-model update; the owed checks listed for the Intel box.

Out of scope: language models on the GPU or NPU through OpenVINO (TODO.md, "The OpenVINO backend for the NPU"); llama.cpp's Vulkan path for language models (SRV-16 keeps it); device memory accounting beyond the host-side measurement (TODO.md, "GPU memory peak"); the `AUTO`, `HETERO` and batching plugins; NPU dynamic shapes; the operating-system drivers' installation (the deployment guide).

## Requirements

Written in EARS form. **A device** is one of `cpu`, `gpu` and `npu`, OpenVINO's `CPU`, `GPU` and `NPU`.

| ID | Requirement |
|---|---|
| DEV-1 | `TaskSettings` SHALL carry a `device`, defaulting to `cpu` when absent, so settings written before this spec keep their meaning. |
| DEV-2 | WHEN a decision model is loaded, the caller SHALL name the device, and the engine SHALL ask the core for its available devices before compiling; IF the device is not among them, THEN the load SHALL be refused naming the device and the ones available, before any model code runs on the device and with nothing kept reserved. |
| DEV-3 | WHEN a model compiles for `cpu`, the engine SHALL pass and read back the three properties of DEC-10 and SEN-4 as before; WHEN it compiles for `gpu`, it SHALL pass `INFERENCE_PRECISION_HINT` `f32` and `ENABLE_CPU_PINNING` `NO` and read both back; WHEN it compiles for `npu`, it SHALL pass `INFERENCE_PRECISION_HINT` `f32`, read it back, and record the precision the compiled model reports, refusing nothing but a failed read-back, since the hardware computes in f16 and the model's own validation on that device is the task's (Design). |
| DEV-4 | The `ModelLoaded` and `ModelLoadRefused` events SHALL carry the device, and `ModelLoaded` the precision the compiled model reported; `DecisionModel` SHALL expose both. |
| DEV-5 | Replaces PKG-2: the packager SHALL take the set of devices the bundle carries, `cpu` always and `gpu` and `npu` optionally; for each it SHALL copy that device's plugin files from the archive (the GPU plugin with `cache.json`; the NPU plugin with its compiler, compiler loader and VM runtime libraries and `npu_compiler_version.txt`), SHALL write `plugins.xml` naming exactly the devices carried by their plugins' bare file names, and SHALL refuse `gpu` or `npu` on a platform whose archive has no such plugin (macOS, Linux arm64) naming the platform. |
| DEV-6 | `anet-sign runtime` SHALL take `--devices cpu,gpu,npu` (default `cpu`) and pass it to the packager. |
| DEV-7 | The service SHALL load a task's model on the device its settings name, and `GET /v1/tasks` SHALL list each task's device beside its threshold. |
| DEV-8 | `anet-coverage decide` SHALL take `--device` (default `cpu`) and record the device and the reported precision in every record. |
| DEV-9 | `security/threat-model.md` SHALL state that a GPU or NPU model runs the operating system's OpenCL or Level Zero driver stack beside the bundle, trusted as the kernel is (specs/0002, decision 3), outside the image check of DEC-4 and DEC-5. |
| DEV-10 | DEC-10's thread read-back, DEC-11's thread class and SEN-4's f32 pin SHALL hold for `cpu`; for `gpu` and `npu` the measured growth of SEN-15 SHALL still be taken and recorded, and the device's own threads and memory SHALL be measured on the Intel box before the device is documented as supported. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| DEV-1 | A unit test parses settings with and without `device`. | |
| DEV-2 | A test loads the IR test model for `gpu` and for `npu` on this Mac and checks the refusal names the device and lists `CPU`, with the budget back at 0; the `cpu` load is unchanged. | |
| DEV-3 | Read from the code (the property sets per device); the `cpu` read-backs by the existing tests; the `gpu` and `npu` read-backs on the Intel box. | |
| DEV-4 | The security log is read back after a `cpu` load and a `gpu` refusal; the `device` and `precision` fields are checked. | |
| DEV-5 | The synthetic-archive tests cover `cpu` alone and `cpu,gpu,npu` for Linux x86-64 and Windows (the files copied, the registry's three entries), and the refusal of `gpu` and `npu` for macOS and Linux arm64. | |
| DEV-6 | An `anet-sign` test runs `runtime --devices cpu,gpu,npu` on a synthetic Linux x86-64 archive and reads the manifest. | |
| DEV-7 | A service test sets the sensor task's device to `gpu` and gets 503 naming the device from the task load; the listing shows `device`. | |
| DEV-8 | A record from a `--device cpu` run holds `device` and `precision`. | |
| DEV-9 | The threat model's diff. | |
| DEV-10 | Owed to the Intel box, listed in TODO.md: a `gpu` and an `npu` load of the sensor scorer and the specs/0024 record set with `anet-coverage decide --device`, the threads created per device and their class on Linux, the host memory growth, and the inference times. | |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets natively, for Windows with cargo-xwin and for Android on `anet-decide`; `cargo test --workspace` with every test setting, since `anet-trust` and the manifest of the runtime bundle change. | |

## Design

**Device.** `anet_decide::Device { Cpu, Gpu, Npu }` with `as_openvino()` (`CPU`, `GPU`, `NPU`) and `as_str()` (`cpu`, `gpu`, `npu`), serialised in lower case; `anet_trust::TaskSettings.device: TaskDevice` is the same three names with `#[serde(default)]` (DEV-1), kept in `anet-trust` so the settings crate does not depend on the runtime. `DecisionModel::load` takes the device after the shapes (DEV-2); the worker creates the core, lists `ov_core_get_available_devices` (a `Vec<String>` through a new wrapper that frees the list), and refuses `DeviceNotAvailable { device, available }` before reading the model, so nothing of the model touches the device. `compile_for_cpu` becomes `compile(&model, device, &properties)`; `set_up` chooses the property set per device (DEV-3) and reads back each property it passed; for `npu` it reads `INFERENCE_PRECISION_HINT` back and records it without comparing, because the plugin may report `f16` for a model it runs in f16 (the reviewer may prefer a refusal; it would make `npu` unusable until the box shows what the plugin reports). `DecisionModel::device()` and `precision()` feed the log (DEV-4), the service's listing (DEV-7) and the records (DEV-8).

**Packaging.** `ArchiveLayout` gains `gpu_files` and `npu_files` per platform (the names above, `None` on macOS and Linux arm64) and `write_runtime_bundle(archive, platform, devices, out)` takes a `DeviceSet`; the registry names each carried device (DEV-5). `cache.json` and `npu_compiler_version.txt` are copied beside the plugins and listed in the manifest like every file, so the signature covers them. `anet-sign runtime --devices` parses the set (DEV-6). The runtime reservation keeps counting every file (DEC-8), which is why the vendor chooses the set.

**Service.** `decisions.rs` passes `task_settings.device` to the load and the task listing adds `device` (DEV-7); a refusal for an absent device is 503 `not_ready` naming the device, the same class as a missing bundle.

**Coverage.** `--device` sets the device for every model of the run; the record gains `device` and `precision` (DEV-8).

Alternatives considered: one device for the whole engine (rejected: tasks differ, and the language models already have their own setting); falling back to the CPU when the device is absent (rejected under Decided); carrying every plugin always (rejected: the NPU compiler alone is 143 MB of reservation on every site); `AUTO` (rejected: it chooses a device by its own rules and would hide which one answered).

## Risks and open questions

1. **Nothing here has a GPU or an NPU.** Every device-side behaviour is written from OpenVINO's documentation and source and refused on this Mac by the availability check; the Intel box runs DEV-10 before either device is documented as supported.
2. **NPU precision.** The read-back policy for `npu` (record, do not refuse) is a decision for the reviewer.
3. **Driver stacks are outside the bundle** (DEV-9). A site that wants the image check to cover them needs a sealed driver install, which is the deployment guide's matter.
4. **The N150's iGPU** is not confirmed supported by the Intel compute runtime; the floor machines may be CPU-only in practice.

## Status log

- 2026-11-08: Draft written from the archive listings and dependencies read for specs/0024, the vendored OpenVINO source (plugin properties, the zero loader, the C API), the OpenVINO documentation at the tag, and our code. Decided by the author, to be confirmed on review: device per task; the vendor chooses the plugins carried; no fallback.
- 2026-11-08: Approved by Ibrahim Rayamah as the header states, by the instruction to finish implementing the specs left. The decisions marked to be confirmed on review stand as drafted. Implementation may start; the checks of DEV-10 are owed to the Intel box and hold the spec at Approved until they run.
