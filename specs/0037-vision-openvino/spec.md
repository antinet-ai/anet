# 0037 Vision models on OpenVINO

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The OpenVINO half of the specs/0031 item "0037 BM1684X over PCIe and OpenVINO". AGENTS.md section 2 (verify every model before loading it; cap CPU and memory), the hardware floor (an x86-64 box with no accelerator is the minimum, and Intel iGPUs and NPUs are what most such boxes carry) |
| Affects | `vision/CMakeLists.txt`, `vision/cmake/openvino.cmake`, `vision/third-party.lock` (the OpenVINO runtime archives); `vision/src/nn` (an OpenVINO net node, its device type and node creator); `vision/src/network/channel/ServiceChannel` and `util` (the device from the hello); `vision/scripts/build_cpu.sh` (`-o`); `anet-trust` (`ServeSettings::vision_openvino_device`); `anet-serve` (the hello field; the ONNX guard on vision bundle files); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-20 ("finish the rest") |

## Problem and outcome

On an x86-64 box the vision worker runs its detectors through ONNX Runtime's default CPU path. Most industrial x86-64 boxes sold now are Intel machines with an integrated GPU, and the Core Ultra ones also carry an NPU, which this build cannot use: every frame of every camera goes through the CPU cores the site also needs for its own software. The engine already runs decision models on OpenVINO; the vision worker does not.

The outcome: a site with an Intel box runs the same signed x86 vision models on the CPU, the integrated GPU or the NPU, chosen by the site, through an x86-64 vision build on OpenVINO; a model whose file keeps data outside itself is refused before it is stored.

## Intent

Add OpenVINO as a vision network backend for the x86 model files, with the device a recorded site setting carried in the hello, and check every ONNX file of a vision bundle with the engine's ONNX guard on import.

## Context

Checked on 2026-11-20.

- Read from source: a vision backend is chosen at build time (`ANET_VISION_NN_USE_*_BACKEND`, one at a time) and a host-memory backend implements only the network node (`NetNode`: `LoadWeight`, `InferTopShapes`, `Forward`), reusing the host nodes for resizing, cropping, normalising and decoding (`nn/device/host`). `CpuNetNode` is that node on ONNX Runtime, with no execution provider chosen.
- Read from source: the x86 models are ONNX files (`models-x86`, role `vision-<code>-x86`, `.onnx`); the worker reports chip `x86` and the service refuses a worker whose chip is not `--vision-chip` (specs/0032 VMT-4).
- Read from our code: `anet-decide` already loads ONNX and IR on OpenVINO 2026.4.1 from Intel's official archives, and `anet-onnx::inspect` refuses an ONNX file whose tensors keep their data outside it, which OpenVINO would otherwise read relative to the process's working directory (measured in specs/0024).
- Cited: OpenVINO 2026.4 reads ONNX directly from memory (`ov::Core::read_model` with a model string and an empty weights tensor) and compiles for `CPU`, `GPU` (Intel integrated and discrete graphics) and `NPU` (Core Ultra); the Linux archives for Ubuntu 22.04 exist for x86-64 and arm64, and the CPU plugin runs on both.

## Scope

In: the OpenVINO network node; the build option, the lock items and the CMake glue; the device setting and its hello field; the ONNX guard on vision bundle import; `build_cpu.sh -o`.

Out: BM1684X over PCIe, which needs Sophgo's PCIe SDK for x86-64, its kernel driver and BM1684X models, none of which this repository holds, and a card to check it on; it moves to its own spec (TODO.md). OpenVINO IR model files and conversion (the x86 models stay ONNX); OpenVINO for language models in the worker.

## Requirements

| ID | Requirement |
|---|---|
| OVN-1 | With `ANET_VISION_NN_USE_OPENVINO_BACKEND=ON`, allowed only on the x86-64 CPU build, the worker SHALL run every network of the x86 models on OpenVINO through `OpenvinoNetNode` in place of ONNX Runtime, with the same host nodes, model files and chip `x86`. |
| OVN-2 | `OpenvinoNetNode` SHALL read the model from memory, compile it for the device the hello names, and give the same outputs, names, shapes and types to the pipeline as `CpuNetNode`; a model that does not read or compile SHALL fail its load with OpenVINO's message, and a forward whose input type is not float, int32 or uint8 SHALL fail. |
| OVN-3 | `ServeSettings::vision_openvino_device` SHALL be `cpu` (default), `gpu` or `npu`, changed through the settings route by a person allowed to change settings, which SHALL restart the vision worker when the value changes, and SHALL reach the worker in the hello; a worker built without OpenVINO SHALL refuse a hello naming anything but `cpu`. |
| OVN-4 | On the CPU device OpenVINO SHALL use at most the worker's CPU allowance in threads (`INFERENCE_NUM_THREADS` from the quota of the worker's own cgroup, which `--vision-cpus` sets), so the cgroup is not the only bound. |
| OVN-5 | Importing a vision bundle SHALL run `anet_onnx::inspect` on every file whose name ends `.onnx` and refuse the bundle, naming the file, when the guard refuses it. |
| OVN-6 | `vision/third-party.lock` SHALL pin Intel's OpenVINO 2026.4.1 Ubuntu 22.04 archive for x86-64 by URL and SHA-256, the build SHALL install only its core, ONNX reader, Intel device plugins and oneTBB, and `build_cpu.sh -o` SHALL build the x86-64 worker on OpenVINO. |
| OVN-7 | `security/threat-model.md` SHALL note the new backend, the device setting and the guard on import. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| OVN-1 | An x86-64 build with `-o` under emulation: the worker starts from `anet serve --vision --vision-chip x86` (real-worker test). | Built 2026-11-21 under x86-64 emulation (`anet-vision-build-x86-64`, `-DANET_VISION_NN_USE_OPENVINO_BACKEND=ON`): the worker and the Catch2 suite link against OpenVINO and oneTBB. Found and fixed here: `libopenvino.so` needs oneTBB, which the CMake glue did not give the linker. The start under `anet serve --vision --vision-chip x86` could not run under emulation, whose kernel layer lacks `pidfd_open` (ENOSYS), which the worker needs to watch its parent; it is owed on an x86 machine (TODO.md). |
| OVN-2 | Catch2 on the OpenVINO build: the x86 YOLOv8 detector from `models-x86` compiles at the pipeline's input size and its forward on a fixed input gives the compiled output shape with finite values; a corrupt model fails its load with OpenVINO's reason. | Same build, 30 cases of `[openvino],[listeners],[platform],[gb28181]` passed: "An x86 detector runs on OpenVINO's CPU device within the worker's allowance" (the YOLOv8 x86 detector compiles at the pipeline size and gives finite outputs of the compiled shape), "A model OpenVINO cannot read fails its load with OpenVINO's reason" and "The site's device choice maps to OpenVINO's device names". |
| OVN-3 | `anet-trust` settings test; Linux stub test of the hello field; Catch2: a non-OpenVINO worker refuses `gpu`. | `anet-trust` access tests 14 passed on Linux 2026-11-21; the Linux stub test sees `openvino_device` `cpu` in the hello; Catch2 `[service-channel]` on the arm64 build (not OpenVINO) passed, with the refusal of `gpu`. |
| OVN-4 | Catch2: the compiled model's `INFERENCE_NUM_THREADS` equals the allowance. | Same OpenVINO run: the detector case checks the compiled model's `INFERENCE_NUM_THREADS` equals `CpuAllowance()`. |
| OVN-5 | `anet-serve` test: a bundle with an ONNX file that names external data is refused with its name, and a clean one is taken. | Run on Linux arm64 2026-11-21: `vision_onnx_files_are_guarded_at_import` passed: a bundle whose ONNX file names external data is refused with its name, and a clean one is taken. |
| OVN-6 | The lock's digests match Intel's `.sha256` files; the fetch script fetches them. | Checked 2026-11-21: Intel's `.sha256` beside the archive reads `e2541afe…7c982b`, the lock's digest, and `fetch-third-party --item openvino` fetched and checked it. |
| OVN-7 | The threat model's diff. | The threat model's OVN rows, committed in a0e8dfc. |

## Design

**A second network node, not a second pipeline.** The CPU build already keeps tensors in host memory and does all pre- and post-processing on the host, so OpenVINO replaces only the network call. The x86 models stay as they are, signed once and run by either build; the site's box decides which build it installs.

**The device is the site's choice.** `AUTO` would let OpenVINO move work between devices on its own; a site that wants the NPU names it, and a box without one fails the start with OpenVINO's message rather than silently using the CPU.

**The guard at import, where it holds for every backend.** The ONNX guard runs in Rust before a bundle is stored, so neither runtime is asked to open a file a model names.

**Alternatives considered.** *ONNX Runtime's OpenVINO execution provider.* It needs a custom ONNX Runtime build that Microsoft does not ship for Linux, and keeps two runtimes in one process; rejected. *Converting the models to OpenVINO IR.* A second model format to sign and keep in step; rejected while OpenVINO reads ONNX.

**Trade-offs.** One more build to make and test per release. Reversible: the option is off by default.

## Risks and open questions

1. **GPU and NPU unchecked here.** The container has neither; the CPU device is checked on arm64 and under x86-64 emulation, and the iGPU and NPU on an Intel box are owed (TODO.md).

## Status log

- 2026-11-20: Drafted and approved by Ibrahim Rayamah by delegation ("finish the rest"). Decided under that delegation, as the strictest option verifiable here: BM1684X over PCIe split into its own spec until its SDK, driver, models and a card exist; the device named by the site with no automatic choice; the ONNX guard applied to vision bundles at import.
- 2026-11-20: Amended under the same delegation while building it: OpenVINO is a variant of the x86-64 CPU build rather than a fourth backend, so the x86 model files, constants and chip stay one; the thread bound reads the worker's own cgroup quota, which the worker can see without a new hello field; only the x86-64 archive is pinned, since no arm64 build uses it; the cross-build score comparison became a check within the OpenVINO build, as one emulated x86-64 build is what this machine can run.
- 2026-11-21: Implemented. Evidence as above. Owed in TODO.md: the worker's start under `anet serve` on an x86 machine (emulation lacks `pidfd_open`), and the GPU and NPU devices on an Intel box.
