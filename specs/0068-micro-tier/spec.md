# 0068 Microcontroller tier: runtime and first build

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The decision of 2026-11-18 to give Antinet a microcontroller tier, `micro/`, beside the engine and `vision/`: models run on the sensor nodes themselves, on a runtime Antinet controls, with kernels from the chip vendors' libraries. The first of the micro specs. AGENTS.md section 1 (controlled builds, fuzzing of outside files, evidence), section 2 (verify before loading, caps, SBOM), section 3 (the model's identity in every decision) |
| Affects | New top-level `micro/` (C and C++ library `anet-micro`, its tests, fuzz target, Cortex-M55 target, build image, lock file, fetch script); `.gitignore`; `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-18, by delegation ("plan the spec, for micro/, and start implementation") |

## Problem and outcome

A plant's vibration, current, acoustic and temperature sensors produce far more data than a cable or radio link can carry, so the first judgement has to happen on the sensor node: is this pump's vibration normal, is this bearing's spectrum drifting. Today a site that wants that buys a node whose model came out of a chip vendor's tool, cannot be inspected, cannot be updated on the site's terms, and reports nothing about which model said what. Antinet stops at the site's x86 machine, so it cannot help.

The outcome of this spec: the runtime that will run on those nodes builds from pinned sources on Antinet's own build image, for the host and for a Cortex-M55 with Arm's Helium kernels. It refuses any model that is malformed or needs an operator the firmware lacks, before reading it. It runs in a fixed memory budget with no heap. It tags every result with the model's SHA-256. And it has been fuzzed. Measured by: the runtime's own suite and ours passing on the host, ours passing under an emulated Cortex-M55, the image's flash and RAM sizes, and a fuzz run with no finding.

It does not yet convert models, sign them, talk to the site's machine or run on a physical board. Those are the next specs (Scope).

## Intent

Put a runtime we control between the sensor and the model: pinned, patched only by us, checked on every load, fixed in memory, and named in every answer, so that the later specs (conversion, signed models, the gateway) build on a base that already holds Antinet's rules.

## Context

Each fact says whether it was measured, read from source, cited or decided.

### The choice of runtime

- Measured on 2026-11-18 on macOS arm64: two candidates were cloned and built. LiteRT Micro (commit `9611ed2e`, 2026-11-17) built with its two pinned dependencies and passed 132 of 132 of its tests. ExecuTorch (`94313c9a`, version 1.6.0) needed PyTorch installed to build its C++ runtime and its 917 MB Python package to make its test models; 84 of 85 tests passed and one did not link (`eigen_blas` not found).
- Read from source: LiteRT Micro's device code is about 44,000 lines (runtime 15,800, memory planner 2,100, reference kernels 26,200, CMSIS-NN glue 5,300, Ethos-U glue 173). ExecuTorch's device code is about 75,000 lines and its export side about 314,000 lines of Python tied to one PyTorch version. Over the last 12 months LiteRT Micro had 433 commits and ExecuTorch 5,262.
- Read from source: LiteRT Micro registers about 110 built-in operators, among them `UnidirectionalSequenceLSTM`, `Svdf`, `BatchMatMul`, `Rfft`, `Mean`, `Rsqrt` and the audio front-end operators; its CMSIS-NN path accelerates 14 of them, LSTM and SVDF included. ExecuTorch's Cortex-M backend accelerates 19 quantized operators and neither LSTM nor SVDF.
- Read from source: LiteRT Micro builds for Cortex-M, Corstone-300, Xtensa (ESP32, Cadence HiFi), ARC, CEVA, Hexagon, 32-bit RISC-V and MIPS.
- Read from source: **LiteRT Micro does not verify a model before reading it.** The only flatbuffer verifier it runs covers the compression metadata (`micro_allocator.cc:405`); the model's own verifier `tflite::VerifyModelBuffer` exists in `schema_generated.h` but nothing calls it. A malformed model makes the runtime read out of bounds.
- Read from source: neither candidate has a fuzz target.
- Read from source: LiteRT Micro takes memory only from one buffer the caller passes (`MicroInterpreter(model, resolver, arena, arena_size)`) and allocates nothing on the heap.
- Read from source: LiteRT Micro's CMake build takes `TFLM_OPTIMIZED_KERNELS=cmsis_nn` with a `cmsis-nn` target, and needs FlatBuffers and, for its signal library, KissFFT. Its `MODULE.bazel` pins FlatBuffers 25.9.23, KissFFT 131.2.0, CMSIS-NN `ece8aa0d`, CMSIS 6 `5782d6f8` and the Ethos-U core driver `9622608a`, each with a SHA-256.
- Decided by Ibrahim Rayamah, 2026-11-18: the tier is LiteRT Micro, taken in and changed by us; kernels are never written in house.

### Model formats

- Read from source: LiteRT Micro reads only the `.tflite` flatbuffer format.
- Cited (project pages, 2026-11-18): ONNX models convert to full-integer `.tflite` with onnx2tf (2.6.9, per-channel and per-tensor int8, int8 with 16-bit activations); PyTorch models convert with litert-torch (0.10.0) and are quantized with ai-edge-quantizer (0.10.1) from a calibration set; Keras and TensorFlow models convert with TensorFlow's own converter; Ethos-U models are compiled from `.tflite` by Arm's Vela.
- Read from our code: the engine's conversion tools (`tools/anet-convert-decide`, specs/0027) start from PyTorch checkpoints and write ONNX or OpenVINO IR, so both converter paths start from what we already produce.

### The target for this spec

- Cited (QEMU documentation): QEMU's `mps3-an547` machine is Arm's Corstone-300 FPGA image with a Cortex-M55, Helium (MVE) included, and semihosting for console output and exit codes.
- Cited (Ubuntu): Ubuntu 24.04 packages `gcc-arm-none-eabi` (GCC 13.2, which knows `-mcpu=cortex-m55`) with newlib, `qemu-system-arm` 8.2 and clang 18; `snapshot.ubuntu.com` serves the archive as it was at a given time, so a package set can be pinned by date.
- Measured: Docker on this Mac runs arm64 Linux.

### Our code

- Read from our code: `vision/` is a C++ tier beside the Rust engine, with its own CMake build, `third-party.lock` (name, version, licence, URL, SHA-256) and fetch script into `vendor/vision/`; `/vendor/` is ignored by Git.
- Read from our code: `anet-sbom` reads only `engine/`; the vision items are not in the SBOM yet (TODO.md).

## Scope

In:

1. `micro/third-party.lock` and `micro/scripts/fetch-third-party`: the runtime at commit `9611ed2e`, with FlatBuffers, KissFFT, CMSIS-NN and CMSIS 6 at the runtime's own pins, fetched into `vendor/micro/`, checked, and patched from `micro/patches/<item>/`.
2. The library `anet-micro` (C API in `micro/include/anet_micro.h`, C++ inside): load with the full model check and the operator check, a fixed arena, the model digest, typed tensor access, invoke, unload.
3. The host build: the runtime's own suite and `anet-micro`'s tests.
4. The Cortex-M55 target: build image, toolchain file, start-up code and memory map for the AN547 board, CMSIS-NN with Helium, the tests and a model run under QEMU, flash and RAM sizes.
5. A fuzz target over load and invoke, run with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer on Linux.
6. The threat model's rows for the tier, and TODO.md entries for what follows.

Out, each its own spec, in this order:

- **0069 Micro model conversion.** ONNX (onnx2tf), PyTorch (litert-torch and ai-edge-quantizer) and Keras or TensorFlow models to int8 `.tflite` from a calibration set, with a measured loss bound against the float model as in specs/0027; the operator list each model needs, so a firmware links only its kernels; Ethos-U compilation with Vela; tree ensembles through our own code generator.
- **0070 Signed models on the device.** A device bundle carrying Ed25519 and ML-DSA-65 signatures as in `anet-trust`, checked on the device before `anet_micro_load`; two model slots, a never-lower version counter, and rollback; signed firmware through a verified boot loader.
- **0071 The device gateway.** A route in `anet-serve` for devices: per-device keys and no default credentials, encrypted links, decisions recorded with the model digest, the confidence and the operator's action, and signed model updates pushed and rolled back from the site's machine.
- **0072 More targets and real boards.** Ethos-U55 and U85 (driver and Vela), ESP32-S3 (ESP-NN), 32-bit RISC-V; flash, RAM and latency measured on physical boards.
- Training models for devices belongs to the training loop and comes last (work order).

## Requirements

Third-party sources and the build:

- **MIC-1.** The micro build SHALL take every third-party source from `micro/third-party.lock`, where each item names its version, licence, URL and SHA-256.
- **MIC-2.** IF a fetched archive's SHA-256 differs from the lock, THEN `fetch-third-party` SHALL refuse it, report both hashes and leave no unpacked copy of that item.
- **MIC-3.** WHERE an item has patches in `micro/patches/<item>/`, `fetch-third-party` SHALL apply them in file-name order, and IF any patch does not apply cleanly, THEN it SHALL refuse and leave no unpacked copy of that item.
- **MIC-4.** The micro build SHALL configure and build with no network access.

Loading a model:

- **MIC-5.** WHEN a model is loaded, `anet-micro` SHALL check the whole buffer with the flatbuffer verifier, its file identifier and its schema version before the runtime reads any field, and IF any check fails, THEN it SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **MIC-6.** IF a model names an operator the firmware does not register, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE` with the operator's code, before any tensor is allocated.
- **MIC-7.** `anet-micro` SHALL take memory only from the arena its caller passes and SHALL NOT allocate from the heap.
- **MIC-8.** IF a model needs more memory than the arena holds, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_ARENA_TOO_SMALL`.
- **MIC-9.** WHEN a model is loaded, `anet-micro` SHALL compute the SHA-256 of the model bytes, and every successful invoke SHALL return that digest.

Running a model:

- **MIC-10.** IF an input or output is read or written with a type or byte size other than the model's tensor, or an index the model does not have, THEN `anet-micro` SHALL return `ANET_MICRO_ERROR_TENSOR_MISMATCH` and leave the tensor unchanged.
- **MIC-11.** IF a call is made on a model that is not loaded, or with a null pointer, THEN `anet-micro` SHALL return `ANET_MICRO_ERROR_ARGUMENT`.
- **MIC-12.** IF the runtime reports a failure while invoking, THEN `anet_micro_invoke` SHALL return `ANET_MICRO_ERROR_INVOKE_FAILED` and no digest.

Targets and checks:

- **MIC-13.** The host build SHALL pass the runtime's own test suite and `anet-micro`'s tests from the pinned and patched sources.
- **MIC-14.** WHERE the target is Cortex-M55, the build SHALL use the CMSIS-NN kernels with Helium, be made in `micro/docker/build.Dockerfile` (base image by digest, packages from a dated Ubuntu snapshot), and `anet-micro`'s tests SHALL pass under QEMU's `mps3-an547` machine.
- **MIC-15.** WHERE the target is Cortex-M55, the image SHALL link the heap allocator's entry points to a stop that fails the run, so a heap allocation cannot pass unseen.
- **MIC-16.** WHERE the target is Cortex-M55, the person detection test model's outputs SHALL be within one int8 step of the host's reference kernels on the same input.
- **MIC-17.** A fuzz target SHALL pass arbitrary bytes to `anet_micro_load` and, when they load, to `anet_micro_invoke`, and SHALL run on Linux with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer.
- **MIC-18.** The threat model SHALL list the micro tier's assets, ways in and controls, and TODO.md SHALL list the specs that follow and the checks owed.

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| MIC-1 | Review of the lock: every directory under `vendor/micro/` comes from one item | macOS arm64, 2026-11-18: `vendor/micro/` holds exactly `runtime`, `flatbuffers`, `kissfft`, `cmsis-nn` and `cmsis-core`, one per lock item, each with its stamp. |
| MIC-2 | Fetch with one hash changed in a copy of the lock: refused, both hashes reported, no directory left | macOS arm64, 2026-11-18: a copy of the lock with KissFFT's hash set to zeros exits 1 with both hashes; the output holds no `kissfft` folder and no staging copy, and the bad download is deleted. |
| MIC-3 | Fetch with a patch that does not apply: refused, no directory left | macOS arm64, 2026-11-18: a patch for a line KissFFT does not have exits 1 naming the patch; no `kissfft` folder is left. The runtime's own patch `0001-arena-shortfall.patch` applies on every fetch. |
| MIC-4 | Configure and build the Cortex-M55 target in the build image with `--network none` | Pending |
| MIC-5 | Tests: truncated model, flipped bytes in the root offset, a wrong file identifier, a wrong schema version, a vector length past the end; each refused with `MODEL_INVALID` | macOS arm64, 2026-11-18, `anet_micro_tests`: truncated to half and to 7 bytes, `XXXX` identifier, version 4, the buffers vector's length set to 2^31-1, a tensor's buffer number past the end, an operator input of 9 in a three-tensor model, and a buffer stored outside the file are each refused with `MODEL_INVALID`. |
| MIC-6 | Test: a model whose operator table names a custom operator the firmware lacks is refused with that operator's code | macOS arm64, 2026-11-18: `a missing custom operator is named` gets code 32 and the name `AnetNotAnOperator`. |
| MIC-7, MIC-15 | Device image built with the allocator wrapped; tests pass under QEMU without reaching the stop; `nm` of `libanet_micro.a` shows no allocator symbol | Pending |
| MIC-8 | Test: the person detection model with a 16 KiB arena is refused with `ARENA_TOO_SMALL` | macOS arm64, 2026-11-18: refused with a non-zero shortfall at 16 KiB and at 64 bytes; the model uses 94,048 bytes of arena on this host. |
| MIC-9 | Tests: SHA-256 against the FIPS 180-4 example vectors; the digest returned by invoke equals the model's digest | macOS arm64, 2026-11-18: the four FIPS 180-4 examples, lengths 55, 56, 63, 64, 65 and 119 and one million bytes match; the load digest equals SHA-256 of the model, and each invoke returns it. |
| MIC-10, MIC-11 | Tests: wrong type, wrong size, index out of range, null pointers, calls after unload | macOS arm64, 2026-11-18: wrong type, one byte short or long and indices 1 and 3 give `TENSOR_MISMATCH`; null pointers, a misaligned model, a second unload and every call after unload give `ARGUMENT`. |
| MIC-12 | Test: invoke with an input the model refuses inside its kernels | macOS arm64, 2026-11-18: a gather model answers index 2 with 3.5 and refuses index 99 with `INVOKE_FAILED`, leaving the digest unwritten. |
| MIC-13 | Host run of the runtime's suite and `anet-micro`'s tests on macOS arm64 and in the build image | macOS arm64, 2026-11-18: `anet_micro_tests` 19 of 19 with the reference kernels from the pinned and patched sources. Owed: the runtime's own suite from the pinned and patched sources, and both in the build image. |
| MIC-14 | Tests under `qemu-system-arm -machine mps3-an547` | Pending |
| MIC-16 | The person detection test: person and no-person images, outputs compared with the host reference values within one step | Pending |
| MIC-17 | Fuzz run in the build image; time and executions recorded | Pending |
| MIC-18 | Review of `security/threat-model.md` and `TODO.md` | Pending |

## Design

### Layout

```
micro/
  third-party.lock          pinned sources with SHA-256
  scripts/fetch-third-party fetch, check, unpack, patch into vendor/micro/
  patches/<item>/           our changes to a third-party item, applied in order
  CMakeLists.txt            anet-micro, its tests and the fuzz target
  include/anet_micro.h      the C API firmware calls
  src/                      the library (C++17, no exceptions, no RTTI)
  tests/                    one test program that runs on the host and on the device
  fuzz/                     the libFuzzer target
  targets/cortex-m55/       toolchain file, start-up code, AN547 memory map
  docker/build.Dockerfile   cross compiler, QEMU and clang, pinned
```

The runtime and its dependencies stay pinned third-party sources in `vendor/micro/`, built from `micro/CMakeLists.txt`. They are carried as shipped dependencies with their licences in the SBOM, like llama.cpp and OpenVINO in the engine. Any change of ours to them is a patch file in `micro/patches/`, so every change we make is a reviewed diff and a new upstream commit is taken by moving the pin and re-applying our patches.

### The API

Firmware is written in C as often as in C++, so the interface is C. A model lives inside the caller's arena: `anet_micro_load` places its own state at the start of the arena and gives the rest to the runtime. One buffer is therefore the whole memory budget, and firmware sizes it once. Every function returns an `anet_micro_status`, and a load failure fills an `anet_micro_failure` with the operator code or the bytes needed. Tensor information carries the type, the byte size, the shape and the quantization scale and zero point, so the application can turn an int8 output into a confidence. Exceptions and RTTI are off, as on every microcontroller build, which is why errors are values.

### Checks on load

The order is: argument checks, the flatbuffer verifier over the whole buffer (this bounds every offset and vector the runtime later reads), the file identifier `TFL3`, schema version 3, the operator check against the firmware's resolver, the SHA-256, then the runtime's own allocation. The verifier needs a little stack but no heap; its depth and table limits are FlatBuffers' defaults (depth 64, one million tables), which bound the work on a hostile buffer.

### Operators

This spec registers every built-in operator the runtime has, so any converted model loads. A firmware for a product should link only the kernels its model needs; generating that list from the model belongs to 0069.

### SHA-256

The digest is computed by our own SHA-256 (FIPS 180-4), small enough for any microcontroller and checked against the standard's example vectors. The same code will check the signed manifest's file digest in 0070.

### Alternatives considered

- **ExecuTorch.** Better on Ethos-U and reads PyTorch exports directly. Rejected for now: it would be about seven times more code to own, it moves twelve times faster, and its build needs PyTorch on the build machine. Its PyTorch path is covered by litert-torch in 0069. This choice can be reversed: the API in `anet_micro.h` names no runtime type.
- **Our own runtime in Rust.** Rejected: it would duplicate a mature interpreter. The kernels would still come from CMSIS-NN, so most of the speed would not change.
- **Patching the runtime to verify the model.** The check sits in `anet-micro` instead, so it holds whichever runtime pin is used, and nothing in the runtime has to change for it.
- **A real board for the first spec.** QEMU runs the same Helium instructions, so it gives correctness and sizes. It cannot give speed, which belongs to 0072.

### Trade-offs on purpose

- Registering every operator costs flash in this first build, accepted until 0069 makes per-model lists.
- The fixed arena means a model that does not fit is refused, never squeezed in.

## Risks and open questions

- QEMU does not model timing, so no latency is claimed here.
- The runtime's pinned GitHub archive could change its bytes if GitHub regenerates archives; the fetch then fails closed, and the store copy of each archive (as in the vision tier) is the fix if it ever happens.
- The SBOM does not yet read `micro/third-party.lock`, as for `vision/`; recorded in TODO.md.

## Status log

- 2026-11-18: Draft and Approved by Ibrahim Rayamah by delegation ("plan the spec, for micro/, and start implementation"). Runtime chosen from a source read and build of two candidates on 2026-11-18 (Context).
- 2026-11-18: Implementation started. Decided while implementing: the runtime gains one patch, `0001-arena-shortfall.patch`, which records the largest number of bytes an allocation lacked so a refused load can say how much arena is missing, and refuses a request larger than the free space before moving any pointer (the unpatched code computes `tail - size` first). The model check found that converters write the filter's quantized dimension into one-dimensional bias tensors (rank 1, dimension 3 in the person detection model), so a vector's per-channel scales are counted against its length. The runtime also reads every subgraph's input and output lists and the per-tensor `buffer` number without checks, so those are checked too. The build image is x86-64, because Ubuntu's snapshot service does not cover the arm64 archive; `ca-certificates` comes from the base image's archive, since the snapshot answers only over HTTPS. The image build, the device run and the fuzz run stopped on 2026-11-18 when the build machine's disk filled (121 MB free); they are owed (TODO.md).
