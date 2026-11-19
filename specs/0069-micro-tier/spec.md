# 0069 Microcontroller tier: runtime and first build

| Field | Value |
|---|---|
| Status | Implemented (revision 2) |
| Implements | The decision of 2026-11-18 to give Antinet a microcontroller tier, `micro/`, beside the engine and `vision/`: models run on the sensor nodes themselves, on a runtime Antinet controls, with kernels from the chip vendors' libraries; revision 2 implements the decision of the same day that the runtime is taken in whole under `micro/`, renamed as Antinet's and changed directly, as `vision/` was. The first of the micro specs. AGENTS.md section 1 (controlled builds, fuzzing of outside files, evidence), section 2 (verify before loading, caps, SBOM), section 3 (the model's identity in every decision) |
| Affects | New top-level `micro/` (the runtime in `micro/runtime/`; C and C++ library `anet-micro`, its tests, fuzz target, Cortex-M55 target, build image, lock file, fetch script, name check); `vision/scripts/check-names`; `.gitignore`; `security/threat-model.md`; `TODO.md`; `README.md` |
| Approved by | Revision 1: Ibrahim Rayamah, 2026-11-18, by delegation ("plan the spec, for micro/, and start implementation"). Revision 2: Ibrahim Rayamah, 2026-11-18 ("Approve revision 2") |

## Problem and outcome

A plant's vibration, current, acoustic and temperature sensors produce far more data than a cable or radio link can carry, so the first judgement has to happen on the sensor node: is this pump's vibration normal, is this bearing's spectrum drifting. Today a site that wants that buys a node whose model came out of a chip vendor's tool, cannot be inspected, cannot be updated on the site's terms, and reports nothing about which model said what. Antinet stops at the site's x86 machine, so it cannot help.

The outcome of this spec: the runtime that will run on those nodes lives in Antinet's repository as Antinet's code and builds, with pinned dependencies, on Antinet's own build image, for the host and for a Cortex-M55 with Arm's Helium kernels. It refuses any model that is malformed or needs an operator the firmware lacks, before reading it. It runs in a fixed memory budget with no heap. It tags every result with the model's SHA-256. And it has been fuzzed. Measured by: the runtime's own suite and ours passing on the host, ours passing under an emulated Cortex-M55, the image's flash and RAM sizes, and a fuzz run with no finding.

It does not yet convert models, sign them, talk to the site's machine or run on a physical board. Those are the next specs (Scope).

## Intent

Put a runtime we own between the sensor and the model: taken in whole, renamed as Antinet's, changed directly by us, checked on every load, fixed in memory, and named in every answer, so that the later specs (conversion, signed models, the gateway) build on a base that already holds Antinet's rules.

## Context

Each fact says whether it was measured, read from source, cited or decided.

### The choice of runtime

The imported codebase is not named in the repository, as in specs/0030; its name, URL and archive digest are kept with the import record in company records. Below it is "the runtime".

- Measured on 2026-11-18 on macOS arm64: two candidates were cloned and built. The runtime (its commit `9611ed2e`, 2026-11-17) built with its two pinned dependencies and passed 132 of 132 of its tests. ExecuTorch (`94313c9a`, version 1.6.0) needed PyTorch installed to build its C++ runtime and its 917 MB Python package to make its test models; 84 of 85 tests passed and one did not link (`eigen_blas` not found).
- Read from source: the runtime's device code is about 44,000 lines (interpreter 15,800, memory planner 2,100, reference kernels 26,200, CMSIS-NN glue 5,300, Ethos-U glue 173). ExecuTorch's device code is about 75,000 lines and its export side about 314,000 lines of Python tied to one PyTorch version. Over the last 12 months the runtime had 433 commits and ExecuTorch 5,262.
- Read from source: the runtime registers about 110 built-in operators, among them `UnidirectionalSequenceLSTM`, `Svdf`, `BatchMatMul`, `Rfft`, `Mean`, `Rsqrt` and the audio front-end operators; its CMSIS-NN path accelerates 14 of them, LSTM and SVDF included. ExecuTorch's Cortex-M backend accelerates 19 quantized operators and neither LSTM nor SVDF.
- Read from source: the runtime builds for Cortex-M, Corstone-300, Xtensa (ESP32, Cadence HiFi), ARC, CEVA, Hexagon, 32-bit RISC-V and MIPS.
- Read from source: **the runtime does not verify a model before reading it.** The only flatbuffer verifier it runs covers the compression metadata (`micro_allocator.cc:405`); the model's own verifier `VerifyModelBuffer` exists in `schema_generated.h` but nothing calls it. A malformed model makes the runtime read out of bounds.
- Read from source: neither candidate has a fuzz target.
- Read from source: the runtime takes memory only from one buffer the caller passes (`MicroInterpreter(model, resolver, arena, arena_size)`) and allocates nothing on the heap.
- Read from source: the runtime's CMake build takes an optimized-kernels option set to `cmsis_nn` with a `cmsis-nn` target, and needs FlatBuffers and, for its signal library, KissFFT. Its Bazel module pins FlatBuffers 25.9.23, KissFFT 131.2.0, CMSIS-NN `ece8aa0d`, CMSIS 6 `5782d6f8` and the Ethos-U core driver `9622608a`, each with a SHA-256.
- Read from source: the runtime's tree at `9611ed2e` holds 1,816 files: the interpreter, kernels, memory planner, schema, tests, example models and tools under one framework-named path; a signal library; Python bindings and tools (122 Python files, 31 of which import the outside training framework's own package to make or convert models); copies of the framework's shared C headers under `third_party/`; Bazel, Make and CMake builds; CI files; documents. Its names appear about 50,000 times in 1,288 files, in five spellings families (lower case, camel case, upper case macros, include guards, paths).
- Read from source: some names differ only in the spelling of the codebase's name (three macro pairs such as two `_CHECK` macros, four type pairs such as two `Tensor` structs, and about ten Python identifiers), so a rename that maps every spelling to one Antinet spelling would merge distinct names.
- Read from source: a model file carries two strings from the codebase's world: the file identifier `TFL3`, and the custom operator name the converters write for detection post-processing. The format's file extension is `.tflite`.
- Decided by Ibrahim Rayamah, 2026-11-18: the runtime is taken in and changed by us; kernels are never written in house.
- Decided by Ibrahim Rayamah, 2026-11-18 (revision 2): the runtime is not a fetched dependency with patch files. Its whole tree is cloned under `micro/`, renamed as Antinet's, and edited directly, as the vision codebase was in specs/0030. Revision 1 kept it as a pinned download with one patch file; that was not what was asked.

### Model formats

- Read from source: the runtime reads only the `.tflite` flatbuffer format.
- Cited (project pages, 2026-11-18): ONNX models convert to full-integer `.tflite` with onnx2tf (2.6.9, per-channel and per-tensor int8, int8 with 16-bit activations); PyTorch models convert with litert-torch (0.10.0) and are quantized with ai-edge-quantizer (0.10.1) from a calibration set; Keras and TensorFlow models convert with TensorFlow's own converter; Ethos-U models are compiled from `.tflite` by Arm's Vela.
- Read from our code: the engine's conversion tools (`tools/anet-convert-decide`, specs/0027) start from PyTorch checkpoints and write ONNX or OpenVINO IR, so both converter paths start from what we already produce.

### The target for this spec

- Cited (QEMU documentation): QEMU's `mps3-an547` machine is Arm's Corstone-300 FPGA image with a Cortex-M55, Helium (MVE) included, and semihosting for console output and exit codes.
- Cited (Ubuntu): Ubuntu 24.04 packages `gcc-arm-none-eabi` (GCC 13.2, which knows `-mcpu=cortex-m55`) with newlib, `qemu-system-arm` 8.2 and clang 18; `snapshot.ubuntu.com` serves the archive as it was at a given time, so a package set can be pinned by date.
- Measured: Docker on this Mac runs arm64 Linux.

### Our code

- Read from our code: `vision/` is a C++ tier beside the Rust engine, with its own CMake build, `third-party.lock` (name, version, licence, URL, SHA-256) and fetch script into `vendor/vision/`; `/vendor/` is ignored by Git. Its imported codebase lives in Git under `vision/`, renamed, and `vision/scripts/check-names` fails on any of that codebase's names, which it holds only as SHA-256 digests.
- Read from our code: `anet-sbom` reads only `engine/`; the vision items are not in the SBOM yet (TODO.md).

## Scope

In:

1. The runtime at its commit `9611ed2e`, taken in whole under `micro/runtime/` and renamed as Antinet's (Design, "The imported runtime"), committed as a rename-only import; our changes to it (the arena shortfall first) made directly in later commits.
2. `micro/third-party.lock` and `micro/scripts/fetch-third-party`: FlatBuffers, KissFFT, CMSIS-NN and CMSIS 6 at the runtime's own pins, fetched into `vendor/micro/`, checked, and patched from `micro/patches/<item>/` where an item ever needs it.
3. The library `anet-micro` (C API in `micro/include/anet_micro.h`, C++ inside): load with the full model check and the operator check, a fixed arena, the model digest, typed tensor access, invoke, unload.
4. The host build: the runtime's own suite and `anet-micro`'s tests.
5. The Cortex-M55 target: build image, toolchain file, start-up code and memory map for the AN547 board, CMSIS-NN with Helium, the tests and a model run under QEMU, flash and RAM sizes.
6. A fuzz target over load and invoke, run with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer on Linux.
7. The micro tier's name check, sharing `vision/scripts/check-names`.
8. The threat model's rows for the tier, and TODO.md entries for what follows.

Out, each its own spec, in this order:

- **0070 Micro runtime hardening** (added 2026-11-18 after the fuzz run): every finding of MIC-17 fixed and a fuzz run with no finding.
- **0071 Micro model conversion.** ONNX (onnx2tf), PyTorch (litert-torch and ai-edge-quantizer) and Keras or TensorFlow models to int8 `.tflite` from a calibration set, with a measured loss bound against the float model as in specs/0027; the operator list each model needs, so a firmware links only its kernels; Ethos-U compilation with Vela; tree ensembles through our own code generator.
- **0072 Signed models on the device.** A device bundle carrying Ed25519 and ML-DSA-65 signatures as in `anet-trust`, checked on the device before `anet_micro_load`; two model slots, a never-lower version counter, and rollback; signed firmware through a verified boot loader.
- **0073 The device gateway.** A route in `anet-serve` for devices: per-device keys and no default credentials, encrypted links, decisions recorded with the model digest, the confidence and the operator's action, and signed model updates pushed and rolled back from the site's machine.
- **0074 More targets and real boards.** Ethos-U55 and U85 (driver and Vela), ESP32-S3 (ESP-NN), 32-bit RISC-V; flash, RAM and latency measured on physical boards.
- Training models for devices belongs to the training loop and comes last (work order).

## Requirements

Third-party sources and the build:

- **MIC-1.** The micro build SHALL take every third-party source from `micro/third-party.lock`, where each item names its version, licence, URL and SHA-256. (From revision 2 the runtime is not third-party source; MIC-19 covers it.)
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

- **MIC-13.** Withdrawn in revision 2 and replaced by MIC-23, because the runtime is no longer built from a pinned and patched download. Original text: The host build SHALL pass the runtime's own test suite and `anet-micro`'s tests from the pinned and patched sources.
- **MIC-14.** WHERE the target is Cortex-M55, the build SHALL use the CMSIS-NN kernels with Helium, be made in `micro/docker/build.Dockerfile` (base image by digest, packages from a dated Ubuntu snapshot), and `anet-micro`'s tests SHALL pass under QEMU's `mps3-an547` machine.
- **MIC-15.** WHERE the target is Cortex-M55, the image SHALL link the heap allocator's entry points to a stop that fails the run, so a heap allocation cannot pass unseen.
- **MIC-16.** WHERE the target is Cortex-M55, the person detection test model's outputs SHALL be within one int8 step of the host's reference kernels on the same input.
- **MIC-17.** A fuzz target SHALL pass arbitrary bytes to `anet_micro_load` and, when they load, to `anet_micro_invoke`, and SHALL run on Linux with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer.
- **MIC-18.** The threat model SHALL list the micro tier's assets, ways in and controls, and TODO.md SHALL list the specs that follow and the checks owed.

The imported runtime (revision 2):

- **MIC-19.** `micro/runtime/` SHALL hold every file of the runtime's tree at `9611ed2e`, with names mapped by MIC-21, except the files Design lists as left out, and the status log SHALL list every file left out.
- **MIC-20.** The import commit SHALL change nothing but names (MIC-21), the files left out (MIC-19) and the generated files rebuilt from renamed sources (MIC-22). Every change of ours after it SHALL be its own commit.
- **MIC-21.** No file name, path, symbol, macro, CMake option or target, string or comment under `micro/` SHALL contain the imported codebase's names, except the strings a model file carries (the file identifier and the converters' custom operator names) and the format's file extension. The rename SHALL keep distinct names distinct: IF two names of the imported tree would map to one name, THEN the import SHALL refuse until the rename table maps them apart.
- **MIC-22.** Files the imported tree generates from a schema SHALL be regenerated from their renamed schema with the compiler built from the locked FlatBuffers, and never edited by hand; regenerating SHALL reproduce the committed files.
- **MIC-23.** WHEN the runtime's own suite is built from the imported revision and from `micro/runtime/` in the same environment, the two runs SHALL report the same test cases, with names mapped by MIC-21, and the same results; and the host build SHALL pass `anet-micro`'s tests from `micro/runtime/`.
- **MIC-24.** A model file that loads on the imported revision SHALL load and give the same outputs on `micro/runtime/`: the file identifier, the schema's field order and the custom operator names are kept.

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| MIC-1 | Review of the lock: every directory under `vendor/micro/` comes from one item | Revision 1, macOS arm64, 2026-11-18: `vendor/micro/` holds exactly `runtime`, `flatbuffers`, `kissfft`, `cmsis-nn` and `cmsis-core`, one per lock item, each with its stamp. Revision 2, macOS arm64, 2026-11-18: the runtime item left the lock in `c1d2659`; `vendor/micro/` holds exactly `flatbuffers`, `kissfft`, `cmsis-nn` and `cmsis-core`, each with its stamp, and the fetch reports all four present. |
| MIC-2 | Fetch with one hash changed in a copy of the lock: refused, both hashes reported, no directory left | macOS arm64, 2026-11-18: a copy of the lock with KissFFT's hash set to zeros exits 1 with both hashes; the output holds no `kissfft` folder and no staging copy, and the bad download is deleted. |
| MIC-3 | Fetch with a patch that does not apply: refused, no directory left | macOS arm64, 2026-11-18: a patch for a line KissFFT does not have exits 1 naming the patch; no `kissfft` folder is left. Revision 1's runtime patch applied on every fetch; from revision 2 that change is a commit in `micro/runtime/`. |
| MIC-4 | Configure and build the Cortex-M55 target in the build image with `--network none` | x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: `docker run --network none` configures and builds the Cortex-M55 target from `micro/` and `vendor/micro/` with exit 0. |
| MIC-5 | Tests: truncated model, flipped bytes in the root offset, a wrong file identifier, a wrong schema version, a vector length past the end; each refused with `MODEL_INVALID` | macOS arm64, 2026-11-18, `anet_micro_tests`: truncated to half and to 7 bytes, `XXXX` identifier, version 4, the buffers vector's length set to 2^31-1, a tensor's buffer number past the end, an operator input of 9 in a three-tensor model, and a buffer stored outside the file are each refused with `MODEL_INVALID`. |
| MIC-6 | Test: a model whose operator table names a custom operator the firmware lacks is refused with that operator's code | macOS arm64, 2026-11-18: `a missing custom operator is named` gets code 32 and the name `AnetNotAnOperator`. |
| MIC-7, MIC-15 | Device image built with the allocator wrapped; tests pass under QEMU without reaching the stop; `nm` of `libanet_micro.a` shows no allocator symbol | x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: the test image runs to the end without reaching the stop; `arm-none-eabi-nm -u libanet_micro.a` lists no `malloc`, `free`, `calloc`, `realloc`, their `_r` forms or `operator new`/`delete`, and the test image defines none of them. A probe image that calls `malloc` stops with `heap allocation attempted: malloc` and exit code 97, and one that returns 5 exits 5, so QEMU passes the image's exit status through. |
| MIC-8 | Test: the person detection model with a 16 KiB arena is refused with `ARENA_TOO_SMALL` | macOS arm64, 2026-11-18: refused with a non-zero shortfall at 16 KiB and at 64 bytes; the model uses 94,048 bytes of arena on this host. |
| MIC-9 | Tests: SHA-256 against the FIPS 180-4 example vectors; the digest returned by invoke equals the model's digest | macOS arm64, 2026-11-18: the four FIPS 180-4 examples, lengths 55, 56, 63, 64, 65 and 119 and one million bytes match; the load digest equals SHA-256 of the model, and each invoke returns it. |
| MIC-10, MIC-11 | Tests: wrong type, wrong size, index out of range, null pointers, calls after unload | macOS arm64, 2026-11-18: wrong type, one byte short or long and indices 1 and 3 give `TENSOR_MISMATCH`; null pointers, a misaligned model, a second unload and every call after unload give `ARGUMENT`. |
| MIC-12 | Test: invoke with an input the model refuses inside its kernels | macOS arm64, 2026-11-18: a gather model answers index 2 with 3.5 and refuses index 99 with `INVOKE_FAILED`, leaving the digest unwritten. |
| MIC-13 | Withdrawn in revision 2; checked as MIC-23 | Before withdrawal, macOS arm64, 2026-11-18: `anet_micro_tests` 19 of 19 with the reference kernels from the pinned and patched download. |
| MIC-14 | Tests under `qemu-system-arm -machine mps3-an547` | x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: 15 of 15 device tests pass (the 4 host-only tests build models at run time and are left out on the device), QEMU exits 0 in about 1 s. Kernels: CMSIS-NN with Helium. The memory map was read from QEMU's `info mtree`: boot memory at `0x0` and `0x10000000`, the subsystem SRAM's Secure alias at `0x31000000`-`0x313fffff`. Image: 1,008,708 bytes of code and constants (300,568 of them the embedded person model and 20,588 the two test images), 760 bytes of data, 1,543,168 bytes zeroed (of which 1,000,000 are the SHA-256 test's input, 327,680 the model copy and 204,800 the arena), 64 KiB stack. The person model uses 87,156 bytes of arena with the CMSIS-NN kernels (94,048 with the reference kernels on the host). |
| MIC-16 | The person detection test: person and no-person images, outputs compared with the host reference values within one step | x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: the device gives (-113, 113) for the person image and (57, -57) for the no-person image, equal to the host's reference kernels. |
| MIC-17 | Fuzz run in the build image; time and executions recorded | x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: libFuzzer with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer, 146 seed models from the runtime's tree, `-fork=3 -ignore_crashes=1`, 1,802 s, 1,632,401 executions, 9,921 coverage edges, corpus 1,705. **253 crashing inputs** (no leak, no out-of-memory, no timeout), replayed one by one and grouped in the status log. The first unmodified seed already failed: the runtime's own keyword model overflows a signed 32-bit sum in the SVDF reduction. After the hardening of specs/0070, same machine and image, 2026-11-19, tree at `aff0031`: the same conditions with each kernel set found nothing. Reference: 1,844 s, 1,187,769 executions, 10,071 edges. CMSIS-NN: 1,831 s, 12,783,847 executions, 11,186 edges. No crash, timeout, out-of-memory or leak report. The 253 inputs and every later finding (360 in all) run as `anet_micro_fuzz_regression` with no report (specs/0070 HRD-11 and HRD-12). |
| MIC-18 | Review of `security/threat-model.md` and `TODO.md` | 2026-11-18: the threat model's micro tier section has seven rows (model bytes, operators, memory, identity, the build, the device console, the runtime import); TODO.md lists the specs that follow and the checks owed, with the fuzz findings. |
| MIC-19 | A script outside the repository maps every file of the imported tree through the rename and reports any that Git does not hold under `micro/runtime/`, apart from the files left out | macOS arm64, 2026-11-18: the tree at `9611ed2e` (archive SHA-256 `2efb3f60…2a94d16`, checked on download) has 1,816 files: 1,746 carried and 70 left out (25 under `.github/`, 4 process files, 34 Python files, 1 C++ test, 6 requirement files; the import record lists each). `git ls-files micro/runtime` holds 1,746 files, three of which the runtime's own nested ignore file would have hidden and were added explicitly. |
| MIC-20 | The import run again from the pinned archive into an empty folder and compared with the import commit's `micro/runtime/` | macOS arm64, 2026-11-18: a second run into an empty folder gives the same report and `diff -r` finds no difference from `micro/runtime/`. The import is commit `02a21bd` (only `micro/runtime/`); the arena shortfall is `419e8e7`; `anet-micro` moved onto the runtime in `c1d2659`. |
| MIC-21 | `vision/scripts/check-names` over `micro/` with the micro digest list: 0 files; a planted name in a file name and in a file's text each reported; the import run on a tree with a planted colliding pair refuses | macOS arm64, 2026-11-18: `check-names --names micro/scripts/name-digests.json micro` reports 0 files; vision's own run still reports 0. Planted: a name in a file name, a name in a file's text and a name right after the extension are each reported; the extension and the detection operator's name alone are not. A tree holding two macros that differ only in the codebase's spelling is refused with both named, exit 1, nothing written. In the import, 1,633 distinct names are renamed and none merge: the micro runtime's own spellings take `anet_micro_runtime`, the shared API's `anet_runtime`, the full-size interpreter's `anet_full_runtime`, and seven misspellings in comments map to the name they misspell. 230 links to the codebase's own sites become `removed-link`. |
| MIC-22 | Generated files rebuilt twice with the locked compiler and compared with the committed files | macOS arm64, 2026-11-18: `flatc` 25.9.23 built from the locked FlatBuffers reproduces the original tree's four generated files byte for byte (`-c --no-union-value-namespacing --gen-object-api` for the model, compression and layer-by-layer headers; `--python --gen-object-api --gen-onefile` for the Python schema). Regenerated from the renamed schemas, all four equal the committed files byte for byte. The schema keeps `file_identifier "TFL3"`. |
| MIC-23 | The runtime's suite built from the imported revision and from `micro/runtime/` on macOS arm64 and in the build image, test lists mapped and compared; `anet_micro_tests` from `micro/runtime/` | macOS arm64, 2026-11-18: 132 of 132 pass from each tree; the 132 case names match once mapped, with the same results. `anet_micro_tests` from `micro/runtime/` passes 19 of 19 with the same 94,048 bytes of arena and the same reference scores, so the MIC-2 to MIC-12 rows hold on the imported runtime. In the image, x86-64 Linux codespace (AMD EPYC 7763), image `anet-micro-build:0069` (gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, clang 18.1.3, CMake 3.28.3), 2026-11-18: the runtime's suite passes 132 of 132 and `anet_micro_tests` 19 of 19, with the same arena and reference scores. |
| MIC-24 | The person detection and keyword models from the imported tree run on both builds with the same inputs; outputs compared byte for byte | macOS arm64, 2026-11-18, widened to every model file in the tree except the two compiled for Ethos-U: 148 models, each given the same fixed input bytes. 147 give byte-identical outputs on both builds (person detection, both keyword models, hello world, micro speech, LSTM, noise suppression, MobileNet v2, the 115 integration layer models and the rest); one, which needs resource variables, is refused the same way by both. |

## Design

### Layout

```
micro/
  runtime/                  the imported runtime, renamed, ours to change
  third-party.lock          pinned dependencies with SHA-256
  scripts/fetch-third-party fetch, check, unpack, patch into vendor/micro/
  scripts/name-digests.json the micro tier's forbidden names, as digests
  patches/<item>/           our changes to a fetched dependency, applied in order
  CMakeLists.txt            anet-micro, its tests and the fuzz target
  include/anet_micro.h      the C API firmware calls
  src/                      the library (C++17, no exceptions, no RTTI)
  tests/                    one test program that runs on the host and on the device
  fuzz/                     the libFuzzer target
  targets/cortex-m55/       toolchain file, start-up code, AN547 memory map
  docker/build.Dockerfile   cross compiler, QEMU and clang, pinned
```

The runtime is our code from revision 2 on. Its dependencies (FlatBuffers, KissFFT, CMSIS-NN, CMSIS 6) stay pinned third-party sources in `vendor/micro/`, carried as shipped dependencies with their licences in the SBOM, like llama.cpp and OpenVINO in the engine.

### The imported runtime

The runtime's tree is copied whole into `micro/runtime/` and renamed by a one-time import run outside the repository, because its rename table has to spell the names the repository must not hold (as in specs/0030). The import record (source URL, archive digest, the table and the script) is kept in company records. The rename:

- Paths: the framework-named source root becomes `micro/runtime/anet_runtime/`, so an include reads `anet_runtime/micro/micro_interpreter.h`; the Python package becomes `anet_runtime`; the signal library keeps `signal/`.
- Symbols: each spelling family maps to one Antinet spelling: lower case to `anet_runtime`, camel case to `AnetRuntime`, upper case and macros to `ANET_RUNTIME`, include guards likewise. The namespace becomes `anet_runtime`, the C types `AnetRuntimeTensor`, `AnetRuntimeStatus` and so on, the CMake targets `anet_runtime::micro` and `anet_runtime::signal`, the CMake options `ANET_RUNTIME_*`.
- Names that differ only in the codebase's spelling are mapped apart by explicit entries in the table, and the import refuses to run while any two names still map to one (MIC-21).
- Kept as they are: the file identifier `TFL3`, the custom operator names converters write, and the `.tflite` extension, because they are the model format every converter produces (MIC-24). The schema keeps its field order; only its namespace and type names change, which a flatbuffer does not carry.
- Comments and documents that name the codebase, its owners or its services are rewritten or removed; header comments naming its authors are removed.
- Generated files (the model schema, the compression metadata schema and the layer-by-layer tool schema) are rebuilt from the renamed `.fbs` files with `flatc` built from the locked FlatBuffers (MIC-22).

Left out of the import, each listed in the status log when it runs:

- `.github/`: workflows run only at a repository root, and they publish the codebase's own package and file its own issues.
- `AUTHORS`, `CODEOWNERS`, `CONTRIBUTING.md`, `SECURITY.md`: the codebase's own people and processes; Antinet's are at the repository root.
- The files that use the outside framework's own packages: the 34 Python files that import its training package (30) or its full-size interpreter package (5, one of which imports both): model generators, converter-driven tools, comparisons against the full-size interpreter and their tests; the one C++ test that links the full-size interpreter (built only by Bazel); and the six Python requirement files that pin those packages. They make, convert or cross-check models with the outside framework, which is 0070's work, and they would carry its names in every import line. 0070 decides which come back, adapted to its converters.

Our changes to the runtime are ordinary commits after the import: first the arena shortfall (record the largest number of bytes an allocation lacked, and refuse a request larger than the free space before moving any pointer). A later upstream fix is taken by renaming the new upstream revision with the same table outside the repository, diffing it against the renamed import, and applying that diff as a reviewed commit.

The model check stays in `anet-micro` (Checks on load): the C API is the only entry firmware uses, and the check is already tested there. Moving it into the interpreter's own load is possible now that the runtime is ours, and is a change for a later spec if a second entry ever appears.

### The API

Firmware is written in C as often as in C++, so the interface is C. A model lives inside the caller's arena: `anet_micro_load` places its own state at the start of the arena and gives the rest to the runtime. One buffer is therefore the whole memory budget, and firmware sizes it once. Every function returns an `anet_micro_status`, and a load failure fills an `anet_micro_failure` with the operator code or the bytes needed. Tensor information carries the type, the byte size, the shape and the quantization scale and zero point, so the application can turn an int8 output into a confidence. Exceptions and RTTI are off, as on every microcontroller build, which is why errors are values.

### Checks on load

The order is: argument checks, the flatbuffer verifier over the whole buffer (this bounds every offset and vector the runtime later reads), the file identifier `TFL3`, schema version 3, the operator check against the firmware's resolver, the SHA-256, then the runtime's own allocation. The verifier needs a little stack but no heap; its depth and table limits are FlatBuffers' defaults (depth 64, one million tables), which bound the work on a hostile buffer.

### Operators

This spec registers every built-in operator the runtime has, so any converted model loads. A firmware for a product should link only the kernels its model needs; generating that list from the model belongs to 0071.

### SHA-256

The digest is computed by our own SHA-256 (FIPS 180-4), small enough for any microcontroller and checked against the standard's example vectors. The same code will check the signed manifest's file digest in 0072.

### Alternatives considered

- **ExecuTorch.** Better on Ethos-U and reads PyTorch exports directly. Rejected for now: it would be about seven times more code to own, it moves twelve times faster, and its build needs PyTorch on the build machine. Its PyTorch path is covered by litert-torch in 0070. This choice can be reversed: the API in `anet_micro.h` names no runtime type.
- **Our own runtime in Rust.** Rejected: it would duplicate a mature interpreter. The kernels would still come from CMSIS-NN, so most of the speed would not change.
- **Keeping the runtime as a pinned download with patch files (revision 1).** Rejected in revision 2: every change would stay a patch against someone else's tree, renames would be impossible, and the code a site runs would not be code we hold in our own repository.
- **A real board for the first spec.** QEMU runs the same Helium instructions, so it gives correctness and sizes. It cannot give speed, which belongs to 0073.

### Trade-offs on purpose

- Registering every operator costs flash in this first build, accepted until 0071 makes per-model lists.
- The fixed arena means a model that does not fit is refused, never squeezed in.

## Risks and open questions

- QEMU does not model timing, so no latency is claimed here.
- A fetched dependency's GitHub archive could change its bytes if GitHub regenerates archives; the fetch then fails closed, and the store copy of each archive (as in the vision tier) is the fix if it ever happens.
- The runtime's Bazel and Make builds and its CI files are carried renamed but not built: CMake is our build. A file they alone use can break unseen; a later spec either builds them or removes them.
- Upstream fixes now arrive only when we take them (The imported runtime); the TODO entry for the tier lists a periodic review of upstream security fixes.
- The SBOM does not yet read `micro/third-party.lock`, as for `vision/`; recorded in TODO.md.

## Status log

- 2026-11-18: Draft and Approved by Ibrahim Rayamah by delegation ("plan the spec, for micro/, and start implementation"). Runtime chosen from a source read and build of two candidates on 2026-11-18 (Context).
- 2026-11-18: Implementation started. Decided while implementing: the runtime gains one patch, `0001-arena-shortfall.patch`, which records the largest number of bytes an allocation lacked so a refused load can say how much arena is missing, and refuses a request larger than the free space before moving any pointer (the unpatched code computes `tail - size` first). The model check found that converters write the filter's quantized dimension into one-dimensional bias tensors (rank 1, dimension 3 in the person detection model), so a vector's per-channel scales are counted against its length. The runtime also reads every subgraph's input and output lists and the per-tensor `buffer` number without checks, so those are checked too. The build image is x86-64, because Ubuntu's snapshot service does not cover the arm64 archive; `ca-certificates` comes from the base image's archive, since the snapshot answers only over HTTPS. The image build, the device run and the fuzz run stopped on 2026-11-18 when the build machine's disk filled (121 MB free); they are owed (TODO.md).
- 2026-11-18: Returned to Draft as revision 2. Ibrahim Rayamah had asked for the runtime to be cloned under `micro/` and edited directly, as `vision/` was; revision 1 kept it as a fetched download with a patch file. Revision 2 withdraws MIC-13 for MIC-23 and adds MIC-19 to MIC-24. The host evidence for MIC-2 to MIC-12 stays valid: those checks do not depend on where the runtime's source lives, and they are run again on `micro/runtime/` before the spec is marked Implemented.
- 2026-11-18: Revision 2 approved by Ibrahim Rayamah ("Approve revision 2").
- 2026-11-18: Corrected while importing, before the import commit: the left-out list named 31 Python files that import the training framework. The tree has 30 of those, plus 4 more that import only the framework's full-size interpreter package, one C++ test that links that interpreter (Bazel only), and six Python requirement files that pin both packages. All are framework tooling of the kind the approved list leaves out, so they are left out for the same reason; 70 files in all, listed by the import record.
- 2026-11-18: Import done: `02a21bd` (import), `419e8e7` (arena shortfall), `91ed606` (name check; the old patch file's deletion landed here too), `c1d2659` (`anet-micro` on `micro/runtime/`). MIC-1 and MIC-19 to MIC-24 have macOS evidence. Still owed: the build image, the Cortex-M55 run (MIC-4, MIC-7, MIC-14 to MIC-16), the fuzz run (MIC-17) and MIC-23 in the image, held by disk space: Docker's virtual disk holds 96 GB, almost all of it other projects' images, and the build cache prune freed 153 MB.
- 2026-11-18: Device and fuzz runs done in an x86-64 Linux codespace, because the build machine's disk could not hold the 5 GB image. Decided while implementing: the AN547 device header (`micro/targets/cortex-m55/an547_device.h`) is board support of ours, because the runtime's Cortex-M timer source includes a device header that ships only in a separate Arm device pack; the build image gains `python3-numpy` and `python3-pil` (the runtime's examples need them when its suite builds) and `llvm-18` (the sanitizers' symbolizer), all from the same dated snapshot.
- 2026-11-18: The fuzz run found 253 crashing inputs, replayed one by one: (1) quantization parameters a model carries (zero, negative, infinite or NaN scales, huge multipliers) reach the multiplier and shift arithmetic: 104 inputs, as float-to-integer conversions out of range, shifts by negative or oversized amounts, and aborts inside the multiplier code; (2) operators missing a tensor their kernel requires, or with an optional slot where a required one belongs, end in a null pointer: 55; (3) tensors whose constant data is shorter than their shape, ranks above the runtime's fixed limit, and outputs that overlap inputs, read or write out of bounds: 26 (20 global-buffer-overflow reads of the model, one stack overflow in a shape copy, one overlapping copy, four aborts on mismatched shapes); (4) signed integer overflow in the add, fully connected, leaky ReLU, depthwise convolution and SVDF kernels on extreme inputs: 30; (5) operator parameters taken without checks (a convolution stride or dilation of zero divides by zero; signal operators shift by out-of-range amounts): 5; (6) custom options read as FlexBuffers without verification: 11; (7) misaligned reads in the flatbuffer: 2; (8) 2 inputs that end the quantized absolute-value kernel without a sanitizer report; (9) 18 inputs that fail only after earlier inputs in the same process and not alone. They are fixed by specs/0070, which comes before model conversion; the specs after it move up one number (conversion 0071, signed device models 0072, the device gateway 0073, more targets and boards 0074). Spec 0069 stays Approved until a fuzz run shows no finding.
- 2026-11-18: Renumbered from 0068 to 0069 by Ibrahim Rayamah's decision ("Renumber micro to 0069"): 0068 was already the site operating system layer draft (committed 02:32, this spec 03:09), and numbers are never reused. Requirement IDs keep their `MIC-` prefix. The specs that follow move up one: 0070 runtime hardening, 0071 model conversion, 0072 signed device models, 0073 the device gateway, 0074 more targets and boards. Commits before the move name it 0068.
- 2026-11-19: MIC-17 met by the clean fuzz runs of specs/0070; every requirement has evidence. Implemented. Correction: the evidence rows name the image `anet-micro-build:0069`; the image those runs used is tagged `anet-micro-build:0068`, built from `micro/docker/build.Dockerfile` before the renumbering, and is the same image.
- 2026-11-19: Correction found under specs/0076: newlib's semihosting start code moved the stack pointer to the top of QEMU's boot memory (`0x0007ff88`), so the device runs recorded for MIC-14 and MIC-15 ran on a stack outside the 64 KiB the linker script reserves. The image now starts on its own reset code and the stack the vector table names, with the stack limit register set; the device tests were rerun under specs/0076 with the same results and a measured stack high-water mark.
