# 0076 Micro runtime hardening follow-ups

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The open items of specs/0070 recorded in TODO.md on 2026-11-19: kernel backends no build compiles, the Decode and detection post-processing internals, recursion through control-flow cycles, the imported no-sanitize attribute, and the Helium kernels that fuzzing never ran. AGENTS.md section 1 (fuzz anything read from outside, keep evidence), section 2 (verify before loading); the rule that every failing thing found is fixed in the next spec |
| Affects | `micro/runtime/` (kernel backends, the Decode kernel and its decode states, detection post-processing, `kernels/internal/common.{h,cc}`, `compatibility.h`, the runtime's CMake); `micro/src/model_check.cc` and its tests; `micro/fuzz/` (two new targets); `micro/tests/` and `micro/targets/cortex-m55/` (a device replay program); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-19 ("i said finshe the fiox do everytjong stop asking me") |

## Problem and outcome

A sensor node runs whatever model reaches it, on a processor where a fault in the model runtime is a fault in the whole node. Specs/0070 made the runtime refuse hostile models and fuzzed it for 30 minutes with no finding, but five gaps were left open, and each is a place where a hostile or badly converted model could still stop a node or make it read the wrong memory:

- code that ships in `micro/runtime/` but that no build here compiles, so nothing checks that it still works;
- two kernels the fuzzer barely reached (Decode, which unpacks compressed weights, and detection post-processing, which every object detector ends with);
- a model whose control-flow operators call each other in a loop, which recurses until the stack runs out;
- arithmetic the sanitizer is told to ignore, so an overflow there is never reported;
- the Helium kernels the device actually runs, which were fuzzed only in their portable form on the host.

The outcome: none of those gaps is left. Measured by: every kernel source in `micro/runtime/` built by some build here; a dedicated fuzz run of 30 minutes on each of the two kernels with no finding; cyclic and too-deep control flow refused at load; no no-sanitize attribute left in the runtime and the regression and fuzz runs still clean; and every input of the fuzz corpus run on the Cortex-M55 under QEMU with the same status and the same output bytes as on the host.

## Intent

Close every open item of specs/0070 with a fix and a check that was run, without changing any output for the models that already work.

## Context

Each fact says whether it was measured, read from source or cited.

### Kernel backends (read from source, 2026-11-19)

| Folder | Files | Compiler it needs | Built here |
|---|---|---|---|
| `kernels/cmsis_nn/` | 15 | Arm GCC or clang | Yes: host and Cortex-M55 |
| `kernels/xtensa/` | 71 | Cadence's Xtensa compiler and HiFi library, licensed from Cadence | No |
| `kernels/arc_mli/` | 17 | An ARC compiler and Synopsys' embARC MLI library | No |
| `kernels/ceva/` | 11 | CEVA's compiler | No |
| `kernels/hexagon/` | 2 | Qualcomm's Hexagon SDK | No |
| `kernels/ethos_u/` | 2 | Arm's Ethos-U driver | No; the model conversion and target specs (0071, 0074) bring the driver in |

Specs/0070 changed the signatures of the quantization helpers; the xtensa and arc_mli folders call them (5 files each) and were edited to match without being compiled. The runtime's CMake offers `xtensa` and `hexagon` as `ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS`. None of these processors is a target in specs/0069 or in the target spec planned next (0074: more Cortex-M targets and physical boards).

### Decode and detection post-processing (read from source)

- Decode (`decode.cc`, `decode_state_lut.cc`, `decode_state_prune.cc`, `decode_state_huffman.cc` and their headers, 56 KB) reads a type, a version and type-specific tables from an ancillary constant tensor. Prepare checks the header's size and version; each decode state's `Setup` and `Decode` read further counts, widths and offsets from the tables.
- Detection post-processing (37 KB) reads its settings from FlexBuffer custom options and checks their ranges and the tensor shapes at prepare (specs/0070). Non-max suppression sorts scores; a NaN score breaks the strict ordering `std::sort` needs, which the C++ standard leaves undefined.
- None of the 148 seed models uses Decode. The whole-model fuzzer reaches a kernel only by mutating a model that already uses it, so both kernels were barely run.

### Control flow (read from source)

IF, WHILE and CALL_ONCE name other subgraphs by index. The model check of specs/0069 checks that each index is in range, not that the references are free of cycles; the interpreter prepares and runs a referenced subgraph by calling itself, so a cycle (a subgraph that reaches itself, the main subgraph included) recurses until the stack overflows, and a long chain without a cycle can do the same on the device's 64 KiB stack.

### The no-sanitize attribute (read from source)

`ANET_RUNTIME_NO_SANITIZE_INTEGER_OVERFLOW` sits on six functions in `kernels/internal/common.{h,cc}`:

- the four `MultiplyByQuantizedMultiplier` overloads (32-bit and 64-bit input, single and double rounding); the 32-bit double-rounding one computes `x * (1 << left_shift)` in `int`, which overflows for a large `x` and is undefined for a shift of 31;
- `AddTensorValuesWithExpectedOverflow` and `MulTensorValuesWithExpectedOverflow`, used by cumulative sum and reductions on int32 and int64 tensors, which rely on two's-complement wrapping that signed arithmetic does not guarantee.

### Helium (measured, specs/0069 and 0070)

The device build uses CMSIS-NN with Helium (MVE) under QEMU's AN547; the host build uses CMSIS-NN's portable C. CMSIS-NN tests both against the same expected outputs. The device tests run 15 tests and one real model; the fuzz corpus of specs/0070 (about 3,800 inputs) never ran on the device.

## Scope

In:

1. Remove the four kernel backends that no build here compiles, and their CMake choices.
2. A structure-aware fuzz target each for Decode and detection post-processing, and the fixes their findings need.
3. Refuse cyclic and too-deep control flow at load.
4. Make the six functions' arithmetic defined and remove the attribute.
5. A device replay program that runs fuzz inputs on the Cortex-M55 under QEMU, compared with the host.

Out: the Ethos-U backend (0071 and 0074). An iteration limit for WHILE: a loop whose condition never turns false is a hang, not a fault, and the firmware's watchdog is the control (recorded in the threat model). Performance work.

## Requirements

Backends:

- **FUP-1.** Every kernel source under `micro/runtime/` SHALL be compiled by the host build, the Cortex-M55 build or the runtime's suite; the xtensa, arc_mli, ceva and hexagon folders and the CMake choices that select them SHALL be removed.

Decode and detection post-processing:

- **FUP-2.** A fuzz target SHALL build a one-operator model around fuzzed Decode inputs (the encoded tensor, the ancillary tensor with each decode type's header, and the output tensor's type and shape), load it and run it, under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer on Linux.
- **FUP-3.** A fuzz target SHALL build a one-operator detection post-processing model around fuzzed custom options, box encodings, class scores and anchors, load it and run it, under the same sanitizers.
- **FUP-4.** IF a Decode ancillary tensor's counts, widths or offsets do not fit the tensors they describe, THEN preparing the Decode kernel SHALL fail with an error status.
- **FUP-5.** IF a detection score or box is NaN, THEN detection post-processing SHALL give a defined answer without breaking the sort's ordering.
- **FUP-6.** A 30-minute run of each target SHALL find nothing.

Control flow:

- **FUP-7.** IF a model's subgraph references through IF, WHILE and CALL_ONCE form a cycle, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **FUP-8.** IF a chain of subgraph references is deeper than 8, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **FUP-9.** A model nested 8 deep SHALL load and run on the Cortex-M55 under QEMU within the image's 64 KiB stack, with the stack's high-water mark recorded.

Arithmetic:

- **FUP-10.** The runtime SHALL carry no `no_sanitize` attribute. The four multiply helpers SHALL compute in a type that cannot overflow and saturate to `int32`; the two tensor helpers SHALL wrap through unsigned arithmetic. Every result that was defined before SHALL be unchanged.

Helium:

- **FUP-11.** A device replay program SHALL read model inputs from files through semihosting, run each as the fuzz target does, and report per input the load status, the invoke status and a SHA-256 of every output's bytes; a fault handler and guard bytes around the arena, the model copy and the input buffer SHALL turn a fault or a stray write into a failed run.
- **FUP-12.** WHEN the regression corpus and the corpus of the fuzz runs are replayed on the Cortex-M55 with Helium and on the host with CMSIS-NN's portable C, every input SHALL give the same statuses and output digests on both.

Found while implementing (added 2026-11-19 under the instruction recorded in the status log):

- **FUP-14.** IF a model has more than 128 subgraphs, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **FUP-15.** IF an operator's output or a model input is a tensor with constant data, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.

- **FUP-16.** IF an operator reads a tensor that the runtime plans in the arena and that no subgraph input and no earlier operator has written, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`. Only a custom operator may read, unwritten, a tensor that the model's own offline memory plan places.
- **FUP-17.** IF an operator's custom options are a FlexBuffer whose root reference does not start at a multiple of the root's byte width, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **FUP-18.** IF a model's offline memory plan is shorter than its header, holds a different number of offsets than its count says, or places a tensor at a negative offset or one that is not a multiple of 16, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **FUP-19.** A model's statuses and outputs SHALL NOT depend on what the arena held before the load. IF a subgraph output is neither a subgraph input, a variable, a constant nor an operator's output, or an LSTM's input is not three-dimensional or its hidden state not two-dimensional, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`; a refusal found while planning an IF or WHILE branch SHALL refuse the model. The replay program SHALL run every input twice, with the arena filled with a different byte each time, and report any difference in statuses or output digests as a failed run.
- **FUP-20.** IF a built-in operator other than IF and WHILE lists an output that its kernel does not prepare, or an IF's else branch takes or gives a different number of tensors than the IF, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.

Checks:

- **FUP-13.** The regression corpus, the runtime's suite, `anet_micro_tests` on the host and under QEMU, the 148-model comparison of specs/0070 and two 30-minute whole-model fuzz runs SHALL give the same results as after specs/0070.

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| FUP-1 | A script lists every `.cc` and `.c` under `micro/runtime/` and the object files the three builds produce; every source not compiled is reported. `git ls-files` shows the four folders gone; configuring with `xtensa` or `hexagon` is refused | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`, 2026-11-20: `check-kernel-coverage` over the host, Cortex-M55 and compression suite builds, 271 of 271 kernel sources compiled; configuring with `xtensa` refused (`Unsupported ANET_MICRO_RUNTIME_OPTIMIZED_KERNELS='xtensa'`). macOS arm64, 2026-11-20: configuring with `hexagon` refused the same way; `git ls-files` lists no path under `micro/runtime/` that names any of the four backends, after the leftovers recorded in the status log were removed; host tests 44 of 44 and the runtime's suite 135 of 135 on that tree |
| FUP-2, FUP-3, FUP-6 | Both targets built in the image; each fed the Decode and detection tests' own models as seeds; 30-minute runs, time, executions and coverage recorded | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`, 2026-11-20: libFuzzer with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer, `-fork=2 -ignore_crashes=1 -max_total_time=1800`, the four runs at once. Decode, seeded from `micro/fuzz/seeds-decode`: 1,824 s, 6,396,483 executions, 3,958 coverage edges, corpus 852. Detection, seeded from `micro/fuzz/seeds-detection`: 1,824 s, 3,642,792 executions, 3,662 edges, corpus 422. Each 0 crashes, 0 timeouts, 0 out of memory, no artifact written. Emulation runs them more slowly than a native machine; the counts are as measured |
| FUP-4, FUP-5 | One test per finding fixed, each a model built in the test, refused or answered; the findings added to the regression corpus | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`, 2026-11-20: `anet_micro_tests` 44 of 44 with each kernel set, the Decode and detection tests among them; the regression test's three runs (380 whole-model, 64 Decode and 85 detection files) pass with each kernel set, 3 of 3, under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer. Each finding failed on the unfixed runtime when it was added (status log) |
| FUP-7, FUP-8 | Tests in `anet_micro_tests`: a subgraph that calls itself, two that call each other, a WHILE whose body calls the main subgraph, a chain of 9, each refused; a chain of 8 loads | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`, 2026-11-20: the subgraph call tests in `anet_micro_tests`, 44 of 44 with each kernel set; macOS arm64 the same |
| FUP-9 | The chain of 8 run under QEMU; the stack painted before the run and its high-water mark read after | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `f6a5aba`, 2026-11-20: the Cortex-M55 image under QEMU's AN547, 19 of 19, the chain of 8 among them; stack high-water mark 3,216 bytes of 65,536; arena 87,172 bytes |
| FUP-10 | `grep` finds no `no_sanitize` in `micro/runtime/`; a unit test per helper at its boundary inputs, with the old result where it was defined; the regression corpus and the fuzz runs of FUP-13 with UndefinedBehaviorSanitizer | macOS arm64, 2026-11-20: `git grep` finds no `no_sanitize` in `micro/runtime/` (only `-fno-sanitize=alignment` in the runtime's build files, the flatbuffers alignment case of FUP-17); the seven `defined_arithmetic_test` cases pass in the runtime's suite. the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`: the suite 135 of 135, the regression test 3 of 3 per kernel set and the four fuzz runs of FUP-2 and FUP-13 under UndefinedBehaviorSanitizer, none reported |
| FUP-11, FUP-12 | The replay program under QEMU with a planted fault and a planted stray write, each reported; then both corpora on both sides, digests compared, counts recorded | the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `f6a5aba`, 2026-11-20: 2,637 inputs (the regression corpus and both whole-model fuzz corpora), each run under both arena fills; host (CMSIS-NN portable C) 0 failed; Cortex-M55 with Helium under QEMU 0 failed in 87 s; the host's and the device's result lines identical; 630 inputs loaded and ran with outputs. Planted on the device: a write past the arena reported `GUARD-WRITTEN`, exit 1; an undefined instruction, exit 98; a heap allocation, `heap allocation attempted: malloc`, exit 97. Device image `.bss` 2,754,800 bytes of the 4 MiB SRAM |
| FUP-14 | `too many subgraphs are refused` in `anet_micro_tests`: 129 subgraphs refused, 128 load | macOS arm64, 2026-11-20: `too many subgraphs are refused` passes; with the count check bypassed it fails (43 of 44) |
| FUP-15 | `each content rule refuses its fault` with an operator output and a model input that hold constant data, each refused; the same test fails with the check switched off | macOS arm64, 2026-11-19: `each content rule refuses its fault` passes; with the constant-tensor check switched off it fails (38 of 39) |
| FUP-16 | `an operator reading an unwritten tensor is refused` in `anet_micro_tests` (an ADD whose second input is its own output, beside the same ADD with a model input); the same ADD refused when the model's offline plan places every tensor; each refusal fails with its check switched off; the runtime's allocator tests, whose custom operators take offline-planned scratch inputs, still pass; the replay input that showed it is in the regression corpus | macOS arm64: `an operator reading an unwritten tensor is refused` passes, the offline-plan case included; with the offline-plan rule bypassed in a form that still compiles it fails (2026-11-19), and with the unwritten-read check bypassed it fails, 43 of 44 (2026-11-20); the runtime's allocator tests pass in the suite (135 of 135); the replay input is in the regression corpus |
| FUP-17 | `each content rule refuses its fault` with custom options whose 8-byte root sits at offset 9 and points back to an aligned value, which the FlexBuffer verifier alone accepts; the test fails with the check switched off; the replay input that faulted the device is in the regression corpus | macOS arm64, 2026-11-19: `each content rule refuses its fault` passes the misaligned-root case; with the check switched off it fails (39 of 40); the replay input that faulted the device is in the regression corpus and replays clean on the device |
| FUP-18 | `an invalid offline memory plan is refused` in `anet_micro_tests`: a valid plan loads; a negative offset, an offset of 8, a count of 4 for 3 offsets and a two-word plan are each refused; the test fails with the check switched off | macOS arm64, 2026-11-19: `an invalid offline memory plan is refused` passes; with the plan check bypassed in a form that still compiles it fails |
| FUP-19 | `a model output nothing writes is refused` in `anet_micro_tests`; the runtime's allocator test of an IF whose empty else branch has an unwritten output, now refused; the replay over the regression corpus, both fuzz corpora and the 148 models on the host and the device, each input under both arena fills; one input per cause in the regression corpus; each check, switched off, makes its test or its replay input fail | macOS arm64, 2026-11-20: `a model output nothing writes is refused` passes; the runtime's allocator test of the empty else branch expects and gets the refusal; the two-fill replay passes 3,018 inputs (regression corpus, both fuzz corpora, 148 models) with each kernel set; each check, bypassed in a form that still compiles, makes its test or its regression input fail; one input per cause in the regression corpus (379 inputs). the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`): the device replay of FUP-12 under both fills, 0 failed |
| FUP-20 | `an output its kernel never prepares is refused` and `an IF branch without its output is refused` in `anet_micro_tests`, each beside the same model without the fault, which loads and runs; the runtime's IF, WHILE and interpreter tests still pass; each check, switched off, makes its test fail | macOS arm64, 2026-11-20: `an output its kernel never prepares is refused` and `an IF branch without its output is refused` pass beside the same models without the fault, which load and run; the runtime's IF, WHILE and interpreter tests pass in the suite (135 of 135); each check, bypassed in a form that still compiles, makes its test fail |
| FUP-13 | The suites on macOS arm64, in the build image and under QEMU; the 148 models compared with the outputs recorded for specs/0070 | macOS arm64, 2026-11-20: `anet_micro_tests` 44 of 44; the runtime's suite 135 of 135 (Release); the 148 models of specs/0070 give byte-identical outputs to those recorded for it (146 in the tree and the 2 removed with the backends' leftovers, run from `HEAD`). the build image from `micro/docker/build.Dockerfile`, built on the macOS arm64 machine and run as linux/amd64 under emulation (tag `anet-micro-build:0076`), tree `8e1ea81`: `anet_micro_tests` 44 of 44 with each kernel set, the suite 135 of 135 and 136 of 136 with compression, the regression test 3 of 3 per kernel set; whole-model fuzz runs seeded from the 148 models, reference kernels 1,837 s, 529,575 executions, 9,808 edges, CMSIS-NN 1,817 s, 2,848,010 executions, 9,431 edges, each 0 crashes, 0 timeouts, 0 out of memory; tree `f6a5aba`: under QEMU 19 of 19 |

## Design

### Backends: remove, not compile

Compiling the xtensa, ceva and hexagon folders needs licensed vendor compilers and libraries that cannot be fetched into the build image under a pinned lock, so they cannot be built here, and code that is never built is never tested. The ARC compiler and MLI library are open source, but ARC is not a target of any spec, and building a backend with no device to run it on shows only that it compiles. The folders are removed in one commit; a target spec that wants one of these processors brings its folder back from the import, with its toolchain in the image and its tests on a device. The import record of specs/0069 lists them as left out from then on.

Alternative considered: keep them and compile only arc_mli. Rejected: it keeps three folders unbuilt, and compiling arc_mli without running it tests very little.

### Decode and detection post-processing

The whole-model fuzzer spends almost all its time on models that never reach these kernels. Each new target takes fuzz bytes, carves them into the fields the kernel reads (for Decode: a decode type chosen from the known ones, the header, the tables, the encoded data and the output shape; for detection: the FlexBuffer options map built from fuzzed values, then the three input tensors), builds a valid one-operator model with the flatbuffer builder and loads it through `anet_micro_load`, so the model check and every kernel check stay in the path. Seeds are the encodings in the runtime's own Decode and detection tests.

Every finding gets its root cause written into the status log before its fix, as in specs/0070. Decode table checks go in each decode state's `Setup`, which already returns a status. For NaN scores, the comparison used for sorting orders NaN below every number, which keeps the order strict and leaves every result for finite scores unchanged.

### Control flow

The model check already visits every operator's subgraph references. It builds the reference graph (at most one edge list per subgraph, bounded by the operator count) and walks it from the main subgraph with a depth-first search that keeps the path on a fixed-size stack of 9 entries: a reference back into the path is a cycle, and a path of 9 is too deep. Nothing is allocated. A referenced subgraph the main subgraph never reaches is still checked from its own start, so no cycle hides in an unreachable part.

The depth of 8 is a choice to measure, not a cited figure: converters nest control flow a few levels for loops inside conditions. FUP-9 measures the stack 8 levels take on the device; if it does not fit in 64 KiB, the limit drops and the spec is revised before going on.

### Arithmetic

- 32-bit input, double rounding: compute `x << left_shift` in `int64_t` (exact, since `|x| < 2^31` and the shift is at most 31) and saturate to `int32` before the doubling high multiply. Where the old code did not overflow, the value is the same.
- 64-bit input: clamp `x` to the `[-2^47, 2^47)` range the function documents and the shift to its supported range inside the function, so the product fits in 64 bits for every input, not only for callers that remember to limit it.
- Single rounding: the 32-bit form cannot overflow `int64_t`; its result is saturated to `int32` before the cast.
- The two tensor helpers compute in the unsigned type of the same width and convert back, which is defined and gives the two's-complement result the hardware gave before.

### Helium

There is no libFuzzer for a microcontroller, so the device runs inputs the host fuzzer found, and the host is the oracle: CMSIS-NN's portable C and its Helium code are written to give the same integers. The replay program is built from the fuzz target's own load-write-invoke steps (shared, not copied), plus a semihosting file reader, a fault handler that prints the fault registers and exits with its own code, and guard bytes checked after every input. QEMU does not emulate an MPU fault for writes inside SRAM, so the guard bytes are what catch a stray write. The corpus is that of the FUP-13 fuzz runs, kept for this check in the build session and not committed; the regression corpus is in the repository.

The host and the device lay out the runtime's own structures differently (64-bit against 32-bit pointers), so a model that reads memory nothing wrote gives different outputs on the two; FUP-19 checks that on one side too, by replaying every input with two different arena fills. The input buffer is as large as the arena, so every input tensor of a model that loads is written.

Floating-point kernels are the same reference code on both sides, but the device compiler may fuse a multiply and an add where the host compiler does not, which changes the last bit of a float. The replay builds on both sides therefore use `-ffp-contract=off`; the integer kernels, which are the Helium code under test, are compiled exactly as in the device image.

### Trade-offs on purpose

- Removing the backends means a site with an Xtensa, ARC, CEVA or Hexagon processor cannot use this tier until a target spec brings that backend back with tests.
- A model nested deeper than 8 is refused even if the device has the stack for it.
- Saturating multiplies cost a compare or two on paths that are not Helium.

## Risks and open questions

- The new targets may find more than the fixes listed here anticipate; FUP-6 requires a clean run, so this spec stays open until one is had, and a finding that needs a check not listed here stops the work for a revision.
- The replay compares Helium against portable C; if CMSIS-NN's two paths really differ on some input, the difference is reported upstream and recorded, and the reviewer decides whether the device or the host result is kept.
- The fuzz corpus is not committed, so FUP-12's inputs cannot be rerun exactly later; the regression corpus is.

## Status log

- 2026-11-19: Draft, from the open items of specs/0070.
- 2026-11-19: Approved by Ibrahim Rayamah as drafted, removal of the four backends included ("i said finshe the fiox do everytjong stop asking me").
- 2026-11-19: Implementation (commits `de2686c`, `575238d`, `9fde331`). Decided while implementing, under Ibrahim Rayamah's instruction of the same day to finish without stopping:
  - FUP-1: the coverage check (`micro/scripts/check-kernel-coverage`) leaves out `kernels/ethos_u/`, as Scope's Out already does, and counts a runtime suite build with compression on, the only build that compiles `decompress_test.cc`. The two generators that print the kernels' committed FlexBuffer test data are now built and run by the suite, which compares their names, sizes and bytes with the committed files. With each backend went its platform folder, its Make target, toolchain, CI and test scripts, its Bazel stub, and every `#if` branch for its processor in code we compile; shared Make and Bazel files and docs that mention them are left, since no build here uses them.
  - FUP-10: the 64-bit and single-rounding multiplies take their product and rounding term with overflow checks and saturate only where the old expression overflowed, instead of clamping inputs to the documented range, so every defined result stays the same. The final conversion of an out-of-range `int64_t` to `int32_t` is implementation-defined in C++17 (and defined as modulo in C++20), not undefined, so it is kept as it was. The 32-bit double-rounding multiply also clamps its right shift to 31, where a larger shift was undefined.
  - FUP-7, FUP-8: the check walks every subgraph as a start with a fixed chain of 9 entries and keeps, per subgraph, whether it is on the chain or finished and the longest chain below it. Keeping that state without allocating needs a bound on the subgraph count, hence FUP-14 (128).
  - FUP-15 was found by the Decode target: an operator whose output is a constant made a kernel write into the model bytes; a model input with constant data has the same flaw through `anet_micro_write_input`.
  - FUP-11: the fuzz target and the replay program share `micro/replay/run_input.cc`, with guard bytes around the arena, the model copy and the input and output buffers. The Decode and detection targets build their models with the heap and run only on the host; those two kernels have no Helium code, so FUP-12 replays the whole-model corpora and the regression corpus.
  - Decode and detection root causes, first round on macOS (1,731 Decode and 1,860 detection crashing inputs): lookup tables shorter than channels times stride, index bytes too few or an index past its channel's values; Huffman walks that left their table or read past the encoded words; tables and indices misaligned for the decoders' wide loads; detection settings stored as another type and converted out of range in the FlexBuffer accessors; and the fast suppression advancing its output row once per class instead of once per box, which wrote past the outputs whenever a box kept two or more classes. Found by reading: bool tables holding bytes other than 0 or 1, a prune zero-point count checked only by a debug assert, and a sorted-indices scratch buffer one entry short when the detection count or the box count is 1. NaN scores sort below every number (`ScoreIsHigher`), which equals `left > right` for two numbers. Detection keeps the runtime's row spacing, `min(max_classes_per_detection, num_classes)`, which its prepare sizes the outputs by; it differs from the full-size interpreter's spacing only when a model asks for more classes per detection than it has classes. 63 Decode and 84 detection findings, minimised, are regression tests that fail on the unfixed runtime.
  - The first Linux whole-model run found 10 inputs: 1 with the reference kernels (an int16 LSTM cell state with scale 0, whose `CheckedLog2` converted `-inf` to `int`) and 9 with CMSIS-NN (the reference concatenation passing a null pointer to `memcpy` for an input with no elements). Both LSTM prepares now refuse a cell state scale not above zero, `CheckedLog2` is defined for every input, and concatenation skips empty copies; the 10 inputs, minimised, join the regression corpus.
  - Device start-up: newlib's semihosting start code asks the debugger for a stack and moves the stack pointer there; under QEMU that was `0x0007ff88`, the top of the boot memory, so since specs/0069 the device tests ran on a stack outside the 64 KiB the linker script reserves. The image is now linked without the C library's start files; `Reset_Handler` clears `.bss`, sets up the semihosting handles, runs the constructors and calls `main` on the stack the processor loads from the vector table. A fault now ends the run with exit code 98 instead of looping.
  - On the host, the reference and CMSIS-NN kernels give different outputs for 2 of the regression inputs; FUP-12 compares the Helium and portable forms of CMSIS-NN, not the two kernel sets, so this is recorded only.
  - The first device replay (5,085 inputs, commit `9fde331`) gave the same load and invoke status as the host for every input, and different output digests for 114. Every differing value was in a float32 output, and none in an integer one. All but one input differed only in NaN bit patterns: x86 gives a NaN its sign bit or passes a NaN's payload on, Arm gives its default NaN, and IEEE 754 leaves the pattern open. One input (`0c388d92…`) ran HARD_SWISH in place on a tensor that is neither a model input nor written by an earlier operator, so it read and passed on whatever the arena held, which differs between a 64-bit host and a 32-bit device. FUP-16 refuses that; the runtime's memory planner, which already tracks when each tensor is first written, checks it, and leaves alone tensors a model's offline plan places, because an NPU's scratch tensors reach its operator that way (two of the runtime's own allocator tests build such models). The replay digests every float32 NaN as one pattern, so FUP-12 compares values, not NaN encodings. The input is in the regression corpus.
  - The planted checks on the device: a write just past the arena is reported (`GUARD-WRITTEN`, exit 1), an undefined instruction ends the run with exit 98, a heap allocation with exit 97.
  - The second Linux pass (commit `c2d6f9b`) found four more faults, none caught on macOS:
    - A null pointer passed to `memcpy` by SQUEEZE for a tensor with no elements, the same flaw as concatenation's. The runtime never gives a zero-byte tensor a data pointer, and several kernels read a null pointer as "no constant data", so the pointer stays null and every copy of tensor data in the kernels goes through `CopyBytes`, `MoveBytes` or `SetBytes` (`kernels/internal/memory_copy.h`), which skip a copy of no bytes; concatenation's own guards went with it. glibc marks `memcpy`'s arguments as never null and macOS does not, which is why UndefinedBehaviorSanitizer reports this only on Linux.
    - An int16 LSTM cell clip of NaN, or an infinite clip over an infinite scale, converted to `int16_t`; the scale check of the first pass allowed neither case. Both prepares now refuse a cell state whose scale is not finite and above zero or whose clip is NaN.
    - Requantize subtracted a model's zero point from an int32 input and added the output zero point in 32 bits, which overflowed; both are now taken in 64 bits, the difference saturated to int32 for the multiply, so every result that fitted before is unchanged.
    - The device faulted (an UNALIGNED usage fault) loading an input the host refuses: the FlexBuffer verifier checks every offset's alignment against the buffer's start but not the position of the root reference itself, and an 8-byte root at offset 9 was read with `ldrd`, which no Cortex-M runs on an unaligned address. flatbuffers suppresses UndefinedBehaviorSanitizer's alignment check on its scalar reads, so the host never saw it. A builder always aligns the root, so FUP-17 refuses a misaligned one before the verifier reads it; every later read is then aligned to its width from the buffer's start, which the flatbuffer verifier keeps 4-byte aligned in memory, enough for every load a Cortex-M makes.
    - The device fault handler now prints the fault status registers and the faulting `pc` and `lr`, as the design asks, and start-up sets `MSPLIM` to the bottom of the linker's stack, so a stack overflow faults instead of overwriting the memory below it.
    - The four inputs join the regression corpus (375 inputs).
  - 2026-11-19: the codespace could not be restarted (GitHub refused it for billing), so the build image was rebuilt from `micro/docker/build.Dockerfile` on the macOS arm64 machine and every Linux check runs there under x86-64 emulation, as the Dockerfile's header provides; Ibrahim Rayamah chose this on the same day ("run on mac, and finsh the micro todos"). Emulation runs the fuzzer more slowly, so a 30-minute run covers fewer executions than on the codespace; the counts are recorded as measured.
  - Under the same instruction, the micro items left open were closed in this spec:
    - FUP-16 now holds for offline-planned tensors too, unless the reading operator is a custom one. No built-in kernel reads working memory, and the runtime's own allocator tests hand offline-planned scratch only to custom operators, as an NPU operator takes it.
    - Reading the offline plan showed FUP-18: the runtime takes the plan's count and offsets without checking them against the plan's length, and places a tensor at any offset the model gives, so a negative offset put a tensor before the arena's start and an unaligned one gave kernels the unaligned wide loads FUP-17 is about. The plan is checked before the runtime reads it; the runtime's planner already refuses a plan whose end does not fit the arena.
    - The Decode and detection targets kept their own copy of the load, write and invoke steps. They now run through `RunModel` in `micro/replay/run_input.cc`, which takes a separate input source and red zones, so all three targets share the reset pattern, the guard bytes and the status rules, and the whole-model target gains the poisoned tail of the model copy the other two had.
- 2026-11-20: The emulated Linux pass of commit `479650b` was clean (the suites, 19 of 19 under QEMU, three regression runs per kernel set, four 30-minute fuzz runs without a finding, the planted faults reported) except FUP-12: 14 of 3,017 inputs gave the same statuses on host and device but different output digests. Replaying every input with two arena fills, added for this as FUP-19, found 20 such inputs on the macOS host alone, from four causes, each fixed under the instruction recorded above:
  - 16 models had a subgraph output that nothing writes, so the caller read whatever the arena held. FUP-16 covered operator inputs only; the planner now refuses such an output too. A branch's refusal was dropped: the planner ignored the status of the IF and WHILE branches it plans, so FUP-16 never held inside a branch either; it is now propagated. The runtime's own allocator test of an IF with an empty else branch builds exactly such an output, so that test now expects the refusal.
  - 2 models listed SUB with eight outputs. SUB writes one, but the planner counts every listed output as written. 49 kernel files have no output-count check of their own, so the check is general: the runtime records which outputs a kernel asks for during its prepare, and any other output is refused. Custom kernels keep their own contract, and IF and WHILE copy their outputs from a subgraph, so those three are left out; IF now checks its else branch's input and output counts as it checks the then branch's, and the copy back no longer skips a branch with no outputs.
  - 1 LSTM had a scalar input. Both LSTM kernels read three dimensions of the input and the second of the hidden state before checking how many they have, so the size information came from past the shape array.
  - 1 model's input tensor (171 KB) was larger than the replay's 64 KB input buffer, so it was never written; the buffer is now as large as the arena.
  - Variables were suspected first; reading the code showed `AllocateTensors` already resets every variable tensor to its zero point, so nothing was changed for them.
  - With the fixes, the 148 models give the same statuses and output digests as at `479650b`, and the 3,018 inputs pass under both fills on the macOS host with each kernel set. One input per cause is in the regression corpus (379 inputs).
- 2026-11-20: Implemented. The emulated Linux pass of `8e1ea81` and `f6a5aba` on the macOS arm64 machine was clean: the suites, 19 of 19 under QEMU, the regression test per kernel set, four 30-minute fuzz runs without a finding, the two-fill replay of 2,637 inputs on the host and the Cortex-M55 with identical lines, and the planted stray write, fault and heap use each reported. The disk of the machine filled during the pass and killed the compiler building the heap plant; it was rebuilt and run alone. The evidence rows record each check with its tree and date. Found while filling them, under the instruction recorded above:
  - FUP-1 had removed the four backends' kernel folders but left files that serve only them: `third_party/xtensa/` (two example programs with their models), `third_party/hexagon/` (the backend's translation headers), the xtensa and hexagon CI Dockerfiles with the xtensa core installer, and the ARC debugger test script. No build compiled or referenced them; they are removed. Two of the 148 models were among those examples, so fuzz runs seeded from `micro/runtime/` now start from 146; both still give the outputs recorded for specs/0070. Bazel files that mention the backends stay, as decided above.
  - The runtime's `memory_arena_threshold_test` fails in a build without `NDEBUG` (an unset build type) on the imported runtime as on this tree, with the same figures, and passes in Release, the build every check here uses; its expected arena sizes hold only for Release. Recorded in TODO.md, not changed here.
