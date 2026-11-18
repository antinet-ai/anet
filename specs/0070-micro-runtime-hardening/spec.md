# 0070 Micro runtime hardening against hostile models

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The fuzz findings of specs/0069 (MIC-17): a model that passes the flatbuffer verifier can still drive the micro runtime into undefined behaviour, out-of-bounds reads and aborts. AGENTS.md section 1 (fuzz-test anything read from outside, keep evidence), section 2 (verify before loading); the rule that every failing thing found is fixed in the next spec |
| Affects | `micro/src/model_check.{h,cc}` and its tests; `micro/runtime/` (kernels and the quantization helpers it shares); `micro/fuzz/` (the target and a regression corpus); `micro/tests/`; `security/threat-model.md`; `TODO.md`; specs/0069's MIC-17 evidence |
| Approved by | Ibrahim Rayamah, 2026-11-18 ("Approve 0070") |

## Problem and outcome

A sensor node takes its model from outside: from a site engineer's laptop today, from the device gateway later. The node has no memory protection between the model runtime and the rest of its firmware, so a model that makes the runtime read the wrong memory or stop can take the node down or leak what sits next to the model. Signed models (0072) make a hostile model harder to deliver, but a signed model can still be built wrong by a converter, and the runtime must refuse it rather than misbehave. The fuzz run of specs/0069 showed the runtime does misbehave: 253 crashing inputs in 30 minutes, the first of them the runtime's own keyword model fed fuzzed input bytes.

The outcome: every one of those inputs is refused with a status code or runs to a defined answer, and a new fuzz run under the same conditions finds nothing. Measured by: the 253 inputs as a regression test with no sanitizer report, a 30-minute fuzz run with no finding with each of the two kernel sets, the runtime's suite and ours still passing, and the 147 models of specs/0069 MIC-24 still giving byte-identical outputs.

## Intent

Make the micro runtime refuse at load any model whose contents its kernels cannot handle safely, and make the arithmetic left in the kernels defined for every input, without changing a single output for the models that already work.

## Context

Each fact says whether it was measured, read from source or cited.

### The findings (measured, specs/0069 MIC-17, 2026-11-18)

Replayed one by one and grouped by the first frame in our tree:

| Group | Inputs | Where it fails |
|---|---|---|
| Quantization parameters never checked: zero, negative, infinite or NaN scales, multipliers out of range | 104 | `QuantizeMultiplier` (float to integer out of range), `MultiplyByQuantizedMultiplier` (shift by a negative or oversized amount), aborts in `QuantizeMultiplierSmallerThanOneExp` and `...GreaterThanOne`, `CheckedLog2`, `AffineQuantize`, `FloatToQuantizedType` |
| An operator missing a tensor its kernel requires | 55 | `MicroContext::AllocateTempInputTensor` (an operator with no input list), `NumDimensions`, `HaveSameShapes`, `GetTensorData`, LSTM and spectral subtraction prepare, subgraph lifetimes |
| Data or shapes that disagree | 26 | 20 global-buffer-overflow reads of the model (`SizeOfDimension`, leaky ReLU, ReLU, requantize, convolution prepare, two signal kernels), 4 aborts in `MatchingElementsSize`, a stack overflow in `RuntimeShape::ReplaceWith` (rank above 6), an overlapping copy in concatenation |
| Signed integer overflow in kernels | 30 | add (broadcast and element-wise, int8 and int16), fully connected, leaky ReLU, depthwise convolution, SVDF |
| Operator parameters never checked | 5 | integer convolution divides by a zero stride or dilation; window and spectral subtraction shift by out-of-range amounts |
| Custom options read without verification | 11 | FlexBuffers `GetRoot` and `Indirect` on options bytes |
| Misaligned reads, and a kernel that ends without a report | 4 | `NumSubgraphOperators`, interpreter graph teardown, quantized absolute value |
| Fail only after earlier inputs in the same process | 18 | none alone |

### The runtime (read from source)

- `ANET_RUNTIME_CHECK` and `ANET_RUNTIME_ABORT` call `abort()`; the quantization helpers use them for range checks (8 sites in `quantization_util.cc`), so a bad scale stops the device instead of refusing the model. `ANET_RUNTIME_ENSURE` returns an error status from a kernel's prepare or eval, which the interpreter turns into a failed load or invoke.
- The 64-bit `MultiplyByQuantizedMultiplier` states its input ranges with `assert`, which a release build removes.
- `RuntimeShape` keeps up to 6 dimensions inline (`kMaxSmallSize = 6`); larger ranks are checked only by a debug check.
- 26 kernel files compute quantized multipliers in their prepare step; 209 kernel sources in all.
- The model check of specs/0069 (`micro/src/model_check.cc`) runs the flatbuffer verifier and range-checks the indices the runtime uses unchecked; it does not look at quantization values, constant data sizes, ranks, operator input lists or custom options.

### The quantization rules

- Cited (the 8-bit quantization specification the converters follow, read 2026-11-18): a real value is `(q - zero_point) * scale`; int8 weights are symmetric with zero point 0, int8 activations may put their zero point anywhere in [-128, 127].
- Not settled from a primary source (2026-11-18): whether every int16 activation must have zero point 0; a forum answer says int16 activations may be asymmetric. So the load check requires only that a zero point fits its element type, and a kernel that needs zero point 0 enforces it in its prepare step (HRD-6), as several already do with `ANET_RUNTIME_ENSURE_EQ`.
- A scale that is zero, negative, infinite or NaN has no meaning under that formula.

## Scope

In:

1. Load-time checks in `anet-micro`'s model check for the contents the kernels rely on (Design, "At load").
2. Kernel changes in `micro/runtime/` where a check cannot be made at load: required tensors, shape agreement, operator parameters, multiplier ranges, and defined arithmetic.
3. A fuzz target that starts every input from the same state, a regression test over the 253 inputs, and the fuzz runs with both kernel sets.
4. specs/0069's MIC-17 evidence once the run is clean.

Out: model conversion (0071), signed device models (0072). Performance work on the kernels.

## Requirements

At load:

- **HRD-1.** IF an operator has no input list or no output list, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **HRD-2.** IF a tensor has more than 6 dimensions, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **HRD-3.** IF a tensor of a fixed-size element type has constant data whose byte length differs from its element count times its element size, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **HRD-4.** IF a tensor's quantization has a scale that is not finite or not greater than zero, or a zero point outside the range of its element type (int8 [-128, 127], uint8 [0, 255], int16 [-32768, 32767], int32 and int64 their own ranges), THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID`.
- **HRD-5.** IF an operator's custom options are not a valid FlexBuffer, THEN `anet_micro_load` SHALL return `ANET_MICRO_ERROR_MODEL_INVALID` before the runtime reads them.

In the runtime:

- **HRD-6.** WHEN a kernel prepares, it SHALL return an error status, never abort, IF a tensor it requires is absent, the shapes or types of its tensors disagree, a parameter is outside its valid range (a stride or dilation below 1, a shift outside what its arithmetic supports), or a quantized multiplier falls outside the range its arithmetic supports.
- **HRD-7.** The quantization helpers SHALL report an out-of-range or non-finite multiplier to their caller instead of aborting.
- **HRD-8.** Kernel arithmetic SHALL be defined for every input the load and prepare checks admit (no signed overflow, no out-of-range shift, no out-of-range float-to-integer conversion), and SHALL give the same output as before for every input on which the old arithmetic was defined.
- **HRD-9.** IF the interpreter refuses a model partway through allocation, THEN tearing it down SHALL read only state it initialised.

Checks:

- **HRD-10.** WHEN the fuzz target runs an input, it SHALL start from the same arena and buffer contents as for every other input, so a finding reproduces alone.
- **HRD-11.** The 253 findings of specs/0069, minimised, SHALL run as a regression test on Linux under AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer with no report, each refused with a status or answered.
- **HRD-12.** A fuzz run of 30 minutes under the conditions of specs/0069 MIC-17 SHALL find nothing, once with the reference kernels and once with the CMSIS-NN kernels built for the host.
- **HRD-13.** The runtime's suite, `anet_micro_tests` on the host and under QEMU's AN547, and the 147 models of specs/0069 MIC-24 SHALL give the same results as before this spec.

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| HRD-1 to HRD-5 | One test per rule in `anet_micro_tests`, each a model built in the test with that one fault, refused with `MODEL_INVALID`; the matching findings refused at load | macOS arm64 and x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: `each content rule refuses its fault` builds the gather model with one fault at a time (no input list, no output list, rank 7, constant data one element short, NaN, infinite, zero and negative scale, a zero point of 2^40, custom options that are not a FlexBuffer, plus the misaligned zero points and constant data, a bool constant of 2 and a subgraph without tensors) and each is refused with `MODEL_INVALID`; `valid custom options pass the content rules` shows a valid FlexBuffer passes. The same test fails against the runtime and model check before this spec (`38cab92^`). The matching findings are in the regression corpus (HRD-11). |
| HRD-6, HRD-7 | Kernel tests for a missing tensor, disagreeing shapes, a zero stride and an out-of-range multiplier, each a failed load with no abort; the matching findings | macOS arm64 and x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: `micro/tests/test_kernel_prepare.cc` loads four one-operator models that pass every load check, each beside the same model without the fault, which loads: LOGICAL_AND with its second input absent, ADD of shapes [3] and [3] into [2], a convolution with stride 0, and an int8 MUL whose multiplier needs a shift of about 100 bits. Each is refused with `MODEL_INVALID` and the process goes on. Against `38cab92^` all four faulty models load, so all four tests fail there and each shows its fix. The quantization helpers return `AnetRuntimeStatus` marked `[[nodiscard]]`, so the compiler warns on any caller that drops the status. |
| HRD-8 | The arithmetic findings replayed with no report; the outputs of HRD-13 unchanged | x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: the overflow findings are in the regression corpus and pass under UndefinedBehaviorSanitizer with `halt_on_error=1` (HRD-11). Outputs: see HRD-13; the one model whose output changed was undefined before. |
| HRD-9 | The teardown findings replayed with no report | x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: the teardown findings are in the regression corpus and pass under AddressSanitizer (HRD-11). |
| HRD-10 | The 18 state-dependent findings replayed in one process in order and alone, with the same result | x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: the whole corpus of 360 inputs, the 18 included, passes in one process (HRD-11) and each of the 360 passes alone in a fresh process, with both kernel sets: 0 failed of 360, twice. |
| HRD-11 | The regression test in the build image | x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: `ctest -R anet_micro_fuzz_regression` with `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1`: 361 runs (360 inputs and the empty one), passed with the reference kernels (2.2 s) and with the CMSIS-NN kernels (0.2 s). The corpus is the 253 findings of specs/0069 minimised, and the 107 crashes and slow inputs of the nine rounds that followed. Against the unfixed runtime it fails with exit 77 on macOS. |
| HRD-12 | Both fuzz runs in the build image, time and executions recorded | x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: libFuzzer with AddressSanitizer, UndefinedBehaviorSanitizer and LeakSanitizer, 148 seed files from `micro/runtime/` (the tree is unchanged since specs/0069, which recorded 146), `-fork=3 -ignore_crashes=1 -max_total_time=1800`. Reference kernels: 1,844 s, 1,187,769 executions, 10,071 coverage edges, corpus 1,302, 0 crashes, 0 timeouts, 0 out of memory, no artifact written. CMSIS-NN kernels: 1,831 s, 12,783,847 executions, 11,186 edges, corpus 2,493, 0 crashes, 0 timeouts, 0 out of memory, no artifact written. |
| HRD-13 | The suites on macOS arm64, in the build image and under QEMU; the 147-model comparison against the outputs recorded for specs/0069 | macOS arm64, 2026-11-18: the runtime's suite 132 of 132. The 148 models of specs/0069 MIC-24 with the same input bytes: 147 give the same result as before (146 byte-identical outputs, and the resource-variables model refused as before); `tools/simple_fc_int8.tflite` differs, because its fixed input reaches a float of about 3.7e24 that the old code converted to `int`, which is undefined (shown by UndefinedBehaviorSanitizer on the old build), so HRD-8 does not hold it to the old output. x86-64 Linux codespace (AMD EPYC 7763), the build image from `micro/docker/build.Dockerfile` (clang 18.1.3, gcc-arm-none-eabi 13.2.rel1, QEMU 8.2.2, CMake 3.28.3; tagged `anet-micro-build:0068` there, built before the renumbering), tree at `aff0031`, 2026-11-19: `anet_micro_tests` 26 of 26 with each kernel set (19 before this spec, 7 added); the runtime's suite 132 of 132; the Cortex-M55 image built with `--network none`, and under QEMU's AN547 15 of 15 with 87,156 bytes of arena and scores (-113, 113) and (57, -57), the same as specs/0069. The device image's code and constants grew from 1,008,708 to 1,048,308 bytes (+39,600, 3.9%) with the checks; data 764 bytes, zeroed 1,608,704 bytes (the 1,543,168 of specs/0069 and its 64 KiB stack). |

## Design

### At load

The checks that depend only on the model file go into `anet-micro`'s model check, beside those of specs/0069, so the runtime never sees a model that fails them and firmware gets one clear status. They are cheap: one pass over tensors and operators, no allocation. The FlexBuffers check uses the verifier that ships with the locked FlatBuffers (`flexbuffers::VerifyBuffer`), so nothing new is written for it.

### In the runtime

What depends on an operator's meaning (which inputs it requires, which shapes must agree, which parameter ranges it supports) belongs in the kernel's prepare step, where the runtime already has `ANET_RUNTIME_ENSURE` to return an error. A table of operator rules inside `anet-micro` would duplicate every kernel's knowledge and drift from it.

The quantization helpers change from aborting to returning a status their callers pass on with `ANET_RUNTIME_ENSURE`. `ANET_RUNTIME_CHECK` stays for conditions that only a bug in our code can break.

For arithmetic, the rule is HRD-8: where the load and prepare checks still admit an input that overflows, the sum is taken in a wider type and saturated to the range the old code assumed. For every input that did not overflow before, the result is bit-identical, which HRD-13 measures on 147 models.

### Each finding

Every group in Context gets its root cause written into the status log before its fix, and a finding that turns out to need a check not listed here stops the work for a revision of this spec.

### Alternatives considered

- **Signed models as the only defence.** Rejected: a converter can produce a wrong model that gets signed, and a node must not fail on it.
- **Compiling with wrapping arithmetic (`-fwrapv`).** Rejected: it hides overflow instead of handling it, it does not cover shifts, float conversion or out-of-bounds reads, and it would change behaviour silently across the whole runtime.
- **Suppressing the sanitizer reports.** Rejected: the reports are the findings.

### Trade-offs on purpose

- The load checks reject models with out-of-spec quantization that might have produced some answer before; such a model was already relying on undefined behaviour.
- Saturating sums cost a few instructions in the reference kernels; the CMSIS-NN kernels used on devices keep their own arithmetic unless a finding points into them.

## Risks and open questions

- More findings may follow once these are fixed and the fuzzer gets deeper; HRD-12 requires a clean run, so this spec stays open until one is had.
- CMSIS-NN is a fetched dependency; a finding inside it becomes a patch in `micro/patches/cmsis-nn/` and is reported upstream by the reviewer's choice.
- The 18 state-dependent findings may hide a read of uninitialised arena memory; HRD-10 makes them reproducible, and their root cause is recorded before the fix.

## Status log

- 2026-11-18: Draft, from the fuzz run of specs/0069 MIC-17.
- 2026-11-18: Approved by Ibrahim Rayamah ("Approve 0070").
- 2026-11-18: Implementation. Ten fuzz rounds on macOS arm64, each fixed before the next: 420 inputs in all, the 253 of specs/0069 first. Root causes by group, as in Context: the quantization helpers aborted or converted out of range (they now return a status every caller passes on); kernels read a required tensor without a null check, or read `node->inputs` of an operator without an input list (the load check refuses the missing lists; prepare checks the rest); constant data shorter than its shape and ranks above 6 (load checks); overflowing sums in add, fully connected, leaky ReLU, depthwise convolution and SVDF (now taken in a wider type and saturated); unchecked strides, dilations and shifts (prepare checks); custom options read without verification (load check); teardown reading state an interrupted allocation never set (`FreeSubgraphs` only after init). The 18 state-dependent findings failed only after other inputs had run in the same process; with the fuzz target's reset (HRD-10) every input starts from the same state, and all 18 pass both in order and alone. Decided while implementing, within this spec's requirements: IF, WHILE and CALL_ONCE without their options are refused at prepare instead of read as zero; slice, broadcast-args, space-to-batch, batch-to-space, filter-bank, mirror-pad and control-flow parameters that are not constants are refused (converters write them as constants, and none of the 148 models is affected); the filter-bank square root shift is checked at eval, where its value is known; a bool input byte other than 0 or 1 is refused by `anet_micro_write_input`, because kernels read it as a C++ `bool`; the runtime's `shape_test.cc` had expected data that was wrong and passed only because it compared the first value, and is corrected; the old patch file's deletion landed in `91ed606`. Commits: `38cab92`, `9857036`, `aff0031` (the HRD-1 output-list case and the HRD-6 and HRD-7 kernel tests).
- 2026-11-19: Linux evidence in the build image: regression corpus, both 30-minute fuzz runs with no finding, suites, device run. Implemented.

Open after this spec, recorded in TODO.md: the xtensa and arc_mli kernel folders were edited to match but are not compiled by any build here; the internals of the Decode kernel (lookup table, pruning and Huffman setup past its header) and of detection post-processing are not hardened beyond what the fuzzer reached; a WHILE or IF whose subgraphs call each other in a cycle could recurse without a bound, though no input has shown it; the 32-bit `MultiplyByQuantizedMultiplier` keeps the no-sanitize attribute it was imported with, so overflow there is not reported; inputs that timed out only in fork mode did not time out alone.
