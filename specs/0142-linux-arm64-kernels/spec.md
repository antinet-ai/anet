# 0142 Linux arm64 builds use the dot-product kernels

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's instruction of 2026-12-09 to finish the open engine work ("finsih these work and push all decsions are on you including critical ones"); the `TODO.md` finding "Linux arm64 builds use none of the runtime's fast CPU kernels" of 2026-12-02, which kept specs/0131 WWO-8 and specs/0137's Linux arm64 checks from meaning anything |
| Affects | `engine/patches/llama-cpp-sys-2/build.rs` (the Linux arm64 level), `engine/crates/anet-host` (`cpu.rs`: the arm64 check; `errors.rs`: the minimum per architecture), `docs/install.md` |
| Approved by | Ibrahim Rayamah, 2026-12-09, by the instruction quoted above |
| Model change | No |

## Problem and outcome

A site that runs Antinet on an ARM board, such as a Jetson Orin or an RK3588 box, gets less than half the prompt-reading speed the board can give, because the Linux arm64 build of the runtime is pinned to plain Armv8.0 and so has neither the dot-product kernels nor the repacked weights they read. The tests that check repacked loads also cannot pass on such a build.

Outcome: a Linux arm64 build reads prompts with the dot-product kernels, and a CPU without them is refused with an error before any model loads instead of dying at its first instruction.

## Intent

Build Linux arm64 for Armv8.2 with the dot-product and half-precision instructions, and check the CPU for them.

## Context

- **Read from source** (`build.rs` at `6c72af47`): for Linux aarch64 without `target-cpu=native` the build sets `GGML_NATIVE=OFF` and `GGML_CPU_ARM_ARCH=armv8-a`, whatever the environment says.
- **Measured** (2026-12-02, Docker arm64 on the Apple M4, llama-bench, 4 threads, Q4_K_M, median of 4, recorded in `TODO.md`): `armv8.2-a+dotprod+fp16` against `armv8-a` reads prompts 2.2 times faster (Granite 3B-A800M 155.5 against 70.1 tokens/s, LFM2-8B-A1B 88.3 against 39.9) and writes 1.5 to 1.6 times faster; `armv8.6-a+i8mm` was level with it.
- **Measured** (2026-12-09, Docker arm64): `a_chunk_verified_load_reserves_no_copy_of_the_file` and `a_sealed_cpu_load_reads_the_copy_and_lets_it_go` fail on the `armv8-a` build, because it repacks no weight.
- **Cited** (Arm core documentation): the Cortex-A55, A76, A78 (Jetson Orin's A78AE) and later implement Armv8.2 with the dot-product and half-precision extensions; the Cortex-A53 implements Armv8.0 and has neither.
- **Decided** (2026-11-02, `TODO.md` "Minimum hardware"): the ARM floor for the engine is the Cortex-A76. The A53 boards of the matrix (Sophgo, RV1126B) run models on their NPUs through their sub-engines.

## Scope

In: the Linux arm64 build level of the language-model runtime and the CPU check that guards it.

Out: per-CPU kernel selection at run time (several levels in one release), which loads code chosen at run time and is its own spec; Android, which keeps its own level; macOS, which is built for the machine.

## Requirements

| ID | Requirement |
|---|---|
| ARM-1 | WHERE the engine is built for Linux arm64 without `target-cpu=native`, the runtime SHALL be built for `armv8.2-a+dotprod+fp16` unless `GGML_CPU_ARM_ARCH` names another level. |
| ARM-2 | IF the engine runs on a Linux arm64 CPU without the dot-product or half-precision instructions, THEN it SHALL refuse with an error that names the missing instructions and the smallest supported CPU, before any model loads. |
| ARM-3 | The `anet-explain` and `anet-engine` suites SHALL pass on Linux arm64 with the new level, the repacked-load tests among them. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| ARM-1 | Code read; the Linux arm64 build's repack estimate is not zero (the repacked-load tests below). | Passed 2026-12-09 in Docker arm64 on the M4 (Debian 12, rust:1-bookworm): after `cargo clean -p llama-cpp-sys-2` the runtime's CMake cache holds the new level, and `a_chunk_verified_load_reserves_no_copy_of_the_file` and `a_sealed_cpu_load_reads_the_copy_and_lets_it_go`, which need repacked weights and failed on the `armv8-a` build with "this build repacks none of the model's weights", pass. A first run reused the old build: Cargo did not rerun the build script for the changed default, so a build machine must clean `llama-cpp-sys-2` once after this change. |
| ARM-2 | Code read of `ensure_supported_cpu` and its guard; the compile-time guard stops a build that would compile the check out. | Code read 2026-12-09; `anet-host` 15 passed in Docker arm64, where the M4 has both instructions. The refusal on a Cortex-A53 is owed until such a board is at hand (`TODO.md`). |
| ARM-3 | Docker arm64 on the M4: `cargo test -p anet-explain --lib` and `-p anet-engine`. | Passed 2026-12-09 in Docker arm64: `anet-explain` 183 of 185, the two others being the GPT-OSS template tests, which need the 12 GB model file the container does not hold and pass on macOS; `anet-engine` 56 passed; `anet-serve --test worker` 14 of 15, the other needing a writable cgroup the container does not give. |

## Design

The build script reads `GGML_CPU_ARM_ARCH` and defaults it to `armv8.2-a+dotprod+fp16` instead of forcing `armv8-a`; it registers the variable so a change rebuilds the runtime. `anet-host::ensure_supported_cpu`, which the engine already calls before any native inference code runs, gains a Linux arm64 branch that asks the kernel for `dotprod` and `fp16`, with a compile-time guard against flags that would answer the question at compile time, as the x86 branch has. The error now states the minimum of the build's architecture.

Alternatives: `armv8.6-a+i8mm` gained nothing over dot-product in the measurement and drops the A76 floor; run-time selection between levels is the way to give servers more, as its own spec.

## Risks and open questions

- A site on a Cortex-A53 that ran language models on the CPU before, slowly, is now refused; the floor decision already excludes it.
- The refusal itself is not seen on hardware.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-09 | Draft | Claude for Ibrahim Rayamah | Written after the Linux arm64 suites failed on the repacked-load tests. |
| 2026-12-09 | Approved | Ibrahim Rayamah | By the instruction of 2026-12-09 quoted in the header. |
| 2026-12-09 | Implemented | Claude for Ibrahim Rayamah | Built and run in Docker arm64; the refusal on a CPU without the instructions is owed until an A53 board is at hand. |
