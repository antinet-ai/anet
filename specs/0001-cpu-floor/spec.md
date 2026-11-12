# 0001 CPU floor for model inference

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Minimum hardware decision of 2026-11-02 |
| Affects | `engine/.cargo/config.toml`, `anet-explain` (`llm.rs`, `errors.rs`) |
| Approved by | Ibrahim Rayamah, 2026-11-02 |

## Intent

The engine must run efficiently on the smallest machine Antinet supports, and on any smaller machine it must stop with a clear error instead of crashing.

## Context

- The minimum supported machine is a 4-core 64-bit x86 CPU with AVX2 and 8 GB of RAM. An NPU or iGPU is never required.
- The llama.cpp CPU code is compiled for whatever instruction sets ggml's build defaults choose. Measured on 2026-11-02, a cross-compiled build and a build with `SOURCE_DATE_EPOCH` set both compile it without AVX2, so it is slow on every machine. Read from ggml's CMake and the `llama-cpp-sys-2` build script, a native build on an x86 machine compiles it with AVX2, which crashes older CPUs with an illegal-instruction signal. Neither outcome is chosen on purpose.
- Read from the `llama-cpp-sys-2` 0.1.154 build script, the Rust compiler flags also steer llama.cpp. With `-C target-cpu=native` the script turns `GGML_NATIVE` on, which compiles llama.cpp with `-march=native` for the build machine. With any other `-C target-cpu` it passes that CPU to the C compiler as `-march`. Each Rust target feature it recognises, such as `avxvnni` or `avx512vnni`, turns on the matching ggml option. The script sets all of these after it forwards the `GGML_*` environment variables, so they override any pin made through the environment.
- Measured with `rustc --print cfg` (Rust 1.98), every Rust target feature that the script maps to a ggml option beyond AVX2 also enables AVX2.
- Read from the `std_detect` source, `std::arch::is_x86_feature_detected!` returns true without asking the CPU for any feature that is enabled at compile time. Code compiled with a feature may also use it anywhere, including before a check runs.
- On Windows, ggml is compiled with MSVC's `/arch:AVX2`. Microsoft documents that this switch may also emit "certain BMI instructions", and Microsoft's DirectX team documents that the MSVC standard library uses LZCNT and POPCNT under it. Every Intel and AMD CPU with AVX2 also has BMI1, LZCNT and POPCNT.
- Measured with `rustc --print cfg` (Rust 1.98), the default CPU of `x86_64-unknown-linux-gnu` goes up to SSE2, of `x86_64-pc-windows-msvc` up to SSE3, and of `x86_64-apple-darwin` up to SSE4.1. The default CPU of `x86_64-linux-android` includes SSE4.2 and POPCNT, because the Android x86_64 ABI requires them.

## Scope

In scope:

- The x86 instruction sets the llama.cpp CPU backend is compiled for.
- The x86 instruction sets the engine's Rust code is compiled for.
- A check before `anet-explain` loads a model.

Out of scope:

- OpenVINO, which is not integrated yet.
- The ARM floor (Cortex-A76 or newer), which gets its own spec.
- Refusing machines by core count or RAM, which stay sizing guidance.
- Choosing faster kernels at runtime on newer CPUs (AVX-VNNI, AVX-512).

## Requirements

Written in EARS form. "The build" means any build of the engine for an x86 target, including developer and test builds.

| ID | Requirement |
|---|---|
| CPU-1 | The build SHALL compile the llama.cpp CPU backend for SSE4.2, AVX, AVX2, FMA, F16C and BMI2, whatever the host architecture, cross-compilation or `SOURCE_DATE_EPOCH`. |
| CPU-2 | The build SHALL NOT compile the llama.cpp CPU backend for any x86 instruction set beyond those in CPU-1, including AVX-VNNI, AVX-512, AMX and `-march=native`, whatever `GGML_*` variables are set in the environment. |
| CPU-3 | IF the CPU lacks any instruction set the build may use, which is those in CPU-1 plus POPCNT, BMI1 and LZCNT, THEN `get_model` SHALL return `LoadModelError::UnsupportedCpu`, naming every missing set and the supported minimum, before any llama.cpp code runs. |
| CPU-4 | WHERE the build targets an architecture other than x86, the engine SHALL ignore the CPU-1 settings and SHALL NOT run the CPU-3 check. |
| CPU-5 | IF the engine's Rust code is compiled with any instruction set that CPU-3 checks enabled at compile time, THEN the build SHALL fail with an error that names the cause. SSE4.2 and POPCNT on x86_64 Android are exempt, because that target's ABI requires them. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| CPU-1 | Build llama.cpp for x86 cross-compiled, with `SOURCE_DATE_EPOCH`, and natively, then read the `GGML_*` options in `CMakeCache.txt` and look for `-mavx2` in the ggml-cpu compile flags. | Cross-compiled with `SOURCE_DATE_EPOCH`: all six ON and `-mavx2` present. Cross-compiled for `x86_64-linux-android` from the cargo config alone: all six ON. Cross-compiled for `x86_64-apple-darwin` with the final config: all six ON, and the ggml-cpu flags are exactly `-msse4.2 -mavx -mavx2 -mfma -mf16c -mbmi2`. A native x86 build has not been run, because no x86 machine is available here. Read from the build script, a native build sets `GGML_NATIVE` to OFF, so ggml's defaults turn all six ON as well. |
| CPU-2 | The same builds, run with `GGML_NATIVE`, `GGML_AVX_VNNI` and `GGML_AVX512` set to ON in the environment, show `GGML_NATIVE`, `GGML_AVX_VNNI`, every `GGML_AVX512*` option and every `GGML_AMX*` option OFF, and no `-march=native` in the ggml-cpu compile flags. The Rust-flag paths are covered by CPU-5. | Cross-compiled for `x86_64-apple-darwin` with those three variables set to ON: `GGML_NATIVE`, `GGML_AVX_VNNI`, all four `GGML_AVX512*` options, all three `GGML_AMX*` options and `GGML_CPU_ALL_VARIANTS` are OFF, and none of the 8 compile flag files contains `-march=native` or `-mavx512`. `x86_64-linux-android`: the same options OFF. |
| CPU-3 | Run `get_model` on an x86 CPU that lacks the checked sets and check the error, and check that the process does not crash first. Rosetta 2 on Apple silicon presents such a CPU (SSE4.2 and no AVX). Also check that a supported x86 CPU loads normally. | Rosetta 2 on an Apple M4 running the `x86_64-apple-darwin` test `chat::tests::test_chat_worker` with the real Qwen3 0.6B model: the process started normally, and `get_model` returned `UnsupportedCpu` with AVX, AVX2, FMA, F16C, BMI1, BMI2 and LZCNT missing, leaving out the SSE4.2 and POPCNT that Rosetta provides. A load on a supported x86 CPU has not been run, because no such machine is available here. |
| CPU-4 | ARM builds lint and pass their tests, and their `CMakeCache.txt` is unaffected. | macOS arm64 with the final code: clippy clean with `-D warnings` on all targets, and the `anet-explain` tests pass with the real Qwen3 0.6B model (29 unit tests and 5 doc tests, 1 ignored). |
| CPU-5 | Check `anet-explain` for x86 with `-C target-cpu=x86-64-v3` and with `-C target-feature=+popcnt`, and see both fail with the error. Check it for `x86_64-linux-android` with no flags and see it pass. | `x86_64-apple-darwin` with `-C target-cpu=x86-64-v3` and with `-C target-feature=+popcnt`: both stop with the `compile_error!` message. `x86_64-linux-android` with no flags: clippy clean with `-D warnings`. |

## Design

- **Pinning the build.** `engine/.cargo/config.toml` sets each CPU-1 option ON and each option beyond it OFF, every one with `force = true` so a value already in the environment cannot replace it. The `llama-cpp-sys-2` build script passes every `GGML_*` variable to CMake, and an explicit `-D` value beats ggml's own `option()` defaults. `GGML_CPU_ALL_VARIANTS` is forced OFF too, because it compiles AVX-512 and AMX variants.
- **Rejecting Rust CPU flags.** `anet-explain` holds a `compile_error!` that fires when any instruction set CPU-3 checks is enabled at compile time, with the Android exemption from CPU-5. This covers `-C target-cpu=native` on every build machine with SSE4.2 or later, any other `-C target-cpu` at Nehalem or later, and every `-C target-feature` the build script maps to a ggml option, because each of those enables AVX2.
- **Checking the CPU.** `get_model` calls a check built on `std::arch::is_x86_feature_detected!` for every set CPU-3 lists. The check runs before `LlamaModelParams::default()`, because building the device list already runs ggml CPU code. CPU-5 keeps the detection real, since it rules out the features the macro would otherwise answer at compile time.

Alternatives considered:

- **Building all Rust code for `x86-64-v3`.** Rejected, because the Rust code itself could then crash before the check runs, and CPU-5 forbids it.
- **Letting developer builds use `-C target-cpu=native` and pinning only release builds.** Rejected. The tests and benchmarks developers run would exercise different kernels from the ones factories run, and the CPU check would be compiled out without any warning. Little speed would be gained, because the engine spends its time in llama.cpp, whose kernels are already pinned.
- **Rejecting every `-C target-cpu` flag in a build script.** Not chosen. It would also catch a `native` build on a machine older than SSE4.2, but it needs a build script that parses the encoded compiler flags, while the `compile_error!` checks the features the compiler actually enables, which is what CPU-3 depends on.
- **Building every CPU variant and picking one at runtime (`GGML_CPU_ALL_VARIANTS` with dynamic backends).** Deferred. Newer CPUs would run faster, but the engine would load shared libraries at runtime, which AGENTS.md section 2 requires to be signed and verified first.

## Risks and open questions

- ggml code compiled with AVX2 might run in a static initialiser before `main` on an unsupported CPU, crashing before the check. The CPU-3 run under Rosetta shows the clang build does not. The MSVC build stays unverified until a Windows machine without AVX2 is available.
- A `-C target-cpu=native` build on a machine older than SSE4.2, or older than AVX when building for x86_64 Android, passes CPU-5 and compiles llama.cpp for that machine, below CPU-1. No such machine builds the engine.
- Enabling the `dynamic-backends` feature of `llama-cpp-2` turns on `GGML_CPU_ALL_VARIANTS` after the environment pins and overrides them. The workspace does not enable it, and enabling it needs its own spec.
- Cargo reruns the llama.cpp build script only for variables it saw at the previous build, so an old x86 target directory keeps its earlier build until it is cleaned. Release builds must start from a clean target directory.
- No open questions remain.

## Status log

- 2026-11-02: Draft written after an implementation already existed. That code was held uncommitted until this spec was approved.
- 2026-11-02: The open question was whether CPU-2 binds developer builds that set `-C target-cpu=native`. Ibrahim Rayamah asked for the strongest engineering option. Reading the `llama-cpp-sys-2` build script and the `std_detect` source showed that such builds override the pins and compile out the CPU check, so CPU-2 now binds every build and CPU-5 enforces it. Researching MSVC's `/arch:AVX2` added POPCNT, BMI1 and LZCNT to CPU-3.
- 2026-11-02: Approved by Ibrahim Rayamah, who delegated the remaining choices.
- 2026-11-02: Code written to match this spec and checked as recorded above. The spec stays Approved, not Implemented, until a native x86 build (CPU-1) and a model load on a supported x86 CPU (CPU-3) have been run.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: a native x86 build with its `CMakeCache.txt` read (CPU-1), a model load on a supported x86 CPU (CPU-3) and the refusal on a CPU without AVX2. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, second pass (the same machine and toolchain as the first entry of this date). CPU-1 natively: every `CMakeCache.txt` of the MSVC builds (Ninja) has `GGML_SSE42`, `GGML_AVX`, `GGML_AVX2`, `GGML_FMA`, `GGML_F16C` and `GGML_BMI2` ON and `GGML_NATIVE` OFF, and the only architecture flag is `/arch:AVX2`. CPU-2 natively: with `GGML_NATIVE`, `GGML_AVX_VNNI` and `GGML_AVX512` set ON in the environment, `GGML_NATIVE`, `GGML_AVX_VNNI`, all four `GGML_AVX512*`, all three `GGML_AMX*` and `GGML_CPU_ALL_VARIANTS` are OFF and no `/arch:AVX512` appears. CPU-3: a load on a supported CPU (i5-11400H) passes in every model suite; under Intel SDE 10.13.1 `-nhm` (a Nehalem CPU, SSE4.2 and no AVX), `chat::tests::test_chat_worker` started normally and `get_model` returned `UnsupportedCpu` missing AVX, AVX2, FMA, F16C, BMI1, BMI2 and LZCNT, the MSVC build refusing as the Rosetta run did. MOVBE: `dumpbin /disasm` of `ggml-cpu.lib` built with `/arch:AVX2` finds no MOVBE, LZCNT, TZCNT or POPCNT and nothing of AVX-512, AVX-VNNI or AMX (no `zmm`, `kmov` or `vpdpbusd`); it finds FMA (517 `vfmadd`), F16C (116 `vcvtph2ps`) and BMI1 and BMI2 (`andn`, `pdep`, `shlx`, `shrx`), all checked. Every check this spec owed to an x86 machine has run.
- 2026-11-12: x86-64 Linux, the default build (Vulkan on) on Ubuntu 24.04 (the codespace of specs/0005's entry of this date, AMD EPYC 7763): llama.cpp's configure step reports `x86 detected` and one CPU backend, `-msse4.2;-mf16c;-mfma;-mbmi2;-mavx;-mavx2` with `GGML_SSE42`, `GGML_F16C`, `GGML_FMA`, `GGML_BMI2`, `GGML_AVX` and `GGML_AVX2`, so the Linux build targets the floor and not the machine it was built on; the test model loads and answers on it (specs/0017's entry of this date).
