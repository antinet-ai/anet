# 0074 Microcontroller tier: Ethos-U55 and Ethos-U85 on the Corstone simulators

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-5 and HWC-11 for the Arm Ethos-U55/U65 and Ethos-U85 rows (wave 1); TODO.md "Hardware coverage (specs/0080)", item "Arm Ethos-U55, U65, U85 and ST STM32N6", and "Microcontroller tier" 0074 (more targets) |
| Affects | `micro/third-party.lock` (the Ethos-U driver), `micro/CMakeLists.txt`, `micro/src/operators.cc`, new `micro/targets/corstone-300-u55/` and `micro/targets/corstone-320-u85/`, new `micro/docker/npu.Dockerfile`, new `micro/scripts/run-npu-suite`, new `micro/tools/npu-compile/` (pinned Vela), new `micro/tests/test_npu.cc` and its compiled models, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-21, by delegation ("start work … and do the todos too"); Arm's FVP end-user licence accepted for the Corstone simulators by Ibrahim Rayamah, 2026-11-22 |

## Problem and outcome

Most new industrial microcontrollers carry an Arm Ethos-U NPU beside a Cortex-M core: Alif Ensemble, Renesas RA8P1, Infineon PSOC Edge, and the coming Cortex-M85 parts with Ethos-U85. Battery sensors in oil and gas and condition monitors on machines are built on them. `micro/` runs models on the Cortex-M55's CPU only, so on these chips the NPU sits idle and models run ten to a hundred times slower than they could.

Outcome:
- `micro/` builds with Arm's Ethos-U driver for an Ethos-U55 (Cortex-M55, Corstone-300) and an Ethos-U85 (Cortex-M85, Corstone-320) target.
- A model compiled by Arm's Vela compiler on the build machine runs its NPU part on the NPU, on Arm's simulator of each platform, and gives the answer the CPU gives on the same model within the stated tolerance.
- Everything runs offline from pinned sources.

## Intent

Run Vela-compiled models on Ethos-U55 and Ethos-U85 through `micro/`, proven on Arm's Corstone-300 and Corstone-320 simulators.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-21:**
  - Ethos-U is wave 1 and belongs in `micro/` (specs/0080; TODO.md specialist picks).
  - On 2026-11-22 he allowed accepting Arm's end-user licence for the Corstone simulators.
- **Read from source, 2026-11-22:**
  - `micro/runtime` (the imported runtime) already holds the Ethos-U kernel (`kernels/ethos_u/ethosu.cc`). It calls `ethosu_reserve_driver`, `ethosu_invoke_v3` and `ethosu_release_driver`.
  - With `ANET_MICRO_RUNTIME_CO_PROCESSOR=ethos_u` it links a CMake target `ethosu_core_driver` and defines `ETHOSU`.
  - The platform must register the NPU once at boot (`ethosu_init`) and route the NPU's interrupt to the driver's handler.
- **Cited (research of 2026-11-22):**
  - **Driver:** Arm's `ethos-u-core-driver` tag 26.08 (commit 5f0b9d1e, archive SHA-256 e300ca07…). It keeps the three functions' signatures and builds `ethosu_core_driver` from `ETHOSU_TARGET_NPU_CONFIG` (`ethos-u55-128`, `ethos-u85-256`).
  - **Compiler:** Vela 5.2.0 (PyPI `ethos-u-vela`, Python 3.10–3.13). It writes a `.tflite` whose NPU part is one `ethos-u` custom operator holding the command stream.
  - **Simulators:** Corstone-300 FVP 11.27_42 and Corstone-320 FVP 11.32.cs320_4, both published for Linux AArch64 and x86-64 as plain HTTPS downloads with an MD5. The installer takes `--i-agree-to-the-contained-eula --no-interactive`.
  - **Toolchain:** Arm GNU Toolchain 15.2.rel1 for arm-none-eabi, published for AArch64 and x86-64 hosts with SHA-256.
  - **Memory map:** Corstone-300 has the Ethos-U55 at 0x48102000 on IRQ 56, ITCM at 0, DTCM at 0x20000000, SRAM 2 × 1 MiB at 0x21000000, DDR at 0x60000000 and UART0 at 0x49303000; booting from 0 needs `INITSVTOR=0`. Corstone-320 has the Ethos-U85 at 0x40004000 on IRQ 16, with the `mps4_board` option names.
  - **Ending a run:** the simulators' own exit status does not carry the program's result, so runners print a marker line and check it.
- **Measured:** QEMU, which `micro/` uses today, does not model the NPU (specs/0069).

## Scope

In scope:
- The driver in the lock.
- Two device targets with linker scripts, start-up and NPU set-up.
- The `ethos-u` operator registered in `anet-micro` when the NPU is built in.
- A pinned Vela environment that compiles the suite's NPU models.
- An arm64-native build and simulator image.
- The NPU suite on both simulators.
- The threat model entry.

Out of scope:
- Physical boards: Alif, Renesas and Infineon on U55; the first U85 parts. They are owed to TODO.md.
- Ethos-U65.
- Signed device bundles (specs/0072).
- The general conversion tool (specs/0071), which will reuse the Vela environment here.
- The STM32N6 and NXP MCX N NPUs (their own specs).
- Language models on the U85, whose memory needs external DRAM a simulator run cannot stand in for.

## Requirements

| ID | Requirement |
|---|---|
| ETU-1 | `micro/third-party.lock` SHALL pin `ethos-u-core-driver` 26.08 by archive SHA-256, fetched like every other item. |
| ETU-2 | WHERE `ANET_MICRO_NPU` is `ethos-u55-128` or `ethos-u85-256`, `micro/` SHALL build the driver for that configuration and the runtime with its Ethos-U kernel, and `anet-micro` SHALL register the `ethos-u` operator beside the CPU kernels. WHERE it is unset, the build SHALL be unchanged. |
| ETU-3 | `micro/targets/corstone-300-u55` (Cortex-M55) and `micro/targets/corstone-320-u85` (Cortex-M85) SHALL each provide a toolchain file, linker script and start-up that register the NPU at its base address before `main`, route its interrupt to the driver, keep the heap trap of specs/0069 MIC-15, and end every run by printing a result marker. |
| ETU-4 | `micro/tools/npu-compile` SHALL pin Vela 5.2.0 in a locked environment and compile each NPU test model for both accelerators. The compiled models SHALL be committed with the command and versions that produced them. |
| ETU-5 | The NPU suite SHALL, on each simulator, load each compiled model through `anet-micro`'s checks, run it with the NPU, and compare its output with the same source model run on the CPU kernels of the same image. IF any output differs by more than one quantization step, THEN the suite SHALL fail naming the model and the output. A model with no `ethos-u` operator SHALL fail the suite, so a fallback to the CPU cannot pass as an NPU run. |
| ETU-6 | `micro/docker/npu.Dockerfile` SHALL build an image for the host's architecture (arm64 or x86-64), with the base pinned by per-platform digest and the toolchain and both simulators downloaded by SHA-256. `micro/scripts/run-npu-suite` SHALL build and run the suite in it with `--network none`. |
| ETU-7 | `security/threat-model.md` SHALL list the NPU command stream inside a model as data the NPU executes, which the signed device bundles of specs/0072 must cover. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| ETU-1 | `fetch-third-party` installs the driver; the digest matches. | Run 2026-11-22: `micro/scripts/fetch-third-party --item ethos-u-core-driver` installed tag 26.08 (archive SHA-256 e300ca07…, matching the lock and Arm's GitLab archive). |
| ETU-2 | Host build without `ANET_MICRO_NPU`: the existing suite passes unchanged; device builds with each NPU link. | Run 2026-11-22: the host build without `ANET_MICRO_NPU` passes 44 of 44 tests on this Mac, and the AN547 device image (QEMU target of specs/0069) still links with GCC 15.2; both NPU device builds link the driver and run the suite (ETU-5). Found on the way: GCC 15 gives a C-linkage declaration inside an unnamed namespace that namespace's name, so `test_subgraph_calls.cc` now declares the stack symbols at file scope. |
| ETU-3 | The suite's marker on both simulators; the heap trap still stops a run that allocates. | Run 2026-11-22: both targets print the suite and the end marker `__ANET_MICRO_RUNTIME_EXIT_CODE=0__`; the heap trap stopped the first Corstone-300 run on the driver's heap semaphore (`ethosu_semaphore_create` calls `malloc`), which `ethos-u-common/npu_semaphores.c` now replaces with a fixed pool of four. Corstone-300 uses the imported Corstone start-up and UART; on Corstone-320 the image's UART writes reach the bus (traced) but none of the simulator's four UARTs shows them, so that target writes and ends through semihosting. |
| ETU-4 | `uv run --locked` in the tool reproduces the committed models byte for byte. | Run 2026-11-22: `uv run --locked python -I compile_npu_models.py` in `micro/tools/npu-compile` (Vela 5.2.0) wrote `person_detect.ethos-u55-128.tflite` (7342c3ec…) and `person_detect.ethos-u85-256.tflite` (08bcb939…); a second run gave identical files and provenance. |
| ETU-5 | The suite on Corstone-300 and Corstone-320, plus a planted mismatch that fails. | Run 2026-11-22: `run-npu-suite corstone-300-u55`: 20 of 20, the NPU's scores equal the CPU's on both images (-113/113 and 57/-57); `run-npu-suite corstone-320-u85`: 20 of 20, the same equal scores. Planted on Corstone-300: a negative bound fails at the comparison, and the CPU model standing in for the NPU model fails at the NPU-operator check, each 19 of 20. |
| ETU-6 | The image built natively on arm64; the suite run with `--network none`. | Run 2026-11-22 on this Mac: the image built natively for arm64 (Ubuntu 24.04 per-platform digest, Arm GNU Toolchain 15.2.rel1 and both simulators checked by SHA-256 against the downloads, whose MD5s match Arm's published ones); both suites built and ran with `--network none`. The x86-64 image is owed to an x86 machine. |
| ETU-7 | Review. | Done 2026-11-22: `security/threat-model.md`, microcontroller tier, the NPU command stream row. |

## Design

**Simulators, not QEMU.** QEMU has no model of the NPU, so its passes would prove nothing about Ethos-U. Arm's Corstone simulators run the real driver against a model of the NPU, and both have arm64 Linux builds, so they run natively on an arm64 build machine.

**Booting from address 0 on Corstone-300.** The simulator boots from the secure alias by default. Setting `INITSVTOR=0` lets the image link at the same non-secure addresses as the AN547 image of specs/0069, so the two targets differ only in memory sizes and the NPU.

**The CPU answer as the reference.** Vela leaves the model's arithmetic unchanged, and the NPU computes the same integer arithmetic as the reference kernels within rounding. Comparing the NPU run with a CPU run of the same source model in the same image needs no external golden file, and catches a silent fallback (ETU-5).

**Alternatives considered:**
- *The driver pin of the imported runtime (2024).* Rejected: 26.08 is Arm's current release with the same three functions, and fixes since 2024 would otherwise be missing.
- *Arm's licensed "MDK" simulator builds.* Rejected: they need a licence server, which an air-gapped build machine cannot reach.

## Risks and open questions

- **Simulators, not silicon.** A simulator pass is not a board pass, so the boards stay owed.
- **Vela and driver versions:** whether Vela 5.2.0's command streams need driver 26.08 rather than older drivers on shipped boards is not settled; boards will tell.

## Status log

- 2026-11-22: Implemented on both simulators. Decisions while implementing: the imported Corstone files take the platform's UART, NPU base and interrupt as settings (defaults are Corstone-300's), the two targets share `ethos-u-common/corstone.cmake`, and Corstone-320 writes through semihosting. Owed (TODO.md): boards (Alif, Renesas or Infineon on U55; a U85 part), the x86-64 image run, Ethos-U65.
- 2026-11-22: Drafted and approved by delegation; the FVP licence acceptance approved by Ibrahim Rayamah the same day.
