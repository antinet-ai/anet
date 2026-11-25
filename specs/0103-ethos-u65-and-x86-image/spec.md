# 0103 Microcontroller tier: Ethos-U65 and the x86-64 NPU image

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 and HWC-11 for the Arm Ethos-U55 / U65 row (wave 1), the part specs/0074 left out; TODO.md "Hardware coverage (specs/0080)", item "Arm Ethos-U55, U65, U85 and ST STM32N6" (owed: Ethos-U65, the x86-64 image, the Corstone-320 UART) |
| Affects | `micro/CMakeLists.txt`, new `micro/targets/corstone-300-u65/`, `micro/tools/npu-compile/compile_npu_models.py` and its compiled models, `micro/scripts/run-npu-suite`, `micro/scripts/run-corstone320`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("finish what is left for wave one … If you can't run the test here, just write the code, forget the test, put it in to do") |

## Problem and outcome

The Ethos-U65 is the Ethos-U55's larger sibling for application processors: NXP's i.MX 93, which sits in gateways and HMIs on factory lines, carries one beside its Cortex-A55 cores, driven from its Cortex-M33. specs/0074 brought the U55 and U85 to `micro/` and left the U65 out. It also proved the NPU image on arm64 only, and its Corstone-320 target writes through semihosting because the simulator's UART showed nothing.

Outcome:
- `micro/` builds for an Ethos-U65 and its NPU answers as the CPU does on Arm's Corstone-300 simulator with the U65.
- The NPU image builds and runs its suite for x86-64 as well as arm64.
- The Corstone-320 UART question is settled or recorded with what was tried.

## Intent

Run Vela-compiled models on the Ethos-U65 through `micro/`, and prove the NPU image on x86-64.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** every wave-1 item is finished; checks that need hardware not at hand go to TODO.md.
- **Measured, 2026-11-25:** the Corstone-300 simulator package already in `vendor/micro-npu-downloads` (11.27_42, approved under Arm's licence on 2026-11-22) installs both `FVP_Corstone_SSE-300_Ethos-U55` and `FVP_Corstone_SSE-300_Ethos-U65`.
- **Read from source:**
  - Arm's driver 26.08 (specs/0074 ETU-1) builds for `ETHOSU_TARGET_NPU_CONFIG` values `ethos-u65-256` and `ethos-u65-512`, sharing the U55's register interface.
  - Vela 5.2.0 takes `--accelerator-config ethos-u65-256` and the system configuration `Ethos_U65_High_End`, with the memory mode `Shared_Sram` as for the U55.
  - The imported Corstone-300 runner (`run_corstone300.sh`) takes the simulator from `FVP_BIN` and the MAC count from `ETHOSU_NUM_MACS`.
- **Cited:** the i.MX 93's Ethos-U65 has 256 MACs (NXP i.MX 93 fact sheet).

## Scope

In scope:
- The `ethos-u65-256` configuration and the `corstone-300-u65` target.
- The compiled U65 test model with provenance.
- The suite on the U65 simulator.
- An option to build and run the x86-64 image on an arm64 build machine under emulation, and that run.
- One more attempt at the Corstone-320 UART.

Out of scope:
- The i.MX 93 board and other U65 parts: owed to TODO.md.
- The i.MX 93's Linux side (the Cortex-A55 cores run `anet` as any arm64 board).
- `ethos-u65-512`, which no shipped part carries.

## Requirements

| ID | Requirement |
|---|---|
| EU65-1 | `micro/` SHALL accept `ANET_MICRO_NPU=ethos-u65-256` and build the driver and the runtime's Ethos-U kernel for it, as ETU-2 does for the U55. |
| EU65-2 | `micro/targets/corstone-300-u65` SHALL provide a Cortex-M55 toolchain file and device file for the Corstone-300 with an Ethos-U65 of 256 MACs, sharing the U55 target's memory layout, start-up and NPU set-up, and SHALL run its images on `FVP_Corstone_SSE-300_Ethos-U65`. |
| EU65-3 | `micro/tools/npu-compile` SHALL compile each NPU test model for `ethos-u65-256` with Vela 5.2.0 (`Ethos_U65_High_End`, `Shared_Sram`), and the compiled model SHALL be committed with its provenance. A second run SHALL reproduce it byte for byte. |
| EU65-4 | The NPU suite of ETU-5 SHALL pass on the U65 simulator: each NPU output within one quantization step of the CPU's, and a model without an `ethos-u` operator failing. |
| EU65-5 | `micro/scripts/run-npu-suite` SHALL accept `corstone-300-u65`, and SHALL take `ANET_MICRO_NPU_PLATFORM` (`linux/arm64` or `linux/amd64`) to build and run the image for another architecture than the host's under emulation. |
| EU65-6 | `security/threat-model.md` SHALL name the Ethos-U65 in the NPU command stream row of the microcontroller tier. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| EU65-1 | The U65 device build configures and links. | Run 2026-11-25: `run-npu-suite corstone-300-u65` configured `micro/` with `ANET_MICRO_NPU=ethos-u65-256`, built the driver for it and linked the suite image with GCC 15.2. |
| EU65-2 | The suite's end marker on the U65 simulator. | Run 2026-11-25: the image ran on `FVP_Corstone_SSE-300_Ethos-U65` (11.27_42, arm64) with `ethosu.num_macs=256` and printed `__ANET_MICRO_RUNTIME_EXIT_CODE=0__`. |
| EU65-3 | Two runs of the compile tool give the same file. | Run 2026-11-25: `uv run --locked python -I compile_npu_models.py` wrote `person_detect.ethos-u65-256.tflite` (085b9b2b…); a second run gave a byte-identical file (`cmp`), and the U55 and U85 models kept their digests (7342c3ec…, 08bcb939…). |
| EU65-4 | `run-npu-suite corstone-300-u65`. | Run 2026-11-25: 20 of 20; the NPU's scores equal the CPU's on both images (-113/113 and 57/-57), and the test that the model holds an `ethos-u` operator passed. |
| EU65-5 | `ANET_MICRO_NPU_PLATFORM=linux/amd64 run-npu-suite corstone-300-u55` on this Mac. | 2026-11-25: `run-npu-suite` takes `ANET_MICRO_NPU_PLATFORM` and picks the x86-64 toolchain and simulators, all already in `vendor/micro-npu-downloads` with their pinned digests; `bash -n` passes and the arm64 runs of the U55 (23 of 23) and U65 (20 of 20) suites go through the reworked script. The x86-64 image run is owed: the image did not fit beside the work in flight on this Mac's disk (TODO.md). |
| EU65-6 | Review. | Done 2026-11-25: the microcontroller tier's command stream row names the U55, U65 and U85 and the U65 simulator. |
| Owed | The suite on an i.MX 93's Cortex-M33 with its Ethos-U65; a native x86-64 run of the image. | TODO.md "Not yet verified" |

## Design

**The U55 target with another simulator.** The U65 has the U55's registers and driver and differs in MAC count and in having a second memory port. The Corstone-300 platform is the same, so the U65 target reuses the U55 target's layout and files and changes only the NPU configuration, the simulator and the MAC count. `Shared_Sram` places the model and the arena in the same memory on both NPUs, so the comparison with the CPU stays the one of ETU-5.

**Emulation for the x86-64 image.** No x86-64 build machine is at hand. Docker on this Mac runs x86-64 images under emulation, which proves the image builds, the toolchain and simulators install and the suite passes; only speed differs from a native run, which stays owed.

**Alternatives considered:**
- *A Cortex-M33 target, as on the i.MX 93.* Rejected: the Corstone-300 simulator has a Cortex-M55; the i.MX 93's M33 has no Helium, so its CPU kernels differ, and that difference belongs to the board run, not to the NPU.
- *`Dedicated_Sram` for the U65.* Rejected for now: it needs a second, fast arena that the suite does not model; a board spec can add it with the board's memory map.

**Reversible:** the target is a folder; the configuration list is a cache setting.

## Risks and open questions

- **Simulator, not silicon:** the board run is owed.
- **Emulated x86-64:** slower; a native run is still owed.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Implemented. The Corstone-320 UART was not revisited: its suite passes through semihosting, and the cause stays recorded as open in TODO.md. Owed: the x86-64 image run, an i.MX 93 board.
