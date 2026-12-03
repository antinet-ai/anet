# 0132 Microcontroller tier: the micro tier on an STM32F401 Nucleo board

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-03 ("stm32 connected … first lets test anet on it"); specs/0080 HWC-1, HWC-2, HWC-3, HWC-4 and HWC-11 for the "Cortex-M without NPU" row |
| Affects | new `micro/targets/stm32f401-nucleo/` (toolchain, memory layout, start-up, clock, console, timer), `micro/third-party.lock` (ST's STM32F4 device headers), new `micro/scripts/run-stm32f401-suite`, new `micro/scripts/micro-arm-image.sh` (the Arm build image, moved out of `micro/scripts/run-npu-suite`, which now sources it), `micro/tests/` (a board build of the suite sized to 96 KiB of RAM, and the families embedded as signed images), specs/0080's matrix and its `AGENTS.md` copy (the "Cortex-M without NPU" row's "Antinet today" cell), `security/threat-model.md` (a board flashed through the debugger's drive), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03 ("Approve and build") |

## Problem and outcome

The Cortex-M4F is the most common microcontroller core on industrial sites: it sits in condition monitors, sensor heads, motor drives and gateways, usually with 64 to 256 KiB of RAM and no accelerator. Antinet's "Cortex-M without NPU" row says the micro tier runs there, but the only evidence is a Cortex-M55 under QEMU (specs/0069). No model has loaded and answered on real Cortex-M silicon, and nothing has been built for the M4's instruction set (Armv7E-M with the DSP extension and a single-precision FPU, no Helium).

Outcome:
- One command builds a firmware image for the NUCLEO-F401RE, flashes it through the board's own ST-LINK, and reads the results back over the ST-LINK's serial port.
- On the board, the micro tier's checks pass, and every model family that fits 96 KiB of RAM and 512 KiB of flash loads from a signed image and answers: the five tree fixtures, the MLP, the LSTM, the binary net, the two-layer encoder and a small CNN. Each answer matches the host's within the bounds of specs/0112 (ES3-17), and the size, arena, load time and latency of each are recorded.
- An unsigned or altered model is refused on the board before it loads.
- The matrix row "Cortex-M without NPU" records real hardware.

## Intent

Build, flash and run the micro tier on a Cortex-M4F board, and record which model families load and answer there.

## Context

- **Measured** on 2026-12-03 on the board at hand: USB device `STM32 STLink`, vendor 0x0483, product 0x374B (ST-LINK/V2-1), serial port `/dev/cu.usbmodem1103`, mass-storage drive `NOD_F401RE` whose `MBED.HTM` names platform code 0720 (NUCLEO-F401RE) and whose `DETAILS.TXT` names ST-LINK firmware version 0221, built 2019-01-07.
- **Cited** (ST's STM32F401xD/xE datasheet and NUCLEO-64 user manual UM1724): STM32F401RE, Cortex-M4F up to 84 MHz, 512 KiB flash at 0x08000000 in sectors of 4 × 16, 64 and 3 × 128 KiB, 96 KiB SRAM at 0x20000000, USART2 on PA2 and PA3 wired to the ST-LINK's virtual serial port, a 16 MHz internal oscillator, flash at 84 MHz needing two wait states at 3.3 V, APB1 at most 42 MHz.
- **Read from source** (`micro/targets/cortex-m55/`, `micro/targets/stm32n6570-dk/`): a device target is a toolchain file, a `device.cmake` that adds start-up, memory layout and the heap trap (MIC-15), and a device header for the runtime's cycle-counter timer. The CMSIS core headers are already pinned (`cmsis-core`); ST's STM32F4 device headers are not.
- **Read from source**, `STMicroelectronics/cmsis-device-f4` tag v2.6.12 (commit 8c79dcf2): `stm32f401xe.h`, `system_stm32f4xx.c` and the GCC start-up file, Apache-2.0.
- **Read from source** (`micro/tests/`): the host and simulator suite uses an 8 MiB arena for `run_model`, a 200 KiB link service buffer and the person-detection CNN; none of these fit 96 KiB of RAM, so the board needs a build of the suite whose buffers are sized to the board.
- **Measured** on the ESP32-S3 (specs/0112, ES3-17): arenas of 5,996 (MLP), 6,892 (LSTM), 10,396 (binary), 23,356 (encoder) and 0 (trees) bytes; person detection needs 87,116 bytes with the reference kernels and 125,804 with ESP-NN and a 300,568-byte file. The models other than person detection total about 186 KiB of flash.
- **Read from source**: the runtime's `micro_speech` example model (`micro_speech_quantized.tflite`, 18.4 KiB) is an int8 convolutional net, small enough to stand for the CNN family here.
- **Cited**: the ST-LINK/V2-1 programs a binary image copied to its mass-storage drive into the target's flash at 0x08000000 and resets the target, with no host tool (UM1724).

## Scope

In scope:
- The `stm32f401-nucleo` target: Cortex-M4F toolchain (`-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard`), CMSIS-NN kernels with the DSP extension, memory layout, start-up, 84 MHz clock from the internal oscillator, USART2 console at 115,200 baud, cycle-counter timer, the heap trap.
- ST's STM32F4 device headers, pinned and fetched like the tier's other items.
- A board build of the suite with buffers sized to the board, the person-detection test left out (below).
- The families image: each model signed on the build machine with `anet-sign micro-model`, embedded with its signature and the device key, verified, loaded, run 100 times and compared with the host.
- `run-stm32f401-suite`: build in the tier's build image with the network off, flash by copying the image to the ST-LINK drive, read the console until the exit marker.

Out of scope:
- Person detection: its arena (87,116 bytes with reference kernels) plus the firmware's own RAM does not fit 96 KiB. This is a physical limit of this part, recorded in the matrix as the CNN cell's ◐.
- Language models: 512 KiB of flash and 96 KiB of RAM hold no language model the tier has (Codon Story is 1 MiB of weights).
- Uploading models into flash slots over the link and `anet run` through the gateway (specs/0073): the next spec, once this board runs the tier.
- Updating the ST-LINK's own firmware.

## Requirements

| ID | Requirement |
|---|---|
| F4-1 | `micro/third-party.lock` SHALL pin `cmsis-device-f4` v2.6.12 by SHA-256, and `fetch-third-party` SHALL unpack only its `Include` and `Source/Templates` folders. |
| F4-2 | `micro/targets/stm32f401-nucleo` SHALL provide a toolchain file for the Cortex-M4F with the hard-float ABI and CMSIS-NN kernels, a memory layout for 512 KiB of flash and 96 KiB of RAM, start-up code that sets the clock to 84 MHz from the internal oscillator with two flash wait states before `main`, and the heap trap of MIC-15. |
| F4-3 | The board's console SHALL write to USART2 at 115,200 baud, 8N1, and the image SHALL wait for one byte on the console before it starts, so that a reader that opens the port after flashing misses nothing. |
| F4-4 | The board build of the suite SHALL run every test of the Cortex-M55 device suite except those that need more RAM than the board has, and SHALL name each test left out and the bytes it needs in its output. |
| F4-5 | WHEN the families image starts, it SHALL verify each embedded model's signature under the embedded device key (N6-3) before loading it, and SHALL refuse a model whose signature does not verify without reading its contents. |
| F4-6 | For each model it loads, the families image SHALL print a record holding the target `stm32f401-nucleo`, the kernel library, the precision, the model's SHA-256, its size, the arena bytes used, the verify and load time, and the median and worst time of 100 runs in microseconds, and the outputs of the first run. |
| F4-7 | `run-stm32f401-suite` SHALL compare the board's outputs with the host's: a network's int8 outputs within one step of `anet_micro_run` with reference kernels, a tree's sums before post-processing bit for bit, and its outputs within 4 units in the last place; IF any comparison fails, THEN it SHALL stop with the model and the values. |
| F4-8 | The families image SHALL carry one model whose signature was made over different bytes, and the board SHALL refuse it. |
| F4-9 | The build SHALL run in the tier's build image with the network off, and the image's map file SHALL show no symbol of the C library's heap allocator outside the trap. |
| F4-10 | specs/0080's matrix and its `AGENTS.md` copy SHALL record, in the "Cortex-M without NPU" row, the families that answered on the board and the spec number. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| F4-1 | `fetch-third-party --item cmsis-device-f4`; the unpacked folders. | Run 2026-12-03: downloaded, checked against SHA-256 8ce38285… and installed `Include/` and `Source/Templates/` only. |
| F4-2 | The image links; the map file places the vector table at 0x08000000 and data and stack in 0x20000000–0x20018000; the board prints `SystemCoreClock` as 84,000,000. | Run 2026-12-03: the map places `anet_vector_table` at 0x08000000, the 8 KiB stack at 0x20000000 and data and zeroed memory above it; the suite image is text 495,056, data 472, bss 96,928 bytes. The board prints "clock: pll from hsi, 84000000 Hz", read back from its clock registers, and its console is readable at 115,200 baud, which holds only with APB1 at 42 MHz. |
| F4-3 | The board run: output read from `/dev/cu.usbmodem1103` after the start byte. | Run 2026-12-03, NUCLEO-F401RE on macOS arm64: every run printed its first line only after the reader's start byte and ended with `__ANET_MICRO_RUNTIME_EXIT_CODE=0__`. |
| F4-4 | `run-stm32f401-suite --board /dev/cu.usbmodem1103`: every test passes, the left-out tests are named. | Run 2026-12-03: 22 of 22 passed with CMSIS-NN on the board; the load checks ran on the speech CNN (arena 11,652 bytes), and the subgraph test's stack high-water mark was 3,180 of 8,192 bytes. 12 tests were left out, each named with its need: the million-byte digest, the frame round trip (two 36,880-byte frames), seven link service tests (204,800-byte service buffer) and three person detection tests. The host suite still passes 59 of 59, and 48 of 48 when built with `ANET_MICRO_TEST_SMALL_RAM`. |
| F4-5, F4-8 | The board run: every signed model verifies; the altered one is refused with the signature failure. | Run 2026-12-03 with a key made by `anet-sign keygen`: all ten signed models verified and loaded; `mlp-altered` (the MLP's bytes with a signature made over the same file with its last byte changed) printed "refused mlp-altered: the model's signature does not verify" and was not loaded. |
| F4-6, F4-7 | `run-stm32f401-suite --families`: the table of sizes, arenas and latencies, with a chart; every comparison within bounds. | Run 2026-12-03: see the table below; every network's outputs equal the host's reference kernels (0 steps), and every tree's sums and outputs equal the fixtures bit for bit. |
| F4-9 | The build log with `--network none`; `nm` on the image. | Run 2026-12-03: every image was built by `docker run --network none` in `anet-micro-npu:0074-arm64` (GCC 15.2), and `arm-none-eabi-nm` found none of `malloc`, `free`, `calloc`, `realloc` or their reentrant forms defined in the suite or either families image. |
| F4-10 | Review of the two tables. | 2026-12-03: the row's "Antinet today" cell names the board, the families and this spec in specs/0080 and in `AGENTS.md`. |

F4-6 on the board (NUCLEO-F401RE, 84 MHz, CMSIS-NN; median and worst of 100 runs, times in microseconds):

| Model | Family | File bytes | Precision | Arena | Verify and load | Median | Worst | Against the host |
|---|---|---|---|---|---|---|---|---|
| mlp | MLP | 4,280 | int8 | 6,052 | 44,748 | 100 | 100 | equal |
| lstm | RNN | 5,760 | int8 | 7,604 | 49,295 | 2,424 | 2,424 | equal |
| binary | BNN | 39,080 | int8 | 9,012 | 134,929 | 8,779 | 8,779 | equal |
| encoder | Encoder | 53,544 | int8 | 22,516 | 204,484 | 56,307 | 56,307 | equal |
| micro_speech | CNN | 18,800 | int8 | 11,652 | 81,624 | 25,878 | 25,878 | equal |
| xgboost-classifier | Trees | 7,824 | f32 | none | 44,815 | 73 | 73 | 0 ulp, sums exact |
| lightgbm-regressor | Trees | 20,848 | f64 | none | 68,968 | 179 | 179 | 0 ulp, sums exact |
| lightgbm-random-forest | Trees | 11,232 | f64 | none | 50,429 | 155 | 155 | 0 ulp, sums exact |
| sklearn-random-forest-classifier | Trees | 28,672 | f64 | none | 82,661 | 211 | 211 | 0 ulp, sums exact |
| sklearn-hist-gradient-boosting-regressor | Trees | 15,480 | f64 | none | 58,794 | 181 | 181 | 0 ulp, sums exact |

The median equals the worst for every model: the image enables no interrupt, so nothing preempts a run. Verify and load is mostly the Ed25519 check, which grows with the file because it hashes the whole model.

## Design

- **Flashing through the ST-LINK drive.** Copying the `.bin` to `/Volumes/NOD_F401RE` programs and resets the board with no host tool, so nothing new is installed on the build machine. OpenOCD or probe-rs would add a debugger and a pinned dependency; they are the fallback if the drive refuses an image, and the choice is reversible.
- **Clock from the internal oscillator.** Older Nucleo boards do not feed the ST-LINK's 8 MHz clock to the target, so the internal 16 MHz oscillator through the PLL (M 16, N 336, P 4, Q 7) gives 84 MHz on every board revision.
- **Models embedded, not uploaded.** The first run puts the signed models in the image so that the board answers with no link code; the signature check is the same C code the link firmware uses, so the next spec only adds the slots and the link.
- **Kernels.** CMSIS-NN with the DSP extension is the kernel library Arm writes for the M4; the reference kernels stay as the comparison on the host.
- **Built for size, without the runtime's error texts.** At `-O3` the suite image is 880,072 bytes of code; at `-Os` it is 585,576, still over 512 KiB, of which 62 KiB are text strings, most of them the runtime's kernel error messages. The toolchain file therefore sets `ANET_MICRO_RUNTIME_STRIP_ERROR_STRINGS`, which brings the suite to 495,056 bytes. On this board a kernel's prepare failure is reported by its status, not its text; the tier's own refusals (model checks, signature, tree checks) keep their texts. Registering only the operators a site's models use would save more and is reversible later; it is not done because it would make the board refuse models the other targets load.
- **Two families images.** With every operator, 512 KiB holds the runtime and either the five networks (501,396 bytes) or the five tree files (458,604 bytes), not both, so `run-stm32f401-suite --families` builds, flashes and reads them one after the other, as the risks below foresaw.
- **The build image.** The NPU targets' image (`anet-micro-npu`, Arm GNU 15.2, native on arm64) is used because it builds here without emulation; its build moved to `micro/scripts/micro-arm-image.sh` so both runners share it.
- **Alternatives not chosen.** ST's HAL for the clock and UART: three registers each, so the HAL's 100+ KiB of sources would add code to review for no gain. Zephyr or Mbed as the board layer: the tier is bare metal on every other Cortex-M target.

## Risks and open questions

- The image size is not yet measured: the runtime, CMSIS-NN, Monocypher and about 186 KiB of models must fit 512 KiB of flash. If they do not, the families split into two images.
- The encoder's arena (23 KiB on the ESP32-S3) may differ on the M4 because CMSIS-NN asks for scratch buffers ESP-NN does not.
- ST-LINK firmware 0221 is from 2019; if the drive refuses an image, its firmware is updated with ST's updater, which the owner runs.

## Status log

| Date | Change |
|---|---|
| 2026-12-03 | Draft, written after identifying the board at hand as a NUCLEO-F401RE. |
| 2026-12-03 | Approved by Ibrahim Rayamah ("Approve and build"). |
| 2026-12-03 | Implemented: the suite and both families images ran on the NUCLEO-F401RE at hand. Found: the speech CNN's input made window by window scores the "yes" recording as "no" on host and board alike, because the preprocessor's noise estimate does not carry between fresh runs; recorded in TODO.md. |
