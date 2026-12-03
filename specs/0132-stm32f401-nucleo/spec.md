# 0132 Microcontroller tier: the micro tier on an STM32F401 Nucleo board

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-12-03 ("stm32 connected … first lets test anet on it"); specs/0080 HWC-1, HWC-2, HWC-3, HWC-4 and HWC-11 for the "Cortex-M without NPU" row |
| Affects | new `micro/targets/stm32f401-nucleo/` (toolchain, memory layout, start-up, clock, console, timer), `micro/third-party.lock` (ST's STM32F4 device headers), new `micro/scripts/run-stm32f401-suite`, `micro/tests/` (a board build of the suite sized to 96 KiB of RAM, and the families embedded as signed images), specs/0080's matrix and its `AGENTS.md` copy (the "Cortex-M without NPU" row's "Antinet today" cell), `security/threat-model.md` (a board flashed through the debugger's drive), `TODO.md` |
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
| F4-1 | `fetch-third-party --item cmsis-device-f4`; the unpacked folders. | Owed |
| F4-2 | The image links; the map file places the vector table at 0x08000000 and data and stack in 0x20000000–0x20018000; the board prints `SystemCoreClock` as 84,000,000. | Owed |
| F4-3 | The board run: output read from `/dev/cu.usbmodem1103` after the start byte. | Owed |
| F4-4 | `run-stm32f401-suite --board /dev/cu.usbmodem1103`: every test passes, the left-out tests are named. | Owed |
| F4-5, F4-8 | The board run: every signed model verifies; the altered one is refused with the signature failure. | Owed |
| F4-6, F4-7 | `run-stm32f401-suite --families`: the table of sizes, arenas and latencies, with a chart; every comparison within bounds. | Owed |
| F4-9 | The build log with `--network none`; `nm` on the image. | Owed |
| F4-10 | Review of the two tables. | Owed |

## Design

- **Flashing through the ST-LINK drive.** Copying the `.bin` to `/Volumes/NOD_F401RE` programs and resets the board with no host tool, so nothing new is installed on the build machine. OpenOCD or probe-rs would add a debugger and a pinned dependency; they are the fallback if the drive refuses an image, and the choice is reversible.
- **Clock from the internal oscillator.** Older Nucleo boards do not feed the ST-LINK's 8 MHz clock to the target, so the internal 16 MHz oscillator through the PLL (M 16, N 336, P 4, Q 7) gives 84 MHz on every board revision.
- **Models embedded, not uploaded.** The first run puts the signed models in the image so that the board answers with no link code; the signature check is the same C code the link firmware uses, so the next spec only adds the slots and the link.
- **Kernels.** CMSIS-NN with the DSP extension is the kernel library Arm writes for the M4; the reference kernels stay as the comparison on the host.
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
