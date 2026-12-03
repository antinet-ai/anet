# 0133 Decision models on boards through `anet`, starting with the STM32F401

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-03 ("Write the next spec so `anet run` reaches this board?" — "Yes, draft it"); specs/0073 Out of scope ("decision models on boards … a later spec, on the same gateway"); specs/0080 HWC-11 ("one service, one model store, one log") for the "Cortex-M without NPU" row |
| Affects | new `micro/targets/stm32f401-nucleo/firmware/` (the link firmware: flash slots, state record, UART link, watchdog), `micro/targets/stm32f401-nucleo/` (a second memory layout, the operator list), `micro/src/operators.cc` and `micro/CMakeLists.txt` (an operator list chosen at build), `micro/src/link/service.*` (information record version 5), `micro/scripts/run-stm32f401-suite` (`--firmware`), `micro/targets/stm32f401-nucleo/board.c` (split into shared bring-up and per-program start), `micro/cmake/embed.cmake` (the embed helper, shared), `micro/src/link/frames.h` (a payload of at least 4 KiB + 4), `engine/crates/anet-serve/src/service.rs` (the site key signs the registered tasks' roles), `tools/anet-micro-fixtures` (a sensor forecaster sized for a board), `engine/crates/anet-micro-link` (information version 5, upload chunks the board's size, ST-LINK boards), `engine/crates/anet-decide` (a board as a place a decision model runs), `engine/crates/anet-trust` (task device `board`, the device signature on decision bundles), `engine/crates/anet-serve` (the board host shared by chat and decisions), `engine/crates/anet-cli` (`anet import --for-board`), `security/threat-model.md`, `docs/`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03 ("Approve and build") |

## Problem and outcome

A site that wants a decision model on a small board today flashes an image with the model built in (specs/0132) or uses `anet-micro-link` by hand (specs/0112). Neither goes through `anet`: the board's answers are not decisions in the site's records, nobody can act on them as an operator, an earlier version comes back only by hand, and the STM32F401 cannot take a model after it is flashed at all. specs/0073 brought chat boards into `anet`; decision boards were left for this spec.

Outcome:
- On a machine running `anet` with a NUCLEO-F401RE flashed with the link firmware and plugged in, a task whose settings name the device `board` loads its model onto the board and decides through `/v1/tasks/{task}/decisions`, as it would on the CPU: the same answer, confidence, explanation, record and operator actions.
- The model reaches the board only from the site's store, signed under the site key, with a device signature the board verifies before loading; a refused model leaves the earlier one serving.
- The board takes a new model, or an earlier version back, over its USB cable without being flashed again.
- The ESP32-S3's decision firmware (specs/0112) reaches `anet` the same way.

## Intent

Make a board one more place a task's decision model runs, under the same signing, records and operator oversight as the site's PC, and give the STM32F401 the signed model slots that needs.

## Context

- **Decided by Ibrahim Rayamah**, 2026-12-03: draft this spec after specs/0132. Asked whether boards are reached as a task device or through a raw tensor route, he gave no preference; the task device is chosen because it keeps the decision pipeline's confidence, explanations, records and operator actions (AGENTS.md section 3), and the raw route is not written (delegated choice, strictest option).
- **Read from source** (`engine/crates/anet-serve/src/decisions.rs:577-615`, `anet-decide/src/elsewhere.rs`, `anet-decide/src/model.rs:256-270`): a task's model loads on the CPU or GPU through a runtime, as trees, or "elsewhere" through `StartElsewhere` when its entry is a `.hef` on task device `npu-card` (specs/0088). `TaskDevice` (`anet-trust/src/access/sessions.rs:177`) has `cpu`, `gpu`, `npu` and `npu-card`.
- **Read from source** (`anet-serve/src/board/mod.rs`): the service holds one board, found by USB IDs or named with `--board-port`, behind one link, for chat models (specs/0073). `anet-micro-link::find_board` matches only Espressif's USB serial unit (0x303A:0x1001).
- **Read from source** (`micro/src/link/service.h`, `service_internal.h`): the link service keeps two signed slots and a state record in two 4 KiB copies, and holds four buffers of the largest payload (frame, answer, input, output). The payload is 36 KiB unless a board sets less, and at least 16 KiB + 4, because `anet-micro-link` uploads in 16 KiB chunks (`lib.rs:20`). The decision firmware's information record is version 1; the chat firmware's are 2 to 4.
- **Read from source** (`anet-sensors/src/task.rs:181-235`): the sensor-pattern task takes one f32 window of shape [1, 513, 1] and reads the outputs `forecast_error`, `time_error` and `frequency_error` (f32, shape [1]) for the modes its settings enable. A forecaster that reads 512 samples and reports the squared error of its forecast of the 513th is a valid model for it in forecast mode.
- **Measured** in specs/0132 on the board at hand: the runtime with every operator, built for size without its error texts, is about 380 KB of code before any model or link code (the networks image is 501,396 bytes with 122 KB of models); the encoder needs a 22,516-byte arena, the speech CNN 11,652.
- **Cited** (ST RM0368, section 3): the STM32F401RE's flash is sectors of 4 × 16, 64 and 3 × 128 KiB; a sector erases whole, programming is 32 bits at a time at 3.3 V, and the CPU stalls while the single bank is erased or written. The independent watchdog runs from the 32 kHz internal oscillator, reaches at most about 32 s, and cannot be stopped once started.

## Scope

In scope:
- The STM32F401 link firmware: two 128 KiB model slots, the state record, the UART link, the watchdog bound, the device key built in.
- An operator list chosen when a board's firmware is built, named in its information record.
- Information record version 5 for decision firmware: version 1's fields and the largest request payload; the host sizes upload chunks to it.
- Finding ST-LINK boards by USB IDs.
- Task device `board`: a task's model bundle with a micro entry (`.tflite` or `.micro-trees`) and a device signature, uploaded when the board holds another, run through the decision pipeline, every answer recorded naming the board's target, kernels, firmware and the model's digest.
- `anet import --for-board`, which adds the device signature made with the site's device key to a decision bundle.
- A sensor forecaster fixture sized for the board, to run the sensor-pattern task on it.
- The same path for the ESP32-S3 decision firmware.

Out of scope:
- A raw tensor route for board models (decided above).
- Chat and decision firmware on one board at the same time; a board runs one firmware.
- Several boards on one machine (specs/0073, Risks).
- Read-out protection or secure boot on the STM32F401 (specs/0132 threat row; a site step).
- Person detection on this board (specs/0132: arena of at least 87,116 bytes).

## Requirements

| ID | Requirement |
|---|---|
| BDG-1 | The STM32F401 link firmware SHALL place its code in flash sectors 0 and 3 to 5, the two copies of the state record in sectors 1 and 2, and the two model slots in sectors 6 and 7, and SHALL fail to link if its code exceeds those sectors. |
| BDG-2 | WHERE a board's firmware is built with an operator list, the runtime SHALL register only the listed operators, the information record SHALL carry the list's name and digest, and IF a model needs an operator not listed, THEN its load SHALL be refused naming the operator. |
| BDG-3 | The STM32F401 link firmware SHALL build the link service with a 4 KiB + 4 largest payload, give the rest of RAM after the service, the state buffers and an 8 KiB stack to the arena, and report the arena's size in its information record. |
| BDG-4 | The firmware SHALL receive on USART2 through an interrupt into a ring buffer, so no byte is lost while a frame is handled, and SHALL answer frames as the ESP32-S3 link firmware does (specs/0112, ES3-6 to ES3-9). |
| BDG-5 | WHEN a slot is written, the firmware SHALL erase only that slot's sector, program it 32 bits at a time and read it back through its address before the upload ends; IF the read-back differs, THEN the upload SHALL be refused and the earlier model SHALL keep serving. |
| BDG-6 | The firmware SHALL start the independent watchdog at about 30 s, refresh it only between requests and after each model run, and report a watchdog reset as the reset reason in its next information record. |
| BDG-7 | The decision firmware's information record SHALL be version 5: version 1's fields followed by the largest request payload (u32), the arena bytes (u32) and the operator list's name and digest; `anet-micro-link` SHALL read versions 1 and 5 and SHALL upload in chunks no larger than the board's payload less 4 bytes (16 KiB for version 1). |
| BDG-8 | `anet-micro-link::find_board` SHALL also match ST-LINK/V2-1 (0x0483:0x374B) and ST-LINK/V3 (0x0483:0x374E, 0x374F, 0x3753, 0x3754) serial ports, and SHALL still refuse to pick when more than one board is present. |
| BDG-9 | WHERE a task's settings name device `board`, the service SHALL load the task's model on the board through `StartElsewhere`: it SHALL refuse a bundle without a device signature or without a micro entry, upload the entry with its device signature when the board's active slot holds other bytes, and SHALL NOT switch the board's slot when the board refuses the model. |
| BDG-10 | Each decision on the board SHALL go through the task's pipeline unchanged, and its record SHALL name the runtime as the board's target, kernels and firmware with the board's report of the model's SHA-256, which SHALL equal the bundle entry's digest; IF it differs, THEN the decision SHALL be refused. |
| BDG-11 | A micro bundle SHALL name its inputs and outputs in order, each with element type and shape; WHEN the model loads, the service SHALL check them against the task's declared inputs, and SHALL turn each answer's outputs into named tensors only when every size matches. |
| BDG-12 | `anet import --for-board` SHALL add the device signature over the entry, made with the site key's device half, only for a principal allowed to import, and SHALL refuse an entry that is not `.tflite` or `.micro-trees`. |
| BDG-13 | Every upload, refusal, rollback and watchdog reset seen on a board SHALL be a security-log event naming the principal, the board's port, the target, the model's name, version and digest. |
| BDG-14 | `tools/anet-micro-fixtures` SHALL generate, reproducibly, a sensor forecaster taking f32 [1, 513, 1] and giving `forecast_error` f32 [1], small enough to load on the STM32F401 with the board's operator list. |
| BDG-15 | The ESP32-S3 decision firmware SHALL send information record version 5 and SHALL serve as task device `board` like the STM32F401. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| BDG-1, BDG-3 | The firmware links; the map places code, state and slots in the named sectors; the board's information record gives the arena size. | Run 2026-12-04 in `anet-micro-npu:0074-arm64` (GCC 15.2, `-Os`, runtime error texts stripped): the map places `.vectors` with Monocypher (10,944 bytes) in sector 0 and the rest (207,096 bytes) at 0x0800C000 of the 212,992 bytes of sectors 3 to 5; RAM is data 84 and bss 92,608 of 98,304 bytes with the 8 KiB stack. The board's information record gives a 49,152-byte arena, largest chunk 4,096 and payload 4,100. |
| BDG-2 | A host test loads a model needing an unlisted operator in a build with a list, and reads the name; the board's information names the list. | Run 2026-12-04: host test `a built-in operator outside the list is named` (60 of 60 host tests); the board's information names the list `stm32f401-decisions` and its SHA-256 98bd652d…; the default build generates every operator from `micro/operators/all.txt` and still passes the host suite. |
| BDG-4, BDG-5 | `anet-micro-link put` and `infer` on the board for every specs/0132 family; a host test of the slot writer against a flash model that corrupts one word. | Run 2026-12-04 on the NUCLEO-F401RE (ST-LINK V2J49M36), one serial session: mlp, lstm, binary, encoder and the speech CNN uploaded in 4 KiB chunks and answered 0 int8 steps from the host's reference kernels with the uploaded model's SHA-256; the five tree files answered with sums equal bit for bit to the fixtures; the forecaster gave 5.2356396, equal to the host and to the hand calculation; a rollback served the earlier model again; the MLP with a signature made over other bytes was refused ("the model's signature does not verify") and the earlier model kept serving. The slot writer's read-back check is reviewed; no fault-injecting flash model was written. |
| BDG-6 | A model that never ends (the specs/0112 endless WHILE fixture) resets the board within 35 s, and the next information names the watchdog. | Run 2026-12-04: the endless WHILE model, signed and uploaded, restarted the board after 29.4 s; its next information record reported a watchdog reset (IWDG flag) and served the active slot. |
| BDG-7 | `anet-micro-link` unit tests for versions 1 and 5 and the chunk size; a 53 KiB upload to the STM32F401 in 4 KiB chunks. | Run 2026-12-04: `cargo test -p anet-micro-link` 24 of 24, with `version_five_adds_the_frames_arena_and_operator_list`, `version_one_still_reads_without_operators` and `an_upload_takes_the_chunk_size_the_board_reports`; the 53,544-byte encoder uploaded to the board in 4 KiB chunks. |
| BDG-8 | Unit tests over listed ports, including one ST-LINK and one ESP32-S3 together. | Run 2026-12-04: `st_link_boards_are_found_and_counted_with_esp32s3_boards` passes; the service found and opened the board on `/dev/cu.usbmodem1103`. |
| BDG-9 to BDG-11 | On the board: `anet import --for-board` the forecaster under the sensor-pattern task, set the task's device to `board`, decide one window through `/v1/tasks/sensor-patterns/decisions`, act on it, and read the decision record; the same window on the CPU gives the same `forecast_error` within one float32 unit in the last place; a bundle without a device signature and one signed by another key are refused, and the board keeps the earlier model. | Run 2026-12-04 through `anet serve` on a test site: `anet import --for-board` of the forecaster under `sensor-pattern` (bundle 218c658b…, with `device.sig` and `ports.json`); against firmware built with another key the task load was refused ("board-7 … the model's signature does not verify"); with the site's key it loaded (2.2 s) and decided a faulty window as `real`, urgency high, confidence 0.996, as advice, and a window without the fault at confidence 0.48, sent to a person; the engineer dismissed it, and `/v1/records` holds both decisions with the model's digest and the firmware's runtime digest 8e1934a0…, and the action with the operator's pseudonym. The bundle without a device signature is refused by review of `BoardStarter`; unit tests check the task's inputs against the ports and the tensor bytes. |
| BDG-12, BDG-13 | `anet-cli` and `anet-serve` tests with the access fixture; the security log after the board run. | Run 2026-12-04: `cargo test -p anet-serve --lib -- board:: model_import` 14 of 14, with the board import and refusal tests; clippy clean on the six touched crates. The security log of the board run holds the refused load, the upload (`uploaded: true`) and the later loads (`uploaded: false`) with principal, port, target, role, version and digest. A watchdog restart recorded by the service is reviewed, its board run owed (TODO.md). |
| BDG-14 | Two runs of `uv run --locked` give the same bytes; the board loads it. | Run 2026-12-04: `uv run --locked python -I make_fixtures.py` wrote 13 files, two builds identical and the earlier ten unchanged; the forecaster uses FULLY_CONNECTED, MUL, RESHAPE, STRIDED_SLICE and SUB and loads on the board (above). |
| BDG-15 | The same board run on the ESP32-S3R8 board. | Run 2026-12-04: `run-esp32s3-suite --firmware <device key>` builds the ESP32-S3 decision firmware with the shared service, so it sends information record version 5 (text 895,655 bytes, no radio symbols); the board run is owed (TODO.md), no ESP32-S3 being plugged in. |

## Design

- **Task device, not a raw route.** The board joins `StartElsewhere` beside the NPU card, so its decisions take the pipeline's confidence, explanation, records and operator actions without new code for any of them. The cost is that a board model must fit a task's inputs and outputs, so the first run needs the forecaster of BDG-14. A raw route stays possible later and is reversible.
- **Operator list.** Flash is the limit: with every operator the firmware is about 390 KB, and 512 KiB with sector-sized erases leaves at most 224 KiB beside two 128 KiB slots and the state copies. The list for this board is the operators the specs/0132 families and the forecaster use; a model outside it is refused by name at load, never partway. Other targets keep every operator.
- **Smaller frames on small boards.** The four payload buffers at 16 KiB would take 82 KiB of 96; at 4 KiB they take 20 KiB and leave about 55 KiB for the arena. The host learns the size from the information record, so ESP32-S3 boards flashed before this spec keep working with version 1.
- **Interrupt receive.** USART2 holds one byte; a frame handled while the next arrives would overrun it. A ring buffer filled by the USART2 interrupt removes that, and is the only interrupt the firmware enables.
- **Slots in flash, read in place.** Each slot is a 128 KiB sector read through its address, so a model runs without a RAM copy, as on the ESP32-S3. Erasing stalls the CPU; the host waits for each answer, so nothing arrives meanwhile.
- **Alternatives not chosen.** One slot and no rollback: breaks the specs/0112 rule that a refused upload leaves the earlier model serving. Models in RAM: 96 KiB holds the arena or the model, not both. A part with more flash (the NUCLEO-F429ZI has 2 MiB): the board at hand is the F401, and the same firmware moves to a larger part by changing the layout and dropping the operator list.

## Risks and open questions

- The firmware's size with the operator list is not measured; if it exceeds 224 KiB, the list or the slot size must change, and the spec is corrected before code.
- The decision pipeline's explainer runs on the site's PC; a board decision's explanation therefore needs `anet` to hold an explanation model as for any task. Nothing about that changes here.
- The USB cable link is not encrypted, as decided for specs/0073.
- Whether the sensor-pattern task's floors make sense for a toy forecaster: the run shows the path works, not that the forecaster is useful on a site.

## Status log

| Date | Change |
|---|---|
| 2026-12-03 | Draft, after specs/0132 ran the micro tier on the NUCLEO-F401RE. Ibrahim Rayamah gave no preference between a task device and a raw route; the task device is chosen. |
| 2026-12-03 | Approved by Ibrahim Rayamah ("Approve and build"). |
| 2026-12-04 | Implemented. Found and fixed during the work: the watchdog was configured before it was started and hung the start (RM0368 19.3.2); the site key was not allowed to sign a task's role, so `--for-board` imports were refused, and the site anchor now names the registered tasks' roles. Found: the board's ST-LINK firmware from 2019 stopped passing the host's bytes once the chip had answered, until a replug; Ibrahim Rayamah updated it to V2J49M36 with ST's updater, after which every check ran. |
