# 0112 Microcontroller tier: the Espressif ESP32-S3 on a physical board

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-1, HWC-2, HWC-3, HWC-4, HWC-5, HWC-8, HWC-10 and HWC-11 for a new ESP32-S3 row; specs/0076 FUP-1 for the kernels this target brings back; TODO.md "Microcontroller tier", item 0074 (physical boards) |
| Affects | `specs/0080-hardware-coverage/spec.md` and its copy in `AGENTS.md` (new row), `micro/third-party.lock` (ESP-NN), `micro/CMakeLists.txt` (`ANET_MICRO_KERNELS=esp_nn`), new `micro/runtime/anet_runtime/micro/kernels/esp_nn/`, `micro/src/stm32n6/model_signature.*` moved to `micro/src/model_signature.*`, new `micro/src/trees/`, new `micro/targets/esp32s3/`, new `micro/docker/esp32s3.Dockerfile`, new `micro/scripts/run-esp32s3-suite`, `micro/scripts/check-kernel-coverage`, new fuzz targets in `micro/fuzz/`, new `micro/tools/model-fixtures/`, `engine/crates/anet-trees` (the micro tree file), new `engine/crates/anet-micro-link`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-26 ("Approve, wave 1") |

## Problem and outcome

The ESP32-S3 is one of the cheapest microcontrollers with vector instructions for neural nets, and it sits in many retrofit sensor nodes, gateways and small machine add-ons on factory floors. A site with these boards can run no Antinet model on them today: the matrix has no row for them, and specs/0076 removed the runtime's Xtensa kernels because they needed Cadence's licensed compiler. Every micro-tier result so far comes from a simulator. No model has run on a physical microcontroller.

Outcome:
- `micro/` builds a firmware image for the ESP32-S3 with Espressif's open-source ESP-NN kernels and toolchain. The build uses pinned sources only and runs offline.
- On the board at hand, a tree ensemble, an MLP, a CNN, an LSTM, a binary net and a tiny encoder each load and answer. Flash, RAM and latency are recorded for each, and outputs match the host's reference kernels.
- The board loads only models whose Ed25519 signature verifies. It keeps the previous model for rollback, sends a record for every load and every answer, and has its radios left out of the image.

## Intent

Make the ESP32-S3 a micro-tier target that runs every model family it can hold, proven on a physical board, with signed models, rollback and no radio.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-26:**
  - The ESP32-S3 at hand is the next target, and the STM32 comes later.
  - Write this spec.
- **Measured on the board, 2026-11-26** (esptool 4.8.1, read only):
  - ESP32-S3 (QFN56), revision v0.2, 40 MHz crystal.
  - 8 MB PSRAM inside the package (eFuse `PSRAM_CAP` 8M, vendor AP_3v3).
  - 16 MB quad SPI flash (maker 0x68, device 0x4018).
  - Security eFuses unburned: `SECURE_BOOT_EN` false, `SPI_BOOT_CRYPT_CNT` 0, `DIS_DOWNLOAD_MODE` false, both JTAG disables false.
  - It enumerates as Espressif's USB serial and JTAG unit (303a:1001) in download mode. It shipped with a TinyUSB LED demo (303a:4001) that does not answer esptool's automatic reset.
- **Cited, read 2026-11-26:**
  - **ESP-NN** (`espressif/esp-nn`, Apache-2.0, 286 stars, Espressif's own):
    - v1.5.0, released 2026-11-11, tag commit `ace42ac7721119cd543fc40ffe719e601fa8f20f`.
    - ESP32-S3 SIMD assembly kernels for int8 convolution, depthwise convolution, fully connected, pooling, add, mul, softmax and others.
    - Dual-core mode is opt-in. v1.4.2 fixed ESP32-S3 pooling bugs.
    - It has no recurrent kernel.
  - **The ESP-NN glue** (`espressif/esp-tflite-micro`, Apache-2.0, 724 stars):
    - v1.4.3, commit `df8722334a80ceabc609c1e72968f417cd9437f1`.
    - It holds the kernel wrappers that call ESP-NN from the runtime's kernel interface: 14 sources and a header in `kernels/esp_nn/` (add, batch_matmul, conv, depthwise_conv, fully_connected, hard_swish, logistic, mul, pad, pooling, quantize, reduce, softmax, transpose, and the dual-core header).
  - **ESP-IDF** v6.1.1, released 2026-11-16, is the newest stable release. Its `tools/tools.json` pins:
    - toolchain `xtensa-esp-elf` esp-15.2.0_20251204 (GCC 15.2), for linux-amd64, linux-arm64 and macos-arm64, each with a SHA-256;
    - Espressif's QEMU `esp_develop_9.2.2_20260417`, whose release binaries include an `esp32s3` machine.
  - **emlearn** (MIT, 776 stars, release 0.21.1): the established library for tree ensembles on microcontrollers. Its `eml_trees` layout is flat node arrays (feature, threshold, left, right) with leaves for each class. Read in full on 2026-11-26 while implementing: thresholds and inputs are int16, a node tests only `<`, there is no missing-value branch or category list, and a prediction is a vote, a class-proportion mean or a regression mean. It cannot hold a gradient-boosted model, which sums leaf values, adds base scores and applies a sigmoid or softmax.
  - **Espressif advisory AR2025-004** (2025-05-22): the undocumented Bluetooth HCI debug commands reported as CVE-2025-27840 exist only on the original ESP32. For the S series, ESP-IDF added an API that keeps vendor HCI commands off by default.
- **Read from source:**
  - specs/0105 added the device-model signature (N6-3): Ed25519 over `"anet micro model v1\n"` followed by the model's SHA-512, made by `anet-sign micro-model`, and checked in C with Monocypher 4.0.2. The C check lives in `micro/src/stm32n6/` but nothing in it is specific to the STM32N6.
  - specs/0076 FUP-1 requires every kernel source under `micro/runtime/` to be compiled by a build. A target that brings a backend back brings its toolchain and its tests on a device.
  - `micro/` has no tree evaluator. `engine/crates/anet-trees` (specs/0081) loads `.trees` files through the tree library's C API.
  - The tree library's predictor (`engine/trees/src/predictor/predict.cc` and `postprocessor.cc`, read 2026-11-26) walks each tree from node 0. At each node, a missing input goes to the default child, a categorical node tests membership in its category list, and a numerical node compares the input with the threshold, in the threshold's type, by the node's operator (`<`, `<=`, `==`, `>`, `>=`). It adds each leaf's value or vector into the output for the tree's target and class, in tree order and in the input's type. It then divides by the tree count per output where the model averages, adds the base scores (stored as double), and applies one of ten named post-processors. Those use `exp`, `exp2`, `log1p` and `copysign`.
  - No spec yet covers signed device bundles (0072) or the device gateway in `anet-serve` (0073).

## Scope

In scope:
- The matrix row.
- ESP-NN pinned and fetched, with its runtime wrappers imported, renamed and compiled.
- The ESP-IDF build image and the `esp32s3` firmware target.
- The shared signature check.
- Two model slots with rollback.
- A framed serial protocol, its fuzz target and the host-side link crate.
- A tree evaluator with a validating loader, plus the `.trees` converter (ES3-16).
- Generated test models for each family.
- Runs on the board at hand.
- The threat model entry.

Out of scope:
- Taking device records into `anet`'s log, and confidence as `anet` reports it. Both belong to the device gateway (specs/0073), which reuses `anet-micro-link`.
- The hybrid Ed25519 and ML-DSA-65 bundle (specs/0072).
- Secure boot and flash encryption: they burn eFuses for good and are a site decision (ES3-15).
- Language models and vision-language models: see ES3-1.
- The ESP32-P4 and other Espressif chips, each of which needs its own row.
- The STM32 board (its own spec when connected).

## Requirements

| ID | Requirement |
|---|---|
| ES3-1 | The matrix of specs/0080 and its copy in `AGENTS.md` SHALL gain the row `MCU \| Espressif ESP32-S3 \| ✓ \| ✓ \| ◐ ≤ 8 MB PSRAM \| ◐ \| ◐ int8 ±1 \| ◐ tiny \| ✗ \| ✗ \| ✗ \| ✗ \| None \| 1`. The status log of specs/0080 SHALL record the language-model limit with figures: 8 MB PSRAM and 16 MB flash, against about 300 MB for a 0.5B model at 4 bits. TODO.md SHALL hold the wave-1 item that names the six families. The "Antinet today" cell SHALL change only under HWC-3. |
| ES3-2 | `micro/third-party.lock` SHALL pin ESP-NN v1.5.0 (commit `ace42ac7`) by archive SHA-256. `micro/docker/esp32s3.Dockerfile` SHALL pin its base by per-platform digest, and SHALL check by SHA-256 the ESP-IDF v6.1.1 release archive, the `xtensa-esp-elf` esp-15.2.0_20251204 toolchain for the host's architecture, and ESP-IDF's Python requirements from a hash-pinned constraints file. `micro/scripts/run-esp32s3-suite` SHALL build the firmware in that image with `--network none`. |
| ES3-3 | The 14 ESP-NN wrapper sources and the dual-core header of esp-tflite-micro v1.4.3 SHALL be imported into `micro/runtime/anet_runtime/micro/kernels/esp_nn/`. The import commit SHALL contain only renames under MIC-21, and later edits that fit our runtime revision SHALL be their own commits. WHERE `ANET_MICRO_KERNELS` is `esp_nn`, which only the `esp32s3` toolchain file sets, the build SHALL compile them with ESP-NN. Elsewhere `esp_nn` SHALL be refused. `check-kernel-coverage` SHALL include the `esp32s3` build and report every kernel source compiled. |
| ES3-4 | The `anet-micro` suite SHALL pass on the board with the `esp_nn` kernels and again with the reference kernels. It SHALL end with the result marker over USB serial. The person detection model's outputs SHALL be within one int8 step of the host's reference kernels on the same input. |
| ES3-5 | The `esp32s3` firmware SHALL link no Wi-Fi, Bluetooth, IEEE 802.15.4 or network-stack component. IF the linked image holds a symbol of those components, THEN `run-esp32s3-suite` SHALL fail and name the symbol. |
| ES3-6 | The C check of specs/0105 N6-3 SHALL move to `micro/src/model_signature.{h,c}` under target-neutral names, with the STM32N6 backend calling it and its tests unchanged. WHEN a model (a runtime model or a tree file) is written to a slot or found there at boot, the firmware SHALL accept it only if its signature verifies under the 32-byte device key built into the image. IF it does not verify, THEN no byte of it SHALL reach the runtime or the tree loader, and the firmware SHALL answer with the refusal. |
| ES3-7 | The firmware SHALL keep two model slots in flash. WHEN a model is written to the inactive slot and verifies (ES3-6), it SHALL become active and the earlier model SHALL stay in the other slot. WHEN rollback is asked, the firmware SHALL verify the other slot again and make it active only if it verifies. IF no slot verifies at boot, THEN the firmware SHALL serve no model and SHALL say so to every request. |
| ES3-8 | The firmware SHALL accept requests only as frames carrying a type, a sequence number, a length no larger than the request's limit, and a CRC-32. IF a frame is malformed, too long, out of sequence or fails its CRC, THEN the firmware SHALL answer with an error frame and change no state. A libFuzzer target SHALL pass arbitrary bytes to the frame parser and the request handlers on Linux with AddressSanitizer and UndefinedBehaviorSanitizer. |
| ES3-9 | WHEN a model loads or answers, the firmware SHALL send a record holding: the target `esp32s3`, the kernel library, the precision, the model's SHA-256, the slot, the arena bytes used, the latency in microseconds and, for an answer, the output tensors. |
| ES3-10 | Withdrawn on 2026-11-26, replaced by ES3-16: emlearn's layout cannot hold the models `anet-trees` runs (Context). Original text: `micro/src/trees/` SHALL evaluate tree ensembles in emlearn's node layout, cloned and renamed as Antinet's, behind a loader that checks the whole file before any prediction; the loader SHALL refuse a node index out of range, a child that does not come after its parent, a feature index beyond the input count, a depth over 64, a leaf class out of range, or a size that disagrees with the counts; `anet-trees` SHALL convert a `.trees` model into this file; the predictions SHALL equal those of `anet-trees` in f32 on the specs/0081 fixtures; the loader SHALL have its own fuzz target. |
| ES3-11 | Withdrawn on 2026-11-26, replaced by ES3-17, because the board's `expf` need not round as the host's does. Original text: as ES3-17, except that the tree's outputs SHALL equal the host's. |
| ES3-12 | The inference task SHALL run on one core at a priority set at build time, by default just above idle, and ESP-NN's dual-core mode SHALL be off unless the build enables it. IF one invoke runs longer than its build-time bound (default 30 s), THEN the task watchdog SHALL reset the board, and the next boot's record SHALL name the reset. |
| ES3-13 | `engine/crates/anet-micro-link` SHALL implement the host side of ES3-8 with four commands: `info`; `put <model> <signature>`, which writes to the inactive slot; `infer <input>`; and `rollback`. It SHALL refuse a device frame that breaks ES3-8 and return typed errors. Its binary SHALL take the serial port by path and open no other device. |
| ES3-14 | `security/threat-model.md` SHALL list three ways in, each with its control: the USB serial link (ES3-6, ES3-8), the model slots (ES3-6, ES3-7) and physical access to an ESP32-S3 without secure boot (ES3-15). It SHALL also record that the radios are left out (ES3-5). |
| ES3-15 | No script or build under `micro/` SHALL burn eFuses or enable secure boot or flash encryption. The firmware integration notes SHALL say that physical access to download mode can replace the firmware and its device key, and that secure boot V2 with flash encryption closes this at the cost of a one-way eFuse change made by the site. |
| ES3-16 | `micro/src/trees/` SHALL evaluate a tree ensemble with the arithmetic of the tree library's predictor (Context), ported to C without a heap, from a micro tree file. `anet-trees` SHALL write that file from a `.trees` model on the build machine. The loader SHALL check the whole file before any prediction, and IF any of the following holds, THEN it SHALL refuse the file with an error naming the check: a bad magic or version; a size that disagrees with the counts; a split feature beyond the feature count; a child that is not after its parent or is out of the tree's nodes; a leaf vector or category list outside its pool; a target or class beyond the model's counts; an unknown operator or post-processor; or a tree deeper than 64. On the host, the predictions SHALL equal those of `anet-trees` in f32, bit for bit, on the five specs/0081 fixtures. The loader SHALL have its own fuzz target. |
| ES3-17 | `micro/tools/model-fixtures` SHALL pin its Python environment and generate an MLP, an LSTM, a binary net (int8 weights limited to ±1) and a two-layer transformer encoder, with seeds fixed, so that a second run reproduces each file byte for byte. On the board, these four, the person detection CNN and the five tree fixtures converted by ES3-16 SHALL each load from a signed slot and answer. The flash size, internal-RAM and PSRAM arena bytes, and median and worst latency over 100 runs SHALL be recorded for each. The networks' outputs SHALL be within one int8 step of the host's reference kernels. A tree's sums before post-processing SHALL equal the host's, and its outputs SHALL be within 4 units in the last place of the host's. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| ES3-1 | Review of specs/0080, `AGENTS.md` and TODO.md. | Owed. |
| ES3-2 | `fetch-third-party --item esp-nn`; the image built natively on arm64; the firmware built with `--network none`; a changed hash refused. | Owed. |
| ES3-3 | The import commit's diff shows only renames; `check-names` over `micro/`; `check-kernel-coverage` over the host, Cortex-M55, compression and `esp32s3` builds; configuring `esp_nn` without the toolchain file is refused. | Owed. |
| ES3-4 | `run-esp32s3-suite --board /dev/cu.usbmodem101`, both kernel libraries. | Owed. |
| ES3-5 | `nm` over the linked image for the radio and network components' symbols; a planted `esp_wifi_init` reference fails the check. | Owed. |
| ES3-6 | Host tests and the STM32N6 suite unchanged after the move. On the board: a signed model loads; an unsigned model, a model with one byte changed and a model signed by another key are each refused before loading. | Owed. |
| ES3-7 | On the board: put A, put B, rollback to A, a planted corrupt slot refused on rollback, and a board with both slots erased answering "no model". | Owed. |
| ES3-8 | Host unit tests for each refusal; the fuzz run with its time and executions recorded; on the board, a corrupt frame answered with an error frame and the state unchanged. | Owed. |
| ES3-9 | Records captured from the board runs of ES3-11. | Owed. |
| ES3-10, ES3-11 | Withdrawn. | |
| ES3-16 | Host tests against the five specs/0081 fixtures; a planted file for each refusal; a fuzz run. | Owed. |
| ES3-17 | Two runs of `uv run --locked` reproduce the files; the board table of sizes, arenas and latencies, with a chart. | Owed. |
| ES3-12 | On the board: a planted model with a WHILE loop that never ends triggers the watchdog reset, and the next boot names it. | Owed. |
| ES3-13 | `cargo test -p anet-micro-link`; the board runs of ES3-6 to ES3-11 driven through it; `cargo test --workspace` with every test setting in place, because a crate is added. | Owed. |
| ES3-14, ES3-15 | Review; `grep` for `espefuse`, `burn_` and the secure-boot settings under `micro/`. | Owed. |

## Design

**ESP-IDF as the platform, fetched rather than imported.**
- The ESP32-S3 needs its second-stage bootloader, cache and MMU set-up, PSRAM start-up and the USB serial and JTAG driver before `main`. ESP-IDF is the only maintained source of these.
- The firmware is an ESP-IDF project in `micro/targets/esp32s3/` that links `anet-micro` as a library, the way the STM32N6 target links ST's HAL.
- ESP-IDF is pinned by archive digest and built in the image like ST's runtime, never renamed, so taking its security fixes stays a version bump.

**ESP-NN fetched; its glue imported.**
- ESP-NN is a kernel library like CMSIS-NN, so it is fetched by digest.
- The wrappers that bind it to the runtime's kernel interface are runtime code, so they enter `micro/runtime/` renamed, as the CMSIS-NN wrappers did.
- They target esp-tflite-micro's runtime revision, not ours. The edits that fit them to our revision are separate commits, as MIC-20 asks.
- Recurrent kernels have no ESP-NN version and run on the reference kernels. That is the reason RNN is ◐.

**Signed slots, mapped not copied.**
- A slot is a flash partition mapped into the data address space, so a model up to the slot size runs without a RAM copy, and PSRAM stays free for the arena.
- The firmware is the only writer to the slots. A writer that bypasses it needs download mode, meaning physical access, which ES3-15 covers.
- The partition table for 16 MB of flash holds a 2 MB app, two 6 MB model slots and a small state record.
- The board keeps one earlier model. Every earlier version, as HWC-4 asks, stays in `anet`'s model store on the host, which can put any of them back through `put`.

**Records, not a log.** The device has no secure clock and no store for a tamper-evident log, so it sends records and `anet` writes the log (specs/0073). Until then, `anet-micro-link` prints the records, and the evidence keeps them.

**Trees through the engine's own predictor.** Trees are ✓ on every microcontroller, and the micro runtime has no tree operator. The source to clone is the tree library already in `engine/trees`, whose predictor `anet-trees` runs on computers. Its arithmetic is ported to C over a flat file, so a model answers the same on a board as on a server. emlearn's layout was the first choice and was dropped when it was read in full (ES3-10). The loader is new, because the file arrives from outside. Children are stored as absolute indices that must come after their parent, so every walk ends.

**Binary nets as int8.** No ESP32-S3 kernel packs 1-bit weights. A binary net with ±1 weights runs as int8 and gives exact answers, but none of the size or speed gain, which is why it is ◐.

**Alternatives considered:**
- *Bare metal without ESP-IDF.* Rejected: bootloader, cache, PSRAM and USB bring-up would be ours to maintain, with no security fixes from upstream.
- *Espressif's QEMU instead of the board.* Rejected for evidence: whether it models the S3's SIMD instructions is not settled (Risks), and the board is at hand. It stays the candidate for a CI run without a board.
- *Writing models with esptool.* Rejected: it needs download mode, which skips the firmware's signature check and its slot state.
- *A Python host tool.* Rejected: the gateway of specs/0073 is Rust in `anet-serve`, and `anet-micro-link` is the piece it reuses.
- *Turning on secure boot on this board.* Rejected here: it is irreversible and a site decision (ES3-15).

**Reversible:**
- The target is a folder.
- The slot layout is a partition table, read from the image.
- The detached signature gives way to specs/0072's bundles.

## Risks and open questions

- **Supply chain and wave:** Espressif is a Shanghai company and is not on the US Entity List. Ibrahim Rayamah decided on 2026-11-26 that the row is wave 1 with no factory-only limit. Leaving Bluetooth out (ES3-5) removes the HCI concern of AR2025-004.
- **QEMU and SIMD:** whether `esp_develop_9.2.2` executes the S3's vector instructions is unknown.
- **Wrapper drift:** the esp-tflite-micro wrappers may call runtime internals that changed between its revision and `9611ed2e`. The size of those edits shows up only at import.
- **PSRAM speed:** a CNN whose arena spills to PSRAM runs slower than one in internal SRAM. ES3-11 records both, and the matrix mark says so.
- **Other ESP32-S3 boards:** variants with less flash, or no PSRAM, need another partition table. Only the N16R8 layout is in scope.

## Status log

- 2026-11-26: Drafted after reading the board at hand (ES3 context) and the current releases of ESP-IDF, ESP-NN, esp-tflite-micro, Espressif's toolchain and QEMU, and emlearn.
- 2026-11-26: Approved by Ibrahim Rayamah as written, wave 1 with no factory-only limit.
- 2026-11-26: While implementing, under Ibrahim Rayamah's instruction of that day to start and complete the work: ES3-10 was withdrawn for ES3-16, because emlearn's layout cannot hold gradient-boosted or multi-output models and compares in int16. ES3-11 was withdrawn for ES3-17, because a tree's post-processor calls the board's `expf`, which need not round as the host's does.
