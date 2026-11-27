# 0115 ESP32-S3: the chat's 2-bit matrix work on the SIMD unit

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0113 ES3C-10 (the same replies, made faster) |
| Affects | `micro/targets/esp32s3/chat/runtime/` (a 2-bit SIMD kernel in assembly, the activation layout it reads, the choice between it and the table kernel), `micro/targets/esp32s3/chat/firmware/` (the dual-core split, a bandwidth probe and a kernel self-test), `micro/targets/esp32s3/chat/tests/`, `micro/targets/esp32s3/chat/model-card.md` (the speed line), `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-27 |

## Problem and outcome

Antinet Codon Beta answers on the ESP32-S3 at 2.35 to 2.50 tokens/s. A sentence of twenty words takes about ten seconds to appear, which is slow enough that a person at a machine stops reading it as a conversation. Nearly all of a token's time goes to multiplying 2-bit weight matrices by the activation vector, and that work runs on the scalar core one table lookup per four weights, while the chip's SIMD unit, which does sixteen 8-bit multiply-adds per instruction, sits idle for it.

Outcome: on the same 10 prompts the board writes at least 3.0 tokens/s, and every reply is byte-for-byte what it is today on the board and on the host build. If the bandwidth probe (SMV-1) shows the board cannot read the weights fast enough for 3.0 tokens/s whatever the kernel does, the work stops there and the measured ceiling is reported instead.

## Intent

Run the chat model's 2-bit matrix-vector products on the ESP32-S3's SIMD unit, with exactly the same integer sums, so the board answers faster and says the same thing.

## Context

- **Measured, specs/0113 ES3C-10 (2026-11-28):** 2.32 to 2.50 tokens/s on the 10 parity prompts; host and board replies identical, 10 of 10.
- **Read from source (`anet_chat_kernels.c`):** Q2 matrices run through a table kernel: per activation vector a 512-byte table per four weights is built (96 KiB of internal RAM for the 768-wide feed-forward input), then each weight byte costs one `extui`, one `addx8`, one `l16si` and one `add`, about one instruction per weight. The SIMD unit is used only in the attention scores (`anet_chat.c`).
- **Read from source (`model-config.json`, the pack loader):** every matrix of Codon Beta is Q2 (2-bit codes c in 0..3, weight 2c−3, per-row float scale). Rows are 576 or 768 columns wide, so every row is 144 or 192 bytes, a multiple of 16; rows start 64-byte aligned.
- **Cited (ESP32-S3 Technical Reference Manual, PIE chapter):** eight 128-bit Q registers; `ee.vld.128.ip` loads 16 aligned bytes and post-increments; `ee.vsr.32` shifts each 32-bit lane right by SAR; `ee.andq` masks; `ee.vmulas.s8.accx` multiplies sixteen signed byte pairs and adds them into the 40-bit ACCX accumulator, exactly; `ee.vmulas.s8.accx.ld.ip` also loads the next operand in the same instruction.
- **Read from source (existing open-source ESP32-S3 kernels):** a published 4-bit dot-product kernel unpacks 16 packed bytes with one `ee.vsr.32` and two `ee.andq`, then feeds them straight to `ee.vmulas.s8.accx`; a published int8 dot product pipelines its loads into `ee.vmulas.s8.accx.ld.ip`. The 2-bit case is the same loop with three shifts by 2 and four masks with `0x03`.
- **Read from source (`anet_chat.c`):** the attention's SIMD code already relies on ESP-IDF v6.1 saving each task's PIE registers on a context switch and on one chat task per core.
- **Measured by SMV-1 (2026-11-27), replacing an estimate made before it:** each token reads 5,971,968 matrix bytes from PSRAM and 7,520,256 from flash (the output layer and about 4 MB of layer matrices that do not fit beside the KV cache in 8 MB of PSRAM). The cheapest possible read loop reaches 89.6 to 91.2 MB/s from PSRAM (the same on one core and on two) and 32.4 MB/s from flash, so reading every weight once takes 298 ms: a ceiling of 3.34 tokens/s before any other work.

## Scope

In:
- A bandwidth probe on the board: the time to read the model's PSRAM core and its flash-resident part with the cheapest possible loop, so the speed ceiling is known.
- A 2-bit SIMD matrix-vector kernel in Xtensa assembly, copied from the open-source ESP32-S3 dot-product kernels above, stripped and edited for 2-bit codes, in our runtime under our names.
- The activation layout it reads, built once per activation vector in place of the Q2 table.
- The choice: Q2 matrices whose rows are a multiple of 16 bytes use the SIMD kernel on the board; other Q2 rows and every ternary matrix keep the table kernel.
- A kernel self-test on the board against `anet_chat_matvec_naive`, and the speed figures with a chart.

Out:
- Ternary (T158) matrices: five weights per byte in base 3 cannot be unpacked by shifts; no Codon model uses them.
- Changing the model file or its format.
- Raising the PSRAM or flash clock (120 MHz modes): a separate change with its own stability evidence.
- The prompt-reading and start times (specs/0114).

## Requirements

| ID | Requirement |
|---|---|
| SMV-1 | WHEN the bandwidth probe runs on the board, the firmware SHALL report the bytes per second it reads from the PSRAM core and from the flash-resident part of the loaded model, and the tokens/s ceiling those rates allow for the model. |
| SMV-2 | WHERE the build targets the ESP32-S3, the runtime SHALL compute each row of a Q2 matrix whose row size is a multiple of 16 bytes on the SIMD unit, as acc = 2·Σ c·x − 3·Σ x over the row, with c the 2-bit code and x the int8 activation. |
| SMV-3 | The SIMD kernel's integer sum for every row SHALL equal the sum `anet_chat_matvec_naive` computes for that row, for every column count the pack format allows and for rows of any count split across both cores. |
| SMV-4 | WHEN a Q2 matrix's row size is not a multiple of 16 bytes, or the matrix is ternary, or the build is not for the ESP32-S3, the runtime SHALL use the table kernel, chosen once per matrix from its shape and type at load time. |
| SMV-5 | WHEN an activation vector is quantized for Q2 matrices that use the SIMD kernel, the runtime SHALL build its SIMD layout and its sum Σ x once, and SHALL build the Q2 table only if a table-kernel Q2 matrix reads that vector. |
| SMV-6 | Withdrawn 2026-11-27: the tensor's name is not known where the buffers are used, and an assertion is compiled out of release builds. Replaced by SMV-9. |
| SMV-7 | WHEN the 10 parity prompts run, the board and the host build SHALL give the same reply bytes, token counts, ends and history FNV-1a as recorded for specs/0113 ES3C-10. |
| SMV-8 | Withdrawn 2026-11-27 with the measured figures: the matrix work already runs at 97% of the read ceiling of SMV-1 with either kernel, and reading the weights (298 ms) plus the work outside the matrices (42 ms) allows at most about 2.93 tokens/s, so no kernel reaches 3.0. |
| SMV-9 | IF a model needs the SIMD activation layout and the state supplies a layout buffer that is missing or not 16-byte aligned, THEN the forward pass SHALL return `ANET_CHAT_ERR_UNSUPPORTED` and compute nothing; matrix rows are covered by the loader's existing refusal of data not 64-byte aligned. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SMV-1 | Probe build on the ESP32-S3R8 board with Codon Beta loaded; the result is recorded here with a chart before SMV-2 work begins. | Done 2026-11-27 on the ESP32-S3R8 board with Codon Beta (diagnostics build, `run-esp32s3-suite --chat <key> --diagnostics`): PSRAM 89.6 MB/s on one core and on two, flash 32.4 MB/s; 5.97 MB of matrices in PSRAM and 7.52 MB in flash; 299 ms to read them, a ceiling of 3.34 tokens/s. With the table kernel a step at positions 0 to 2 took 376 ms: layer matrices 196 ms, output layer 114 ms, table builds 27 ms, the rest 38 ms (2.66 tokens/s). The ceiling is above 3.0, so the kernel work went ahead. |
| SMV-2 | Disassembly of the firmware's kernel shows the `ee.vmulas.s8.accx` loop; the self-test of SMV-3 runs through it. | Done: `xtensa-esp32s3-elf-objdump --disassemble=anet_chat_q2_simd_dot` shows the kernel in IRAM (0x40376748) with its loop of two `ee.vld.128.ip`, four `ee.andq`, three `ee.vsr.32`, three `ee.vmulas.s8.accx.ld.ip` and one `ee.vmulas.s8.accx`; the board self-test ran through it (SMV-3). |
| SMV-3 | Board self-test: random Q2 matrices with column counts 16 to 1024 in steps of 16, row counts 1 to 67, random int8 activations including −128 and 127, all codes 0 to 3, each through the SIMD kernel on one core and split over both, compared integer for integer against `anet_chat_matvec_naive`. Host unit test of the layout builder and Σ x. | Done 2026-11-27: board self-test, 384 random Q2 matrices (column counts 16 to 1024 in steps of 16, row counts 1, 2, 3, 5, 17 and 67, activations including −128 and 127), 96 of them on the SIMD kernel, each on one core and split over both: 0 rows differ from `anet_chat_matvec_naive`, bit for bit. Host: `anet_chat_kernel_tests` checks the layout index by index for 10 widths, Σ x, and the kernel's sum formed lane by lane from the layout against `anet_chat_matvec_naive` on random matrices: 0 failures. |
| SMV-4 | Host and board tests that a 144-byte row takes the SIMD kernel, a 4-byte-multiple row that is not a 16-byte multiple takes the table kernel, and a T158 matrix takes the table kernel. | Done: the same self-test sent the 288 matrices whose rows are not a whole number of 16 bytes through the table kernel, with 0 differences; `anet_chat_kernel_tests` checks that a 144- and a 192-byte Q2 row are eligible only on the ESP32-S3 build and that a 148-byte Q2 row, a T158 and an I8 matrix never are. The host build keeps the table kernel, and `anet_chat_tests` passes 8 of 8 on it. |
| SMV-5 | Test that a model with only SIMD-eligible Q2 matrices allocates no Q2 table, and the freed internal RAM is recorded from the heap report. | Done 2026-11-27 (diagnostics build): with Codon Beta the board allocates no Q2 table (0 bytes) and a 768-byte layout; the internal block is 33,760 bytes, against about 131,300 bytes with the 98,304-byte table (computed from the same sizing code), so about 97.5 KB of internal RAM is freed; 242,491 bytes of internal RAM stay free after staging. The table-build time per step went from 27 ms to 0. |
| SMV-6 | Withdrawn. | Withdrawn; see SMV-9. |
| SMV-7 | `anet-micro-link chat --json` on the board and `anet-chat-host` on the 10 prompts of `micro/targets/esp32s3/chat/tests/parity-prompts.txt`, compared with the ES3C-10 record. | Done 2026-11-27: the 10 prompts of `micro/targets/esp32s3/chat/tests/parity-prompts.txt`, each in a new conversation, gave the same reply bytes, prompt and reply token counts, context used, dropped turns, ends, history FNV-1a and model SHA-256 on the board (`anet-micro-link chat --json`, `/reset` before each) and on the host (`anet-chat-host`): 10 of 10, with the SIMD firmware and again with the table-kernel firmware. |
| SMV-8 | Same run as SMV-7; tokens/s per prompt before and after, as a table and a chart. | Withdrawn with figures. Measured on the board the same day, table-kernel firmware then SIMD firmware, tokens/s per prompt: Hello 2.57 → 2.73, capital of Germany 2.58 → 2.74, largest planet 2.56 → 2.72, three focus tips 2.54 → 2.70, thermometer 2.56 → 2.72, rain poem 2.44 → 2.59, days in a week 2.46 → 2.61, pump 2.56 → 2.73, sky colour 2.43 → 2.58, goodbye 2.58 → 2.75: 6.3% faster on average. A step at positions 0 to 2 went from 376 to 350 ms; the matrix time did not change (196 → 193 ms, 114 → 114 ms), the saving is the table build. |
| SMV-9 | `anet_chat_kernel_tests`: Codon Beta marked as needing the layout, with a layout one byte off 16-byte alignment, then aligned. | Done 2026-11-27: the misaligned layout gives `ANET_CHAT_ERR_UNSUPPORTED`, the aligned one a normal step; 0 failures. |

## Design

**The sum.** With weight 2c − 3, a row's sum is Σ(2c − 3)·x = 2·Σ c·x − 3·Σ x. Σ x is the same for every row of every matrix that reads the vector, so it is computed once. Σ c·x runs on the SIMD unit with c in 0..3 as a signed byte: sixteen products per instruction into the 40-bit ACCX, exact. The largest row sum is 1024 · 3 · 128, far inside 40 bits, so the result is the same integer the table kernel and the naive loop give, and the float output `acc · scale[r] · a.scale` is bit-identical. That is why SMV-7 can ask for byte-identical replies.

**The unpack.** Sixteen bytes of a row hold 64 codes: byte j holds the codes of columns 4j to 4j+3 at bits 0, 2, 4 and 6. One load, three `ee.vsr.32` by 2 and four `ee.andq` with `0x03` give four vectors; vector k holds, in lane j, the code of column 4j + k. Bits that a 32-bit shift carries in from the next byte land above bit 1 and are masked off.

**The activation layout.** So that each of those four vectors meets its own activations, the quantized activations are stored per 64-column block as four 16-byte vectors, vector k holding x[4j + k] for j = 0..15. It is built once per activation vector, 16-byte aligned, and replaces the Q2 table: 768 bytes for a 768-wide vector instead of 96 KiB, and a single pass instead of the table's partial sums.

**The loop.** Per 64 weights: one fused `ee.vmulas.s8.accx.ld.ip` load, three shifts, four masks and four multiply-adds, about twelve instructions against sixty-four for the table kernel, with the activation loads pipelined as in the open-source int8 kernel. The row's ACCX is read once at the end with `rur.accx_0`; the float multiply stays in C.

**Where it comes from.** The loop is copied from the open-source ESP32-S3 4-bit and int8 dot-product kernels named in the Context, into `micro/targets/esp32s3/chat/runtime/` as our own file under our names, with their names and comments stripped and the unpack edited from nibbles to 2-bit codes. Nothing is vendored or linked from outside the repository.

**The dual-core split** stays as it is: each core takes half the rows. PIE registers are per core and saved per task by ESP-IDF, as the attention code already relies on.

**Alternatives not chosen:**
- *Keep the table and make it faster.* The table kernel already runs in hand-scheduled assembly at about one instruction per weight; a table cannot use the SIMD multiply, and its 96 KiB table competes with the stack and the KV cache for internal RAM.
- *Expand the weights to int8 and call ESP-NN's fully connected kernel.* Four times the weight bytes; the model would no longer fit in 8 MB of PSRAM, and the bandwidth cost would cancel the gain.
- *Repack the model so codes sit in separate bit planes.* Saves the shifts but changes the model file and its signature; the shifts cost three instructions in twelve, not worth a format change.

**Trade-offs and reversibility.** Two Q2 kernels exist side by side (SIMD on the board for 16-byte rows, table elsewhere); the choice is made once per matrix from its shape, so the host keeps proving the same integers. The change is code-only: the model file, its signature and the wire records do not change, and returning to the table kernel is one revert.

## Risks and open questions

- **Bandwidth ceiling (found):** the matrix work is bound by reading the weights, not by arithmetic; flash reads take 232 of the 350 ms of a step. The next lever is the memory clocks (flash or PSRAM at 120 MHz), out of scope here and recorded in TODO.md.
- **Diagnostics build:** `ANET_CHAT_DIAGNOSTICS` prints on the link's serial port before the link serves, so it is for measuring only; it is off by default and never in a release.
- **Shapes:** only 16-byte-multiple rows take the SIMD kernel; a future model with other widths falls back to the table kernel by shape, which SMV-4 tests.

## Status log

- 2026-11-27: Drafted at Ibrahim Rayamah's request ("lets do that"), after reading the chat's kernels and the open-source ESP32-S3 SIMD kernels.
- 2026-11-27: Approved by Ibrahim Rayamah ("Approve, start").
- 2026-11-27: Probe run (SMV-1): read ceiling 3.34 tokens/s, above 3.0, so the kernel work went ahead.
- 2026-11-27: Amended, approved by Ibrahim Rayamah ("Approve, commit"): SMV-6 withdrawn and replaced by SMV-9 (an explicit refusal instead of an assertion compiled out of release builds); SMV-8 withdrawn with the measured figures (the matrix work runs at 97% of the read ceiling with either kernel).
- 2026-11-27: Implemented: every evidence row records a check run on the board or the host.
