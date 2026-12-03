# 0122 Microcontroller tier: a story model on the original ESP32

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-01 (an original ESP32 board, "we can deploy the model on it"); specs/0080 HWC-1, HWC-2, HWC-3, HWC-4, HWC-8 and HWC-11 for a new MCU row |
| Affects | specs/0080's matrix and its `AGENTS.md` copy (a new "Espressif ESP32" row), new `micro/targets/esp32/` (device support, settings and the chat firmware), `micro/targets/esp32s3/chat/runtime/` (pack v4, the scored-piece tokenizer, the completion mode of `anet_dialogue`, the build without the ESP32-S3's assembly), `micro/targets/esp32s3/chat/link/` (the information record's tokenizer kind), `micro/scripts/run-esp32s3-suite` (`--chip esp32`), `micro/scripts/check-esp32s3-radio`, new `tools/anet-convert-codon/` (the story model's converter), `tools/anet-convert-codon/inputs.json` (the imported checkpoint's digests), `micro/scripts/name-digests.json`, `micro/targets/esp32s3/chat/firmware/` (the chat board code both chips share), `micro/targets/esp32s3/anet_esp_require.h` and every Espressif image (a check that stays on in Release builds), `micro/src/link/frames.h` (a smaller frame where a board builds one), new fuzz target and regression inputs in `micro/fuzz/` (the scored-piece tokenizer), `engine/crates/anet-micro-link` (UART boards, the text mode), `docs/micro-esp32s3.md`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-01 ("Approve and build"), with the name Antinet Codon Story |
| Model change | Yes: a new model, Antinet Codon Story, version `1.0.0-beta.1`, replacing none; `ml/lifecycle.md` applies |

## Problem and outcome

Original ESP32 boards are everywhere on factory floors and in kits: cheap, dual-core, often with a small screen, and usually with 4 MB of flash and no PSRAM. Antinet runs nothing on them. The ESP32-S3 firmware needs the S3's vector instructions, and Antinet Codon Beta needs 16 MB of flash and 8 MB of PSRAM, so a site holding these boards can use none of them.

Outcome:
- A small language model, Antinet Codon Story, writes text entirely on the same chip: a person types the opening of a story at the host and the board continues it, streaming, at reading speed or faster.
- The model is signed, verified at upload and at every start, logged with a record per reply, and identical token for token to the host build of the same runtime.
- The hardware matrix gains an "Espressif ESP32" row whose LLM-S cell says what runs, with the evidence recorded.

## Intent

Run a story-writing language model on the original ESP32 under the same signing, records and link as the ESP32-S3.

## Context

- **Decided by** Ibrahim Rayamah, 2026-12-01: use the original ESP32 board at hand; read the model's weights from flash; use a small story model.
- **Decided by** Ibrahim Rayamah, 2026-12-02: story mode only ("do the story mode only"); the decision models are left out on this chip, an exception to `AGENTS.md`'s rule that a new target covers every family it can hold, approved by the owner.
- **Measured** on 2026-12-01 with `esptool v5.7.0 flash-id` on the board at hand (`/dev/cu.usbserial-10`): chip ESP32-D0WD-V3 revision v3.1, two cores at 240 MHz, 40 MHz crystal, 4 MB of flash (manufacturer 0x5e, device 0x4016), flash voltage 3.3 V from a strapping pin. Its USB link is a bridge chip with USB IDs 1a86:7523, not the chip's own USB unit.
- **Measured** on 2026-12-01, the board's own firmware at boot: `E (237) psram: PSRAM ID read error: 0xffffffff`, so it has no PSRAM. That firmware was built with the Arduino core on ESP-IDF v4.4.5 and runs a Wi-Fi access point; it is replaced by Antinet's firmware, which links no radio.
- **Read from source**, ESP-IDF v6.1.1 (`vendor/micro-esp32s3-downloads/esp-idf-v6.1.1.zip`): the original ESP32 is a supported target (`tools/cmake/toolchain-esp32.cmake`, `components/soc/esp32/include/soc/soc_caps.h`: 2 cores, 3 UARTs), built by the same Xtensa toolchain the ESP32-S3 image pins.
- **Cited**, Espressif's ESP32 datasheet: 520 KB of internal SRAM, of which the heap is the part the image and ESP-IDF leave free; flash is mapped into the data address space through the cache, so a model in a flash partition is read in place.
- **Read from source**, `micro/targets/esp32s3/chat/runtime/` at c0c038b6: the chat runtime is plain C99 with portable loops beside the ESP32-S3's assembly; it already runs F32 and int8 weights and an int8 KV cache, uses rotate-half rotary pairs, ties the LM head to the embedding, and takes its tokenizer from a byte-level BPE blob ("ETOK") in a pack v3. `anet_dialogue` frames every turn with a ChatML template and a system prompt. The chat firmware's staging and prefetch (`components/anet_chat_stage`) move the model into PSRAM, which this board does not have.
- **Read from the imported checkpoint**, 2026-12-01: a 260K-parameter Llama-shaped story model, 64 wide, 5 layers, 8 query heads sharing 4 key-value heads (head size 8), a 512-token vocabulary of scored pieces with byte fallback, a 512-token context; the weights file is 1.06 MB of float32, the vocabulary 6.23 kB. It writes short children's stories in simple English and nothing else.
- **Guess**: the checkpoint's float32 layout (a seven-integer header, then the tensors layer-major) and its interleaved rotary pairs; confirmed by the converter's own reference forward pass matching the runtime's logits (E32-9).
- **Guess**: the free heap with no radio is about 300 KB; the KV cache at 512 tokens with int8 entries and per-head float scales takes 5 layers × 512 × (2 × 32 bytes + 2 × 4 heads × 4 bytes) = 245,760 bytes, so the full context is near the limit; measured at start (E32-8).
- **Guess**: the reply is bound by reading 1.06 MB of weights through the flash cache per token, about 20 to 40 tokens/s; measured on the board (E32-11).
- **Read from source**, `AGENTS.md` "Hardware coverage": a spec that adds a target covers every family the matrix marks ✓ or ◐ for it, and leaves one out only for a physical limit stated with figures; the owner's decision of 2026-12-02 above is the exception here.
- **Measured** on 2026-12-01, the board at hand: macOS's built-in driver for its USB bridge refuses 921,600 baud and then holds the port shut until the board is unplugged, so the link runs at 115,200 baud: a 1 MB upload takes about 1 min 50 s, and a reply's text arrives far faster than it is written.
- **Measured** on 2026-12-01: ESP-IDF's `ESP_ERROR_CHECK` compiles to nothing under `NDEBUG`, which every Release build of the micro tree defines, so a failed allocation or driver start went on unnoticed in every Espressif image.

## Scope

In scope:
- The original ESP32 (no PSRAM, 4 MB of flash or more) as a micro-tier target in `micro/targets/esp32/`, built by `run-esp32s3-suite --chip esp32 --chat <key>`.
- Its chat firmware over a UART link through the board's USB bridge, running Antinet Codon Story, converted from the imported checkpoint with F32 weights and an int8 KV cache, read in place from flash.
- The scored-piece tokenizer and the completion mode in the shared chat runtime, pack v4.
- The matrix row and its evidence.
- A check that stays on in Release builds in place of `ESP_ERROR_CHECK, in every Espressif image`.

Out of scope:
- The decision models on this chip (the owner's decision of 2026-12-02; TODO.md).
- The board's built-in screen: specs/0123.
- Running Antinet Codon Beta or any ChatML chat model on this chip: 14.5 MB of weights against 4 MB of flash, and a 1.47 MB KV cache against about 300 KB of heap.
- `anet run` through the device gateway (specs/0073) for this board (TODO.md).
- Boards with PSRAM (WROVER modules): a later spec when one is at hand.
- Training or tuning the story model.

## Requirements

| ID | Requirement |
|---|---|
| E32-1 | The micro build SHALL build the chat firmware for the original ESP32 (`run-esp32s3-suite --chip esp32 --chat <key>`) from the pinned ESP-IDF v6.1.1 and toolchain, with `--network none`, and the image SHALL link no radio or network code (the check of specs/0112 ES3-5). |
| E32-2 | Withdrawn 2026-12-02: the decision models on this chip are out of scope (the owner's decision). |
| E32-3 | The firmwares SHALL speak the link of specs/0112 and 0113 over UART0 at 115,200 baud through the board's USB bridge, with no console on that UART; `anet-micro-link` SHALL open such a port without asserting DTR or RTS, so opening it never resets the board or enters its download mode. |
| E32-4 | IF a board is reached through a USB bridge chip rather than the ESP32's own USB, THEN `anet-micro-link` SHALL talk to it only on the port named with `--port`, since a bridge's USB IDs do not identify an ESP32. |
| E32-5 | The firmwares SHALL serve only models whose signature verifies under the built-in device key, at upload and at every start, as on the ESP32-S3; the chat firmware keeps one model. |
| E32-6 | `anet-convert-codon` SHALL convert the imported checkpoint and vocabulary, each checked against its SHA-256 in `tools/anet-convert-codon/inputs.json` (the lock's entries carry a download URL, and the import names none), into a pack v4 with F32 weights, an int8 KV cache, the query and key rows reordered to the runtime's rotary pairing, and the scored-piece tokenizer; IF the input's digest or shape differs, THEN it SHALL refuse with what differs. |
| E32-7 | WHEN a pack carries the scored-piece tokenizer, the runtime SHALL run it in completion mode: each message is a story opening, encoded after the begin token; the reply continues it until the begin or end token, 256 new tokens or the context's end; the next message starts a new story. The ChatML path for byte-level BPE packs SHALL stay byte for byte as it is. |
| E32-8 | WHEN the chat firmware loads the model, it SHALL size the context to what the free internal RAM holds, up to the model's 512 tokens, and SHALL report that context in its information record; IF fewer than 256 tokens fit, THEN it SHALL serve nothing and say why with the figures. |
| E32-9 | The converted model with a float KV cache SHALL give logits on the host within 1e-4 relative error of the converter's own float64 reference forward pass of the imported checkpoint over the 10 story openings in `micro/targets/esp32s3/chat/tests/story-openings.txt`, the runtime SHALL encode text exactly as the imported vocabulary model does, and the board's replies to those openings SHALL be the host build's token for token, with equal record FNVs. |
| E32-10 | IF a scored-piece tokenizer blob is malformed (sizes, offsets, piece lengths, token ids or scores outside their bounds), THEN the loader SHALL refuse the model with `ANET_CHAT_ERR_BOUNDS` (sizes and sections) or `ANET_CHAT_ERR_SHAPE` (everything else) before encoding anything; the blob's parser SHALL have a fuzz target with regression inputs. |
| E32-11 | The chat firmware SHALL write at least 5 tokens/s on the board (faster than a person reads), with each step bounded by the task watchdog as on the ESP32-S3; the measured speed is recorded in the model card. |
| E32-12 | The information record SHALL name the tokenizer kind (byte-level BPE or scored pieces), as a new record version that `anet-micro-link info` decodes, so a host knows whether the board chats or completes. |
| E32-13 | specs/0080's matrix and `AGENTS.md` SHALL gain the row "MCU, Espressif ESP32 (no PSRAM)", each cell set from this spec's evidence and each ✗ stated with figures, and "Antinet today" filled only for the family that answered on the board. |
| E32-14 | Every Espressif image SHALL stop and restart the board when an ESP-IDF call it checks fails, in every build type. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| E32-1 | `run-esp32s3-suite --chip esp32 --chat <key>`; `check-esp32s3-radio` on the image. | 2026-12-02: 1,566 symbols, none from a radio or network stack; text 273,775 bytes. The ESP32-S3's images build on the shared board code and the new check: chat 1,732 symbols, chat with the ST7735S screen 2,008, decision firmware 3,113, none from a radio. |
| E32-2 | Withdrawn. | — |
| E32-3, E32-4 | `anet-micro-link info` and `put` on the board through its bridge; the port opened ten times without a reset; a run without `--port` finds no board. | 2026-12-01, ESP32-D0WD-V3 board on macOS arm64 at 115,200 baud: `info` and `put` work through the bridge; after a story left 261 tokens in the context, ten `info` runs, each opening the port, all read 261, so none reset the board. Without `--port` the tool finds no board and says a bridge board is named with `--port`. |
| E32-5 | Upload of an unsigned and a wrongly signed model refused; the signed one served after a restart. | 2026-12-01: a blank signature and one by another key both refused ("the model's signature does not verify"); the signed model uploaded in 1 min 51 s and was served again after a reset, verified at start. |
| E32-6, E32-9 | `uv run --locked pytest` in `tools/anet-convert-codon`; the 10 openings on the board against `anet-chat-host`. | 2026-12-01, macOS arm64: 6 of 6 passed. Largest relative error of the float-KV pack's logits against the reference 1.10e-6 over 126 positions; the shipped int8-KV pack picks the reference's top token at 120 of 126. The runtime's encoding equals the vocabulary model's on 617 texts. On the board: all 10 openings gave the host build's stories token for token, with equal history FNVs (a4783298, c5b39c3c, 608107a7, d72c96f8, 29716c2e, 93ef90dd, 9e1107fe, d8f96035, 7551f749, 4461a2c6). |
| E32-7 | Host chat tests: a scored-piece pack completes and starts afresh each message; the ChatML tests and Antinet Codon Beta's parity unchanged. | 2026-12-01: the same opening twice gives the same story and FNV through `anet-chat-host`; `anet_chat_tests` and `anet_chat_kernel_tests` pass (again 2026-12-02); Antinet Codon Beta's 10 host replies byte for byte and FNV for FNV those recorded before the change. On the board, ten openings in one session each started a new story. |
| E32-8 | `info` on the board reports the context. | 2026-12-01: a first sizing by total free RAM (352 tokens) was refused by the heap's split regions; sizing by what the heap gives served 336 tokens, and 352 once the link's frames were cut to 17 KiB. `info` reports `context_size` 352. |
| E32-10 | The fuzz target replays its regression inputs and runs 120 s clean. | 2026-12-01: `anet_micro_fuzz_chat_story_tokenizer` replays its 10 regression inputs and ran 120 s, 94,163 runs, clean under ASan and UBSan. |
| E32-11 | Tokens/s from the board's records over the 10 openings. | 2026-12-01: 11.74 to 12.04 tokens/s, median 11.81; the first text 0.3 to 1.2 s after a message. |
| E32-12 | `anet-micro-link` tests decode the new record version; `info` on the board. | 2026-12-01: tests 19 of 19, versions 2 to 4 decoded and an unknown text mode refused; the board's `info` says `"text_mode": "completion"`, and `"none"` before an upload. |
| E32-13 | The row in specs/0080 and `AGENTS.md`. | 2026-12-02: row added; LLM-S ◐ from the board run above, LLM-M to VLM ✗ for 4 MB of flash and 520 KB of RAM, the decision families left "?" as not built. |
| E32-14 | The panic seen on the board when a failed allocation went on unchecked; every image rebuilt. | 2026-12-01: before the check, the ESP32's link service started from a refused 148 KB allocation and the board panicked at the first request; with `ANET_ESP_REQUIRE` in every Espressif image all images build. A failing call stopping an S3 board is not yet seen (TODO.md). |

## Design

**One runtime, two chips.** The chat runtime, the link and the micro tier's runtime stay where they are and build for both chips; the ESP32-S3's assembly and its two-core hooks are compiled only for the S3, and the original ESP32 runs the portable loops, which give the same results by construction (the host build already runs them). `micro/targets/esp32/` holds only what differs: device support, the sdkconfig, the partition table and the chat firmware with its UART transport; the flash, state, clock, watchdog and serve loop of the chat board are shared with the ESP32-S3 in `micro/targets/esp32s3/chat/firmware/board/`.

**Read in place from flash.** With no PSRAM there is nothing to stage into: the chat model sits in its own flash partition, mapped through the cache, and the runtime reads its F32 rows there. F32 keeps the imported weights exact (1.06 MB fits a 4 MB flash with room), so the converter loses nothing and the reference comparison is tight. Only the KV cache, activations and logits live in RAM.

**Flash layout (4 MB).** Chat firmware: the state record at 0x9000 as on the S3, the app at 0x10000 (1 MB), the model at 0x110000 (2.94 MB).

**The scored-piece tokenizer.** A new blob kind ("STOK") in the pack: each piece's bytes and score, the begin and end token ids, and the byte-fallback range. Encoding prepends the space piece, maps each UTF-8 character to its piece or to its bytes' fallback tokens, then merges the highest-scored adjacent pair until none merges. Decoding writes each piece's bytes, a fallback token as its byte. The blob lives in flash like the weights and needs no RAM table. Pack v4 is v3 plus this blob kind; packs without it are unchanged, so Antinet Codon Beta's file stays valid.

**Completion mode.** `anet_dialogue` keeps one history; in completion mode a turn is the begin token, the opening and the continuation, with no template and no system prompt, and the next message resets the history. Greedy decoding with the existing n-gram loop breaker, so the host and the board agree token for token.

**The link over UART.** These boards reach the host through a USB bridge wired to UART0 and to the chip's reset and boot pins through DTR and RTS. The firmware takes UART0 for the link at 115,200 baud with the console off and routes it to GPIO1 and GPIO3 itself, since nothing else does without a console; it reads the first byte of a request and then whatever has arrived, as ESP-IDF's read otherwise waits for its whole buffer; `anet-micro-link` opens such ports with both lines released, as `esp32s3-console` already does. A bridge's USB IDs say nothing about what is behind it, so these boards are addressed by `--port`.

**Context from RAM.** The internal RAM is several separate regions, so at load the firmware takes the longest context, from 512 down in steps of 16, whose buffers the heap actually gives while 24 KB stays free. The link's frames are built at 17 KiB on this chip (`ANET_MICRO_LINK_MAX_PAYLOAD`), which still holds the host's 16 KiB upload chunks and leaves the context more RAM.

**A check that stays on.** `ANET_ESP_REQUIRE` replaces ESP-IDF's `ESP_ERROR_CHECK` in every Espressif image: it restarts the board through `esp_system_abort` naming the failed call, in every build type.

Alternatives considered:
- **int8 weights.** Not chosen: four times smaller, but flash has room for F32 and F32 keeps the model exact.
- **A larger story model (15M parameters).** Not chosen: its 32,000-piece vocabulary alone is 9.2 million parameters, 3.75 MB even at 2 bits, over the flash left; its KV cache at 256 tokens is 885 KB, over the RAM.
- **A model with a 50,257-token vocabulary (about 3.7 million parameters).** Not chosen: 1.9 MB only at 4 bits, with a loss not measured, for a short context.
- **Converting the scored pieces to the byte-level BPE format.** Not chosen: the two encoders segment text differently, so the model would read prompts it was never trained on.
- **A copy of the runtime under `micro/targets/esp32/`.** Not chosen: two copies drift; the shared runtime already has portable loops.
- **USB-ID discovery for bridge boards.** Not chosen: the same bridge sits in countless unrelated devices.

Trade-offs: completion mode adds a second path through `anet_dialogue`, kept small and covered by the same host tests. Reversible: the target is one folder and one script option; pack v4 only adds a blob kind.

Open-source search (SPEC-19): ESP-IDF v6.1.1 (already pinned) supports the chip; its UART driver carries the link. For the model, story models of 260K, 15M, 42M and 110M parameters and of 1M and 3M parameters with a 50,257-token vocabulary were compared by size; the 260K model is the one that fits (above). The checkpoint is imported and converted by our own tool, and its digests are pinned; no third-party code enters the tree.

## Risks and open questions

- **The model's use.** It writes children's stories only; it cannot answer questions about a machine. It proves a language model on a $5 chip; it is not a factory tool.
- **The S3's images with the new check** built, but did not run on an S3 board here (TODO.md).
- **The board's screen** is specs/0123.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-01 | Draft | Claude, for Ibrahim Rayamah | Written from the board at hand (read with esptool and its boot log), ESP-IDF v6.1.1's source, the chat runtime's source and the imported checkpoint's files |
| 2026-12-01 | Approved | Ibrahim Rayamah | "Approve and build"; the name Antinet Codon Story kept |
| 2026-12-02 | Approved | Ibrahim Rayamah | "do the story mode only": decision models withdrawn (E32-2), the link at 115,200 baud, E32-14 added for the check the board run showed missing |
| 2026-12-02 | Implemented | Claude, for Ibrahim Rayamah | Every requirement shown on the board at hand or on the host; the S3 run of the new check is in TODO.md |
