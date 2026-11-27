# 0116 ESP32-S3: cache prefetch over the chat model's flash-resident weights

| Field | Value |
|---|---|
| Status | Implemented: change not kept (the SPF-1 gate, 2026-11-27) |
| Implements | specs/0115's finding (the chat is bound by reading weights from flash); TODO.md "Chat speed: the memory clocks" |
| Affects | `micro/targets/esp32s3/chat/firmware/components/anet_chat_stage/` (a second autoload region over the mapped model), `micro/targets/esp32s3/chat/firmware/chat_firmware.c` (the region switched off before the model is unmapped or the board restarts), `micro/targets/esp32s3/chat/firmware/chat_diagnostics.c`, `micro/targets/esp32s3/chat/model-card.md` (the speed line), `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-27 |

## Problem and outcome

Antinet Codon Beta writes 2.6 to 2.75 tokens/s on the ESP32-S3. specs/0115 measured why: two thirds of every token (232 of 350 ms) is spent reading 7.5 MB of weights from flash at 32.4 MB/s, and the matrix arithmetic already keeps up with the reads. Raising the clocks is not safe on this board: ESP-IDF allows quad flash at 120 MHz only with octal PSRAM at 120 MHz too, and marks that PSRAM speed experimental, with random crashes once the chip drifts about 20 °C from its power-on temperature. A plant floor drifts more than that.

The cache already prefetches the next lines on a miss, but only over the PSRAM arena; the flash-mapped weights get no prefetch. Flash at 80 MHz in quad mode can carry 40 MB/s, so up to a fifth of the flash time is lost to waiting on misses.

Outcome: with the prefetch over the flash-resident weights, the diagnostics probe reads flash faster than 32.4 MB/s and the board writes faster on the same 10 prompts, with every reply byte-for-byte unchanged and the board still restarting cleanly after a watchdog reset. If the probe shows the flash read rate up by less than 5%, the change is not kept and the figures are recorded instead.

## Intent

Let the data cache prefetch the chat model's flash-resident weights as it already does the PSRAM-resident ones, at the clocks the board runs safely today.

## Context

- **Measured, specs/0115 SMV-1 (2026-11-27):** per token, 5,971,968 matrix bytes from PSRAM at 89.6 to 91.2 MB/s and 7,520,256 from flash at 32.4 MB/s (one core or two); 298 ms to read them, 350 ms a step; matrix work at 97% of that read rate.
- **Read from source (ESP-IDF v6.1.1, `docs/en/api-guides/flash_psram_config.rst`, the ESP32-S3 F4R8 table):** flash and PSRAM share one clock; quad flash at 120 MHz SDR works only with octal PSRAM at 120 MHz DDR or with PSRAM off; `SPIRAM_SPEED_120M` for octal PSRAM needs `IDF_EXPERIMENTAL_FEATURES` and its help text warns of random crashes after a temperature change of about 20 °C.
- **Read from source (`anet_chat_boot.c`):** `anet_chat_boot_autoload` sets DCache autoload region 0 over the PSRAM arena only (trigger on miss, size 3), and its comment keeps the flash-mapped spill out on purpose: specs/0113 found that an autoload region left pointing at memory that is no longer mapped hangs the next boot, and fixed it by switching autoload off in `esp_restart_noos` (`-Wl,--wrap`).
- **Read from source (ESP-IDF ROM header `esp32s3/rom/cache.h`):** `Cache_Config_DCache_Region_Autoload` takes a region number, start and size, and returns `ESP_ROM_ERR_INVALID_ARG` for a region it does not have. **Cited (ESP32-S3 Technical Reference Manual, cache chapter):** the DCache has two autoload regions. Region 1 is unused today.
- **Read from source (`chat_firmware.c`):** the model is mapped once with `esp_partition_mmap` (`View`) and unmapped in `DropView`, which runs before an upload rewrites the partition and when a new model is staged.
- **Not measured:** whether prefetching flash lines slows PSRAM reads, since both share the memory bus. SPF-1 measures both rates together.

## Scope

In:
- A second DCache autoload region over the mapped model while it is served.
- Switching that region off before the model is unmapped, before an upload writes the partition, and on every restart.
- The diagnostics probe reporting both read rates with the region on, and a site build option to switch it off.

Out:
- Any clock above 80 MHz, and any ESP-IDF experimental feature.
- Changing the model file, which weights are staged in PSRAM, or the kernels.

## Requirements

| ID | Requirement |
|---|---|
| SPF-1 | WHEN the diagnostics build runs on the board, the firmware SHALL report the PSRAM and flash read rates, the step time split and the self-test of specs/0115 with the flash region on, so the change is judged on the same probe. |
| SPF-2 | WHILE a chat model is served and the prefetch is built in, the firmware SHALL keep DCache autoload region 1 over exactly the mapped model image, beside region 0 over the PSRAM arena. |
| SPF-3 | WHEN the model view is about to be unmapped (an upload, a new model staged, a model refused after mapping), the firmware SHALL switch region 1 off first. |
| SPF-4 | WHEN the board restarts by any path (a watchdog, a panic, a requested restart), the firmware SHALL switch all autoload off before the restart, as specs/0113 does for region 0. |
| SPF-5 | IF the ROM refuses the region (a non-zero result), THEN the firmware SHALL refuse to serve the model with a reason naming the flash prefetch and the ROM's code, as it does for region 0. |
| SPF-6 | WHEN the 10 parity prompts run, the board and the host build SHALL give the same reply bytes, token counts, ends and history FNV-1a as recorded for specs/0115 SMV-7. |
| SPF-7 | Withdrawn 2026-11-27 by its own clause: SPF-1 showed the flash read rate up by 0% (32.40 → 32.38 MB/s). |
| SPF-8 | WHEN the board is restarted by its watchdog and by an upload while the prefetch is on, it SHALL boot, verify and serve the model again, as `check-esp32s3-chat` checks today. |
| SPF-9 | WHERE a site builds the firmware with `ANET_CHAT_FLASH_PREFETCH` off, the firmware SHALL leave region 1 off and behave as before this spec. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SPF-1 | Diagnostics build on the ESP32-S3R8 board, region 1 on and off, back to back; table and chart. | Done 2026-11-27, diagnostics build on the ESP32-S3R8 board, one boot: with regions 0 and 1 on, flash 32.38 MB/s and PSRAM 89.6 MB/s on two cores, a step 351.6 ms (2.84 tokens/s); then with all autoload off, flash 32.40 MB/s, PSRAM 89.8 MB/s, a step 352.0 ms. The flash read rate rose by 0%, under the 5% gate, so the change was not kept and its code reverted. The off phase had region 0 off as well (see the finding in the status log), which shows the PSRAM prefetch also changes nothing measurable here (0.1%). |
| SPF-2 | The diagnostics build prints both regions' start and size read back from the cache registers, against the mapped view's address and length. | Done 2026-11-27: the registers read back section 0 at 0x3c05d780 + 7,823,872 bytes (the arena) and section 1 at 0x3c850000 + 14,548,992 bytes (the mapped model), both enabled, matching the addresses the firmware passed. |
| SPF-3 | `check-esp32s3-chat`'s upload step with the prefetch on, and a host-side review of every `DropView` caller. | Not run: the change was not kept (the SPF-1 gate), so there is nothing on the board to check. |
| SPF-4 | `check-esp32s3-chat`'s watchdog step with the prefetch on: the board comes back without BOOT and RESET. | Not run: the change was not kept (the SPF-1 gate), so there is nothing on the board to check. |
| SPF-5 | A diagnostics run with region 1 given an invalid region number: the link's info names the reason. | Done in part 2026-11-27: the ROM answered 1 (refused) for region 2. The refusal message in the link was not checked, since the change was not kept. |
| SPF-6 | `anet-micro-link chat --json` against `anet-chat-host` on `micro/targets/esp32s3/chat/tests/parity-prompts.txt`. | Not run: the change was not kept (the SPF-1 gate), so there is nothing on the board to check. |
| SPF-7 | Same run, the firmware with the prefetch off then on, tokens/s per prompt, table and chart. | Withdrawn by its own clause: SPF-1 showed the flash read rate up by 0%. |
| SPF-8 | `check-esp32s3-chat`, all steps, with the prefetch on. | Not run: the change was not kept (the SPF-1 gate), so there is nothing on the board to check. |
| SPF-9 | The image built with `-DANET_CHAT_FLASH_PREFETCH=OFF`: the diagnostics build reports region 1 off. | Not run: the change was not kept (the SPF-1 gate), so there is nothing on the board to check. |

## Design

**Region 1 over the mapped model.** `anet_chat_boot_autoload` takes the mapped view's address and length as well as the arena and sets region 1 over the view, with the same trigger and size as region 0. The whole view is covered rather than only the spilled units: it is one contiguous mapping, the units staged in PSRAM are never read from flash after staging, and one region cannot describe the spill's gaps anyway.

**Switching off.** The danger found in specs/0113 is an autoload region aimed at memory that is no longer mapped. Region 1 therefore goes off in `DropView` before `esp_partition_munmap`, and the existing restart wrapper switches all autoload off, which covers both regions. Region 1 goes on only after `anet_chat_boot_stage` succeeds and the view is final.

**Build option.** `ANET_CHAT_FLASH_PREFETCH` (on by default once SPF-7 holds), beside `ANET_CHAT_PREFETCH`, so a site can return to today's behaviour by rebuilding, and so SPF-7 can compare both on the same day.

**Alternatives not chosen:**
- *Flash and PSRAM at 120 MHz.* Up to about 4.5 tokens/s on paper, but only with octal PSRAM at 120 MHz, which ESP-IDF marks experimental with random crashes after a temperature drift of about 20 °C; its temperature-tracking retuning is experimental too. Not acceptable on a plant floor.
- *Moving more weights into PSRAM.* PSRAM is full: the staged core, the KV cache for 512 positions and the link's buffers leave about 450 KB.
- *A smaller output layer or skipping it.* Changes the model's answers.

**Trade-offs and reversibility.** The prefetch may fetch lines that are not used at the end of each matrix, and it may take bus time from PSRAM reads; SPF-1 measures the net effect before the change is kept. The change is a build option and one more region in an existing call; turning it off is a rebuild.

## Risks and open questions

- **Gain unknown:** the ceiling is 40 MB/s at 80 MHz quad; the real gain may be small. SPF-7's 5% gate decides.
- **Shared bus:** if flash prefetch slows PSRAM reads, the net gain may be zero or negative; SPF-1 shows both rates.
- **Region count:** the TRM's two autoload regions are taken from the manual; the ROM's return code confirms it on the first run (SPF-5).

## Status log

- 2026-11-27: Drafted at Ibrahim Rayamah's request ("Draft it", then "Flash prefetch" over 120 MHz clocks), after reading ESP-IDF v6.1.1's flash and PSRAM speed rules.
- 2026-11-27: Approved by Ibrahim Rayamah ("Approve, start").
- 2026-11-27: SPF-1 run on the board: the flash prefetch region was set exactly over the mapped model but flash reads stayed at 32.4 MB/s and a step at 352 ms. Under the 5% gate, so the change was not kept: its code was reverted and the board returned to the specs/0115 firmware, serving again. Found on the way: the ROM refuses region 1 switched off with address 0 (non-zero result), so the off path of the reverted code also switched region 0 off; with every autoload off a step took the same time, so the existing PSRAM prefetch (`ANET_CHAT_PREFETCH`) gains about 0.1% on this firmware. Both recorded in TODO.md. The remaining lever for this chat is hardware: a module with octal flash.
