# 0121 ESP32-S3 chat firmware: a status screen on an I2C OLED

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-11-30 (an SSD1306 OLED wired to the chat board) |
| Affects | `micro/targets/esp32s3/chat/firmware/` (the screen), `micro/targets/esp32s3/chat/link/` (the information record's screen field), `micro/targets/esp32s3/device.cmake` (ESP-IDF's `esp_lcd` and `esp_driver_i2c` components), `micro/scripts/run-esp32s3-suite` (`--display`), `engine/crates/anet-micro-link` (decoding the screen field), `micro/scripts/check-esp32s3-chat`, `docs/micro-esp32s3.md`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-30 ("Approve and build") |
| Model change | No |

## Problem and outcome

A person standing at the chat board cannot see whether it is ready, busy or stuck, or what it is saying, without a computer plugged in and a terminal open. A small screen on the board answers that at a glance.

Outcome:
- With an SSD1306 OLED wired to the board, the chat firmware shows on it whether the model is served, the reply as it streams, and the reply's speed and context used.
- A board with no screen, or a screen that stops answering, keeps chatting exactly as before, and says so in its information record.
- Replies are unchanged: the same tokens as without the screen, and speed within 2 % of it.

## Intent

Give the chat board a calm status screen that never changes what the model says or how the link behaves.

## Context

- **Decided by** Ibrahim Rayamah, 2026-11-30: a 0.96-inch I2C OLED with an SSD1306 controller, 128 × 64 pixels, wired GND to GND, VDD to 3V3, SCK to GPIO9 and SDA to GPIO8 (photo of the wiring, 2026-11-30).
- **Read from source**, ESP-IDF v6.1.1 (`vendor/micro-esp32s3-downloads/esp-idf-v6.1.1.zip`): `components/esp_lcd/src/esp_lcd_panel_ssd1306.c` and `components/esp_lcd/i2c/esp_lcd_panel_io_i2c.c` drive an SSD1306 over the I2C master driver (`components/esp_driver_i2c`); the panel takes 1-bit pixel rows through `esp_lcd_panel_draw_bitmap`; `examples/peripherals/lcd/i2c_oled` uses address 0x3C at 400 kHz.
- **Read from source**, specs/0113 and 0115: the chat service calls its platform's `watch_step` after every generation step (about 0.4 s apart); the original status display was left out on import (ES3C-3); the reply is flash-read bound at about 2.5 tokens/s.
- **Guess**: a whole 128 × 64 frame (1,024 bytes) takes about 25 ms over I2C at 400 kHz; confirmed by measuring the reply speed with and without the screen (SCR-6).
- **Read from source**, `docs/micro-esp32s3.md`: "the firmware never drives a pin or an output". A screen is a pin the firmware drives, though never a machine output.

## Scope

In scope:
- The SSD1306 at 128 × 64 over I2C, on build-time pins and address (default SDA GPIO8, SCL GPIO9, 0x3C), in the chat firmware only.
- What it shows: the state, the reply's last lines, the speed and the context used.

Out of scope:
- Other controllers or sizes (a later spec per screen).
- The decision firmware's screen (tracked in TODO.md if wanted).
- Anything typed on the board itself: messages still come only over the link.

## Requirements

| ID | Requirement |
|---|---|
| SCR-1 | WHERE the chat firmware is built with a screen (`run-esp32s3-suite --chat <key> --display`, pins and address set at build time), the firmware SHALL drive an SSD1306 128 × 64 over I2C; built without it, the image SHALL hold no screen code and drive no screen pin. |
| SCR-2 | WHILE the firmware runs with a screen, the screen SHALL show one header line with the state (`starting`, `ready`, `reading` while the prompt is read, `writing` while the reply streams, `no model` with the refusal's first words), the reply's last lines word-wrapped at 21 characters, and a footer line with the last reply's tokens per second and the context used of the context size. |
| SCR-3 | The firmware SHALL redraw the screen only between generation steps and at most every 500 ms, and SHALL NOT change any byte the link sends or any token the model picks. |
| SCR-4 | IF the screen does not answer at start or stops answering, THEN the firmware SHALL keep serving the link without the screen, SHALL stop drawing, and its information record SHALL say the screen is absent or failed. |
| SCR-5 | The information record SHALL carry the screen's state (none built in, working, absent, failed) as a new version of the record, and `anet-micro-link info` SHALL decode it. |
| SCR-6 | With a screen, the board's replies to the 10 parity prompts SHALL be the host build's token for token, and its tokens per second within 2 % of the same build without a screen. |
| SCR-7 | The chat image with a screen SHALL link no radio or network code (specs/0112 ES3-5's check). |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| SCR-1, SCR-7 | Both builds: `check-esp32s3-radio`; the image without `--display` has no `esp_lcd` symbol. | 2026-11-30, e92ceb59: without `--display`, 1,718 symbols, none from a radio or network stack, and no `esp_lcd`, `i2c_master`, `ssd1306` or screen symbol (the ROM's `rom_i2c_master_reset` address is in both images); with it, 1,900 symbols, none from a radio or network stack. Text 310,007 bytes without, 334,679 with. |
| SCR-2, SCR-3 | On the board with the OLED: each state seen on the screen while chatting through `anet-micro-link chat`, photographed. | Owed. |
| SCR-4, SCR-5 | On the board: the screen unplugged before a start (`info` says absent, chat works); unplugged mid-reply (`info` says failed, the reply completes); `anet-micro-link` unit test of the new record. | 2026-11-30, e92ceb59: host chat tests 10 of 10, among them the screen's events matching what the host is sent and the record's four screen states; `anet-micro-link` tests 18 of 18, versions 2 and 3 decoded and an unknown state refused; chat link fuzz target replayed its 12 regression inputs and ran 120 s clean. On the board with the screen build: `info` says `"screen": "absent"` and a chat reply completes. The failed path is owed. |
| SCR-6 | The 10 parity prompts on the board with the screen against the host build, and tokens per second with and without the screen. | Owed. |

## Design

**ESP-IDF's driver, our own text.** ESP-IDF's `esp_lcd` SSD1306 driver and I2C panel transport handle the controller; the firmware keeps a 1,024-byte frame in internal RAM, writes text into it with a 6 × 8 font (21 characters by 8 lines), and sends the frame with `esp_lcd_panel_draw_bitmap`. No graphics library: a status screen needs text only.

**Drawn between steps.** The chat service already calls `watch_step` after every generation step; the firmware draws from there when 500 ms have passed, so a redraw never lands inside a step and never touches the model's buffers. The text streamed to the host is copied into a small ring of the last lines, never read back.

**A screen failure is reported, not fatal.** The screen is a convenience: a board without one, or with a loose wire, still chats, and the information record says why the screen is dark.

**Built in on request.** The pins could be used by something else on another board, so the screen is a build option, off by default, with its pins and address named at build time.

Alternatives considered:
- **A graphics library (as ESP-IDF's example does).** Not chosen: tens of kilobytes of code and RAM for text a 6 × 8 font covers.
- **Drawing on its own task.** Not chosen: a second writer to I2C and to the frame needs locking, and drawing between steps is already frequent enough.
- **The original project's status display.** Not chosen: it was for one particular board's screen and was left out on import (specs/0113 ES3C-3).

Reversible: the screen is one build option and one file; a build without `--display` is today's image.

Open-source search (SPEC-19): ESP-IDF's own `esp_lcd` SSD1306 driver and its `i2c_oled` example were read and are used as ESP-IDF components (Apache-2.0, already in the SBOM with ESP-IDF). Graphics libraries were rejected above. The font is a 6 × 8 printable-ASCII bitmap; where it comes from is settled in implementation and pinned like every third-party item if it is not drawn here.

## Risks and open questions

- **The font's source** is settled during implementation (drawn here, or pinned with its licence in the SBOM).
- **Speed:** the 2 % bound (SCR-6) rests on a guess of 25 ms per frame; if the measurement is worse, the redraw interval grows before the bound is relaxed.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-11-30 | Draft | Claude, for Ibrahim Rayamah | Written from the wiring photo and ESP-IDF v6.1.1's source |
| 2026-11-30 | Approved | Ibrahim Rayamah | "Approve and build" |
| 2026-11-30 | Approved | Claude, for Ibrahim Rayamah | Built (e92ceb59). On the board no I2C device answers at 0x3C or 0x3D on GPIO8 and 9 in either order, nor on any of 600 pairs of 25 free GPIOs (a scan build that was not kept): the screen gets no power or a wire is loose; SCR-2, SCR-3, SCR-4's failed path and SCR-6 wait for it |
