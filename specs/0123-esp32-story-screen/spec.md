# 0123 Microcontroller tier: stories on the original ESP32 board's own screen

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-02 ("this should run on the screen, not on my PC"); extends specs/0122 and specs/0121 |
| Affects | new `micro/targets/esp32s3/chat/firmware/screen/panel_tft320x240.c`, `micro/targets/esp32s3/chat/firmware/screen/screen_panel.h` (per-controller width and lines), `micro/targets/esp32s3/chat/firmware/screen/chat_screen.c` (the story opening shown), `micro/targets/esp32s3/chat/link/chat_link_chat.cc` and `chat_link.h` (the opening carried on the reading event in completion mode), `micro/targets/esp32/chat/firmware/` (the screen built in), `micro/targets/esp32/device.cmake`, `micro/scripts/run-esp32s3-suite` (`--chip esp32 --display tft320x240`), `docs/micro-esp32s3.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-02 ("this should run on the screen"; the picture confirmed upright and readable, "Yes, reads right") |
| Model change | No |

## Problem and outcome

Specs/0122 put Antinet Codon Story on the original ESP32, but its stories showed only on the host. The board at hand (HW-950) has a 2.8-inch colour screen built on, and a person at the board saw nothing.

Outcome: the board shows each story on its own screen as it is written, with the opening typed, the state, the speed and the context used, in the status layout of specs/0121.

## Intent

Draw the story model's text and state on the original ESP32 board's built-in screen.

## Context

- **Measured** on the board, 2026-12-02, by trial with photos from the owner: the screen is an ST7789 at 320 × 240, wired to HSPI's own pins (MOSI GPIO13, SCLK GPIO14, CS GPIO15), RS to GPIO2 and the backlight to GPIO27. An ILI9341 start sequence and a backlight on GPIO21, as other boards of this kind use, gave a blank screen; GPIO27 lit it.
- **Measured**: every ID read returns zeros, so the screen's data-out line is not wired and the firmware cannot tell whether a screen is there. Its reset is tied to the chip's, so it is reset by the SWRESET command.
- **Measured**: MADCTL 0xA8 drew the text upside down; 0xA8 with inversion drew it mirrored with light and dark swapped; 0xE8 (MY, MX, MV, BGR) without inversion reads upright, unmirrored, grey on black (owner's photo and confirmation).
- **Read from source**, specs/0121's chat screen: one text layer redrawn line by line, controller back ends behind `screen_panel.h`.

## Scope

In scope: the ST7789 back end for this board, built with `run-esp32s3-suite --chip esp32 --chat <key> --display tft320x240`; the story opening on screen in completion mode.

Out of scope: touch input on the board; other ESP32 boards' screens; screens on the ESP32-S3 (specs/0121).

## Requirements

| ID | Requirement |
|---|---|
| ESC-1 | The ESP32 chat firmware SHALL build with `--display tft320x240`, starting the ST7789 on HSPI at 40 MHz writes, and the image SHALL link no radio or network code. |
| ESC-2 | WHEN a message arrives in completion mode, the screen SHALL show the opening, then the story as it is written, the reply's state, its tokens/s and the context used. |
| ESC-3 | Because the board gives nothing to read back, the firmware SHALL report the screen as working once its start sequence is taken by the SPI driver, and SHALL say so nowhere else. |
| ESC-4 | The screen SHALL keep the replies identical to the build without it, token for token, and SHALL cost no more than 5 % of tokens/s. |
| ESC-5 | The ESP32-S3's chat images (no screen, SSD1306, ST7735S) SHALL still build and the host chat tests pass. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| ESC-1 | `run-esp32s3-suite --chip esp32 --chat <key> --display tft320x240`; `check-esp32s3-radio`. | 2026-12-02: built; 1,745 symbols, none from a radio or network stack. |
| ESC-2 | "Once upon a time" sent with `anet-micro-link --port /dev/cu.usbserial-10 chat`; the owner's photo of the board. | 2026-12-02: the screen shows "ready", the opening and story, "11.63 tok/s" and "261/336"; confirmed upright and readable by the owner. |
| ESC-3 | Code read: `anet_screen_panel_answers` returns true; the start returns FAILED when the bus or a command is refused. | 2026-12-02. |
| ESC-4 | The same opening with and without the screen. | 2026-12-02: history FNV a4783298 both ways, equal to the host build's; 11.63 tokens/s against 11.74–12.04 without (about 2 %). The context is 336 tokens with the screen's line buffer, 352 without. |
| ESC-5 | The three S3 chat images rebuilt; `ctest -R anet_chat` on the host. | 2026-12-02: no screen 1,732 symbols, SSD1306 1,921, ST7735S 2,008, none from a radio; `anet_chat_tests` and `anet_chat_kernel_tests` pass. |

## Design

`panel_tft320x240.c` is one more back end behind `screen_panel.h`: a single SPI device with CS and RS driven by hand, a 320 × 16 RGB565 line buffer in DMA memory, each font pixel drawn 2 × 2, giving 26 characters by 15 lines in landscape. `screen_panel.h` now gives each controller its width and line count, so `chat_screen.c` lays out the same status for every screen. In completion mode the link's reading event carries the opening, and the screen adds it to the text before the story, so the screen shows what was asked as well as the answer.

Alternatives considered: an ILI9341 driver (the screen did not start with it); ESP-IDF's LCD panel component (more code for one fixed screen, and the S3 back ends already use the plain SPI driver).

Trade-offs: the line buffer costs 16 tokens of context. Reversible: the screen is one build option.

## Risks and open questions

- **No presence check**: with the data-out line unwired, a missing or broken screen still reports working.
- Other ESP32 boards with built-in screens use other pins and controllers; each needs its own back end.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-02 | Approved | Ibrahim Rayamah | "this should run on the screen" |
| 2026-12-02 | Implemented | Claude, for Ibrahim Rayamah | Evidence above, from the board at hand |
