# 0121 ESP32-S3 chat firmware: a status screen

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-11-30 (an SSD1306 OLED wired to the chat board), amended 2026-12-01 for the replacement screen (a 1.44-inch ST7735S colour module, SKU MAR1441) |
| Affects | `micro/targets/esp32s3/chat/firmware/` (the screen), `micro/targets/esp32s3/chat/link/` (the information record's screen field), `micro/targets/esp32s3/device.cmake` (ESP-IDF's `esp_lcd`, `esp_driver_i2c` and `esp_driver_spi` components), `micro/scripts/run-esp32s3-suite` (`--display`), `engine/crates/anet-micro-link` (decoding the screen field), `micro/scripts/check-esp32s3-chat`, `docs/micro-esp32s3.md`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-30 ("Approve and build"); the ST7735S amendment 2026-12-01 ("start and complete") |
| Model change | No |

## Problem and outcome

A person standing at the chat board cannot see whether it is ready, busy or stuck, or what it is saying, without a computer plugged in and a terminal open. A small screen on the board answers that at a glance.

Outcome:
- With a supported screen wired to the board, the chat firmware shows on it whether the model is served, the reply as it streams, and the reply's speed and context used.
- A board with no screen, or a screen that stops answering, keeps chatting exactly as before, and says so in its information record.
- Replies are unchanged: the same tokens as without the screen, and speed within 2 % of it.

## Intent

Give the chat board a calm status screen that never changes what the model says or how the link behaves.

## Context

- **Decided by** Ibrahim Rayamah, 2026-11-30: a 0.96-inch I2C OLED with an SSD1306 controller, 128 × 64 pixels, wired GND to GND, VDD to 3V3, SCK to GPIO9 and SDA to GPIO8 (photo of the wiring, 2026-11-30). That module overheated on the bench and was replaced.
- **Decided by** Ibrahim Rayamah, 2026-12-01: the replacement is a 1.44-inch SPI colour module, labelled "Driver: ST7735, Dots: 128X128, Bus: SPI, SKU: MAR1441" (photo of the module and its bag). Its wiring: CS to GPIO10, RST to GPIO8, RS to GPIO9, SDI to GPIO11, CLK to GPIO12, LED to 3V3, GND to GND, VCC to 3V3.
- **Read from the maker's page**, LCDWIKI "1.44inch Arduino SPI Module ST7735S SKU:MAR1441": driver IC ST7735S, 128 × 128, 16-bit RGB565, 4-wire SPI; pins 1 VCC (3.3 V to 5 V), 2 and 3 GND, 4 and 5 NC, 6 LED (backlight, on when high, "connect 3.3V always bright", 33.4 mA), 7 CLK, 8 SDI, 9 RS (register or data select), 10 RST (reset, active low), 11 CS (active low).
- **Read from the controller's datasheet**, ST7735S V1.1 (2011-11), from the maker's page: write clock cycle at least 66 ns and read clock cycle at least 150 ns (§8.4); the serial data line is read back after an 8-bit read command (§9.4.4); RDID1 (DAh) returns the manufacturer ID 0x7C after power-on, software reset and hardware reset (§10.1.34); a reset pulse is at least 10 µs, and the next command waits 120 ms after a reset or after SLPOUT (§9.17, §10.1.2, §10.1.12); display RAM is 132 × 162, so a 128 × 128 panel sits at a column and row offset set by the module's maker (§9.9).
- **Read from source**, ESP-IDF v6.1.1 (`vendor/micro-esp32s3-downloads/esp-idf-v6.1.1.zip`): `components/esp_lcd/src/esp_lcd_panel_ssd1306.c` and `components/esp_lcd/i2c/esp_lcd_panel_io_i2c.c` drive an SSD1306 over the I2C master driver (`components/esp_driver_i2c`); the panel takes 1-bit pixel rows through `esp_lcd_panel_draw_bitmap`; `examples/peripherals/lcd/i2c_oled` uses address 0x3C at 400 kHz. ESP-IDF has no ST7735 driver (its RGB drivers are ST7789 and NT35510); its SPI panel transport `components/esp_lcd/spi/esp_lcd_panel_io_spi.c` sends commands, parameters and pixel data and reads parameters back over one bidirectional data line (`sio_mode`), but at one clock for both, which cannot meet the ST7735S's slower read clock without slowing every write; the SPI master driver (`components/esp_driver_spi`) takes several devices on one bus, each at its own clock.
- **Read from the ESP32-S3 technical reference**: GPIO10, 11 and 12 are SPI2's own pins (CS0, D, CLK) through the IO MUX; GPIO8 to 12 are free on the chat board (flash on 26 to 32, octal PSRAM on 33 to 37).
- **Read from source**, specs/0113 and 0115: the chat service calls its platform's `watch_step` after every generation step (about 0.4 s apart); the original status display was left out on import (ES3C-3); the reply is flash-read bound at about 2.5 tokens/s.
- **Guess**: a whole SSD1306 frame (1,024 bytes) takes about 25 ms over I2C at 400 kHz, and a whole ST7735S frame (32,768 bytes) about 18 ms over SPI at 15 MHz; confirmed by measuring the reply speed with and without the screen (SCR-6).
- **Guess**: the MAR1441's offset of its 128 × 128 panel in the 132 × 162 RAM; measured on the board by drawing a one-pixel border, and pinned in the firmware.
- **Read from source**, `docs/micro-esp32s3.md`: "the firmware never drives a pin or an output". A screen is a pin the firmware drives, though never a machine output.

## Scope

In scope:
- The SSD1306 at 128 × 64 over I2C, on build-time pins and address (default SDA GPIO8, SCL GPIO9, 0x3C), in the chat firmware only.
- The ST7735S at 128 × 128 over SPI as wired on the MAR1441 module, on build-time pins (default CS GPIO10, RS GPIO9, RST GPIO8, SDI GPIO11, CLK GPIO12), in the chat firmware only, with its backlight on the 3V3 rail.
- What it shows: the state, the reply's last lines, the speed and the context used.

Out of scope:
- Other controllers, sizes or modules (another ST7735 module may sit at another offset; a later spec per screen).
- Switching the backlight from a pin.
- The decision firmware's screen (tracked in TODO.md if wanted).
- Anything typed on the board itself: messages still come only over the link.

## Requirements

| ID | Requirement |
|---|---|
| SCR-1 | WHERE the chat firmware is built with a screen (`run-esp32s3-suite --chat <key> --display ssd1306` or `--display st7735s`, pins set at build time), the firmware SHALL drive that screen; built without it, the image SHALL hold no screen code and drive no screen pin. |
| SCR-2 | WHILE the firmware runs with a screen, the screen SHALL show one header line with the state (`starting`, `ready`, `reading` while the prompt is read, `writing` while the reply streams, `no model` with the refusal's first words), the reply's last lines word-wrapped at 21 characters (6 lines on the SSD1306, 14 on the ST7735S), and a footer line with the last reply's tokens per second and the context used of the context size. |
| SCR-3 | The firmware SHALL redraw the screen only between generation steps and at most every 500 ms, and SHALL NOT change any byte the link sends or any token the model picks. |
| SCR-4 | IF the screen does not answer at start or stops answering, THEN the firmware SHALL keep serving the link without the screen, SHALL stop drawing, and its information record SHALL say the screen is absent or failed. On the ST7735S, answering means RDID1 reads 0x7C, checked at start and before every redraw. |
| SCR-5 | The information record SHALL carry the screen's state (none built in, working, absent, failed) as a new version of the record, and `anet-micro-link info` SHALL decode it. |
| SCR-6 | With a screen, the board's replies to the 10 parity prompts SHALL be the host build's token for token, and its tokens per second within 2 % of the same build without a screen. |
| SCR-7 | The chat image with a screen SHALL link no radio or network code (specs/0112 ES3-5's check). |
| SCR-8 | On the ST7735S, the screen SHALL draw light text on black and use colour only for an abnormal state (`no model`, in amber), as the operator screens rule asks (ISA-101). |
| SCR-9 | The ST7735S SHALL be driven within its datasheet: writes at no more than 15 MHz, reads at no more than 6.6 MHz, a reset pulse of at least 10 µs and 120 ms before the next command after a reset or SLPOUT. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| SCR-1, SCR-7 | Each build: `check-esp32s3-radio`; the image without `--display` has no `esp_lcd` symbol. | 2026-11-30, e92ceb59 (SSD1306): without `--display`, 1,718 symbols, none from a radio or network stack, and no `esp_lcd`, `i2c_master`, `ssd1306` or screen symbol (the ROM's `rom_i2c_master_reset` address is in both images); with it, 1,900 symbols, none from a radio or network stack. Text 310,007 bytes without, 334,679 with. ST7735S owed. |
| SCR-2, SCR-3, SCR-8 | On the board with the screen: each state seen on the screen while chatting through `anet-micro-link chat`, photographed. | Owed (the SSD1306 overheated before it answered; the ST7735S replaces it). |
| SCR-4, SCR-5 | On the board: the screen unplugged before a start (`info` says absent, chat works); unplugged mid-reply (`info` says failed, the reply completes); `anet-micro-link` unit test of the new record. | 2026-11-30, e92ceb59: host chat tests 10 of 10, among them the screen's events matching what the host is sent and the record's four screen states; `anet-micro-link` tests 18 of 18, versions 2 and 3 decoded and an unknown state refused; chat link fuzz target replayed its 12 regression inputs and ran 120 s clean. On the board with the SSD1306 build and no screen answering: `info` says `"screen": "absent"` and a chat reply completes. ST7735S absent and failed paths owed. |
| SCR-6 | The 10 parity prompts on the board with the screen against the host build, and tokens per second with and without the screen. | Owed. |
| SCR-9 | The build's SPI clocks and the reset and wake waits read from the source; RDID1 reads 0x7C on the board. | Owed. |

## Design

**ESP-IDF's drivers, our own text.** ESP-IDF drives both controllers' buses: its `esp_lcd` SSD1306 panel driver over its I2C transport, and its SPI master driver for the ST7735S. The text layer is shared: 21 characters a line from one 6 × 8 font, a header, the reply's last lines and a footer. Each controller has a small back end that knows only how to start the screen, check it answers and send one text line's pixels; a redraw sends only the lines whose text changed since the last one, so a streaming reply usually costs one or two lines. No graphics library: a status screen needs text only.

**SSD1306.** The firmware sends each changed line as one 128-byte page with `esp_lcd_panel_draw_bitmap`.

**ST7735S.** ESP-IDF has no ST7735 panel driver, so the back end sends the datasheet's own sequence over ESP-IDF's SPI master driver: a hardware reset (RST low for at least 10 µs, then 120 ms), SLPOUT and 120 ms, COLMOD for 16-bit colour, MADCTL, the whole 132 × 162 RAM cleared to black, DISPON. The frame and power registers keep the values the controller loads at reset. Two SPI devices share SPI2 on its own IO MUX pins: one writes at no more than 15 MHz, the other reads RDID1 at no more than 6.6 MHz over the same data line, since the module brings out no separate read line; the firmware drives CS and RS itself so both devices address the one chip, and refuses to draw if the driver's actual clocks exceed the datasheet's. The screen is drawn one text line (128 × 8 pixels, 2 KiB) at a time from a single line buffer in internal RAM, so a whole 32 KiB frame is never held. The panel's offset in the controller's RAM is the MAR1441's, measured on the board and pinned.

**Drawn between steps.** The chat service already calls `watch_step` after every generation step; the firmware draws from there when 500 ms have passed, so a redraw never lands inside a step and never touches the model's buffers. The text streamed to the host is copied into a small ring of the last lines, never read back.

**A screen failure is reported, not fatal.** The screen is a convenience: a board without one, or with a loose wire, still chats, and the information record says why the screen is dark. An SPI write cannot fail when the screen is gone, so the ST7735S back end reads the controller's ID before each redraw to notice it.

**Built in on request.** The pins could be used by something else on another board, so the screen is a build option, off by default, with its controller and pins named at build time.

Alternatives considered:
- **A graphics library (as ESP-IDF's example does).** Not chosen: tens of kilobytes of code and RAM for text a 6 × 8 font covers.
- **ESP-IDF's ST7789 driver for the ST7735S.** Not chosen: its start sequence sends an ST7789-only command (RAMCTRL) that the ST7735S does not define, and a driver named for one controller running another misleads the next reader.
- **A community ST7735 component.** Not chosen: the start sequence is five datasheet commands, less than a pinned third-party component would add.
- **A whole-frame buffer for the ST7735S.** Not chosen: 32 KiB of internal RAM for what one 2 KiB line buffer draws.
- **Drawing on its own task.** Not chosen: a second writer to the bus and to the frame needs locking, and drawing between steps is already frequent enough.
- **The original project's status display.** Not chosen: it was for one particular board's screen and was left out on import (specs/0113 ES3C-3).

Reversible: the screen is one build option and one folder; a build without `--display` is today's image.

Open-source search (SPEC-19): ESP-IDF's own `esp_lcd` SSD1306 driver, SPI transport and its `i2c_oled` example were read and are used as ESP-IDF components (Apache-2.0, already in the SBOM with ESP-IDF). Graphics libraries and third-party ST7735 components were rejected above. The 6 × 8 font is drawn here (`make-screen-font`).

## Risks and open questions

- **The ID read:** the MAR1441's SDI pin is assumed to reach the controller's bidirectional data line directly. If RDID1 does not read 0x7C on the board, presence cannot be checked over SPI, and this spec comes back for a decision before the ST7735S is built further.
- **The panel offset** is measured on the one module at hand; another batch of the same SKU may differ.
- **Speed:** the 2 % bound (SCR-6) rests on guesses of 25 ms and 18 ms a frame; if the measurement is worse, the redraw interval grows before the bound is relaxed.
- **Power:** the backlight draws 33.4 mA from the board's 3V3 rail. The first module overheated, most likely from swapped power; each module's VCC and GND are read from its own labels before it is powered.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-11-30 | Draft | Claude, for Ibrahim Rayamah | Written from the wiring photo and ESP-IDF v6.1.1's source |
| 2026-11-30 | Approved | Ibrahim Rayamah | "Approve and build" |
| 2026-11-30 | Approved | Claude, for Ibrahim Rayamah | Built (e92ceb59). On the board no I2C device answers at 0x3C or 0x3D on GPIO8 and 9 in either order, nor on any of 600 pairs of 25 free GPIOs (a scan build that was not kept): the screen gets no power or a wire is loose; SCR-2, SCR-3, SCR-4's failed path and SCR-6 wait for it |
| 2026-12-01 | Draft | Claude, for Ibrahim Rayamah | The SSD1306 overheated and was replaced by a MAR1441 ST7735S module over SPI; amended to add it (SCR-1, SCR-2, SCR-4 amended; SCR-8, SCR-9 added), from the maker's page and the ST7735S datasheet |
| 2026-12-01 | Approved | Ibrahim Rayamah | "start and complete"; the ST7735S runs on ESP-IDF's SPI master driver, not its LCD SPI transport, whose single clock cannot meet both the write and the read limit |
