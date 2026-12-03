# The ESP32-S3 on the microcontroller tier

`micro/` runs models on an Espressif ESP32-S3 with Espressif's ESP-NN kernels (specs/0112). The board needs 16 MB of flash, and 8 MB of PSRAM for models whose arena does not fit in internal RAM. It runs trees, small dense nets, CNNs, LSTMs, binary nets and small encoders. A separate chat firmware runs one small language model, Antinet Codon Beta (specs/0113, below).

## What runs where

| Step | Where | Command |
|---|---|---|
| Build the image and the firmware | Build machine, `--network none` | `micro/scripts/run-esp32s3-suite --firmware <device key>` |
| Run the test suite on a board | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --board <port>` |
| Write a tree model for the board | Build machine | `anet-micro-trees <model.trees> <file>` |
| Sign a model | Build machine | `anet-sign micro-model <model> --key <signing-key.json> --out <signature>` |
| Upload, run, roll back | The host the board is plugged into | `anet-micro-link put / infer / rollback / info` |

`anet-micro-link` finds the one ESP32-S3 board plugged in over USB by its USB IDs; with none or several plugged in it says so, and `--port <path>` names the port.

The device key is the 32-byte public half of the site's signing key (`anet-sign micro-model ... --public-out <file>`). It is built into the firmware; the board serves only models whose signature verifies under it.

## Model slots and rollback

The firmware keeps two model slots. An upload goes to the slot not being served and is served only after its signature verifies and it loads; the slot served before stays as it was, and `rollback` serves it again after verifying it once more. An upload, even a refused one, replaces whatever the other slot held, so the board keeps one earlier model; every earlier version stays in `anet`'s model store. At start the board serves the active slot only if it verifies, and never switches slots by itself.

Each load and each answer comes back as a record naming the target, the kernel library, the model's SHA-256, the slot, the precision, the arena used and where it went, and the time taken.

## Security notes for integrators

- The firmware links no Wi-Fi, Bluetooth or network stack; the build refuses an image that does. The board's only way in is its USB serial link.
- A model that runs longer than 30 seconds restarts the board through the task watchdog, and `info` then names the watchdog as the reset reason.
- **Physical access is not covered by the firmware.** On a board whose eFuses are unburned, anyone who can put the chip into its download mode can write any firmware, with any device key. Secure boot V2 with flash encryption closes this, at the cost of a one-way eFuse change made by the site. No script or build in `micro/` burns eFuses or enables either; doing so is the site's decision, made with Espressif's tools.
- Antinet only advises: the firmware never drives a machine output. The one pin it may drive is the chat firmware's own status screen, and only when it is built in on purpose (below).

## Chat firmware: Antinet Codon Beta

The chat firmware (specs/0113) replaces the decision firmware on the board: one 13.8 MB chat model fills the 16 MB flash, so a board runs one or the other. Flashing the decision firmware back takes one command, and the chat model in flash stays where it is.

**Through `anet` (specs/0073).** With the board plugged into the machine that runs `anet`:

| Step | Who | Command |
|---|---|---|
| Write the site's device key, once | Anyone signed in | `anet board key device.key` |
| Build and flash the chat firmware with it, once | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chat device.key --board <port>` |
| Import the model, once | An Engineer | `anet import antinet-codon-1.0.0-beta.1-54m-2bit.bin --name codon --version 1 --role micro-chat` |
| Chat | An Engineer the first time, as it loads the model; then an Operator too | `anet run codon` |

The first `anet run codon` uploads the model to the board (about two minutes) when the board holds another one; later runs start at once. Running an earlier version from the store uploads it, which is how a board rolls back. The board's system prompt is built into its firmware, so a request with its own system prompt is refused, as is a conversation the board did not hold: `anet run` always continues the board's conversation one message at a time. Every reply is in `anet`'s records, without the message or the reply text.

**Without `anet`.** `anet-micro-link` talks to the board directly, for development and the factory:

| Step | Where | Command |
|---|---|---|
| Fetch the model | Build machine | `micro/scripts/fetch-third-party` (installs `vendor/micro/antinet-codon/antinet-codon-1.0.0-beta.1-54m-2bit.bin`, checked by SHA-256) |
| Build and flash the firmware | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chat <device key> --board <port>` |
| Build in a status screen (an SSD1306 128 × 64 over I2C) | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chat <device key> --display --board <port>` |
| Measure read speeds and step times, and self-test the kernels (never for a site) | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chat <device key> --diagnostics --board <port>` |
| Sign the model | Build machine | `anet-sign micro-model <model> --key <signing-key.json> --out <signature>` |
| Upload it | The host the board is plugged into | `anet-micro-link put <model> --signature <signature> --kind chat` |
| Chat | The same host | `anet-micro-link chat` |

`chat` sends each line typed as a message, and the reply prints as it streams. `/reset` starts a new conversation, and pressing Enter while a reply streams stops it. Each reply's record stays out of the conversation: `/record` prints the last one, `--records` prints each after its reply, and `--log <file>` appends each to a file as one JSON line, without the message or the reply. `--json` prints one JSON line a reply, record included, instead.

**Status screen (specs/0121).** Built with `--display`, the firmware drives an SSD1306 128 × 64 OLED wired to the board's 3V3 and GND, with SDA on GPIO8 and SCL on GPIO9 at address 0x3C; `--display-pins <sda>,<scl>` and `--display-address <0xNN>` set others. The top line shows the state (`starting`, `ready`, `reading`, `writing`, or `no model` with why below it), the middle six lines the reply's last lines, and the bottom line the last reply's tokens per second and the context used of its size. It redraws between generation steps, at most twice a second, and changes no reply. A board whose screen is missing or stops answering keeps chatting, and `anet-micro-link info` says `"screen": "absent"` or `"failed"`; without `--display` the image holds no screen code and says `"none built in"`.

**Limits.** The model has 54 million parameters at 2 bits and a 512-token context. It writes about 2.6 to 2.75 tokens a second, with the first text 3 to 5 seconds after a message, and the board takes about 20 seconds after a start to verify and load it. Its facts are often wrong: it is for small talk at a machine, and nobody may act on what it says. See `micro/targets/esp32s3/chat/model-card.md`.

**Signing and rollback.** The board verifies the model's signature at upload and at every start, before any byte of it is read, and serves nothing (saying why) when it does not verify. It keeps one model: an upload empties the slot before writing, so a stopped upload leaves nothing served, and an earlier version comes back by uploading it again from `anet`'s model store.

**Records.** Each reply ends with a record naming the target, the kernels, the model's SHA-256, the prompt and reply token counts, the time each took, the tokens per second, the context used, the earlier turns dropped and why the reply ended. The record's history FNV-1a equals the host build's when every token matched: `anet-chat-host` (built with the micro host build) answers the same prompts on a computer for that comparison.

## Original ESP32: Antinet Codon Story

An original ESP32 with 4 MB of flash and no PSRAM runs Antinet Codon Story, a 260K-parameter story model (specs/0122). Type the opening of a story; the board continues it, entirely on the chip, at about 12 tokens a second. Each message starts a new story. The board reaches the host through its USB serial bridge, so its port is always named.

| Step | Where | Command |
|---|---|---|
| Convert the model | Build machine | `uv run --locked python convert_codon.py --weights <checkpoint> --vocabulary <vocabulary> --out antinet-codon-story-1.0.0-beta.1-260k-f32.bin` in `tools/anet-convert-codon` |
| Sign it | Build machine | `anet-sign micro-model <model> --key <signing-key.json> --out <signature>` |
| Build and flash the firmware | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chip esp32 --chat <device key> --board <port>` |
| Build and flash it with the board's 2.8-inch screen showing the stories | Build machine with the board on USB | `micro/scripts/run-esp32s3-suite --chip esp32 --chat <device key> --display tft320x240 --board <port>` |
| Upload it (about 2 minutes) | The host the board is plugged into | `anet-micro-link --port <port> put <model> --signature <signature> --kind chat` |
| Write stories | The same host | `anet-micro-link --port <port> chat` |

With the screen built in, the board writes stories on its own: 8 s after the host or the last story, it continues the next of the openings in `micro/targets/esp32s3/chat/tests/story-openings.txt`. Any request from the host stops the story at once and is answered.

`anet-micro-link info` says `"text_mode": "completion"` for a story model. The board sizes its context to its free RAM (352 tokens on the board measured), and a reply stops at 256 tokens or the story's end.
