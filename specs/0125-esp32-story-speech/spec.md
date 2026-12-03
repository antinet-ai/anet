# 0125 Microcontroller tier: the ESP32 board reads its stories aloud

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-12-02 ("let's add sound, no matter how robotic it sounds"); extends specs/0123 and specs/0124 |
| Affects | new `micro/speech/` (an imported formant speech synthesizer, renamed and edited as ours), `micro/CMakeLists.txt`, new fuzz target and regression inputs in `micro/fuzz/`, new host test in `micro/tests/`, `micro/targets/esp32/chat/firmware/` (speech through the DAC), `micro/targets/esp32/device.cmake`, `micro/scripts/run-esp32s3-suite` (`--speech`), `docs/micro-esp32s3.md`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-02 ("let's add sound, no matter how robotic it sounds") |
| Model change | No |

## Problem and outcome

The story board of specs/0124 writes stories on its screen with no host, but a person must stand at the screen to follow them. The board (ESP32-024 / HW-950) carries a speaker socket ("SPEAK") behind an amplifier.

Outcome: with a speaker plugged in, the board reads each story aloud as it writes it, in a plain robotic voice made on the chip.

## Intent

Speak the story text the board shows, through the board's own speaker, with no model and no data beyond the firmware.

## Context

- **Seen** in the owner's photo of 2026-12-02: a two-pin socket marked "SPEAK" beside an 8-pin amplifier, a battery socket with a charger and a power switch, a 16-pin touch controller, a microSD slot and the headers P3 and CN1.
- **Guess**: the amplifier is fed from the ESP32's DAC on GPIO26, as on other boards of this design; confirmed by ear (SPK-5).
- **Read from source**, ESP-IDF v6.1.1 `components/esp_driver_dac`: the ESP32's DAC has a continuous mode fed by DMA, 8-bit samples, at 19.6 kHz and up with the default clock; `dac_continuous_write` blocks until the samples are loaded.
- **Read from source**, the imported synthesizer (a C formant synthesizer of about 4,700 lines with English letter-to-sound rules): it renders 8-bit samples at 22,050 Hz through a per-sample callback, one utterance of up to 254 characters at a time, with about 3.5 KB of working state and its rule and formant tables as constants, which stay in flash.
- **Read from source**, the imported synthesizer: every variable and function is global with short names (`speed`, `pitch`, `Init`, `Render`, `A`, `X`, `Y`), and its letter-to-sound pass walks its 256-byte input buffer with 8-bit indexes.
- **Measured**, specs/0123: with the screen the story firmware serves a 336-token context; the firmware needs at least 256 (specs/0122 E32-8).
- **Read from source**, the chat firmware: the story service runs on core 0; core 1 runs nothing of ours.

## Scope

In scope: the synthesizer under `micro/speech/`, a host build with tests and a fuzz target, and speech in the ESP32 story firmware with the screen (`--display tft320x240 --speech`).

Out of scope: other voices, languages or a better voice model; the ESP32-S3 (no speaker on its boards at hand); volume control; touch, the microSD card and the battery (later specs).

## Requirements

| ID | Requirement |
|---|---|
| SPK-1 | `micro/speech/` SHALL hold the imported synthesizer renamed and edited as ours: one public header (`anet_speech.h`), every other symbol private to the library, no debug printing, and no allocation; it SHALL build on the host and for the ESP32. |
| SPK-2 | `anet_speech_say(text, size, sample, context)` SHALL speak up to `ANET_SPEECH_MAX_TEXT` bytes of any bytes: letters, digits, spaces and `. , ? ! ' -` are spoken, every other byte is read as a space; it SHALL return an error for a longer text or a NULL callback, and the samples for the same text SHALL be the same on every run. |
| SPK-3 | The synthesizer SHALL have a fuzz target that speaks arbitrary input, with regression inputs, and SHALL run 120 s clean under ASan and UBSan. |
| SPK-4 | WHEN built with `--speech`, the ESP32 firmware SHALL speak, on core 1, the text the screen shows of each story (the opening and the continuation), a sentence at a time, through the DAC on GPIO26 at 22,050 Hz; a new story SHALL stop the speech of the last one. |
| SPK-5 | Writing SHALL wait for speech: while more than 160 bytes of story text are not yet spoken, the story SHALL pause between steps, with the watchdog fed; the next story written alone SHALL start only once the last is spoken. |
| SPK-6 | The story text SHALL stay token for token what it is without speech, and the context SHALL stay at least 256 tokens. |
| SPK-7 | IF the DAC or the speech task cannot start, THEN the firmware SHALL stop the board at start naming the call (specs/0122 E32-14). |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| SPK-1, SPK-2 | Host test: a sentence gives a non-silent sample stream of a plausible length, the same on two runs; bytes outside the spoken set give the same samples as spaces; a text of `ANET_SPEECH_MAX_TEXT + 1` bytes and a NULL callback are refused; `nm` on the library shows only `anet_speech_` symbols. | |
| SPK-3 | The fuzz target replays its regression inputs and runs 120 s. | |
| SPK-4, SPK-5 | The board with a speaker: the stories are heard as they are written (the owner's ear). | |
| SPK-6 | The 10 openings on the board with speech: history FNVs equal those of specs/0122; `info` reports the context. | |
| SPK-7 | Code read. | |

## Design

**The synthesizer.** The imported C sources are compiled as one translation unit, `anet_speech.c`, which includes them, so every variable and function they define is made `static`; their working state is one static structure, not a heap allocation; their debug printing is removed; their tables stay `const` in flash. `anet_speech_say` maps the text to the spoken set, upper-cases it, runs the letter-to-sound rules and renders, passing each sample to the caller.

**On the board.** A speech task pinned to core 1 takes story text from a 1,280-byte stream buffer, gathers it into sentences (ending at `.`, `!`, `?`, a line break, 200 bytes, or 600 ms with nothing new), speaks each and writes the samples to the DAC in 256-sample blocks. The firmware's observer passes the screen each event and copies the opening and each piece of text into the buffer; a new story empties the buffer and makes the task drop the rest of the sentence it is speaking. The step callback waits, feeding the watchdog and drawing the screen, while more than 160 bytes are unspoken; the opening (at most 1,024 bytes) always fits the emptied buffer.

Alternatives considered: a phoneme-to-waveform neural voice (megabytes of weights against 4 MB of flash shared with the story model); recorded words (cannot say arbitrary story text); the same synthesizer in its original form, which renders a whole utterance into a 220 KB buffer (over the RAM).

Trade-offs: the voice is robotic and its letter-to-sound rules mispronounce some words; writing slows to the pace of speech; the buffers cost some context. Reversible: speech is one build option.

Open-source search (SPEC-19): small English text-to-speech engines for microcontrollers were compared: a formant synthesizer with letter-to-sound rules in about 4,700 lines of C (two versions: one renders into a 220 KB buffer, one streams per sample), and larger engines that need megabytes of data. The streaming version is imported and edited as ours.

## Risks and open questions

- The speaker's wiring is a guess until heard; if GPIO26 is silent, GPIO25 is the other DAC output.
- The imported code walks fixed buffers with 8-bit indexes; the fuzz target is what shows it safe on any input.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-02 | Approved | Ibrahim Rayamah | "let's add sound, no matter how robotic it sounds" |
| 2026-12-02 | Paused | Ibrahim Rayamah | No speaker to hear it; resume when one is at hand (TODO.md) |
