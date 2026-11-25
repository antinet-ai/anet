# 0104 NPU card follow-ups: model-parser fuzzing, driver in the SBOM, resampling on chat, Opus

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-5 for the Hailo-8/8L and Hailo-10H rows (wave 1); the items specs/0088 and specs/0099 owed to TODO.md "Hardware coverage (specs/0080)", item "Plug-in accelerators: Hailo-8/8L and Hailo-10H": a fuzz target for the runtime's model parser, the driver and firmware versions in the SBOM, resampling on the chat routes, Opus |
| Affects | new `accelerators/npu-card/fuzz/`, new `accelerators/scripts/fuzz-npu-card`, `engine/crates/anet-sbom` (an accelerators lock reader), `engine/crates/anet-explain` (resampling in the tokenizer), `engine/crates/anet-media` (Opus in Ogg and WebM), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("finish what is left for wave one … If you can't run the test here, just write the code, forget the test, put it in to do") |

## Problem and outcome

The card sub-engine answers decisions, chat, tools, images and speech on Hailo cards, but four gaps remain that a site or an auditor would hit:
- **Model files from outside are parsed by C++ that was never fuzzed.** The card runtime reads every `.hef` (header, protobuf, sections) before the card sees it. AGENTS.md section 1 asks for fuzzing of anything that reads model files from outside.
- **The SBOM does not say which kernel driver and firmware the card runtime needs.** The runtime refuses a driver whose version differs from its own, so a site cannot plan an install from the SBOM.
- **A voice clip at 44.1 kHz is refused on the chat routes** when the model's projector wants 16 kHz, although the transcription routes resample.
- **Browser recordings are refused.** Browsers record Opus in WebM (Chrome, Edge) or Ogg (Firefox), and the engine decodes no Opus.

Outcome:
- A libFuzzer target runs the card runtime's model parser under AddressSanitizer, with a regression corpus.
- `anet-sbom` lists the card runtime's pinned externals and the kernel driver and firmware versions it requires.
- The chat routes resample audio to the projector's rate where the model is loaded.
- Opus in Ogg and in WebM decodes in safe Rust, checked against the reference decoder's test vectors.

## Intent

Close the four card gaps that can be closed without a card.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** every wave-1 item is finished; checks that need hardware not at hand go to TODO.md.
- **Read from source, 2026-11-25:**
  - **Parser:** `Hef::create(const MemoryView &)` (`accelerators/npu-card/line-*/anet_accel_rt/libanet_accel_rt/src/hef/hef.cpp`) parses a model from memory without a device; the card worker reaches it through the bridge (specs/0088).
  - **Driver check:** `validate_driver_version` refuses a driver whose major, minor and revision differ from the library's, which `libanet_accel_rt/CMakeLists.txt` sets (`ANET_ACCEL_RT_MAJOR_VERSION` and its two siblings); the firmware's major is the line's `FIRMWARE_VERSION_MAJOR` (5 or 4).
  - **Rate refusal:** `anet-explain`'s tokenizer refuses audio whose rate differs from the projector's (`Refusal::AudioSampleRate`); the tokenizer runs where the model is loaded (in process or in the model worker), which is the first place the projector's rate is known. `anet-media::resample_mono` (rubato, specs/0099) already resamples for the transcription routes.
  - **Containers:** the pinned `symphonia` 0.6.1 reads Ogg and Matroska/WebM and hands over Opus packets with the codec's identification header, but carries no Opus decoder.
- **Read from crates.io, 2026-11-25:** three pure-Rust Opus decoders publish: `opus-decoder` 0.1.1 (MIT or Apache-2.0, "no unsafe, no FFI", March 2026), `opus-rs` 0.1.42 (BSD-3-Clause, encoder and decoder, updated 2026-11-10) and `ropus` 0.12.18 (BSD-3-Clause, compiles C at build time). The RFC 8251 test vectors (`opus_testvectors-rfc8251.tar.gz`, opus-codec.org) are the reference decoder's conformance set, compared with its `opus_compare` tool.

## Scope

In scope:
- The fuzz target for both runtime lines, its build script, a 30-minute run and a regression corpus.
- The accelerators lock in the SBOM with the driver and firmware versions.
- Resampling in the tokenizer.
- Opus in Ogg and WebM, after the decoder passes the RFC 8251 vectors.

Out of scope:
- Runs on a Hailo card (owed to TODO.md as before).
- Opus in other containers (MP4, CAF), and Opus encoding.

## Requirements

| ID | Requirement |
|---|---|
| CFU-1 | `accelerators/npu-card/fuzz/` SHALL hold a libFuzzer target that passes its input to the runtime's `Hef::create(const MemoryView &)` and, when that succeeds, reads the model's network groups and stream infos. `accelerators/scripts/fuzz-npu-card <line-5|line-4> <seconds>` SHALL build the runtime and the target with clang, AddressSanitizer and UndefinedBehaviorSanitizer in the pinned build image with `--network none`, and run it for the given time seeded with the test models' headers. |
| CFU-2 | Every input that crashed the target SHALL be fixed in the runtime and kept in `accelerators/npu-card/fuzz/regression/`, and the script SHALL replay the regression corpus before fuzzing and fail on any crash. |
| CFU-3 | WHEN given `--accelerators-lock <accelerators/third-party.lock> --accelerators-line <npu-card-5|npu-card-4>`, `anet-sbom` SHALL add the line's pinned externals as components, and a component for the card's kernel driver whose version is the runtime's own version read from that line's `libanet_accel_rt/CMakeLists.txt`, and one for the card firmware with the line's firmware major. IF either version cannot be read, THEN it SHALL fail naming the file. |
| CFU-4 | WHEN audio reaches a model whose projector names a sample rate other than the audio's, the tokenizer SHALL resample it to the projector's rate with `anet-media::resample_mono` instead of refusing. IF resampling fails, THEN it SHALL refuse with the resampler's reason. |
| CFU-5 | `anet-media::decode_audio` SHALL decode Opus in Ogg and in WebM to mono samples at 48 kHz, under the same length bound as the other formats, with a pure-Rust decoder that contains no `unsafe` code it adds. The decoder SHALL be chosen only after its output passes the 12 RFC 8251 test vectors under the reference `opus_compare` check, recorded in the status log. |
| CFU-6 | `anet-media`'s audio fuzz target SHALL be seeded with Opus in Ogg and WebM and run for 20 minutes without a crash. |
| CFU-7 | `security/threat-model.md` SHALL list the card runtime's model parser as fuzzed and the Opus decoder as a reader of outside bytes. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CFU-1 | `fuzz-npu-card line-5 1800` and `fuzz-npu-card line-4 1800`. | |
| CFU-2 | The regression replay; a crash input planted in the corpus fails it. | |
| CFU-3 | A unit test of the lock reader and version parser; an SBOM written with both options. | |
| CFU-4 | A tokenizer test with a 44.1 kHz clip on a 16 kHz projector; the serve chat test with a 22.05 kHz WAV. | |
| CFU-5 | The RFC 8251 vectors; unit tests decoding an Ogg Opus and a WebM Opus clip. | |
| CFU-6 | `cargo +nightly fuzz run decode_audio` for 20 minutes. | |
| CFU-7 | Review. | |
| Owed | A chat answer and a transcription on a Hailo-10H from a browser recording at 48 kHz. | TODO.md "Not yet verified" |

## Design

**Fuzz the parser apart from the card.** `Hef::create` needs no device, so the target links the runtime built with sanitizers and coverage and calls the parser directly. The runtime is built once per line inside the pinned image with clang added; the target lives beside the lines, not inside the imported tree.

**Driver version from the runtime's own build file.** The runtime refuses any driver but its own version, so the version the SBOM must state is the runtime's. Reading it from the line's CMake file keeps one source.

**Resample where the rate is known.** The projector's rate is known only once the model is loaded, which happens where the tokenizer runs. Resampling there handles both in-process and worker loads with one change, and the worker's memory cap bounds the resampler's buffers.

**Choose the Opus decoder by test, not by name.** No pure-Rust Opus decoder is yet widely trusted, so CFU-5 makes the RFC 8251 vectors the gate: the first candidate that passes all twelve is taken, in the order `opus-decoder` (no unsafe at all), `opus-rs`, `ropus` (only if built without C). libopus in a capped worker stays the fallback if none passes, and would need its own spec.

**Alternatives considered:**
- *libopus in the service process.* Rejected: C parsing outside bytes in the service, against the rule that readers of outside bytes in the service are memory-safe or isolated.
- *Resampling in the service before the model loads.* Rejected: the service does not know the projector's rate until the load.

## Risks and open questions

- **Young Opus decoders:** a decoder that passes the vectors may still have bugs the vectors miss; CFU-6's fuzzing narrows that.
- **No card here:** every card run stays owed.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
