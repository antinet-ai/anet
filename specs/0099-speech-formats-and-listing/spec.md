# 0099 Speech formats and the model list

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0097 (its owed items: other audio formats, resampling, speech models in `/v1/models`); specs/0096 (its owed item: `vision` in the list before a card model loads) |
| Affects | `engine/crates/anet-media` (audio decoding through `symphonia`, resampling through `rubato`), `engine/crates/anet-npu-card` (the compiled model's configuration, read without the runtime), `engine/crates/anet-serve` (the transcription route, the chat routes' audio, `/v1/models`), `engine/deny.toml`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-24 ("do these") |

## Problem and outcome

A technician records a defect note on a phone or a tablet and sends it to the site's speech model. The phone saves M4A, the tablet's recorder 44.1 kHz WAV, a handheld MP3; today every one of them is refused, because the service takes WAV at exactly 16 kHz. An integrator writing the client asks `/v1/models` which models it can use and gets no speech models at all, and a card vision-language model looks like a text model until someone has already loaded it.

Outcome: a clip in WAV (any common sample rate and depth), FLAC, MP3, AAC in MP4 or M4A, or Vorbis in Ogg is transcribed, resampled to the model's 16 kHz; Opus is refused by name. `/v1/models` lists the site's speech models with `audio`, and a card vision-language model with `vision`, before either is loaded.

## Intent

Decode the common recorded formats through Rust decoders only, resample to the speech model's rate, and make the model list tell a client what each card and speech model takes without loading it.

## Context

- **Read from source (`anet-media`, `anet-serve`):** `decode_wav` takes 16-bit PCM or 32-bit float, mono or stereo, through `hound`, checks the duration from the header before reading samples, and either requires a rate or leaves it to the caller. The transcription route requires 16 kHz; the chat routes leave the rate to the model's projector, which refuses a rate other than its own (`Refusal::AudioSampleRate`). The crate's stated property is that media are decoded "through Rust decoders only" (specs/0026, VIS-2).
- **Cited, 2026-11-24:** `symphonia` 0.6.1 is the established pure-Rust audio decoding library: WAV (PCM, float, ADPCM), FLAC, MP3, AAC-LC, Vorbis, and the RIFF, ISO MP4 and Ogg containers. It has no Opus decoder of its own: its Opus support is an adapter over the C `libopus`. The pure-Rust Opus decoders found (`opus-decoder`, `ruopus`, `opus-rs`) are 0.1 releases from 2026, one stating it has no fuzz harness.
- **Cited, 2026-11-24:** `rubato` 5.1.0 is the established Rust audio resampler, with band-limited sinc interpolation.
- **Read from source (runtime line 5) and measured on the test models, 2026-11-24:** a compiled model (`.hef`, header version 3) starts with a 56-byte big-endian header (magic `0x01484546`, version, protocol-buffer size, then the version-3 fields with the padding size at byte 28). The protocol buffer's field 7 lists external resources (offset, size, name, xxh3 checksum), placed from `56 + proto size + padding`. The card's language models carry `hailo-config.json` there: Qwen2-VL-2B's names `image_pad`, Whisper-Base's names `num_mel_bins` and `task_transcribe_token_id`, Llama 3.2 1B's neither. The protocol buffers measure 2.5 MB (Llama), 5.7 MB (Qwen2-VL), 0.2 MB (Whisper); the configurations 1.3 to 4.9 KB. The worker classifies a model from the same keys (specs/0096 CVL-2, specs/0097 CST-2).
- **Read from source (`anet-serve`):** the list already reads files of the store without loading them: a GGUF entry's header for the estimate and a projector's header for `media`. A bundle whose header cannot be read is left out of the list with a warning.

## Scope

In scope:
- one audio decoder for the transcription and chat routes: WAV, FLAC, MP3, AAC in MP4 or M4A, Vorbis in Ogg, recognised from the bytes, not the file name;
- resampling to 16 kHz on the transcription route;
- speech models in `/v1/models` with role `transcription` and media `audio`;
- `vision` and `audio` in `/v1/models` for card models, read from the compiled model's configuration;
- fuzz targets for the decoder and the configuration reader.

Out of scope:
- Opus (in Ogg or WebM): refused by name, until a mature pure-Rust decoder exists or a spec decides on `libopus` in a worker;
- resampling on the chat routes (the model's rate is known only once it loads; a clip at another rate stays refused naming both rates);
- loading or unloading speech models through `/v1/models/load` and `/unload`;
- the runs on a Hailo-10H (owed since specs/0096 and 0097).

## Requirements

| ID | Requirement |
|---|---|
| SPL-1 | The media decoder SHALL decode WAV (8-, 16-, 24- and 32-bit integer and 32- and 64-bit float samples), FLAC, MP3, AAC in MP4 or M4A, and Vorbis in Ogg, recognised from the bytes, into mono f32 samples, through Rust decoders only; channels SHALL be averaged into one. |
| SPL-2 | IF a clip is in another format, carries Opus, has more than 8 channels or a rate of 0 or above 384 kHz, holds a non-finite sample or a float sample outside [-1, 1], or lasts longer than the site's `max_audio_seconds`, THEN the decoder SHALL refuse it naming the cause; the duration SHALL be checked from the container's header before decoding where the header states it, and decoding SHALL stop as soon as the decoded samples pass the bound. |
| SPL-3 | WHEN a clip for a speech model is at a rate other than 16 kHz, the transcription route SHALL resample it to 16 kHz with band-limited sinc interpolation, to within one sample of the length the ratio gives; a tone below 7 kHz SHALL keep its frequency. |
| SPL-4 | The chat routes SHALL decode audio with the same decoder, and the model's own rate check SHALL stay. |
| SPL-5 | `/v1/models` SHALL list each speech model (role `transcription`) by name with its digest, version, signer, size, an estimate of twice its entry, whether it is loaded, and media `audio`, under the caller's `list models` permission as the other models. |
| SPL-6 | WHEN `/v1/models` lists a model compiled for the card, the service SHALL read its header, its protocol buffer (at most 64 MiB) and its `hailo-config.json` resource (at most 1 MiB, its xxh3 checksum checked when non-zero) without the runtime, and SHALL list `vision` for a configuration naming `image_pad` and `audio` for one naming `num_mel_bins` and `task_transcribe_token_id`; IF the file cannot be read so, or its kind does not fit its role (a speech model with a chat role, a chat model with the role `transcription`, no configuration), THEN the bundle SHALL be left out of the list with a warning naming the cause. |
| SPL-7 | Each new parser SHALL have a fuzz target, run before the spec is Implemented; `security/threat-model.md` SHALL record the decoder and the reader; the new dependencies SHALL pass `cargo deny check`, with a workspace test run. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SPL-1 | `anet-media` tests: each format decoded from a clip made by a reference encoder (a fixed tone, its samples' frequency checked), 8- and 24-bit WAV, a stereo clip averaged. | 2026-11-24, macOS arm64: `anet-media --test audio` decodes 16-bit mono and stereo (averaged), 32-bit float, 8- and 24-bit WAV exactly, and FLAC, MP3, AAC in M4A and Vorbis in Ogg made by ffmpeg 8.1.1 from a one-second 440 Hz sine at 22.05 kHz, each lasting 0.95 to 1.15 s and holding 440 ± 5 Hz. The same suite passes on Linux arm64 in Docker. Passed. |
| SPL-2 | `anet-media` tests: an Opus clip, a text file, a 9-channel WAV, a float WAV above 1, a WAV and an MP3 over the bound (the MP3 without a stated duration) are refused naming the cause. | 2026-11-24: `refuses_opus_naming_it`, `refuses_bytes_of_no_audio_format` (text and empty, naming the formats), `refuses_nine_channels`, `refuses_a_float_sample_outside_the_unit_range`, `refuses_a_wav_over_the_bound_from_its_header`, `refuses_an_mp3_without_a_length_header_over_the_bound` (3.06 s against 2 s), `refuses_a_wav_cut_inside_its_header`, and the two fuzz findings below. Passed. The MP3 without a Xing header was refused from the length symphonia states for it, so the bound while decoding is shown only by review. |
| SPL-3 | `anet-media` tests: 44.1 kHz and 8 kHz tones resampled to 16 kHz, length and frequency checked; the transcription route test with a 44.1 kHz WAV and an M4A clip reaching the stub worker as 16 kHz samples. | 2026-11-24: `resamples_to_the_speech_rate_keeping_the_tone` (44.1 kHz at 1 kHz, 8 kHz at 440 Hz, 48 kHz at 6.5 kHz to 16 kHz: length within one sample, frequency within 5 Hz); Linux arm64 in Docker, `the_card_transcribes_and_translates_wav_clips`: a 44.1 kHz WAV of 0.5 s reaches the stub worker as 8000 samples and the M4A fixture within 15000 to 18500. Passed. |
| SPL-4 | `anet-serve` media tests pass unchanged, and a FLAC clip reaches the model in a chat request. | 2026-11-24, macOS arm64: `api::bounds::tests::chat_audio_takes_the_decoders_formats`: a FLAC `input_audio` part becomes 22.05 kHz samples in the conversation, the format `opus` is refused naming the formats taken, and an Opus clip sent as `ogg` is refused naming Opus; the media suite (`anet-serve --test media`, SmolVLM-256M) passes, 3 tests. Passed. |
| SPL-5 | Card media tests: the stub speech model listed with `audio` before and after a clip; a caller without the permission refused. | 2026-11-24, Linux arm64 in Docker: `the_card_transcribes_and_translates_wav_clips` lists the speech model with role `transcription`, media `audio`, twice its size and `loaded` false before its first clip and true after. The permission is the store's `read-models` listing that `/v1/models` already requires. Passed. |
| SPL-6 | `anet-npu-card` tests on the three test models (when present) and crafted headers; card tests: a vision-language model listed with `vision` before it loads, a mismatched role left out. | 2026-11-24: `compiled::tests` (crafted files: the three kinds, a wrong checksum, a configuration past the end, none, an older header, junk, malformed JSON, a cut or oversized description, an overlong number) and, with the card test models present, Llama 3.2 1B as text, Qwen2-VL-2B as vision, Whisper-Base as speech, the ResNet of header 3 refused for no configuration and the line-4 ResNet for its header; Linux arm64 in Docker: `the_card_vision_model_reads_images_as_frames` lists `vision` before the model loads, `card_models_of_the_wrong_role_are_left_out_of_the_list` leaves out a speech model signed as a chat model and a text model signed as `transcription`, and the card suites `card_chat` (4) and `card_tools` (1) pass with the stub models now real compiled-model files. Passed. |
| SPL-7 | Fuzz runs; review; `cargo deny check`; `cargo test --workspace` with the test settings. | 2026-11-24: fuzz targets `decode_audio` (`anet-media`) and `compiled_kind` (`anet-npu-card`). The first run of `decode_audio` found a panic in `symphonia-format-riff` 0.6.1 (`wave/chunks.rs:100`, a 16-bit multiply of a crafted channel count by the sample width), then the same header after two leading bytes, which the probe also finds; both are refused before the parser by a check of every `RIFF…WAVE` format chunk, with the two inputs kept as tests and seeds. After the fix: `decode_audio` 1,338,123 runs and `compiled_kind` 52,876,818 runs, 15 minutes each, no failure. `security/threat-model.md`: section "Audio formats and the card model list (specs/0099)" (reviewed). `cargo deny check`: advisories, bans, licences and sources pass, with MPL-2.0 (the `symphonia` crates) added to the allowed licences. Clippy with `-D warnings` on the three crates passes on macOS arm64 and Linux arm64. `cargo test --workspace --no-fail-fast` on macOS arm64 with every test setting: 831 passed, 0 failed, 12 ignored, in 87 binaries. Passed. |

## Design

**`symphonia` for every format, WAV included.** One decoder path means one set of bounds and one fuzz target; keeping `hound` for WAV beside it would double them. The decoder is probed from the bytes with a size-bounded in-memory source, and only the format and codec features in scope are compiled in.

**Opus refused, not bound to `libopus`.** `libopus` is well fuzzed, but it is C in the service process, breaking the decoder's stated Rust-only property; the pure-Rust ports are too young to be trusted with untrusted input. A worker process for `libopus` is the route if a site needs browser recordings, which a later spec can take.

**Resampling only where the rate is known.** The transcription route knows its model's rate (16 kHz, the card's Whisper input) before the model loads, so it resamples. The chat routes learn the rate from the loaded projector; resampling there would mean moving the decoder into the worker, which is a change of its own.

**The WAV header checked before the parser.** `symphonia-format-riff` 0.6.1 overflows on a crafted channel count before checking it; the decoder checks every WAV format chunk the probe could reach (channels, rate, sample width) first, and also answers any panic inside a decoder as a refusal of the clip.

**The configuration read in Rust, not through a worker.** Asking the card worker to describe each model would map a sealed copy of the whole model (3 GB for Qwen2-VL) and start a capped process for every listing; the list's existing practice is to read headers of the store's files. The reader decodes only the protocol buffer's top-level field 7, skipping every other field by its length, and reads one resource of at most 1 MiB. The worker stays the authority at load: it classifies the model again and the service refuses a kind that does not fit (specs/0096, 0097).

**Reversible.** The formats are cargo features of one crate; Opus can be added by a later spec without changing the route.

## Risks and open questions

- **MP3 without a duration in its header:** the bound is enforced while decoding, so the most a crafted clip costs is the bound's worth of samples.
- **Resampling quality:** sinc interpolation adds a few milliseconds of latency at the clip's edges; Whisper's accuracy at 16 kHz is unaffected by the resampler at speech frequencies, but no word-error measurement is made here (no card).
- **Opus:** browser recorders (Chrome and Firefox) produce Opus; until a later spec, a browser client must record WAV.

## Status log

- 2026-11-24: Drafted and approved by Ibrahim Rayamah's instruction of that day ("do these", on the items owed by specs/0096 and 0097).
- 2026-11-24: Implemented; evidence above. Design gained the WAV header check after the fuzz finding. Owed: Opus, resampling on the chat routes, and the runs on a Hailo-10H (TODO.md).
