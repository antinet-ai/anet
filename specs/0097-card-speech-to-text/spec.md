# 0097 Speech to text on the card

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 for the Hailo-10H row, Enc (speech encoder-decoder models) |
| Affects | `accelerators/npu-card/line-5` (the runtime's speech-to-text model loads from memory), `engine/crates/anet-npu-card` (protocol version 6, the worker and the bridge), `engine/crates/anet-trust` (the `transcription` role), `engine/crates/anet-serve` (the transcription routes, the card speech model, the `multer` form parser), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("finish everything") |

## Problem and outcome

A technician dictates a shift note or a defect report at the machine: the gloves are on and typing is slow. A Hailo-10H runs Whisper, but the service has no way to give it audio: there is no transcription route, no role for a speech model, and the runtime loads a speech model from a file path only.

Outcome: a signed bundle whose entry is a speech-to-text model compiled for the card answers `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` as OpenAI's API does, from a WAV upload, through a card worker of its own, loaded from the sealed copy.

## Intent

Add OpenAI's transcription routes, a model role for speech-to-text, and the card path for Whisper, with the same loading, capping and refusals as the card's other models.

## Context

- **Read from source, 2026-11-23 (runtime line 5):**
  - `Speech2TextParams` takes a file path; `Speech2Text::create` reads the whole file into a buffer for direct memory access and sends it with the create request.
  - `generate_all_segments` takes PCM float32 in [-1, 1), mono, at 16 kHz, with a task (transcribe or translate) and an optional language, and returns segments with start and end seconds and text.
- **Read from the model, 2026-11-23:** Whisper-Base for Hailo-10H (vendor store v5.5.0, SHA-256 `90d8fbf2…`, 124 MiB).
  - Its embedded `hailo-config.json` names `num_mel_bins`, `task_transcribe_token_id` and `chunk_size_seconds` (10).
  - The language and vision-language configurations have none of them.
- **Read from source (`anet-media`, `anet-serve`):**
  - WAV clips are decoded by `hound` into mono f32 samples under the site's `max_audio_seconds`, and a required sample rate is refused by name when it differs (specs/0026).
  - `anet-serve` has no multipart parsing; `multer` is the parser axum's own `multipart` feature wraps, and the routes use it directly on the body the service already bounds.
- **OpenAI's routes:** `multipart/form-data` with `file` and `model`, and optional `language`, `prompt`, `response_format` (`json`, `text`, `srt`, `verbose_json`, `vtt`) and `temperature`; the answer is `{"text": ...}` for `json`.

## Scope

In scope:
- `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` with `file` (WAV, 16 kHz), `model`, `language` and `response_format` `json`, `text` or `verbose_json` (segments);
- the `transcription` role;
- the card speech model, loaded on first use and kept, under the engine's budget;
- the worker and runtime path.

Out of scope:
- other audio formats and resampling (refused naming WAV at 16 kHz);
- `prompt`, `temperature`, `srt` and `vtt` (refused by name);
- speech models outside the card (there is no other speech runtime yet);
- unloading speech models by request (they stay until the service stops);
- listing them in `/v1/models`;
- the run on a Hailo-10H (owed).

## Requirements

| ID | Requirement |
|---|---|
| CST-1 | WHERE a speech-to-text model is given as memory, the runtime SHALL send it from that memory and SHALL NOT read a file. |
| CST-2 | WHEN the worker loads a model whose embedded configuration names `num_mel_bins` and `task_transcribe_token_id`, it SHALL load it as a speech-to-text model and report that kind; a speech model SHALL NOT be asked to chat, and a chat model SHALL NOT be asked to transcribe. |
| CST-3 | The service SHALL answer `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` from a `multipart/form-data` body with a WAV `file` and a `model` whose bundle has the role `transcription`, as `{"text": ...}`, plain text, or `verbose_json` with segments, and SHALL require the caller's `chat` permission for that model, as a chat request does. |
| CST-4 | IF the upload is not a WAV clip at 16 kHz, exceeds the site's `max_audio_seconds` or the service's body bound, or the form carries a field not in scope, THEN the request SHALL be refused naming the field, before the worker is asked. |
| CST-5 | WHEN a transcription model is first asked, the service SHALL reserve twice its entry from the engine's budget, start a card worker as for a card chat model (specs/0094 CCR-2), and record the load in the security log; IF the service was started without `--npu-card-worker`, THEN the request SHALL be refused naming the option. IF the worker fails, THEN the request SHALL fail naming it and the next request SHALL start a new one. |
| CST-6 | The worker protocol SHALL be version 6: `LanguageModelLoaded` carries the model's kind (text, vision with its frame, speech); `Transcribe` carries the task and language with the samples as one binary part; `Transcribed` carries the segments. |
| CST-7 | `security/threat-model.md` SHALL record the upload's path and checks, and the new dependency SHALL be checked by `cargo deny` and recorded with a workspace test run. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CST-1 | The line-5 worker builds against the changed runtime; the real worker reads Whisper-Base from the sealed copy and refuses it `no-card`. | 2026-11-24: the line-5 worker builds against the changed runtime (`Speech2TextParams::set_model_buffer`; `Speech2Text::create` copies the memory into a buffer for the card, never reading a file); the real worker reads Whisper-Base (124 MiB, `90d8fbf2…`) from the sealed copy and refuses it `no-card` before the card is asked. The send itself is owed on a Hailo-10H. |
| CST-2 | Real line-5 worker: Whisper-Base is reported as a speech model, Llama 3.2 1B as a language model; stub tests of the kinds' refusals. | 2026-11-24, Linux arm64 in Docker: `a_language_model_without_a_card_is_read_then_refused` with the real line-5 worker reports Whisper-Base as a speech-to-text model, Qwen2-VL-2B as a vision-language model and Llama 3.2 1B as a language model; a speech model asked to chat and a text model asked to transcribe are refused in the worker (`LanguageOnCard::generate`, `Worker::transcribe`). Passed. |
| CST-3 | Linux tests with a stub worker: both routes, the three response formats, a caller without the permission refused. | 2026-11-24: `the_card_transcribes_and_translates_wav_clips` with the stub worker: `json`, `text` and `verbose_json` answers on `/v1/audio/transcriptions` and `/v1/audio/translations`, the task and language reaching the worker, 8000 samples for half a second; `api::audio::tests` (form and answer, macOS and Linux). The permission is the `chat` authorisation of `Transcriptions::transcribe`. Passed. |
| CST-4 | Tests: an MP3-like body, a 44.1 kHz WAV, a clip over the bound, `temperature` and an unknown field are refused before the worker is asked. | 2026-11-24: `speech_refusals_and_a_worker_that_dies`: a 44.1 kHz WAV, a non-WAV file, a 31-second clip over the 30-second bound, `temperature` and `srt` are answered 400 naming them and the stub recorded no transcription; `answer::tests::a_clip_is_read_as_whole_samples_within_range`. Passed. |
| CST-5 | Stub tests: no worker option refused naming it; a worker that exits mid-request fails it and the next succeeds; `model_loaded` recorded once. | 2026-11-24: `speech_without_the_card_worker_is_refused` names `--npu-card-worker`; in `speech_refusals_and_a_worker_that_dies` a worker that exits fails its clip naming the NPU card worker and the next clip is answered by a new one; `the_card_transcribes_and_translates_wav_clips` finds one `model_loaded` with the role `transcription` and the device `npu-card` for three clips. Passed. |
| CST-6 | Protocol unit tests. | 2026-11-24: `protocol::tests` round-trip `Transcribe` (both tasks), `Transcribed` and `LanguageModelLoaded` of each kind. Passed. |
| CST-7 | Review; `cargo deny check`; `cargo test --workspace` with the test settings. | 2026-11-24: `security/threat-model.md`, three rows under "Language models on the card behind the chat routes" (reviewed). `cargo deny check`: bans, licences and sources pass with `multer` 3.1.0; advisories fail on `chrono` (RUSTSEC-2026-0543, unmaintained), which predates this spec and is recorded under "Threat model findings" in TODO.md. `cargo test --workspace --no-fail-fast` on macOS arm64 with every test setting: 816 passed, 0 failed in 86 binaries (2821 s). Both worker lines build on Linux arm64 without warnings. |

## Design

**The chat permission.** A transcription is a request to a model for text, so it is governed by the same `chat` permission on the named model; a permission of its own would touch every base policy, and can be split out later if a site asks.

**A role, not a chat model.** A speech model answers audio with text and has no conversation, so it does not fit the engine's chat models. A separate small registry holds the loaded speech models under the engine's budget, the way the typed runner sits beside the engine.

**OpenAI's routes and form.** Clients and SDKs send `multipart/form-data`; parsing it with `multer`, the parser axum's own feature wraps, keeps the parser to a widely used crate rather than code of our own, applied to a body already read within the site's bound.

**Refuse what would need guessing.** Resampling and compressed formats would add decoders and quality choices; a WAV at the model's rate is the floor every recorder can produce.

## Risks and open questions

- **Clips longer than the model's 10-second window:** the runtime splits the audio into segments itself; the site's `max_audio_seconds` bounds the work.
- **No card here:** a transcription on a Hailo-10H is owed.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day ("finish everything").
- 2026-11-24: Implemented; evidence above. The form parser is `multer` used directly (the parser axum's `multipart` feature wraps), not the axum feature; Context and Design say so. Owed on a Hailo-10H: the load from memory and a transcription.
