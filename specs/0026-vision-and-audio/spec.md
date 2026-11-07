# 0026 Vision and audio on the chat runtime

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md "More of the API" (vision) and the coverage line "vision and audio" of the model-agnostic goal (specs/0021 Scope left them out); AGENTS.md section 1 (fuzz anything that reads files from outside: images and audio are such files), section 2 (no outbound connection: media arrive inline, never by URL), section 3 (every decision logged with a reference to its input) |
| Affects | `anet-explain` (`Cargo.toml`: the `mtmd` feature of the pinned bindings; `llm.rs`: the projector loaded beside the model; `tokenizer.rs`: media chunks; `chat.rs`: media in messages, decoded through the projector; `memory/`: the projector's reservation); new crate `anet-media` (image and audio decoding in Rust, fuzzed); `anet-serve` (`api/bounds.rs`, `api/messages.rs`, `api/types.rs`: content parts with images and audio on both chat routes; `config.rs`, `anet-trust` `ServeSettings`: media bounds); `anet-coverage` (vision and audio checks and records); `anet-cli` (`import` of a bundle with a projector); specs/0020 (MSG-2 amended); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-08, by the instruction to finish implementing the specs left, with the design as drafted |

## Problem and outcome

A factory's questions are not all text. An operator photographs a gauge, a label, a weld or a screen and asks what it says; a maintenance engineer records the sound of a bearing and asks whether it is the one the manual describes. The chat routes refuse an image block today (specs/0020, MSG-2) and know no audio at all, so a vendor whose product has a camera or a microphone cannot use Antinet for it, and "model-agnostic" stops at text while the small open models that read images and hear audio (SmolVLM at 256 M parameters, Qwen3-ASR at 0.6 B) fit the hardware floor with room to spare (research of 2026-11-08: 0.28 GB and 1.0 GB of files).

The outcome: a chat request on either route may carry an image (PNG or JPEG) or an audio clip (WAV) inline beside its text; a signed explanation bundle may carry the model's projector beside the model; the engine decodes the media in memory-safe Rust, hands the pixels or samples to llama.cpp's multimodal library through the model's own projector, and answers under the same bounds, budget, queue and log as text, with the media's size and digest in the log and never its content. The runtime's claim to run a vision or audio model is backed by records from the coverage tool on public models, with synthetic media, so "supported" means "tested".

## Intent

Add images and audio to the chat runtime through llama.cpp's `libmtmd` and the model's own projector, with the decoding of outside bytes kept in fuzzed Rust, media bounded by site settings and inline only, and the whole proven on public models by the coverage tool.

## Context

Each fact says whether it was measured, read from source, read from our code, cited or decided. All were checked on 2026-11-08.

### llama.cpp's multimodal library

- Read from the pinned `llama-cpp-2` 0.1.154 and its `llama-cpp-sys-2` (the local registry copy): the crates carry an `mtmd` feature; the sys build compiles `tools/mtmd/**/*.cpp` with `cc` and binds `mtmd.h` and `mtmd-helper.h`; the safe module `src/mtmd.rs` offers `MtmdContext::init_from_file(mmproj_path, &LlamaModel, &MtmdContextParams)`, `support_vision`, `support_audio`, `get_audio_sample_rate`, `MtmdBitmap::from_image_data(nx, ny, rgb)`, `MtmdBitmap::from_audio_data(&[f32])`, `MtmdBitmap::from_buffer` (which decodes through `stb_image` and `miniaudio`), `tokenize(MtmdInputText, &[&MtmdBitmap]) -> MtmdInputChunks` and `MtmdInputChunks::eval_chunks(&MtmdContext, &LlamaContext, n_past, seq_id, n_batch, logits_last)`. The engine's patched copy at `engine/patches/llama-cpp-2` carries the same file; the feature is off today (`features = ["sampler"]`). Release 0.1.157 fixed a use-after-free in `MtmdInputChunks::get` (utilityai/llama-cpp-rs#1133), which the patch must carry.
- Read from `tools/mtmd` at the pinned copy and on master (the same research): the projector is a second GGUF (`mmproj-*.gguf`) whose `clip` metadata names the projector type; `mtmd_tokenize` takes the rendered prompt with a marker (`mtmd_default_marker()`, `<__media__>`) where each bitmap goes and returns chunks of text tokens and of media embeddings; audio is a bitmap of f32 mono samples at the rate the projector states (16 kHz for the Whisper-style encoders), turned into log-mel chunks of 30 s; the projector is run on the CPU when `use_gpu` is false. `mtmd_init_from_file` takes a path and no buffer, so the projector is opened by path (Design).
- Read from the research of 2026-11-08 (Hugging Face file listings): vision models that fit the floor are SmolVLM-256M-Instruct (Q8_0 175 MB plus mmproj 104 MB), LFM2-VL-450M (379 plus 104 MB), SmolVLM-500M (437 plus 109 MB), InternVL3-1B (675 plus 333 MB); the one audio model that fits is Qwen3-ASR-0.6B (805 plus 214 MB, speech recognition only); every audio chat model with a Whisper-large encoder (Ultravox, Voxtral) and Gemma 4 E2B exceed the 2 GB budget on file size alone.
- Read from `tools/mtmd/mtmd-helper.cpp`: `mtmd_helper_bitmap_init_from_buf` decodes images with `stb_image` and audio with `miniaudio`, both single-header C libraries compiled into the library; they are parsers of bytes from outside, which AGENTS.md section 1 asks to fuzz, and both have had memory-safety findings upstream. The engine does not call them (Decisions).

### Our code

- Read from our code: `Message::Message { role, content: String }` (`chat.rs`) is the history's only shape; the template renders it, `tokenize_conversation` compares the control tokens of the render against a placeholder render (CTL-1), and the result is `TokenizerChunks` of `TokenizerChunk::Text(tokens, id)`, whose ids let the worker keep the prefix of the context that did not change (`find_chunks_prefix_difference`, `sync_context_with_render`, `read_chunks`). The chunk type was built for more than text and has one variant today.
- Read from our code: `get_model` (`llm.rs`) opens the entry by path on macOS and Linux (on Linux the sealed copy's `/proc/self/fd/N` path) and through the verified handle on Windows (WIN-10); a bundle lists every file it holds and `VerifiedBundle::file_path(name)` gives a listed file's verified path. The reservation of a model comes from its GGUF header (specs/0022); `anet-gguf` reads any GGUF header, a projector's included.
- Read from our code: the chat routes read a closed list of fields (`bounds.rs`); `content` must be a string or, on the Messages route, blocks of `type` `text`, and an `image` block is refused with 400 (MSG-2); `ServeSettings` bounds the request bytes, the messages and the tokens (SRV-11); the service makes no outbound connection (AGENTS.md section 2), so a URL that is not a data URL cannot be fetched.
- Read from our code: `anet-coverage` (specs/0021) checks chat models with fixed questions and records counts, times and memory, never text; the records live beside the spec.
- Read from specs/0016: no prompt text reaches a log; an image or a clip is prompt content.

### Decided

- Decided by the author, to be confirmed on review: media are decoded in Rust (`anet-media`: PNG and JPEG through the `image` crate with only those two decoders enabled, WAV through `hound`), and the pixels and samples go to `libmtmd` through `MtmdBitmap::from_image_data` and `from_audio_data`; `stb_image` and `miniaudio` are never called, so the only C++ that touches outside bytes is the projector's own GGUF reader, which `anet-gguf` guards as it does for the model. Audio must be 16-bit or float PCM at the projector's sample rate, mono or stereo (downmixed); any other rate or encoding is refused naming it, since a resampler would be a second place for numbers to change.
- Decided by the author: media come inline only (a `data:` URL on the chat-completions route, a base64 `source` on the Messages route, base64 `input_audio`), bounded by new site settings `max_image_bytes` (default 4 MiB), `max_image_pixels` (default 4 million), `max_audio_seconds` (default 30, one projector chunk) and `max_media_per_request` (default 4).
- Decided by the author: the projector ships in the explanation bundle as a listed file named `mmproj.gguf` beside the entry; a model without one keeps answering text and refuses media with 400 `media_not_supported`; a projector whose `clip` metadata does not match the model's architecture family is refused at load.
- Decided by the author: the first records are of SmolVLM-256M-Instruct, LFM2-VL-450M and InternVL3-1B for vision and Qwen3-ASR-0.6B for audio, with media the coverage tool synthesises (a 64 by 64 pattern image, a one-second 440 Hz tone), so no picture or recording is downloaded or committed.

## Scope

In scope: the `mtmd` feature and the #1133 fix in the patch; the projector in the bundle and its reservation; media chunks in the tokenizer and the worker; the `anet-media` crate with its fuzz targets; content parts on both chat routes with the bounds; the log fields; the coverage checks and records; the threat-model update; the Windows note under Risks.

Out of scope, each its own item in TODO.md: images in explanations of decision cases (the pipeline's prompt is text); video; audio generation; the projector on the GPU; models above the budget; fetching media by URL (never); OCR as a decision task (a decision model, not the chat runtime).

## Requirements

Written in EARS form. **Media** is an image or an audio clip a request carries. **The projector** is the `mmproj.gguf` file a bundle lists.

| ID | Requirement |
|---|---|
| VIS-1 | WHEN an explanation bundle lists `mmproj.gguf`, the engine SHALL read its header with `anet-gguf`, refuse it if its architecture is not `clip` or its `clip.projector_type` does not belong to the model's architecture, add its tensor bytes twice plus an encoder allowance to the model's reservation, and open it through `libmtmd` beside the model; IF the bundle lists no projector, THEN the model SHALL load as before and SHALL refuse media with a typed error. |
| VIS-2 | `anet-media` SHALL decode PNG and JPEG into RGB8 with width and height, and WAV (PCM 16-bit or 32-bit float, mono or stereo) into f32 mono samples with the sample rate, through Rust decoders only, and SHALL refuse any other format, an image above the pixel bound, a clip above the seconds bound or at a rate other than the projector's, naming the bound or the rate; it SHALL have fuzz targets for both decoders. |
| VIS-3 | A message SHALL be able to carry media beside its text; WHEN the history is rendered, each medium SHALL become the projector's marker in the content, the control-token check of CTL-1 SHALL hold on the rendered text, and `mtmd_tokenize` SHALL turn the render and the media into chunks whose media chunks carry the medium's SHA-256 as their id, so an unchanged prefix of the context is kept across turns as for text. |
| VIS-4 | WHEN the worker reads a media chunk, it SHALL evaluate it through the projector with `n_batch` at most the context's micro-batch, counting its positions into `n_past`; IF the chunks exceed the context, THEN the request SHALL be refused as a text prompt that does not fit is (SRV-11), never shifted through a medium. |
| VIS-5 | Both chat routes SHALL accept content parts: on `POST /v1/chat/completions` `text`, `image_url` whose `url` is a `data:image/png` or `data:image/jpeg` URL, and `input_audio` with `format` `wav`; on `POST /v1/messages` `text` and `image` with a base64 `source` of those media types, and an audio block of the same shape; IF a part names a URL that is not a data URL, an unknown part type, or more media than `max_media_per_request`, THEN the request SHALL be refused with 400 naming the part. MSG-2's refusal of image blocks is withdrawn by this. |
| VIS-6 | `ServeSettings` SHALL carry `max_image_bytes`, `max_image_pixels`, `max_audio_seconds` and `max_media_per_request` with the defaults under Decided, applied before decoding (bytes) and after (pixels, seconds). |
| VIS-7 | The `request_refused` and the completion's records SHALL carry the count, kinds, byte sizes and SHA-256 of the media and nothing of their content; no pixel or sample SHALL reach a log or a record (specs/0016). |
| VIS-8 | `GET /v1/models` SHALL say for each model whether it carries a projector and which media it supports (`vision`, `audio`), read from the projector. |
| VIS-9 | `anet-coverage` SHALL load a model with its projector, send a synthesised image and, where the projector supports audio, a synthesised one-second clip at the projector's rate, record whether an answer came, its token count, the time to the first token, the media tokens the projector produced and the memory growth, and SHALL exit non-zero when a projector-bearing model fails; the records of the four public models under Decided SHALL be committed. |
| VIS-10 | `security/threat-model.md` SHALL list images and audio as inputs decoded by `anet-media` (fuzzed) and the projector as a second GGUF read by `anet-gguf` and llama.cpp, and SHALL state that `stb_image` and `miniaudio` are compiled in and never called. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| VIS-1 | Tests import SmolVLM-256M with its projector and load it; a bundle with a projector of another family (the SmolVLM projector beside the Qwen3 test model) is refused naming the mismatch; the Qwen3 test model refuses media with the typed error. | |
| VIS-2 | Unit tests on hand-made PNG, JPEG and WAV files (written by the test through the same crates' encoders) and on truncated, oversized and wrong-rate inputs; `cargo fuzz run png_jpeg` and `wav` for a bounded time. | |
| VIS-3 | A test renders a history with one image and checks the marker, the control-token check and the chunk ids; a second turn with the same image keeps the prefix (the worker's prefix index equals the first turn's chunk count). | |
| VIS-4 | A test with a context of 512 tokens and an image whose chunks exceed it is refused naming the fit. | |
| VIS-5 | Service tests on both routes: a data-URL image answers; an `http` URL, an unknown part and five media are 400 naming the part. | |
| VIS-6 | A service test puts settings with `max_image_pixels` of 1000 and sends a 64 by 64 image, refused naming the bound. | |
| VIS-7 | The log is read back after a media request: count, kinds, sizes and digests present, and a search for a pixel value and a sample value finds nothing. | |
| VIS-8 | A service test lists models with and without a projector. | |
| VIS-9 | The records in `specs/0026-vision-and-audio/results/`. | |
| VIS-10 | The threat model's diff. | |
| All | `cargo fmt --all`; clippy with `-D warnings` natively, for Windows with cargo-xwin and for Android where the crate builds there; `cargo test --workspace` with every test setting, since a crate and a feature are added; the Linux run in Docker once Docker answers. | |

## Design

**Bindings.** `anet-explain` enables `mtmd` on the patched `llama-cpp-2`; the patch gains the #1133 fix from upstream 0.1.157. The sys build compiles `tools/mtmd` with `cc`, including `stb_image.h` and `miniaudio.h`, which the engine never calls; the Windows cross-build of that code is checked with cargo-xwin (Risks).

**Projector.** `get_model` looks for `mmproj.gguf` among the bundle's files; `anet-gguf` reads its header for the architecture, the projector type and the tensor bytes; the reservation adds the tensor bytes twice (weights and the CPU plan) plus an encoder allowance the coverage records set per family (the first value is measured on SmolVLM and written into the status log). `MtmdContext::init_from_file` takes the verified path (on Linux the sealed copy's `/proc/self/fd/N`, on macOS the store path; Windows, see Risks) after the model is loaded, with `use_gpu` false and `n_threads` the worker's count. `Model` exposes `supports_vision()`, `supports_audio()` and `audio_sample_rate()`.

**Media in messages.** `Message::Message` keeps its shape; a new `Message::WithMedia { role, text, media: Vec<MediaRef> }` carries decoded media (`Media::Image { width, height, rgb }`, `Media::Audio { rate, samples }`) with their SHA-256; the template sees the text with one marker per medium. `tokenize_conversation` renders, checks control tokens, and when the history holds media calls `mtmd_tokenize` on the render with the bitmaps, mapping the chunks to `TokenizerChunk::Text` and a new `TokenizerChunk::Media(MtmdInputChunk, ChunkId)` whose id is the medium's digest. `read_chunks` evaluates text chunks as today and media chunks through `mtmd_helper_eval_chunk_single`, adding the positions to `n_past`; `context_shift` refuses when a medium would be cut.

**The service.** `bounds.rs` reads content parts into text and `MediaInput { kind, bytes }` under the byte bound, `anet-media` decodes them under the pixel and seconds bounds, and the request's `Message::WithMedia` goes to the engine; `messages.rs` does the same for the Messages shapes. The log event carries `media_count`, `media_kinds`, `media_bytes` and `media_sha256` (VIS-7).

**Coverage.** `anet-coverage` loads a model that ships a projector beside it (`<stem>.mmproj.gguf` next to the file), synthesises a 64 by 64 RGB pattern and a 440 Hz tone, asks one fixed question about each, and records the counts and times; the records name the model and projector files with their digests.

Alternatives considered: decoding through `mtmd_helper_bitmap_init_from_buf` (rejected: two C parsers of outside bytes the engine cannot fuzz with sanitizers); fetching image URLs (rejected: no outbound connection, ever); resampling audio in the engine (rejected: a second place for numbers to change; the vendor's product resamples); a separate bundle role for projectors (rejected: a projector belongs to one model and the bundle's signature should bind them).

## Risks and open questions

1. **Windows opens the projector by path.** `mtmd_init_from_file` has no handle variant, so on Windows the projector is opened by its verified path, which WIN-10 avoids for the model; until llama.cpp's clip loader takes a file pointer (a patch like `load_from_file_ptr`), vision on Windows rests on the store's protected directory alone. Listed in TODO.md.
2. **Encoder memory** is unmeasured until the records exist; the allowance starts from the first measurement.
3. **Downloads:** about 2.8 GB for the four models and projectors against 10 GB free; deleted after the run.
4. **Audio chat models that fit** are one ASR model; audio chat with a Whisper-large encoder waits for machines above the floor.
5. **The `image` crate** is a large dependency even with two decoders; `png` and `zune-jpeg` alone are the lighter alternative the implementation may take.

## Status log

- 2026-11-08: Draft written from the pinned bindings' `mtmd` module and sys build, llama.cpp's `tools/mtmd` sources and documentation (the research of 2026-11-08), the Hugging Face listings of the candidate models, and our chat runtime, service and coverage code. Decided by the author, to be confirmed on review: Rust decoding only; inline media only with site bounds; the projector as a listed file of the explanation bundle; synthetic media for the records.
- 2026-11-08: Approved by Ibrahim Rayamah as the header states, by the instruction to finish implementing the specs left. The decisions marked to be confirmed on review stand as drafted. Implementation may start.
