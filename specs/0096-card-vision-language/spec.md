# 0096 Vision-language models on the card

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 for the Hailo-10H row, VLM |
| Affects | `accelerators/npu-card/line-5` (the runtime's vision-language model loads from memory), `engine/crates/anet-npu-card` (protocol version 5, the worker and the bridge), `engine/crates/anet-media` (resizing), `engine/crates/anet-serve` (the card chat model's images), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("finish everything") |

## Problem and outcome

An inspector asks the line PC what a camera picture shows ("is this weld cracked?", "which gauge reads high?"). A Hailo-10H runs a 2B vision-language model, but the service can only send it text: the runtime loads a vision-language model from a file path only, and the card chat model refuses images.

Outcome: a signed bundle whose entry is a vision-language model compiled for the card answers chat requests with images on the three chat routes, streamed or whole, loaded from the sealed copy like every other card model.

## Intent

Load the card's vision-language models from memory, recognise them from their own configuration, and hand them the request's images at the size the model was compiled for.

## Context

- **Read from source, 2026-11-23 (runtime line 5):**
  - `VLMParams` takes a file path only; `VLM::create` hashes the file, asks the card whether it holds a copy of that path and hash, and otherwise sends the file in chunks.
  - Its default constructor leaves `optimize_memory_on_device` uninitialised.
  - `VLM::generate` takes chat messages whose content lists text and `{"type": "image"}` parts, and one raw frame per image part.
  - The frame's shape, element type and order come from the card when the model is created (`input_frame_shape`, `input_frame_format_type`, `input_frame_format_order`).
- **Read from the model, 2026-11-23:** Qwen2-VL-2B-Instruct for Hailo-10H (vendor store v5.5.0, SHA-256 `ca662f61…`, 2.98 GiB).
  - Its embedded `hailo-config.json` carries the vision token ids (`image_pad`, `video_pad`, `begin_of_vision_token_id`).
  - Llama 3.2 1B's configuration has none of them.
- **Read from source (`anet-serve`):** the API decodes every image with `anet-media` (Rust decoders, bounded by `max_image_pixels`) into packed RGB8 before the engine sees it, and writes a marker in the message text where each medium stands.

## Scope

In scope:
- vision-language models on the three chat routes, with images;
- loading them from memory;
- recognising them;
- resizing images to the model's frame.

Out of scope:
- video;
- tools with a vision-language model (refused naming the card);
- continuing a conversation on the card for a vision-language model (every answer starts from a cleared context);
- advertising `vision` in the model list before the model is loaded (the list does not read card models);
- the run on a Hailo-10H (owed).

## Requirements

| ID | Requirement |
|---|---|
| CVL-1 | WHERE a vision-language model is given as memory, the runtime SHALL send it from that memory in chunks, SHALL NOT ask the card for a copy by path or hash, and SHALL initialise every parameter it reads. |
| CVL-2 | WHEN the worker loads a language model whose embedded configuration names an image pad token, it SHALL load it as a vision-language model and report the frame's width, height and element type with the load. |
| CVL-3 | WHEN a card vision-language model answers, the service SHALL resize each image of the request to the reported frame with bilinear filtering, send the frames with the messages (each image as an image part where its marker stood), and stream the answer as for a text model, with counts from the card's context. |
| CVL-4 | IF the reported frame is not three-channel 8-bit, or a request to a vision-language model carries audio or tools, THEN the request SHALL be refused naming the card. Images sent to a card text model SHALL still be refused (specs/0094 CCR-5). |
| CVL-5 | The worker protocol SHALL be version 5: `LanguageModelLoaded` carries the frame of a vision-language model; `Generate` carries one image part per frame, whose pixels travel as the packet's binary parts. |
| CVL-6 | `security/threat-model.md` SHALL record the frames' path and checks. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CVL-1 | The line-5 worker builds against the changed runtime; the real worker loads Qwen2-VL-2B from the sealed copy as far as the card (no card here: refused `no-card`). | 2026-11-23: the line-5 worker builds against the changed runtime (`VLMParams::set_model_buffer`, `VLM::create` from memory, the flag initialised); the real worker reads Qwen2-VL-2B-Instruct (2.98 GiB, `ca662f61…`) from the sealed copy and refuses it `no-card` before the card is asked. The send itself is owed on a Hailo-10H. |
| CVL-2 | Bridge describe on Qwen2-VL-2B reports a vision model and on Llama 3.2 1B a text model (Linux, real files). | 2026-11-23, Linux arm64 in Docker: `a_language_model_without_a_card_is_read_then_refused` with the real line-5 worker: Llama 3.2 1B is reported as a language model and Qwen2-VL-2B as a vision-language model, from their embedded configurations. Passed. |
| CVL-3 | Unit test of the resize (sizes, corners, a uniform image stays uniform); Linux test with the stub worker reporting a frame: the worker receives the frames at that size and the image part in place, and the answer comes back on the three routes. | 2026-11-23: `resize::tests` (three, macOS and Linux); `the_card_vision_model_reads_images_as_frames` with the stub worker reporting an 8×6 frame: two 40×40 images reach the worker as two frames of 144 bytes with the text part and two image parts in order, and the answer comes back on chat completions (whole and streamed), Messages and Responses. Passed. |
| CVL-4 | Stub tests: audio and tools to the vision model, and images to a text model, are refused before the worker is asked; a frame that is not RGB8 refuses the load. | 2026-11-23: the same test: tools and audio to the vision model and an image to the text model are answered 400 naming the NPU card, and the stub recorded no generation for them. The refusal of a frame that is not packed RGB8 is in `anet_card_vlm_open` and needs a card to reach. Passed. |
| CVL-5 | Protocol unit tests. | 2026-11-23: `protocol::tests` round-trip `LanguageModelLoaded` with and without a frame; the line-5 and line-4 workers build. Passed. |
| CVL-6 | Review. | 2026-11-23: `security/threat-model.md`, three rows under "Language models on the card behind the chat routes". Reviewed. |

## Design

**Resize in the service, decode nowhere new.** The service already decoded each image with the Rust decoders, inside its bounds. Resizing the pixels it holds to the card's frame is arithmetic on a known buffer, and it makes the frames small: a 448×448 frame is about 0.6 MB, against up to 12 MB for a 4-megapixel image. The worker checks each frame's byte count against the frame it reported.

**Recognise by the model's own configuration.** The configuration is signed with the model; a vision token id is what the runtime's vision-language path needs. Alternatives: a role per kind in the bundle (a manifest change for one target), or trying one loader after the other (two loads of a 3 GB model on a failure).

**No continuation for vision-language models.** The chat library continues text conversations only; a vision answer clears the card's context first, which is always correct and costs only the re-read prompt.

## Risks and open questions

- **Preprocessing beyond resizing:** the runtime normalises on the card; if a model needs aspect-preserving padding instead of a plain resize, answers on stretched images may be worse. Checked on the card when one is at hand.
- **No card here:** answers on a Hailo-10H are owed.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day ("finish everything").
- 2026-11-23: Implemented; evidence above. Owed on a Hailo-10H: the load from memory, an answer on an image, and the frame refusal.
