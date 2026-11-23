# 0092 Language models on the Hailo-10H card: loading from verified memory and generating in the card worker

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0080 HWC-2, HWC-4 and HWC-11 for the Hailo-10H row, family LLM-S (wave 1); TODO.md "Plug-in accelerators", the next spec named by specs/0088 |
| Affects | `accelerators/npu-card/line-5` (buffer loading in the language-model runtime: `LLMParams`, `LLM::Impl::create_unique`, `Hef::parse_hef_for_transfer`, `SessionWrapper`), `engine/crates/anet-npu-card` (protocol version 2, the bridge, the worker), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("Hailo-10H LLMs") |

## Problem and outcome

The Hailo-10H card runs language models up to about 4B parameters, but its runtime loads a compiled language model only from a file path (read 2026-11-23). Antinet loads models only from the sealed in-memory copy it verified (specs/0002), so it cannot hand the card a language model at all, and the card worker of specs/0088 runs decision models only.

This spec is the first of two for language models on the card:
- **This spec:** the runtime loads a language model from memory, and the card worker loads one from the sealed copy and generates text for chat messages.
- **The next spec:** `anet serve` lists these models and answers its chat routes with them through the card worker. Vision-language models follow the same path after that.

Outcome:
- The card runtime takes a compiled language model as a buffer and sends it to the card from that buffer, never from a path and never from a copy the card already holds.
- The card worker loads a language model from the verified sealed copy, reads its embedded tokenizer and configuration without a card, and generates for chat messages with the request's sampling settings.

## Intent

Load the card's language models from verified memory, and generate with them in the card worker.

## Context

- **Read from source, 2026-11-23 (`line-5`, the runtime line for Hailo-10H):**
  - **The card runs the model on its own operating system.** The host library opens a PCIe session to a server on the card (`VDeviceHrpcClient`, port 12145 for language models); no host service process is needed.
  - **`LLM::Impl::create_unique`** (`src/genai/llm/llm.cpp`) takes the path from `LLMParams`, hashes the file, asks the card whether it already holds a file of that path and hash, and if not parses the file for transfer (`Hef::parse_hef_for_transfer(path, …)`) and sends it chunk by chunk (`SessionWrapper::send_file_chunked(path, …)`). If the card says it holds the file, only the path is sent and the card loads its own copy.
  - **Readers:** `SeekableBytesReader::create_reader` has a `MemoryView` overload; `Hef::create(MemoryView)` exists; `Hef::parse_hef_for_transfer` and `send_file_chunked` take paths only.
  - **One file:** the tokenizer (`tokenizer.json`), the configuration and the embeddings are resources inside the compiled file.
  - **Generation API:** `LLM::create_generator(params)`, `LLMGenerator::write(std::vector<std::string> messages_json)`, `generate()`, then `LLMGeneratorCompletion::read(timeout)` returns one token's text at a time until `generation_status()` reports `MAX_TOKENS_REACHED`, `LOGICAL_END_OF_GENERATION` or `ABORTED`. Parameters: temperature, top_p, top_k, frequency_penalty, max_generated_tokens, do_sample, seed. The chat template is rendered on the host from a template the card sends. `set_chat_template_kwargs` sets template settings.
  - **One model at a time:** the card's KV cache is held by one model.
- **Read from the vendor's public model store, 2026-11-23:** Llama 3.2 1B Instruct compiled for Hailo-10H, store v5.5.0 (`Llama3.2-1B-Instruct.hef`, 1,349,337,790 bytes), the smallest language model listed. It is a test input only and is not committed.

## Scope

In scope:
- The runtime's buffer loading for language models.
- The card worker's language-model load and generation, protocol version 2.
- The threat-model entry.

Out of scope:
- `anet serve`'s chat routes for card models (the next spec).
- Vision-language and speech models (later specs, by the same path).
- Cancelling a generation mid-answer: a generation ends at its token limit or at the model's end; the next spec decides whether cancellation needs the worker's channel read beside the generation.
- LoRA adapters and `optimize_memory_on_device`.
- The run on a Hailo-10H: there is none here, so it is owed to TODO.md.

## Requirements

| ID | Requirement |
|---|---|
| CLM-1 | `LLMParams` SHALL take a compiled model as a memory view, which the caller keeps alive until `LLM::create` returns. WHEN a model is given that way, `LLM::create` SHALL parse it for transfer from memory and send every chunk from memory, SHALL NOT ask the card whether it holds a copy, and SHALL NOT send a path. |
| CLM-2 | `Hef::parse_hef_for_transfer` SHALL have a `MemoryView` overload with the same result as the path form, and `SessionWrapper` SHALL send a chunk of a memory view with the same chunked transfer as a file. The path forms SHALL behave as before. |
| CLM-3 | The card worker's protocol SHALL be version 2, adding `LanguageModel` (one sealed descriptor and its size), `Generate` (chat messages as JSON strings, template settings, maximum tokens, temperature, top_p, top_k and seed) and the answers `LanguageModelLoaded`, `Piece` (one token's text) and `Generated` (how the generation ended and the tokens written). A worker SHALL hold either a decision model or a language model, not both. |
| CLM-4 | WHEN the worker receives a language model, it SHALL check the descriptor as in specs/0088 NPC-3, read the model's embedded tokenizer and configuration from memory and refuse `not-a-compiled-model` if either is missing, and IF no card is present, THEN refuse `no-card` naming the resources it found. |
| CLM-5 | WHEN the worker is asked to generate, it SHALL refuse a request before a language model is loaded (`out-of-order`), refuse sampling values outside the runtime's ranges (`invalid-input`), and otherwise send each token's text as a `Piece` and end with `Generated`. |
| CLM-6 | `security/threat-model.md` SHALL record that the card's own copy of a model is never used: the model the card runs is always the bytes the worker was handed. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CLM-1 | The line-5 worker builds with the edited runtime; the run on a card is owed. | |
| CLM-2 | The worker's describe step parses the test model for transfer from memory and finds its resources; the run on a card is owed for the chunked send. | |
| CLM-3 | Protocol unit tests: round trip of every message, unknown fields refused. | |
| CLM-4 | Linux test with the line-5 worker and Llama 3.2 1B for Hailo-10H: refused `no-card`, naming `tokenizer.json` and the configuration; 4,096 bytes of junk refused `not-a-compiled-model`. | |
| CLM-5 | Unit tests of the request checks; a worker test of `Generate` before a model. | |
| CLM-6 | Review. | |

## Design

**Never the card's copy.** The runtime saves transfer time by asking the card whether it already holds a file of the same path and hash, and loading that copy. Antinet cannot check what the card holds, so a model given from memory is always sent.

**A memory view, not an owned buffer.** The worker maps the sealed copy read-only and keeps the mapping for as long as the model lives, as for decision models; the runtime only reads it while sending.

**Text in, text out.** The runtime renders the chat template on the host from the template the card reports and takes chat messages as JSON, so the worker passes the service's messages through and returns token texts. Token counts come from the number of pieces.

## Risks and open questions

- **No card here:** loading and generation on a Hailo-10H are unproven; the chunked send from memory runs only against a card.
- **Host memory:** the sealed copy stays mapped while the model lives (1.3 GB for the test model); the next spec sets the worker's memory cap from it.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day ("Hailo-10H LLMs").
