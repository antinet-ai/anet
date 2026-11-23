# 0093 The card's chat library: Hailo-Ollama imported as Antinet's, without its server or downloads

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-11 for the Hailo-10H row, LLM-S: the specialist for chat on the card; the step after specs/0092 |
| Affects | New `accelerators/npu-card/chat/` (the imported library, renamed), `accelerators/npu-card/names.json`, `accelerators/third-party.lock`, `accelerators/scripts/build-npu-card-chat`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("go ahead, copy hailo-ollama") |

## Problem and outcome

specs/0092 made the card worker load a language model from memory and generate text, but only in the simplest way: every answer clears the card's context and reads the whole conversation again, tool calls are not understood, and the model's answer is passed through as raw text. The vendor's own chat server for the card, Hailo-Ollama (`hailo-ai/hailo_model_zoo_genai`, MIT, C++ on the same runtime version as line 5), already solves these: it continues a conversation on the card when the new request only adds messages, parses tool calls by the model's chat template, and streams answers. It is also an HTTP server listening on all interfaces and a model downloader from the vendor's host, neither of which Antinet may ship.

This spec is the first of two:
- **This spec:** the library comes into the repository as Antinet's code, renamed, with the HTTP server, the model store and the downloads removed, and builds offline against runtime line 5.
- **The next spec:** the card worker uses the library for continuation and tool calls, and `anet serve` answers its chat routes with card language models.

Outcome:
- `accelerators/npu-card/chat/` holds the chat library as Antinet's code, with no upstream name left and no network code.
- One command builds it offline for Linux against runtime line 5.
- The tool-call parser and the continuation rule are covered by tests that run without a card.

## Intent

Bring the card's chat logic into Antinet as its own library, without the parts that open ports or reach the internet.

## Context

- **Read from source, 2026-11-23 (`hailo_model_zoo_genai`, tag v5.5.0, commit e4ab0ff8, 4,716 lines of C++ and CMake):**
  - **`generation_context`:** owns the card device and one language model; on each request it compares the messages with the conversation it last sent and, when the request only adds messages, sends the new ones without clearing the card's context (`generate_one`); a request with tools always starts fresh. Keep-alive expiry unloads the model.
  - **`tool_parsers/tool_call_parser`:** finds the tool-call markup of the model's chat template and parses tool calls out of the generated text (uses the minja template engine and nlohmann JSON).
  - **`controller/llm_generation_callback`:** streams a generation as Ollama NDJSON chunks, collecting tool calls, through the oatpp HTTP framework.
  - **Removed by this spec:** `src/apps/server` and `src/apps/cli` (an oatpp HTTP server, default `0.0.0.0:8000`), `controller/controller` (the Ollama HTTP routes), `controller/pull_callback`, `controller/writefile_callback`, `model/*` (a model store fed by downloads from `dev-public.hailo.ai:443` over oatpp-openssl), `utils/sha256` (the downloads' check), `dto/*` and `utils/dto_json` (the HTTP message types), and the 8 model manifests.
  - **Externals:** oatpp and oatpp-openssl (removed with the server), eventpp (used only by the downloads), nlohmann JSON 3.11 and minja (kept; already pinned for line 5 in `accelerators/third-party.lock`).
- **Decided by Ibrahim Rayamah:** every cloned project becomes Antinet's, renamed (2026-11-22); copy this one (2026-11-23).

## Scope

In scope: the import, the removals, the rename, the offline build, tests without a card.

Out of scope: using the library from the card worker and `anet serve` (the next spec); vision-language and speech models; runs on a card.

## Requirements

| ID | Requirement |
|---|---|
| CCI-1 | `accelerators/npu-card/chat/` SHALL hold the library's sources from tag v5.5.0, renamed as Antinet's (namespace `anet_card_chat`, the runtime's renamed names for the runtime's types), with no upstream project or product name left, as checked by `vision/scripts/check-names` with `accelerators/npu-card/names.json`. |
| CCI-2 | The import SHALL NOT contain an HTTP server, a listening socket, a model download, a model store or any code that opens a network connection; the HTTP and download externals SHALL not be pinned or built. |
| CCI-3 | The generation callback SHALL report pieces of text, tool calls and the end of a generation through an interface of the library instead of HTTP chunks, and log through the library's own logging instead of the HTTP framework's. |
| CCI-4 | `accelerators/scripts/build-npu-card-chat <linux-aarch64|linux-x86_64> <output>` SHALL build the library and its tests against runtime line 5 offline, from the repository and the externals pinned in `accelerators/third-party.lock`. |
| CCI-5 | Tests that need no card SHALL cover the tool-call parser on the test model's chat template and the continuation rule (a request that only adds messages continues; any other, or one with tools, starts fresh). |
| CCI-6 | `security/threat-model.md` SHALL list the library as code that parses model output and chat templates inside the card worker. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CCI-1 | `check-names` on `accelerators/npu-card` reports 0 files; the same names find the upstream tree. | 2026-11-23: `vision/scripts/check-names --names accelerators/npu-card/names.json accelerators/npu-card` reports 0 files; on the upstream `src` tree the same names find 38. Ten upstream files kept (generation context, deconfigure, tool-call parser, the generation callback as `generation_stream`, JSON helpers, configuration) and the third-party guard header; renamed by a script kept outside the repository. |
| CCI-2 | `grep` of the import for socket, listen, connect, http, ssl and the vendor host finds nothing; the CMake files fetch nothing. | 2026-11-23: the grep finds only the licence URL in the third-party guard header; the library's `CMakeLists.txt` takes the runtime and the externals as paths and has no FetchContent. The server app, the CLI, the Ollama routes, the pull and write-file callbacks, the model store, the SHA-256 check of downloads, the HTTP message types, the manifests and the oatpp, oatpp-openssl and eventpp externals are not imported. |
| CCI-3 | The library builds with no oatpp header. | 2026-11-23: it builds with no HTTP framework present; `GenerationStream::next` gives `PIECE` and `FINAL` events (the final one with the parsed tool calls, the reason and the token count), and the library logs through `log_info` to standard error. |
| CCI-4 | `build-npu-card-chat linux-aarch64` with `--network none`. | 2026-11-23: built runtime line 5 and the library in `anet-release-build:linux-aarch64` with the network cut off, against the pinned JSON 3.11.3 and minja of `npu-card-5`, with no compiler warning (`libanet-card-chat.a` a1a21019…). |
| CCI-5 | The tests run in that build. | 2026-11-23: `anet-card-chat-tests` passed 11 of 11 on the chat template read from Llama 3.2 1B for Hailo-10H: six continuation cases, the template probed as taking tools, plain text as content, a tool call parsed with its arguments, a cut tool call refused. |
| CCI-6 | Review. | 2026-11-23: `security/threat-model.md`, section "The card's chat library (specs/0093)". |

## Design

**The library, not the server.** Antinet already has its HTTP and Unix-socket service with authentication, roles and logs; a second HTTP server inside a worker would be an unauthenticated port. The worker channel replaces the server, and `anet serve`'s routes replace the Ollama ones.

**The continuation rule stays as upstream wrote it.** The next spec adds what the service needs on top: a conversation continues only for the same principal, as the engine's prefix cache does (specs/0063).

**Reversible.** The import is a library; the next spec decides how much of it the worker uses.

## Risks and open questions

- **Template parsing:** the tool-call parser runs the model's chat template through minja on output the model wrote; it is fuzzed by no target yet.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day ("go ahead, copy hailo-ollama").
- 2026-11-23: Edits made while importing, as Antinet's code:
  - **Models from memory.** `GenerationContext` loads a model from a memory view through specs/0092's `set_model_buffer`, never from a path.
  - **No guess on tool support.** Upstream treated a chat template it could not probe as taking tools; the library now refuses such a model.
  - **The continuation rule as a function.** `GenerationContext::continuation_messages` holds upstream's rule unchanged, so it can be tested without a card.
  - **JSON 3.11.3.** Upstream pins the JSON library at 3.12.0; the library builds and passes on the 3.11.3 already pinned for runtime line 5, so no second version is pinned.
- 2026-11-23: Implemented.
