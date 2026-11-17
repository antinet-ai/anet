# 0066 Cached prompt tokens on the chat route

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | `usage.prompt_tokens_details.cached_tokens` on `POST /v1/chat/completions`, streamed and not |
| Affects | `anet-serve` (chat usage), `TODO.md` item 12 |
| Approved by | Ibrahim Rayamah, 2026-11-17, by delegation ("check if there are any todos you can do now do them"; TODO.md item 12, finding 9) |

## Problem and outcome

A vendor whose product calls the chat route cannot see whether a prompt was served from the cache. The Responses route reports it (specs/0050, RSP-5), llama-server and Ollama report it on the chat route, and anet does not, so the comparison of specs/0064 records "the engine reports no cached-token count" for anet only, and a vendor tuning its prompts for reuse has nothing to go on.

Outcome: every chat-completions usage carries the count of prompt tokens kept from a cached prefix, in the field OpenAI's clients already read, equal to what the Responses route reports for the same generation.

## Intent

Report on the chat route the figure the service already has for every generation.

## Context

- Read from source: every generation carries `cached_tokens`, the prompt tokens the runtime kept rather than read anew, at most the prompt's tokens (`anet-serve/src/api/stream.rs`). The Responses route reports it as `input_tokens_details.cached_tokens`.
- Cited: OpenAI's chat-completions usage object has `prompt_tokens_details.cached_tokens`; the official Python client and LangChain's OpenAI integration read it (`langchain_openai/chat_models/base.py` reads `prompt_tokens_details`).
- Read from source: the typed-decision route builds the same `Usage` type for answers that use no prompt cache.

## Scope

In: the chat-completions usage, in the non-streamed body and in the usage chunk of a stream that asks for it.

Out: the Messages route (Anthropic's usage counts cache reads outside `input_tokens`, which changes what `input_tokens` means there and how it matches `count_tokens`; its own spec, TODO.md). The SDKs' own types (the Python, Node and .NET SDKs hand out the official OpenAI clients, which read the field already; the Rust client's `Usage` is a follow-up). The typed-decision route.

## Requirements

| ID | Requirement |
|---|---|
| CTU-1 | WHEN the chat route reports usage, the usage SHALL hold `prompt_tokens_details.cached_tokens`: the prompt tokens kept from a cached prefix, at most `prompt_tokens`, the same figure the Responses route reports for a generation. |
| CTU-2 | The chat route's other usage fields SHALL keep their meaning: `prompt_tokens` counts every prompt token, cached or not. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| CTU-1, CTU-2 | A real-model test on the chat route: a request reports 0 cached tokens; the same request again reports its prompt tokens less one, non-streamed and in a stream's usage chunk, with `prompt_tokens` unchanged. | 2026-11-17, test model, in process and with `ANET_TEST_ENGINE=worker`: `the_chat_route_reports_cached_prompt_tokens` passes (0 cached on the first request; the prompt less one on the repeat, non-streamed and in the stream's usage chunk). The `model` (24 passed, 1 ignored), `service` (27) and `media` (3) suites pass; clippy with `-D warnings` on `anet-serve` is clean. |

## Design

- The field is filled where the chat route's `Usage` is built from a generation, so the non-streamed and streamed answers cannot disagree. The typed-decision route leaves it out, since nothing there is cached; it is skipped when absent rather than reported as zero, which would claim a cache was looked at.
- Alternative considered: report it only when non-zero. Not chosen: a zero is the answer a vendor needs to see that a prompt missed the cache.
- Reversible: an added field in an object clients already read leniently.

## Risks and open questions

- A client that refuses unknown fields in `usage` would fail. The official OpenAI clients do not, and the field is part of OpenAI's own shape.

## Status log

- 2026-11-17: Drafted and approved under the owner's instruction to do the TODO items that can be done now; TODO.md item 12 finding 9 is the request.
- 2026-11-17: Implemented on macOS arm64 as the evidence row records. The Windows run of the new test goes with the Windows pass.
