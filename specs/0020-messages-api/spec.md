# 0020 The Anthropic Messages API on the local service

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0015 "More of the API" goal (TODO.md, serve layer goals): the Anthropic Messages API as a translation onto the chat handler; AGENTS.md "No fallbacks" for one finding in `api/stream.rs` |
| Affects | specs/0015 (SRV-9 withdrawn for MSG-8); `anet-serve` (a new `api/messages.rs`; `api/mod.rs`, `api/stream.rs`, `api/types.rs`, `tests/service.rs`, `tests/model.rs`); `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-05, who asked for the API work to be done and finished ("after 0018 work on the threat model and more of the API"); the scope and the text were chosen by delegation and not read by the approver, who can veto them |

## Problem and outcome

A vendor or integrator who builds on Anthropic's SDKs, or on a tool that speaks the Messages API, cannot use the engine on the factory machine today without rewriting its calls into the OpenAI chat-completions shape the service reads. Each such rewrite is code the vendor maintains only for us, and a reason to keep calling a cloud API from the plant instead.

The outcome: a client that speaks the Messages API, pointed at the service's socket, gets answers, streams and errors in the shape it expects, under the same login, roles, bounds, queue, records and refusals as a chat completion, with no second path into the engine.

## Intent

`POST /v1/messages` is a translation onto the existing chat path, not a second engine path.

## Context

Each fact was read on 2026-11-05.

- Read from our code: `chat_completions` in `anet-serve/src/api/mod.rs` authenticates, parses within `max_request_bytes`, bounds the request (`bounds::bound_request`, SRV-10, SRV-11), takes an in-flight slot, authorizes `Action::Chat` on the model before any engine work (SRV-8), loads the model, waits for its queue, starts the completion and answers through `stream::Generation` with SSE or one object. A refused bound is recorded as `request_refused`.
- Read from our code: `stream::StopMatcher` reports that a stop string matched but not which one, and `Generation` reports `stop` both for a natural end and for a stop string. `stream::completion_id` uses an identifier of twelve zero bytes when the system random source fails, a silent fallback the rules forbid; `sessions.rs` already turns the same failure into `ServeError::Engine("the random source failed")`.
- Read from our code: the service takes a session token only from `Authorization: Bearer` (`bearer_token`), and a request without one runs as the peer's bound program (SRV-4, SRV-6).
- Cited, the bundled Claude API reference (`curl/examples.md`, `shared/error-codes.md`, read 2026-11-05): a Messages request carries `model`, `max_tokens`, `messages` (role `user` or `assistant`, content a string or an array of blocks), `system` (a string or text blocks), `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream` and `metadata`, with the key in `x-api-key` and an `anthropic-version` header. The answer is a `message` object with `id`, `type`, `role`, `model`, `content` blocks, `stop_reason` (`end_turn`, `max_tokens`, `stop_sequence`, among others), `stop_sequence` and `usage` (`input_tokens`, `output_tokens`). A stream is the events `message_start`, `content_block_start`, `content_block_delta` (`text_delta`), `content_block_stop`, `message_delta` (with `stop_reason` and `usage.output_tokens`) and `message_stop`, each named in its SSE `event:` line. Errors are `{"type": "error", "error": {"type", "message"}}`, with the type `invalid_request_error` (400), `authentication_error` (401), `permission_error` (403), `not_found_error` (404), `request_too_large` (413), `rate_limit_error` (429), `api_error` (500) and `overloaded_error` (529).
- Read from Anthropic's SDK behaviour as documented there: a client must be given some key, so a program that the service knows by its operating-system account still sends an `x-api-key` header.

## Scope

In scope: `POST /v1/messages`, streaming and not, for text; its errors; `x-api-key` as a token carrier on every route; the matched stop string; the identifier finding.

Out of scope, staying in TODO.md: tool calling, which needs tool calls and tool results in the chat runtime's history and a grammar per tool set; the OpenAI Responses API; embeddings and vision, which need models whose download needs the user's approval; `count_tokens`; thinking blocks, since a model's reasoning reaches the client as text as on the chat-completions route.

## Requirements

| ID | Requirement |
|---|---|
| MSG-1 | The service SHALL answer `POST /v1/messages` by translating the request into a chat-completions request and running it through the same authentication, bounds, in-flight limit, authorization of `Chat` on the model, model load, queue and completion as `POST /v1/chat/completions`. |
| MSG-2 | The service SHALL read `model`, `max_tokens`, `messages`, `system`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`, and its own `chat_template_kwargs` and `keep_alive`; message content and `system` SHALL be a string or an array of text blocks, whose texts are joined in order with nothing between them; other fields SHALL be ignored. IF `max_tokens` is missing, a role is neither `user` nor `assistant`, a content block is not a text block, or `tools` or `tool_choice` is present, THEN the service SHALL answer 400 naming the field before any engine work and record the refusal as for a chat completion. |
| MSG-3 | WHEN a non-streaming request ends, the service SHALL answer a `message` object whose `id` is `msg_` followed by 24 hexadecimal characters from the system random source, with `role` `assistant`, the model's name, one text block, `stop_reason` `max_tokens` when the cap stopped it, `stop_sequence` with the matched string when a stop sequence did and `end_turn` otherwise, and `usage` with `input_tokens` and `output_tokens`. |
| MSG-4 | WHEN `stream` is true, the service SHALL send the events `message_start`, `content_block_start`, one `content_block_delta` with a `text_delta` per piece of text, `content_block_stop`, `message_delta` with the stop reason, the matched stop sequence and `usage.output_tokens`, and `message_stop`, each with its name in the SSE `event:` field; a client that stops reading SHALL stop the generation, as on the chat-completions route (SRV-12). |
| MSG-5 | WHEN a request to `/v1/messages` fails, the service SHALL answer the status it answers on the chat-completions route with the body `{"type": "error", "error": {"type", "message", "code"}}`, where `type` is `invalid_request_error` for 400, `authentication_error` for 401, `permission_error` for 403, `not_found_error` for 404, `rate_limit_error` for 429, `overloaded_error` for 503 and `api_error` for 500, and `code` is the service's own code (specs/0015, specs/0018). |
| MSG-6 | The service SHALL take a session token from a non-empty `x-api-key` header as from `Authorization: Bearer`, on every route; an empty `x-api-key` SHALL count as no token; IF both headers carry a token and the tokens differ, THEN the service SHALL answer 401. |
| MSG-7 | IF the system random source fails while an answer's identifier is made, THEN the request SHALL fail with an error and SHALL NOT use a fixed identifier. |
| MSG-8 | The service SHALL serve HTTP/1.1 over the listener with these routes and no others: `GET /health`, `GET /v1/models`, `GET /v1/status`, `POST /v1/login`, `POST /v1/logout`, `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/models/load`, `POST /v1/models/unload`, `POST /v1/models/import`. Only `GET /health` answers without a session. It replaces specs/0015 SRV-9. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| MSG-1 | `tests/service.rs` on the stub engine, `messages_answer_in_the_anthropic_format`: the engine receives the same conversation and options as for the equivalent chat completion; an observer is refused with 403 before the engine is called. | macOS arm64, 2026-11-05: `messages_answer_in_the_anthropic_format` passes: the stub engine receives the system prompt, the user message and the cap the chat route would give it; `messages_errors_use_the_anthropic_shape` shows an observer refused with 403 and the engine never called. Both routes call `start_chat`, the one function from a chat request to a started generation. |
| MSG-2 | Unit tests of the translation in `api/messages.rs`: string and block content, `system` as blocks, stop sequences, and a 400 naming the field for a missing `max_tokens`, a `system` role in `messages`, an image block, `tools` and a NUL character; `messages_errors_use_the_anthropic_shape` shows a refused request recorded as `request_refused`. | macOS arm64, 2026-11-05: `a_messages_request_becomes_the_same_chat_request` and `unsupported_requests_are_refused_naming_the_field` pass (blocks joined, `cache_control`, `metadata` and unknown fields ignored; `max_tokens`, `messages` for a `system` role, an image block and a NUL, `system` for a document block, `tools`, `tool_choice` refused); `messages_errors_use_the_anthropic_shape` shows three refused bounds recorded as `request_refused`. |
| MSG-3 | `messages_answer_in_the_anthropic_format`: the object's fields, the text, `end_turn`, and `stop_sequence` with the matched string when a stop sequence cuts the answer; `tests/model.rs`, `messages_on_the_test_model`: `max_tokens` when the cap stops a real answer, with token counts. | macOS arm64, 2026-11-05: the stub test shows `msg_` and 24 hex characters, the text, `end_turn` with a null `stop_sequence`, then `stop_sequence` with `END` and the text before it, and usage 7 and 4; `messages_on_the_test_model` shows `max_tokens` with 6 output tokens and more than 10 input tokens on Qwen3 0.6B. |
| MSG-4 | `messages_answer_in_the_anthropic_format` with `stream` true: the event names in order, the deltas joining to the whole text, and the final usage. | macOS arm64, 2026-11-05: with `stream` true the events arrive as `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, each `event:` name equal to its data's `type`; the deltas join to the stopped text and `message_delta` carries `stop_sequence` `END` and 4 output tokens. |
| MSG-5 | `messages_errors_use_the_anthropic_shape`: 400 `invalid_request_error`, 401 `authentication_error`, 403 `permission_error` and 404 `not_found_error` bodies with the service's codes; `messages_on_the_test_model`: a message that spells a control token is 400 `invalid_request_error` with the code `control_token_in_content`. | macOS arm64, 2026-11-05: 401 `authentication_error`, 403 `permission_error` with code `refused`, 400 `invalid_request_error` with code `bound`, and 404 `not_found_error` in the stub test; 400 `invalid_request_error` with code `control_token_in_content` on the test model; `error_types_follow_the_status` covers 429, 503 and 500. |
| MSG-6 | `x_api_key_carries_the_session_token`: a person who logged in chats with the token in `x-api-key`; differing tokens are 401; a bound program with an empty `x-api-key` runs as the program. | macOS arm64, 2026-11-05: `x_api_key_carries_the_session_token` passes: a bound program with an empty key chats as the program, a person's token in `x-api-key` chats and lists models, and differing `Authorization` and `x-api-key` tokens are 401 with nothing reaching the engine. |
| MSG-7 | Code review of the identifier functions; the random source cannot be made to fail from a test. | Reviewed 2026-11-05: `random_id` returns `ServeError::Engine` when the system random source fails, and both identifiers use it; the twelve-zero-byte fallback is gone. |
| MSG-8 | The router in `api/mod.rs` lists exactly the ten routes; `health_needs_no_login_and_unknown_routes_are_404` and the MSG-1 test, which reaches `/v1/messages` only with a session. | macOS arm64, 2026-11-05: the router lists the ten routes; `health_needs_no_login_and_unknown_routes_are_404` passes and `/v1/messages` answers 401 without a session. `cargo test -p anet-serve -p anet-cli` with `TEST_MODEL`: 31 passed, 0 failed, no workspace left; `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo xwin clippy --target x86_64-pc-windows-msvc -p anet-serve -p anet-cli --all-targets -- -D warnings` clean. Nothing ran on Windows. |

## Design

**One path.** `api/messages.rs` holds the Messages types and `translate`, which turns a `MessagesRequest` into a `ChatCompletionRequest`: `system` becomes the first message with role `system`, each message keeps its role and its joined text, `stop_sequences` becomes `stop`, and `max_tokens` is required. The chat handler's body moves into one function that both routes call with a `ChatCompletionRequest`, so the bounds, the access check, the queue and the records are the same code. Joining text blocks with nothing between them adds no character the client did not send.

**Answers.** `StopMatcher` reports which stop string matched, and `Generation` keeps it, so both routes know whether a stop string or the model ended an answer; the chat-completions answer does not change. The Messages answer and stream are built in `messages.rs` from the same `Generation`.

**Errors.** A `MessagesError` wraps `ServeError` and writes the Anthropic shape; the status and the logging of server errors are shared with `ApiError`, so both routes log the same lines. The 503 the service answers when the budget or the queue cannot take the request maps to `overloaded_error`, Anthropic's type for the same condition, without changing the status.

**Tokens.** `x-api-key` is read beside `Authorization` in `bearer_token`, so every route accepts it. An empty key carries nothing, which lets a bound program use an SDK that insists on a key.

**Identifiers.** `completion_id` and the new `message_id` return an error when the random source fails, as `sessions.rs` does.

Alternatives considered: a separate engine call for the Messages route (two paths to keep equal; not chosen); passing `tools` through as text (a client would believe tools exist; refused instead); accepting a `system` role inside `messages` as Anthropic's newest models do (the chat runtime allows one system prompt, first; refused instead).

Reversible: every choice here; the route is additive.

## Risks and open questions

- The service ignores `anthropic-version` and answers one format. A client that depends on a newer field gets the fields listed here only.
- `temperature`, `top_p` and `top_k` stay accepted, though Anthropic's own API version of 2026-10-21 refuses them; the service's sampling is its own.

## Status log

- 2026-11-05: Drafted after the user asked for the API work to be finished alongside the threat model, with the rest left in TODO.md.
- 2026-11-05: Approved as the header states; the scope is the Messages API, with tool calling, the Responses API, embeddings and vision left in TODO.md for the reasons under Scope.
- 2026-11-05: Found when implementing: specs/0015 SRV-9 lists the routes "and no others", so adding the route changes its meaning. SRV-9 is withdrawn and MSG-8 states the new list, under the same delegation.
- 2026-11-05: Implemented on macOS arm64. The threat model lists the new route (specs/0019 TM-4).
- 2026-11-06: MSG-2's refusal of `tools` and `tool_choice`, and MSG-8's route list, are replaced by specs/0023 VEN-12 and VEN-26: both routes read tools and the list gains the embeddings, task, records and settings routes. The other requirements stand.
- 2026-11-08: MSG-2's refusal of `image` blocks is withdrawn by specs/0026 VIS-5: an `image` block with a base64 `source` of `image/png` or `image/jpeg`, and an `audio` block of the same shape with `audio/wav`, are translated to chat-completions parts and decoded by the service; a `url` source stays refused.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `anet-serve` `tests/service.rs` 18 of 18 and `tests/model.rs` 12 of 12 over the named pipe, `/v1/messages` and `x-api-key` among them.
