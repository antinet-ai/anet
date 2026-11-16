# 0058 The response bound under its current name

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | A finding of specs/0057: the chat route drops the response bound the official .NET OpenAI library sends. Extends specs/0015 SRV-10 and SRV-11 |
| Affects | `anet-serve` (`api/types.rs`, `api/bounds.rs`, and the two places that build a chat request from another API: `api/messages.rs`, `api/responses/translate.rs`) |
| Approved by | Ibrahim Rayamah, 2026-11-16 ("Approve 0058") |

## Problem and outcome

A .NET vendor sets `MaxOutputTokens = 12` on Microsoft.Extensions.AI's chat client, or `MaxOutputTokenCount` on the OpenAI client. Their reply comes back hundreds of tokens long and takes 40 seconds instead of one.

The cause is that the OpenAI API renamed the field from `max_tokens` to `max_completion_tokens`, and the official .NET library sends only the new name. Our chat route reads only `max_tokens` (SRV-10), and ignores every other field without an error. So the vendor's bound is dropped silently, and the answer runs to the site's `max_response_tokens`. On the CPU floor, that wastes the vendor's time and the site's shared compute on every call.

Outcome: a bound sent under either name holds, with the same checks, and a request that sends two different bounds is refused rather than guessed at.

## Intent

The chat-completions route reads the response bound under its current name, as well as the old one.

## Context

- **Measured, 2026-11-16, on macOS arm64.** specs/0057's `TheProgramChatsStreamsAndCallsAToolThroughTheChatClient` asked for `MaxOutputTokens = 12`. The answer reported more than 12 output tokens and took 43 s. The same request through the Python and Node SDKs, which send `max_tokens`, stays within 12.
- **Read from source, `vendor/openai-dotnet` at commit 08f6467 (2.15.0).** `ChatCompletionOptions.MaxOutputTokenCount` is serialised as `max_completion_tokens`. The deprecated `max_tokens` is internal ("Hide deprecated max_tokens and reroute to newer max_completion_tokens").
- **Read from source, `vendor/extensions` at commit e29d20a.** Microsoft.Extensions.AI.OpenAI maps `ChatOptions.MaxOutputTokens` to `MaxOutputTokenCount`.
- **Read from source, `vendor/langchainjs` at commit 7704471.** LangChain.js sends `max_completion_tokens` instead of `max_tokens` for OpenAI's reasoning models. The `openai` packages for Python and Node pass whichever field the caller names.
- **Read from source, `anet-serve/src/api/types.rs` and `bounds.rs`.** `ChatCompletionRequest` has no `max_completion_tokens` field. serde drops unknown fields, as SRV-10 requires. `bound_chat` checks `max_tokens` against `max_response_tokens` (SRV-11).

## Scope

In:
- `max_completion_tokens` on `POST /v1/chat/completions`, bounded as `max_tokens` is.
- A refusal when the request sends both fields with different values.

Out:
- Any other renamed or new OpenAI field.
- The Messages and Responses routes, which have their own field names (`max_tokens` and `max_output_tokens`) and already read them.

## Requirements

| ID | Requirement |
|---|---|
| MCT-1 | WHEN a chat-completions request sets `max_completion_tokens` and not `max_tokens`, the service SHALL bound the response by it exactly as by `max_tokens`. IF it is 0 or above `max_response_tokens`, THEN the service SHALL answer 400 naming `max_completion_tokens` and record `request_refused` with that field (SRV-11). |
| MCT-2 | IF a chat-completions request sets both `max_tokens` and `max_completion_tokens` to different values, THEN the service SHALL answer 400 naming `max_completion_tokens`, and nothing of the request SHALL reach the runtime. WHEN both are set to the same value, the service SHALL bound the response by it. |
| MCT-3 | The .NET SDK's chat test (specs/0057 CS-4), which asks for 12 tokens through Microsoft.Extensions.AI, SHALL receive at most 12. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| MCT-1 | Unit tests in `bounds.rs`: `max_completion_tokens` alone sets the bound; 0, and `max_response_tokens + 1`, are refused naming it. | Run 2026-11-16: unit `the_bound_is_read_under_either_name` (`max_completion_tokens` alone sets the bound to 12; 0 and `max_response_tokens + 1` are refused naming it). `every_bound_names_its_field` still names `max_tokens` for the old field. The rest of `cargo test -p anet-serve` with the test settings passes: 60 unit, `decisions` 1, `embeddings` 3, `model` 17, `service` 27, `typed` 2 and `worker` 10. `media` (2) failed only for want of its setting in that run; it passed the same day with `ANET_TEST_VISION_MODEL=models/coverage/vision/SmolVLM-256M-Instruct.gguf` (specs/0059's workspace run). An earlier note here said the vision model was gone; that was wrong. Clippy with `-D warnings` is clean. |
| MCT-2 | Unit tests in `bounds.rs`: two different values are refused naming `max_completion_tokens`; two equal values are accepted. | Run 2026-11-16: the same test (12 and 13 refused naming `max_completion_tokens`; 12 and 12 accepted). |
| MCT-3 | `the_dotnet_sdk_chats_and_embeds` passes. | Run 2026-11-16 on macOS arm64: `the_dotnet_sdk_chats_and_embeds` passes; the 12-token request through Microsoft.Extensions.AI took 7.3 s and stayed within 12, where it took 43 s before the fix. |

## Design

`ChatCompletionRequest` gains `max_completion_tokens: Option<u32>`. `bound_chat` resolves the requested bound before the existing range check, so both names pass through the one check. The check names the field the caller used. The Messages and Responses translations set the new field to `None`, because their own field maps to `max_tokens` as before.

**Alternatives considered:**
- *Have the .NET SDK rewrite the field to `max_tokens`.* Refused. It would fix one client and leave every other caller of the current OpenAI name with a silently dropped bound.
- *Prefer one field when both differ.* Refused. A caller that sends two different bounds has a bug, and picking one would hide it.
- *Refuse every unknown field.* Not chosen here. It would break clients that send harmless extra fields, and it would change SRV-10, which deserves a spec of its own.

## Risks and open questions

- Other renamed fields may be dropped the same way. Such a field changes behaviour only if it bounds or shapes the answer, and this spec covers the one that does in today's SDKs.

## Status log

- 2026-11-16: Drafted after specs/0057's chat test measured a 43 s answer to a 12-token request. Ibrahim Rayamah chose to fix it now ("Spec 0058 now").
- 2026-11-16: Approved by Ibrahim Rayamah ("Approve 0058").
- 2026-11-16: Implemented as the evidence rows record.
