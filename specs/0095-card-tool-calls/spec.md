# 0095 Tool calls on the card through the model's own chat template

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 for the Hailo-10H row, LLM-S; the item specs/0094 left out of scope |
| Affects | `engine/crates/anet-serve` (the conversation as the model's template reads it, the chat model's tool path, the card chat model), `engine/crates/anet-npu-card` (protocol version 4, the worker and the bridge), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("finish everything") |

## Problem and outcome

A program that calls tools (a maintenance assistant that looks up a work order, a line agent that reads a tag) gets a 400 from a language model on the NPU card today: the engine enforces its tool format with a grammar, and the card has none. Answering without the grammar in the engine's own JSON format would rely on a 1B model following an unfamiliar instruction, which small models do poorly; the models the card runs were trained on their own chat template's tool format.

Outcome: a request with tools to a card language model is answered on all three chat routes, streamed or not, with tool calls in the same response shapes as a GGUF model's, and the tool loop continues: the next request carries the calls and their results, and the model reads them in its own template.

## Intent

Send a card model the tools and the conversation as its own chat template takes them, parse its calls with the card's chat library, and check them against the request's tools exactly as the engine checks a GGUF model's answer.

## Context

- **Read from source, 2026-11-23 (`anet-serve`):**
  - The API bounds every tool request into one plan (`tools::bound_tools`): the tools, the mode (auto, required, a named tool), the most calls, and a JSON schema of the answer (`{"response": ...}` or `{"tool_calls": [...]}`).
  - For a GGUF model it describes the tools in the system prompt in the engine's own text, renders earlier calls and tool results into that format, and enforces the schema with a grammar (specs/0023 VEN-13 to VEN-16).
  - The answer is collected whole and checked against the schema (`parse_tool_answer`); a mismatch is answered as the engine's error. Tool answers are never streamed token by token.
- **Read from source, 2026-11-23 (the card's chat library, specs/0093):** `Generation` takes the tools as JSON strings for the template; `GenerationStream` holds back text that may open a tool call, and its final event carries the calls parsed by `ToolCallParser` (a name and JSON arguments) and the content left.
- **Templates:** chat templates written for OpenAI-shaped messages take an assistant message's `tool_calls` (each with `function.name` and `function.arguments` as an object) and `tool` messages with `tool_call_id` and `content`.

## Scope

In scope: tools on the three chat routes for card language models; the tool loop's history; the worker protocol and bridge.

Out of scope: forcing a call on the card (`tool_choice` required or named is passed through the schema check: an answer without the call is refused, not retried); response formats on the card (still refused, CCR-5); the run on a Hailo-10H (owed).

## Requirements

| ID | Requirement |
|---|---|
| CTC-1 | WHEN a chat request with tools in effect is bounded, the service SHALL also build the conversation as a chat template reads it: the messages with their roles, an assistant message's calls as `tool_calls` with object arguments and their ids, each tool result as a `tool` message with its `tool_call_id`, and each tool's definition, without the engine's tool text. |
| CTC-2 | WHEN a card language model answers a request with tools, the service SHALL send the worker that conversation and the tools, and SHALL NOT refuse the request for its tool grammar; a request with a response format SHALL still be refused (specs/0094 CCR-5). |
| CTC-3 | WHEN the card's answer ends, the service SHALL hand the API the calls the card's chat library parsed, or the content when there are none, in the engine's tool answer format, so the answer is checked against the request's tools, mode and call limit as a GGUF model's is; an answer that does not match SHALL be answered as an error, never passed on. |
| CTC-4 | The worker SHALL continue a conversation on the card only WHEN the tools also equal the previous answer's (in addition to specs/0094 CCR-4). |
| CTC-5 | The worker protocol SHALL be version 4: `Generate` carries the tools; `Generated` carries the calls, each a name and JSON arguments. |
| CTC-6 | A runtime that takes tools as a grammar SHALL answer a request with tools as it does today. |
| CTC-7 | `security/threat-model.md` SHALL record that card tool calls are checked against the request before they reach the caller. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CTC-1 | Unit test of the template conversation: a system message, a user message, an assistant message with two calls (string arguments read as objects), two tool results; no engine tool text. | 2026-11-23: `api::bounds::tests::tools_render_into_the_conversation` checks the template conversation (system, user, an assistant call with object arguments, two tool results, the tool definition) beside the engine's own rendering, and none without tools. Passed on macOS and Linux arm64. |
| CTC-2 | Linux test with the stub worker: the worker received the tools and the template conversation; a response format is still refused. | 2026-11-23, Linux arm64 in Docker: `the_card_calls_tools_on_every_route`: the stub worker received the tool definitions and, on the follow-up, the template conversation with the call and its `tool` result; `what_the_card_cannot_do_is_refused_before_the_worker_is_asked` still refuses a response format. Passed. |
| CTC-3 | Linux test with the stub worker: a call on `/v1/chat/completions`, `/v1/messages` and `/v1/responses` comes back in each route's shape; a call to an unknown tool is answered as an error. | 2026-11-23: the same test: the call comes back as `tool_calls` with `finish_reason` `tool_calls` (chat completions), `tool_use` (Messages) and `function_call` (Responses), with the card's 9 tokens as the completion count; a call to a tool the request did not give is answered as an error naming the schema mismatch. Passed. |
| CTC-4 | Worker unit test of the continuation decision with tools. | 2026-11-23: `answer::tests::only_the_same_owner_settings_and_tools_may_continue` (macOS and Linux arm64). Passed. |
| CTC-5 | Protocol unit tests; the line-5 worker builds. | 2026-11-23: `protocol::tests` round-trip `Generate` with tools and `Generated` with calls; the line-5 worker (calls through the chat library) and the line-4 worker build. Passed. |
| CTC-6 | The existing tool tests of `anet-serve` (`tools::tests`, `bounds` tests) pass unchanged. | 2026-11-23: the 75 `anet-serve` library tests, including `tools::tests` and the bounds tests, pass unchanged on macOS and Linux arm64. |
| CTC-7 | Review. | 2026-11-23: `security/threat-model.md`, two rows under "Language models on the card behind the chat routes". Reviewed. |

## Design

**One check for every runtime.** The card's calls are written back into the engine's tool answer format, so the schema check that guards a GGUF model's answer guards the card's too. The card's chat library parses the model's own format; the engine never guesses at it.

**The template conversation travels beside the request.** The API builds it for every request with tools, and the engine hands it to the chat model through a method whose default answers as before, so the GGUF runtimes, which already carry the tools in the system prompt and the grammar, are unchanged. Alternatives: asking the engine which runtime a model has before bounding (a second lookup on every request), or a field on `CompletionRequest` in `anet-explain` (fifteen construction sites for a value one runtime reads).

**Reversible:** if the card gains a constrained decoder, the card model can take the grammar path like any other.

## Risks and open questions

- **Small models miss the required mode:** a 1B model may answer text when a call is required; the answer is refused as not matching, and the caller retries.
- **No card here:** a call made by a real model on a Hailo-10H is owed.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day ("finish everything").
- 2026-11-23: Implemented; evidence above. Owed: a call made by a real model on a Hailo-10H.
