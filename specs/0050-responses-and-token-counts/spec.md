# 0050 The Responses API and token counts

| Field | Value |
|---|---|
| Status | Approved |
| Implements | MVP item 6 in TODO.md: the OpenAI Responses API (`POST /v1/responses`) and token counting (`POST /v1/responses/input_tokens`, `POST /v1/messages/count_tokens`), so a vendor's application written against either vendor's current SDK runs on Antinet unchanged. AGENTS.md section 2 (every caller authenticates; nothing leaves the machine) |
| Affects | `anet-serve` (`api/responses.rs`: the routes, the translation, the answer and its events; `api/messages.rs`: the count route; `api/mod.rs`: the shared start of a chat and of a count; `engine.rs`: `Engine::count`; `worker/`: the count and the cached-token figure on the worker channel, protocol version 2); `anet-explain` (`chat.rs`: counting a request without touching the context; the reused prefix reported when a completion starts); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-15, by delegation ("start and finish mvp stage 6"; "we always choose high quality repo to copy stuff from since they are made by senior engineers") |

## Problem and outcome

OpenAI's SDKs and the frameworks built on them, LangChain among them, now default to the Responses API. A vendor whose application already speaks it cannot point it at Antinet: the service answers chat completions and Anthropic Messages only.

Neither vendor's token-counting route exists either. An application that fits a long document into a model's context, or trims a conversation before it overflows, has no way to ask how many tokens a request will take. It guesses from character counts and fails when the guess is wrong.

Outcome:
- The official OpenAI Python SDK's `client.responses.create` works against Antinet over its socket, streamed and not, with and without function tools.
- `client.responses.input_tokens.count` works the same way, and so does the Anthropic Python SDK's `client.messages.count_tokens`.
- Each count equals the input tokens that the same request reports when it runs.

## Intent

Antinet serves the stateless part of the Responses API through the same chat path, bounds and rules as its other chat routes. It also counts a request's input tokens exactly, by rendering the request as the model would read it.

## Context

- Read from source, 2026-11-15:
  - **OpenAI's OpenAPI description**, `github.com/openai/openai-openapi` `openapi.json`, last pushed 2026-11-14. It is the authoritative definition: OpenAI generates its reference pages and its SDKs from it, and the Python SDK's types say they are generated from it. The following schemas fix the wire shapes this spec answers with: `CreateResponse`, `Response`, `ResponseUsage`, `InputImageContent`, `OutputTextContent`, `FunctionToolCall`, `FunctionCallOutputItemParam`, `EasyInputMessage`, `FunctionTool`, `TokenCountsBody`, `TokenCountsResource`, the `Response*Event` stream events and `Error`.
    - `Response` requires `id`, `object`, `created_at`, `error`, `incomplete_details`, `instructions`, `model`, `tools`, `output`, `parallel_tool_calls`, `metadata`, `tool_choice`, `temperature`, `top_p` and `access_programs`, null where empty.
    - `ResponseUsage` requires `input_tokens_details` with `cached_tokens` and `cache_write_tokens`, and `output_tokens_details` with `reasoning_tokens`.
    - Message content parts are `input_text`, `input_image` (whose `detail` is required) and `input_file`. There is no audio part on this API.
    - `CreateResponse` has no `seed`, and `store` defaults to true.
    - Stream events carry `sequence_number` from 0 and an `event:` line, and the stream ends after `response.completed` with no `[DONE]`.
    - `/responses/input_tokens` answers `{"object":"response.input_tokens","input_tokens":N}`.
  - **The official `openai-python` SDK** (`src/openai/types/responses/`), generated from that file. It agrees with it. `output_text` is a property the SDK computes, not a wire field.
  - **Anthropic's count-tokens reference and its Python SDK** (`message_count_tokens_params.py`). The request is `model` and `messages`, with optional `system`, `tools` and `tool_choice`. There is no `max_tokens`. The answer is `{"input_tokens":N}`, which Anthropic calls an estimate.
  - **llama.cpp's server** (`ggml-org/llama.cpp`, `tools/server`, maintained by the ggml-org team with public review). It serves `/v1/responses`, `/v1/responses/input_tokens` and `/v1/messages/count_tokens`. It translates a Responses request into a chat-completions request, and it counts by applying the model's chat template and tokenizing the result (`server-context.cpp`). This is the design followed here. Its answer object leaves out fields the OpenAPI file requires, so its shapes are not copied.
  - **Ollama** (`vendor/ollama`, `openai/responses.go`). It translates the request the same way and streams the same event order. It answers fixed values instead of the request's (`tool_choice`, `parallel_tool_calls`, `store`, `metadata`), never answers `incomplete`, has no input-token route, and estimates Anthropic counts as characters ÷ 4. It is used only as a check on the event order.
  - **`async-openai`** 0.43.0 (MIT): the one Rust crate with these types. It is hand-maintained by one person, unofficial by its own README, and its answer types drop required nullable fields and the required `logprobs` of a text delta. It is not used.
- Read from our code, 2026-11-15:
  - `POST /v1/messages` (specs/0020, specs/0023) translates into a chat-completions request and runs through `start_chat`. Every bound, rule, queue and tool grammar applies unchanged.
  - Bounding a request puts the tool instructions into the conversation, so the bounded conversation is exactly what the model reads.
  - The chat worker renders a conversation into chunks with `tokenize_conversation`. The worker's context position after reading a prompt counts a medium by its positions, as `n_tokens` does, so a count of the rendered chunks equals the `prompt_tokens` a run reports.
  - The worker keeps the longest unchanged prefix of its context between requests. The position it keeps before reading the new tokens is the number of tokens it reused.
- Decided (strictest option, by delegation):
  - The service stores nothing. It refuses whatever needs a stored response, conversation or file: `previous_response_id`, `conversation`, `store: true`, `background: true`, `prompt`, item references and `file_id`.
  - It fetches nothing, so an image arrives as a base64 data URL.
  - It refuses the parameters it cannot honour (`reasoning`, `include`, `truncation: "auto"`, `max_tool_calls`, `text.verbosity`, `tool_choice` of type `allowed_tools`, hosted tools) rather than ignore them.
  - Every other field outside the named set is ignored, as on the other chat routes (specs/0015).

## Scope

In:
- `POST /v1/responses`, streamed and not, with text, PNG and JPEG images, function tools and their results, `text.format`, `instructions`, `max_output_tokens`, `temperature`, `top_p`, `tool_choice`, `parallel_tool_calls` and `metadata`. The service's extensions `chat_template_kwargs` and `keep_alive` are accepted as on the other chat routes.
- `POST /v1/responses/input_tokens` and `POST /v1/messages/count_tokens`.
- The reused prefix reported by the chat worker, in process and in a worker process.

Out:
- Stored responses: retrieve, delete, cancel, input items and compact.
- Conversations, hosted tools, MCP tools, custom tools, reasoning items and summaries.
- Audio. The Responses API defines no audio input part, so audio stays on the chat-completions and Messages routes.
- Cached-token figures on the chat-completions and Messages routes.

## Requirements

| ID | Requirement |
|---|---|
| RSP-1 | WHEN `POST /v1/responses` arrives, the service SHALL translate it into the chat-completions request it stands for and run it through the same authentication, bounds, access rule, load, queue, tool grammar and records as `POST /v1/chat/completions`. |
| RSP-2 | The translation SHALL map the request as follows.<br>• `instructions`, then any `system` or `developer` messages that open `input`, become the one system message, in that order, joined by a blank line.<br>• A string `input`, or a message item, becomes a user or assistant message. Its content is a string or parts: `input_text`, `output_text`, and `input_image` with a PNG or JPEG base64 data URL and `detail` `auto`.<br>• Consecutive `function_call` items become one assistant message's tool calls, joined to an assistant message directly before them.<br>• `function_call_output` items become tool messages.<br>• `max_output_tokens` becomes `max_tokens`. `temperature`, `top_p`, `parallel_tool_calls` and the extensions pass through unchanged.<br>• `text.format` of type `text`, `json_object` or `json_schema` becomes the matching `response_format`.<br>• Flat `function` tools become chat-completions tools.<br>• `tool_choice` of `auto`, `none`, `required` or `{type:"function", name}` becomes the matching chat-completions choice. |
| RSP-3 | IF a request carries a field or value the service cannot honour (named under Context), THEN the service SHALL answer 400 naming the field and why, and run nothing. The same applies to an audio part, an `input_file` part, an image by URL or by `file_id`, an image `detail` other than `auto`, an item type outside RSP-2, or a non-function tool. |
| RSP-4 | WHEN a non-streamed request ends, the service SHALL answer a `response` object with every field the OpenAPI `Response` schema requires:<br>• `id` is `resp_` followed by 24 hex characters from the system random source.<br>• `created_at` and `completed_at` are Unix seconds.<br>• `output` holds a `message` item (`msg_` id) with one `output_text` part (`annotations` and `logprobs` empty) when there is text, and a `function_call` item (`fc_` id, `call_` call id, the arguments as JSON text) per call.<br>• The request's own values are echoed: `instructions`, `max_output_tokens`, `temperature`, `top_p`, `tools`, `tool_choice`, `parallel_tool_calls`, `text`, `metadata`.<br>• `store` is false, `truncation` is `disabled`, and `previous_response_id`, `reasoning` and `access_programs` are null or empty.<br>• `status` is `completed`, or `incomplete` with `incomplete_details.reason` `max_output_tokens` when the cap ended the answer. |
| RSP-5 | `usage` SHALL report `input_tokens` (the prompt's tokens) and `output_tokens`.<br>• `input_tokens_details.cached_tokens` is the number of prompt tokens the worker reused from its context.<br>• `cache_write_tokens` is the number it read anew into its context.<br>• `reasoning_tokens` is 0, since the service answers no reasoning items.<br>• `total_tokens` is the sum of input and output tokens.<br>The cached and written figures SHALL add up to `input_tokens`. |
| RSP-6 | WHEN `stream` is true, the service SHALL send server-sent events, each with an `event:` line naming its `type` and a `sequence_number` counting from 0, and no `[DONE]`.<br>• A text answer sends, in order: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, one `response.output_text.delta` per delivered piece (with empty `logprobs`), `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, then `response.completed` or `response.incomplete` carrying the whole object with `usage`.<br>• A tool answer, once parsed, sends each item as added, its text or one arguments delta, done, and item done, then the final event.<br>• A generation that fails after the stream began ends with `response.failed`, its `error` holding `code` `server_error` and the message.<br>• A client that stops reading stops the generation. |
| RSP-7 | Every refusal on the Responses routes SHALL take OpenAI's error shape `{"error":{"message","type","param","code"}}` with the status the chat route gives. `type` follows the status, `param` names the bounded field or is null, and `code` is the service's error code. |
| RSP-8 | WHEN `POST /v1/responses/input_tokens` or `POST /v1/messages/count_tokens` arrives, the service SHALL translate it as its generating route does (with `max_tokens` not required), bound it, authorise `Chat` on the model, load the model when needed, and answer the number of tokens the model would read for it. The answer is `{"object":"response.input_tokens","input_tokens":N}` and `{"input_tokens":N}` respectively, in each route's error shape on refusal. The count SHALL leave the worker's context and history unchanged. |
| RSP-9 | Withdrawn 2026-11-15, replaced by RSP-12: a request longer than the model's context is shortened by the run (the context shift), so the count of the full request cannot equal what the run reads. |
| RSP-12 | For any request that fits the model's context, the count SHALL equal the `input_tokens` the same request reports when it runs. For a longer one, the count SHALL be the length of the full request. A request whose content the model's rules refuse (a control token, a media marker, a medium the model cannot read) SHALL be refused by the count as by the run. |
| RSP-10 | The service and its worker process SHALL carry the count and the reused prefix on the worker channel at protocol version 2. A worker of another version is refused at the handshake, as for any version change (specs/0028). |
| RSP-11 | `security/threat-model.md` SHALL list the new routes among the service's ways in, with the threats of a count used to load models and of stored state assumed by a client. TODO.md SHALL mark item 6 done. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| RSP-1, RSP-2 | Unit tests of the translation: each mapping of RSP-2 produces the chat request the chat route would take for the same conversation. A real-model test answers a text request and a tool request, in process and in the worker. | Not yet run. |
| RSP-3 | Unit test: each refused field and part is answered 400 naming it. | Not yet run. |
| RSP-4, RSP-5 | Real-model tests: the non-streamed answer holds every required field. A length-capped answer is `incomplete`. A repeated request reports `cached_tokens` above 0, and in every answer cached plus written equals `input_tokens`. | Not yet run. |
| RSP-6 | Real-model tests read the event types and sequence numbers in order for a text answer and a tool answer. The official OpenAI Python SDK, pinned in a scratch environment and pointed at the service's socket, streams and collects a text answer, a function call, a `json_schema` answer and an input token count. | Not yet run. |
| RSP-7 | Unit test of the error body for each status. The SDK check reads a 400 as its `BadRequestError`. | Not yet run. |
| RSP-8, RSP-12 | Real-model tests: each count route's answer equals the run's `input_tokens`, for text, tools and an image (vision model). A chat after a count still reuses its prefix. A message spelling a control token is refused by both. The Anthropic Python SDK's `messages.count_tokens` reads the count. | Not yet run. |
| RSP-10 | The worker suite runs the count and the cached figure with `ANET_TEST_ENGINE=worker`. A protocol test refuses version 1. | Not yet run. |
| RSP-11 | The threat model's and TODO's diffs. | Not yet run. |

## Design

- **`api/responses.rs`** holds:
  - the request types for the fields of RSP-2, read as JSON values where the OpenAPI file allows several shapes;
  - `translate`, which builds a `ChatCompletionRequest`;
  - the answer types written from the OpenAPI schemas, with every required field always serialised;
  - the collected and streamed answers.

  The streamed answer follows the Messages route's pattern: a task writes events to a channel, so a client that leaves stops the generation.
- **Counting:**
  - `start_chat` is split. Its first half (bounds, slot, rule, load, queue turn) becomes `prepare_chat`, which both the chat routes and the count routes use. A count therefore holds the same slot and queue turn as a chat, and the worker never runs a count beside a generation.
  - `Engine::count` takes the bounded conversation and the template variables and returns the count. It blocks, like `embed`, and runs on a blocking thread.
  - In process, the chat worker gets a `Count` message. It builds the messages as `complete` does, renders them with `tokenize_conversation` and returns `n_tokens`, without changing the worker's messages or context.
  - Over the worker channel, `Count` and its replies `Counted` and `CountFailed` carry the same request encoding as `Complete`.
- **The reused prefix:** `sync_context_with_render` returns the context position it kept, less the one token it re-reads on the truncate-only path. `CompletionStart` and the worker's `Started` message carry it. `Generation::usage` exposes it.
- **Alternatives:**
  - *Using `async-openai`'s types.* Not chosen, for the defects named under Context.
  - *Estimating counts from characters, as Ollama does.* Not chosen. A count that differs from what the run reports defeats its purpose, and the chat template and tool instructions change the true figure.
  - *Counting in the service process with a tokenizer of its own.* Not chosen. It would need the model's vocabulary loaded twice and its chat template rendered outside the worker, and could drift from what the worker reads.
  - *Reporting `cached_tokens` as 0.* Not chosen. It would be a made-up value, which the project forbids.
- **Reversible:**
  - Joining several system messages into one.
  - Accepting `detail` `auto` only.
  - Ignoring fields outside the named set.

## Risks and open questions

- A count loads the model if it is not loaded, as the first chat would, so a count can make room by unloading an idle model. It needs the same `Chat` permit and the same per-session limits, which bound that.
- Windows: the worker channel's new messages are covered by the worker suite only where it runs. The Windows run stays in TODO.md.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation, after the wire shapes were read from OpenAI's OpenAPI file and SDK, Anthropic's reference and SDK, llama.cpp's server, Ollama and `async-openai`, and the sources were judged as the reviewer asked.
- 2026-11-15: RSP-9 withdrawn and replaced by RSP-12 before its code was written, approved under the same delegation. Reading the worker showed that a conversation longer than the context is shortened before it is read. The shortening has a defect of its own: it measures the worker's previous messages instead of the shortened list, so it drops every turn it may. That is recorded in TODO.md and left for its own spec. A count reports the full request, which is what a client trimming its conversation needs to know.
