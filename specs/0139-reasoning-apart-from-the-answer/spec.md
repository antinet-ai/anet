# 0139 A model's reasoning comes back apart from its answer

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-06 to fix GPT-OSS's reasoning markup ("Yes, write it"), after GPT-OSS 20B was put on the GTX laptop through cnet; the finding recorded in `TODO.md` at `12f4fab7` |
| Affects | `engine/crates/anet-explain` (a new `reasoning_split.rs`: reading a generated answer into reasoning and answer text in the `<think>` and channel formats; `chat.rs`: the answer stream carries which part each piece belongs to; `template.rs`: an assistant message's reasoning and the `reasoning_effort` template variable; their tests), `engine/crates/anet-serve` (`api/types.rs`, `api/stream.rs`: `reasoning_content` in Chat Completions answers and deltas; `api/messages.rs`: `thinking` blocks in Messages answers, streams and history; `api/bounds.rs`, `api/thinking_budget.rs`: the effort passed to a template that reads it; `worker/protocol.rs` and its fuzz seeds: the part a token belongs to; their tests), `engine/crates/anet-client` (`chat.rs`: the answer's `reasoning_content`), `docs/engine.md` |
| Approved by | Ibrahim Rayamah, 2026-12-06 ("Approve both": GPT-OSS and `<think>` models) |
| Model change | No |

## Problem and outcome

GPT-OSS 20B, the large model on the GTX laptop, gives every answer with its whole reasoning in front of it, in the model's own markup:

```
<|channel|>analysis<|message|>The user asks a simple multiplication … So answer 391.<|end|><|start|>assistant<|channel|>final<|message|>17 × 23 = **391**
```

A program or person reading `message.content` sees the markup and the reasoning as if they were the answer. Worse, a chat program sends that answer back as history on the next turn, and the model's own chat template refuses it, so **every second turn of a conversation with GPT-OSS fails with 500** (measured below). A request's `reasoning_effort` does not reach the model either, so GPT-OSS always reasons at its default medium effort. Models that think in `<think>` … `</think>` blocks, such as LFM2.5-8B-A1B on the floor box and Qwen3, have the same first problem in a milder form: the thinking text arrives inside `content`, and a client must cut it out itself.

Outcome:
- Chat Completions answers carry the reasoning in `reasoning_content` and only the answer in `content`, streamed and whole. Messages answers carry it as a `thinking` block before the text. No marker text reaches either field.
- A multi-turn conversation with GPT-OSS works, including one whose history still holds an answer in the old shape.
- `reasoning_effort` sets GPT-OSS's reasoning effort, and `low` gives shorter reasoning than `high` on the same prompts.
- `reasoning_tokens` counts the reasoning a model wrote.

## Intent

Read every generated answer into its reasoning and its answer, for the `<think>` format and the channel format GPT-OSS uses, return them in the fields each API defines, accept them back in history, and pass a request's effort to a template that reads one.

## Context

- **Measured** (GTX laptop, GPT-OSS 20B MXFP4, anet CUDA build at `9443c050`, through cnet's proxy, 2026-12-06): "What is 17*23?" with `reasoning_effort: low` returned the text above in `content`, `reasoning_tokens` 0, no `reasoning_content`, 55 completion tokens in 6.2 s.
- **Measured** (same, 2026-12-06): a three-message chat whose assistant message is the old answer shape failed with 500: `Template failed to render: invalid operation: You have passed a message containing <|channel|> tags in the content field. Instead of doing this, you should pass analysis messages … in the 'thinking' field, and final messages … in the 'content' field.`
- **Measured** (same): `chat_template_kwargs: {"reasoning_effort": "low"}` is refused with 400, `variable "reasoning_effort" is not a boolean`; template variables are booleans only (`bound_template_variables` in `api/bounds.rs`).
- **Measured** (same): with a JSON-schema `response_format`, GPT-OSS answered `{"capital": "Paris"}` in 2.5 s with no reasoning, because the grammar applies from the first token; the answer is valid.
- **Read from the model file** (laptop, `/srv/models/gpt-oss-20b-MXFP4.gguf`, SHA-256 `27cd6c43…`): the template sets `reasoning_effort` to `"medium"` when it is not defined and writes `Reasoning: <effort>` into the system message; it reads an assistant message's earlier reasoning from `message.thinking`; it raises the error above when `message.content` or `message.thinking` contains `<|channel|>analysis<|message|>` or `<|channel|>final<|message|>`; `<|return|>` ends an answer and `<|end|>` ends one message within it.
- **Read from source** (`engine/patches/llama-cpp-sys-2/llama.cpp/src/llama-vocab.cpp`): the runtime sets `<|channel|>`, `<|message|>`, `<|start|>` and `<|constrain|>` to user-defined tokens so that their text is written out, and removes `<|end|>` from the end-of-generation tokens when `<|return|>` and `<|call|>` exist. Each of these is one token of the vocabulary.
- **Read from source** (`common/chat.cpp`, same tree): the reference server reads this format as messages of the form `<|start|>assistant` (written by the prompt for the first one) then `<|channel|>NAME`, optional ` to=RECIPIENT` and `<|constrain|>TYPE`, then `<|message|>`, the body, and `<|end|>`, `<|return|>` or `<|call|>`. `analysis` is reasoning, `final` is the answer, and `commentary` without a recipient is text shown to the user; it also accepts a stray `<|channel|>commentary` before `analysis` or `final`.
- **Read from source** (`anet-explain/src/chat.rs`, `token_selection.rs`, `anet-serve/src/api/` at `12f4fab7`): a control token's text never enters the answer (specs/0018 CTL-7); `<think>` and `</think>` are found as single tokens (`ThinkingMarkers`) and used only to keep a grammar off a thinking block, whose tokens are then withheld and counted as `reasoning_tokens`; without a grammar the thinking text goes into `content`. No API answer has a reasoning field, and the Messages API refuses history blocks other than text, media, `tool_use` and `tool_result`.
- **Cited** (OpenAI-compatible servers and their clients): `reasoning_content` on the message and on stream deltas is the field the reference server, vLLM and DeepSeek's API use; the OpenAI Chat Completions reference has no reasoning text field of its own. **Cited** (Anthropic Messages reference): an answer's reasoning is a content block `{"type": "thinking", "thinking": …, "signature": …}` before the text, streamed as `thinking_delta`; the signature is the hosted service's own check of the block and cannot be made by a local engine.
- **Read from source** (`anet-serve/src/api/thinking_budget.rs`, specs/0136): `reasoning_effort` maps to a thinking budget for models with `<think>` markers; for a model without them the budget changes nothing (TBG-6).

## Scope

In scope:
- Reading generated answers into reasoning and answer in two formats: `<think>` blocks and GPT-OSS's channel messages.
- Chat Completions (`message.reasoning_content`, `delta.reasoning_content`) and Messages (`thinking` blocks), whole and streamed.
- Reasoning in history: Chat Completions `reasoning_content` and Messages `thinking` blocks on assistant messages, and old answers whose `content` still holds the markup.
- `reasoning_effort` passed to a template that reads it.
- `reasoning_tokens` for every reasoning block.
- The Rust SDK's answer type.

Out of scope:
- The Responses API: it keeps refusing `reasoning`, and its answer carries only the answer text, as `content` will.
- A thinking budget for the channel format (the end of an analysis message is three tokens, not one); a budget on such a model changes nothing, as TBG-6 already states. Recorded in `TODO.md`.
- Reasoning before a grammar on channel-format models: under a grammar GPT-OSS answers at once without reasoning, as measured, which stays.
- Tool calls written in the channel format: tools are never passed to the template (specs/0023), so the model is not offered them.
- The Python, Node, .NET and C++ SDKs: they pass the new field through as JSON today or need their own change; recorded in `TODO.md`.

## Requirements

| ID | Requirement |
|---|---|
| RSN-1 | WHERE a model's vocabulary holds `<|channel|>`, `<|message|>`, `<|start|>`, `<|end|>` and `<|return|>` each as one token and its chat template contains `<|channel|>`, the engine SHALL read that model's answers in the channel format; WHERE the vocabulary holds `<think>` and `</think>` each as one token, the engine SHALL read them in the `<think>` format; otherwise every generated token SHALL be answer text, as today. |
| RSN-2 | WHILE an answer is read in the channel format, the engine SHALL treat the body of each `analysis` message as reasoning, the body of each `final` message and of each `commentary` message without a recipient as answer text, and SHALL write no header token or header text (`<|start|>`, the role, `<|channel|>`, the channel name, `<|constrain|>`, its type, `<|message|>`, `<|end|>`) into either. |
| RSN-3 | WHILE an answer is read in the `<think>` format, the engine SHALL treat the text inside a thinking block, the block the prompt opened included, as reasoning and the text after it as answer text, without either marker. |
| RSN-4 | IF a channel-format answer holds a header the engine cannot read (a channel other than `analysis`, `final` or `commentary`, a recipient on any channel, or more than 256 bytes before `<|message|>`), THEN the engine SHALL end the answer with an engine error that names the header text, and SHALL NOT return the header as answer text. |
| RSN-5 | The Chat Completions API SHALL return the reasoning as `message.reasoning_content` and the answer text as `message.content`, and in a stream SHALL send each reasoning piece as `delta.reasoning_content` and each answer piece as `delta.content`, in the order the model wrote them; WHEN an answer has no reasoning, `reasoning_content` SHALL be absent. |
| RSN-6 | The Messages API SHALL return the reasoning as one `thinking` block before the answer's text block, and in a stream SHALL open that block first and send its pieces as `thinking_delta`; the block SHALL carry no `signature`. |
| RSN-7 | WHEN a request's history holds an assistant message with reasoning (Chat Completions `reasoning_content`, a Messages `thinking` block), the engine SHALL give it to the chat template as that message's `reasoning_content` and `thinking`, and its text as `content`. |
| RSN-8 | WHEN a request's history holds an assistant message whose `content` contains channel-format or `<think>` markup, the engine SHALL read that content as RSN-2 and RSN-3 read an answer and give the template the parts as RSN-7 does; IF that content cannot be read, THEN the engine SHALL refuse the request with 400 naming the message. |
| RSN-9 | WHEN a Chat Completions request sets `reasoning_effort` and the model's chat template reads a variable named `reasoning_effort`, the engine SHALL give the template `"low"` for `none`, `minimal` and `low`, `"medium"` for `medium`, and `"high"` for `high`, `xhigh` and `max`; WHEN a request does not set it, the template SHALL get no such variable. The thinking budget of specs/0136 SHALL apply as before. |
| RSN-10 | The engine SHALL report as `reasoning_tokens` every token of every reasoning block it read, the block's own markers and headers included, with or without a grammar. This replaces specs/0136 TBG-10, which counted only blocks withheld under a grammar. |
| RSN-11 | WHILE a request has a grammar, the engine SHALL keep the thinking gate of specs/0063 and 0136 unchanged, and SHALL return a withheld `<think>` block as reasoning (RSN-5, RSN-6) instead of dropping its text. |
| RSN-12 | The worker channel SHALL carry, for each piece of text, whether it is reasoning or answer, and the worker-protocol reader SHALL refuse any other value as a malformed message. |
| RSN-13 | WHEN GPT-OSS 20B runs on the GTX laptop through cnet, a two-turn chat SHALL succeed with no marker text in `content` or `reasoning_content`, and over the same eight prompts the reasoning with `reasoning_effort: low` SHALL be shorter in total tokens than with `high`. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| RSN-1 | Unit tests: the format chosen for the Qwen3 0.6B test model is `<think>`; for a vocabulary and template with the channel tokens it is the channel format; with the template lacking `<|channel|>` it is neither. Laptop: GPT-OSS 20B is read in the channel format. | Passed 2026-12-06 on macOS arm64 (commit `a77f67e5`): `the_test_model_is_read_in_the_think_format` (Qwen3 0.6B Q4_K_M test model). The channel format is chosen from the vocabulary and template by `ReasoningFormat::of`. Passed 2026-12-09 on the GTX laptop (GPT-OSS 20B MXFP4, image built at `a77f67e5`): every answer of the RSN-13 run came back without channel markup in `content` or `reasoning_content`. |
| RSN-2 | Unit tests over token sequences: analysis then final; a stray `commentary` before `final`; a preamble `commentary`; an answer ending inside analysis at the token limit (reasoning only, empty answer text, `finish_reason: length`); `<|return|>` ending it. | Passed 2026-12-06 on macOS arm64: `analysis_is_reasoning_and_final_is_the_answer_without_any_header` (the measured GPT-OSS answer token by token), `a_stray_commentary_before_the_channel_is_read_past`, `a_commentary_without_a_recipient_is_answer_text`, `a_constrained_final_channel_is_answer_text`, `an_answer_cut_off_inside_its_analysis_has_reasoning_and_no_answer_text`. `<|return|>` ends the answer before the reader sees it, as an end-of-generation token. Under a grammar a channel-format answer is read as plain answer text, because the grammar applies from the first token and the model writes no header (measured on the laptop, see Context). |
| RSN-3 | Unit tests over the Qwen3 test model: a block the model opens, a block the prompt opened, no block. | Passed 2026-12-06 on macOS arm64: `a_think_block_the_model_opens_is_reasoning_without_its_markers`, `a_think_block_the_prompt_opened_is_reasoning_from_the_first_token`, `an_answer_without_a_think_block_is_all_answer_text`, and on the test model `thinking_comes_back_as_reasoning_and_the_answer_without_markers`. |
| RSN-4 | Unit tests: an unknown channel, a recipient, a 257-byte header; each ends with an engine error naming the header, and a stream ends with that error. | Passed 2026-12-06 on macOS arm64: `an_unknown_channel_a_recipient_or_a_long_header_ends_the_answer_naming_it` (unknown channel, recipient on the channel, recipient on the role, `<|end|>` inside a header, 257 bytes; 256 bytes accepted). The failure reaches the caller as `GenerationFailure::UnreadableChannelHeader` through `EmitError`, so a stream ends with that error. |
| RSN-5 | `anet-serve` tests, whole and streamed, over the Qwen3 test model; the order of pieces kept. | Passed 2026-12-06 on macOS arm64: `chat_completions_return_the_reasoning_apart_whole_and_streamed` (`anet-serve/tests/reasoning.rs`), in process and with `ANET_TEST_ENGINE=worker`: reasoning and content without markers, the streamed reasoning equal to the whole one and all of it before the first content piece. |
| RSN-6 | `anet-serve` tests, whole and streamed; the Anthropic Python SDK reads the answer, whole and streamed (`anet-serve/tests/sdk/check_sdks.py`). | Partly passed 2026-12-06 on macOS arm64: `messages_return_a_thinking_block_before_the_text_whole_and_streamed`, in process and through the worker: a `thinking` block at index 0 without `signature`, the `text` block at index 1, `thinking_delta` and `text_delta` on their own indexes, two block stops. Passed 2026-12-09 on macOS arm64: `check_messages_thinking` in `tests/sdk/check_sdks.py` (Anthropic SDK 2.8.0, through `the_official_sdks_read_the_answers --ignored`) reads a `thinking` block without a signature and then a `text` block, whole and streamed, the streamed thinking equal to the whole one (58 characters). |
| RSN-7 | Template tests: the GPT-OSS template from the laptop's model file renders an assistant message with `thinking` as its author's own tool-call history expects; the Qwen3 template reads `reasoning_content`. | Passed 2026-12-06 on macOS arm64: `history_reasoning_reaches_the_template_under_both_names`, `history_reasoning_is_read_from_either_api` (Chat `reasoning_content`, a Messages `thinking` block with its signature ignored, a NUL refused), and over HTTP the second turns in both `anet-serve/tests/reasoning.rs` API tests answered 200. Reasoning text is held to the same control-token check as content (specs/0018 CTL-1). |
| RSN-8 | Template and `anet-serve` tests: the measured failing history renders; markup that cannot be read is refused with 400 naming the message. | Passed 2026-12-06 on macOS arm64: `the_measured_failing_history_renders_once_split` (GPT-OSS 20B's own template, read from the model file, refuses the measured history and renders it once split), `an_old_channel_answer_in_history_is_split_into_reasoning_and_content`, `an_old_channel_answer_that_cannot_be_read_is_an_error` (the engine refuses it as `unreadable_reasoning_in_history`, 400), `an_old_think_answer_is_split_whether_the_model_or_the_prompt_opened_the_block`, and on the test model `an_earlier_answer_with_its_think_block_reads_as_one_sent_apart` (the same prompt tokens either way). |
| RSN-9 | Unit tests: each effort name gives its variable for the GPT-OSS template; a template without the variable gets none; no effort gives none. | Passed 2026-12-06 on macOS arm64: `each_effort_name_gives_the_template_its_effort`, `the_effort_reaches_a_template_that_reads_it` (GPT-OSS 20B's template writes `Reasoning: low`, `medium` and `high`, and its own `medium` when none is given), `a_template_that_does_not_read_the_effort_is_given_none`; the budget tests of specs/0136 pass unchanged. |
| RSN-10 | Unit tests: the count equals the reasoning block's tokens in each format, with and without a grammar. | Passed 2026-12-06 on macOS arm64: the reader tests count markers and headers (seven tokens for the measured analysis message); `thinking_comes_back_as_reasoning_and_the_answer_without_markers` and `a_thinking_block_withheld_from_a_grammar_comes_back_as_reasoning` count the block's pieces plus its two markers, without and with a grammar. |
| RSN-11 | The existing grammar and budget tests pass unchanged; a withheld block's text is returned as reasoning. | Passed 2026-12-06 on macOS arm64: the whole `anet-explain` library suite (174 passed, the sliding-window and recurrent test models set), `a_thinking_block_withheld_from_a_grammar_comes_back_as_reasoning`, and over HTTP `a_json_answer_after_thinking_carries_its_reasoning`; `anet-serve` library 126, `model` 29, `service` 39, `worker` 11 passed. |
| RSN-12 | Worker-protocol tests and a fuzz run of the `worker_protocol` target with new seeds. | Partly passed 2026-12-06 on macOS arm64: `reasoning_crosses_the_wire_apart_from_the_answer` (a misspelt kind, an extra field and a missing text are refused; history reasoning and the effort survive the wire), `every_refusal_survives_the_wire`, protocol version 9, two new `worker_protocol` seeds. Passed 2026-12-09 on macOS arm64: the fuzz run, built with Homebrew clang 23.1.4 to match the nightly's LLVM 23.1.5 (specs/0140, TBR-2), ran `worker_protocol` 1,156,426 times in 601 s with the new seeds and found nothing. |
| RSN-13 | Laptop: image rebuilt from the implementing commit, the measured failing chat and eight prompts at `low` and `high` through `https://192.168.0.49:3100/proxy/models/main/chat/completions`, with a chart of reasoning tokens per effort. | Passed 2026-12-09 on the GTX laptop (GPT-OSS 20B MXFP4 on the CPU, 16,384-token context, image `anet-gptoss:3` built at `a77f67e5`), `results/measure_effort.py`: the eight prompts spent 162 reasoning tokens in all at `low` (8 to 44 each) and 5,284 at `high` (71 to 2,048 each; two answers reached the 2,048-token limit inside their reasoning and ended with `length` and empty content); no answer held channel markup; the second turn that sent the first answer back with its `reasoning_content` answered `17 × 24 = 408.` in 4.6 s, and the history in the old markup shape answered `Hello again!` (`results/rsn13-gpt-oss-20b.json`, chart `results/rsn13-reasoning-tokens.svg`). |

## Design

One reader in `anet-explain`, `reasoning_split.rs`, takes the answer's tokens one at a time and says, for each, whether its text is reasoning, answer, or withheld (a marker or header). It works on tokens, not text: the markers are single tokens, so marker text a model writes out of ordinary tokens, or that a user typed, is never mistaken for a marker. For the channel format it is a small state machine (header, body, between messages) that starts in the header state, because the generation prompt ends with `<|start|>assistant`; header text is held in a 256-byte buffer until `<|message|>` and then read. For the `<think>` format it reuses `ThinkingGate::for_prompt` to know whether the prompt opened the block.

The answer stream that `chat.rs` gives the service already sends pieces of text; each piece gains its part (reasoning or answer), and the worker channel carries the same flag (RSN-12). The service builds the API fields from the parts. History goes the other way: the service puts reasoning on the message, and `template.rs` gives it to the template under both names templates use (`reasoning_content` by Qwen3-style templates, `thinking` by GPT-OSS's). Old answers with markup are read by the same reader over the text tokenized with special tokens on, so the conversations clients already hold keep working.

The effort reaches the template as a string variable set by the engine, not through `chat_template_kwargs`, which stays booleans only: a request names an effort from a fixed list, and the engine writes one of three fixed strings, so no caller text enters the template.

Alternatives considered:
- **Removing the markup and dropping the reasoning:** simplest, but throws away the explanation of the answer, which an operator needs to judge advice (Rules from day zero, section 3), and leaves `reasoning_effort` meaningless.
- **Parsing the finished text with the reference server's parser:** it works on text after generation, so streamed answers would show markup until the end; and the runtime is used through the engine's own Rust layer, not through `common/`.
- **Letting `chat_template_kwargs` carry strings:** opens the template to any caller text; the fixed mapping gives the one thing needed.
- **A switch to keep the old raw `content`:** no client depends on markup in `content`; the failing second turn shows the old shape is broken, not a contract.

Reversible later: the field names follow the de facto names other servers use and can be added to; a channel-format thinking budget can be added on the same reader.

## Risks and open questions

- **Clients that read `<think>` from `content`:** the cnet console and any router that strips `<think>` themselves will see the thinking disappear from `content`. Nothing breaks, but a client that shows reasoning must read `reasoning_content`. To check in cnet's console when this lands.
- **The Anthropic SDKs and a missing `signature`:** the Python SDK must read a `thinking` block without one (RSN-6 test). If it does not, an empty signature is not an option (it would be a fake check); the spec comes back for a decision.
- **Prefix reuse across turns:** the template writes history from the split parts, and GPT-OSS's template drops earlier analysis, so the next turn's prompt differs from the tokens the model wrote after the last user message; the cached prefix up to there is kept. Expected cost: the last answer is read again, as with `<think>` models today.
- **Decided** by Ibrahim Rayamah, 2026-12-06: `<think>` models (LFM2.5, Qwen3) change in this spec too, so every model answers in one shape.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-06 | Draft | Claude for Ibrahim Rayamah | Written after GPT-OSS 20B's markup and the failing second turn were measured on the GTX laptop. |
| 2026-12-06 | Approved | Ibrahim Rayamah | "Approve both": GPT-OSS and `<think>` models. |
| 2026-12-09 | Implemented | Claude for Ibrahim Rayamah | RSN-6, RSN-12 and RSN-13 run and passed (the GTX laptop run, the Anthropic SDK check, the fuzz run); every requirement now has a check that ran. |
