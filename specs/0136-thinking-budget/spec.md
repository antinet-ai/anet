# 0136 A limit on how long a model thinks before it answers

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's decision of 2026-12-05 to make the floor machine's fast tier answer sooner by capping its reasoning ("Reasoning cap + RAM"); the research in `research.md` beside this spec |
| Affects | `engine/crates/anet-explain` (`token_selection.rs`: ending a thinking block at a budget; the request type that carries the budget; their tests), `engine/crates/anet-serve` (`api/types.rs`, `api/messages.rs`, `api/bounds.rs`, `worker/protocol.rs`: reading and bounding the budget; their tests), `docs/engine.md` |
| Approved by | Ibrahim Rayamah, 2026-12-05 ("Approve spec 0136"; amendments: "Approve amendment", "Approve and commit") |
| Model change | No |

## Problem and outcome

A program that sends a short question to a model that always reasons first, such as LFM2.5-8B-A1B, waits for the whole reasoning before the first word of the answer. On the floor machine that wait averaged 15.8 s over eight everyday requests, and one request took 52 s in all (measured, `research.md` C-18). A router that sends easy requests to the small machine and hard ones to a larger model cannot make the small machine answer sooner today, because the engine has no way to limit the reasoning: the Messages API ignores the `thinking` field, the Responses API refuses `reasoning`, and Chat Completions only switches thinking on or off for models whose template reads `enable_thinking`, which this model's does not.

Outcome:
- A request can set how many tokens a model may spend thinking; with a 64-token budget the wait before the answer on the floor machine falls from about 15.8 s to about 3.4 s (measured with the reference server, C-18).
- A request that sets no budget is answered exactly as today.
- The answer reports how many tokens were spent thinking, as today.

## Intent

Let each request cap the thinking block of a reasoning model by a token budget, ending the block with the model's own close marker when the budget is spent, and change nothing for requests that do not ask.

## Context

- **Decided by** Ibrahim Rayamah, 2026-12-05: speed first on the small machine; hard requests go to the larger model; lighter weights are dropped because they change the model's answers.
- **Measured** (floor machine, 2026-12-05, `research.md` C-17): the model's own draft head gives at most +3%, so a thinking budget and more memory bandwidth are what remain.
- **Measured** (C-18, C-19): budgets of 256, 128, 64 and 0 tokens on eight prompts; at 64 the time for all eight fell from 217 s to 124 s; with no thinking at all the answers grew longer and the total was 174 s, so a small budget beats switching thinking off for this model.
- **Read from source** (`anet-explain/src/token_selection.rs` at `1e09aff3`): `ThinkingMarkers` finds the `<think>` and `</think>` tokens, and `ThinkingGate` (`MayOpen`, `Open`, `Closed`) tracks whether the answer is inside a thinking block while tokens are chosen; withheld thinking tokens are counted as `reasoning_tokens`.
- **Read from source** (`anet-serve/src/api/messages.rs`, `api/types.rs`, `api/responses/request.rs` at `1e09aff3`): `MessagesRequest` has no `thinking` field and unknown fields are ignored; `ChatCompletionRequest` has no `reasoning_effort`; the Responses API refuses `reasoning` with a message pointing to `chat_template_kwargs`.
- **Cited** (Anthropic extended-thinking documentation, docs.anthropic.com, read 2026-12-05): `thinking` is `{"type": "enabled", "budget_tokens": N}`, with `budget_tokens` at least 1,024 and below `max_tokens`; the fixed-budget form is being replaced by adaptive thinking on the newest hosted models. **Guess**: the `{"type": "disabled"}` form exists in the API reference; not re-read, confirmed when TBG-4 is implemented against the published request schema.
- **Cited** (OpenAI Chat Completions reference and reasoning guide, developers.openai.com, read 2026-12-05): `reasoning_effort` takes `none`, `minimal`, `low`, `medium`, `high` and `xhigh` (the guide adds `max` for some models); which values a model accepts varies by model. It names an effort, not a token count.
- **Read from source** (`anet-trust/src/security_log.rs`, `anet-serve/src/api/mod.rs` at `dfbcd875`): the security log has no per-request event for a chat; a refused bound is logged as `RequestRefused` with the field name.
- **Read from source** (`anet-explain/src/token_selection.rs`, `sampler_config.rs` at `dfbcd875`): the thinking gate is used only when a grammar applies; without one, thinking text streams as answer content and `reasoning_tokens` is 0.
- **Read from source** (`common/reasoning-budget.cpp` in `vendor/`): the reference server ends thinking by forcing the close marker once the budget is spent, which is the behaviour measured in C-18.

## Scope

In scope:

- A thinking budget in tokens on the Messages API (`thinking`) and the Chat Completions API (`reasoning_effort` and an engine field `thinking_budget_tokens`), carried to the worker and enforced while tokens are chosen.
- Bounds and refusals for every budget value a caller can send.

Out of scope:

- A per-model or per-site default budget (a request without a budget is answered as today; a later spec can add a default).
- The Responses API, which keeps refusing `reasoning`; tracked in TODO.md.
- Judging answer quality under a budget beyond the owed check TBG-8.
- Logging each chat request: the engine writes no per-request entry for a chat today (refusals, loads and access are logged), and a budget is not a security setting, so none is added here.

## Requirements

| ID | Requirement |
|---|---|
| TBG-1 | WHEN a chat request carries a thinking budget of N tokens and the model's answer is inside a thinking block, the engine SHALL choose the model's thinking close token as the next token once N thinking tokens have been chosen, and SHALL then choose the rest of the answer as it does today. |
| TBG-2 | WHEN a chat request carries a thinking budget of 0 and the answer would open a thinking block with its first token, the engine SHALL close the block at once, so that no thinking token is spent. |
| TBG-3 | WHILE a chat request carries no thinking budget, the engine SHALL choose every token exactly as before this spec. |
| TBG-4 | The Messages API SHALL read `thinking` as `{"type": "enabled", "budget_tokens": N}` (budget N) or `{"type": "disabled"}` (budget 0). The Chat Completions API SHALL read `thinking_budget_tokens` as the budget, and `reasoning_effort` as a budget of 0 for `none` and `minimal`, 64 for `low`, 256 for `medium` and no budget for `high`, `xhigh` and `max`. |
| TBG-5 | IF a request's `thinking` is not one of the two forms in TBG-4, its `budget_tokens` is not a whole number from 0 to the request's `max_tokens`, `thinking_budget_tokens` is not such a number, `reasoning_effort` is not one of the seven names in TBG-4, or a request carries both `thinking_budget_tokens` and `reasoning_effort`, THEN the engine SHALL refuse the request with status 400 and an error that names the field, before any token is chosen. |
| TBG-6 | IF a request carries a thinking budget for a model whose vocabulary has no single-token thinking markers, THEN the engine SHALL answer as it does today and SHALL report 0 reasoning tokens. |
| TBG-7 | Withdrawn 2026-12-05: it asked for the budget in a per-request log entry that the engine does not write (see Context); replaced by TBG-9. |
| TBG-8 | WHEN LFM2.5-8B-A1B runs on the floor machine through `anet run` or the HTTP API with a 64-token budget, the engine SHALL return a complete answer, and its wait before the answer and total time SHALL be within 10% of the reference server's at the same budget on the same prompts. |
| TBG-9 | Withdrawn 2026-12-06: `reasoning_tokens` counts the block's two markers too, so it could not stay as today and never pass the budget; replaced by TBG-10. |
| TBG-10 | Withdrawn 2026-12-06 by specs/0139: reasoning is now counted for every block the engine reads, with or without a grammar (RSN-10). It read: the engine SHALL report `reasoning_tokens` as it does today (the tokens of the thinking block withheld under a grammar, its two markers included) and SHALL never report more than the request's budget plus those two markers. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| TBG-1 | Unit test over a fixture model with thinking markers: a budget of 3 gives exactly 3 thinking tokens followed by the close token. | Passed (macOS arm64, Qwen3 0.6B Q4_K_M test model, 2026-12-06): `a_budget_closes_the_thinking_block_after_exactly_that_many_tokens` (the three are the model's own first three, then the close marker, then the answer goes on) and, under a grammar, `a_budget_closes_the_withheld_thinking_block_before_the_grammar_applies`. |
| TBG-2 | Unit test: with budget 0, the close marker directly follows the open marker the model chose, and 0 reasoning tokens are reported. | Passed (macOS arm64, Qwen3 0.6B Q4_K_M test model, 2026-12-06): `a_budget_of_zero_closes_the_block_at_once`. |
| TBG-3 | The existing thinking and grammar tests pass unchanged; a test with no budget gives the same tokens as before (`cargo test -p anet-explain --lib`). | Passed (macOS arm64, Qwen3 0.6B Q4_K_M test model, 2026-12-06): `a_budget_that_is_never_reached_changes_no_token`; the whole `anet-explain` library suite, 152 passed, 0 failed, with the embedding, recurrent and sliding-window test models set. |
| TBG-4 | Unit tests in `anet-serve` for each accepted form and each `reasoning_effort` name. | Passed 2026-12-06 on macOS arm64 and on the x86-64 floor machine (Linux): `api::thinking_budget` tests, including whole Chat Completions and Messages requests through `bound_request`; `a_thinking_budget_survives_the_wire` (worker protocol); `anet-serve` library suite 123 passed on macOS. |
| TBG-5 | Unit tests: a negative, fractional, too large, wrongly typed or doubled budget, and an unknown `thinking.type` or `reasoning_effort`, each give 400 naming the field. | Passed 2026-12-06 (macOS and floor machine): `a_bad_exact_budget_is_refused_naming_its_field`, `a_bad_effort_is_refused_naming_its_field`, `a_bad_messages_thinking_is_refused_naming_its_field`, `both_chat_fields_together_are_refused`, and the request-level refusals. A worker without the engine's token choice refuses a budget by name: `a_thinking_budget_is_refused_naming_it` (NPU card, Linux). |
| TBG-6 | Unit test over a fixture model without thinking markers. | Passed (macOS arm64, Qwen3 0.6B Q4_K_M test model, 2026-12-06) with the gate closed as it is for a model without markers: `a_budget_changes_nothing_when_the_answer_cannot_open_a_thinking_block` (thinking switched off, budget 0, same tokens as no budget). The test models all have markers, so the no-marker path is shown through the same closed gate. |
| TBG-7 | Withdrawn. | — |
| TBG-8 | Floor machine: the eight prompts of `research.md` C-18 through anet with budgets 64 and none, against the reference server's figures. | Passed 2026-12-06 on the floor machine (commit after `7b7de2a3`, anet with specs/0137, 5 threads, greedy, streamed, one warm-up pass first): with a budget of 64 anet waited 3.69 s on average before the answer and took 129.1 s for all eight, against 4.17 s and 127.4 s for the reference server; with no budget 15.21 s and 197.8 s against 16.63 s and 222.6 s. The total is within 1.3%; the wait is 11.5% shorter than the reference's, outside the 10% band in anet's favour. All 32 answers finished. Found on the way: anet's greedy answers differ from the reference's from the thinking onward (thinking lengths and the timetable answer differ), tracked in `TODO.md`. |
| TBG-9 | Withdrawn. | — |
| TBG-10 | Unit test: under a grammar with a budget of 3, exactly the two markers and three thinking tokens are withheld and the rest is the answer's text. | Passed (macOS arm64, Qwen3 0.6B Q4_K_M test model, 2026-12-06): `a_budget_closes_the_withheld_thinking_block_before_the_grammar_applies`. |

## Design

The budget travels with the chat request from the HTTP layer to the worker as an optional count. In token selection, the state that already knows whether the answer is inside a thinking block gains a counter of thinking tokens chosen; when the counter reaches the budget, the next token is the close marker instead of a sampled one, and the gate moves to `Closed` exactly as when the model closes the block itself, so grammars, tool calls and stop handling run unchanged after it. A budget of 0 closes the block before the first thinking token. Without a budget the counter is never consulted, so the tokens chosen are those of today (TBG-3).

`reasoning_effort` names efforts, not counts, so the mapping in TBG-4 is a choice: `low` at 64 matches the measured sweet spot (C-18), `medium` at 256 matches the longest measured thinking that still changed timing little, and `high`, `xhigh` and `max` mean no limit. The engine field `thinking_budget_tokens` gives an exact count for callers that want one. The Anthropic minimum of 1,024 for `budget_tokens` is not enforced, because the point of the field here is a small budget on a small model; values below 1,024 are accepted.

Alternatives considered:

- **Switching thinking off (`enable_thinking: false`).** This model's template ignores it, and with thinking forced off its answers grew longer and slower than at a 64-token budget (C-18).
- **A stop sequence on `</think>` from the caller.** Ends the whole answer, not the thinking.
- **A per-model default budget.** Useful for a router that does not send one, but it changes answers for every caller of that model; left to a later spec.
- **The model's draft head (C-17) or lighter weights (C-12).** Measured at +3% at best, or dropped by the owner because it changes answers.

Trade-offs: a budget changes the answer by design, so it is applied only when the request asks for it. Reversible: the field and the counter can be removed without touching stored data.

Open-source search (SPEC-19): the runtime's reference server enforces a thinking budget by forcing the close marker (`common/reasoning-budget.cpp`); the same approach is taken here inside the engine's own token selection, which already owns the thinking state, instead of adding the reference server's sampler.

## Risks and open questions

- Answer quality under a budget is shown on two checkable prompts only (C-19); TBG-8 checks completeness and timing, not correctness. A graded set is owed and tracked in TODO.md.
- A model whose answer reopens a thinking block after closing it is capped only for the first block; none of the supported templates does this.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-05 | Draft | Claude for Ibrahim Rayamah | Written after the floor-machine measurement round (`research.md`). |
| 2026-12-05 | Approved | Ibrahim Rayamah | "Approve spec 0136". |
| 2026-12-05 | Draft | Claude for Ibrahim Rayamah | Amended before any code: the engine writes no per-request log entry for a chat, so TBG-7 is withdrawn and replaced by TBG-9 without the log clause; TBG-2's check describes the open marker followed directly by the close marker. Awaiting approval. |
| 2026-12-05 | Approved | Ibrahim Rayamah | Amendment approved ("Approve amendment"). |
| 2026-12-06 | Draft | Claude for Ibrahim Rayamah | Second amendment, found while testing: `reasoning_tokens` includes the open and close markers, so TBG-9 (never above the budget) contradicted "as today"; TBG-9 withdrawn and replaced by TBG-10 (budget plus the two markers). No code depends on the choice. Awaiting approval. |
| 2026-12-06 | Approved | Ibrahim Rayamah | Second amendment approved ("Approve and commit"). TBG-1 to TBG-6 and TBG-10 passed; TBG-8 owed on the floor machine once a site is set up there. |
| 2026-12-06 | Implemented | Claude for Ibrahim Rayamah | TBG-8 measured on the floor machine after specs/0137 let the service load the model; every requirement not withdrawn has passed. |
| 2026-12-06 | Implemented | Claude for Ibrahim Rayamah | TBG-10 withdrawn by specs/0139 RSN-10, which counts reasoning without a grammar too. |
