# 0094 Chat with language models on the card through anet's chat routes

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2 and HWC-11 for the Hailo-10H row, LLM-S; the step after specs/0092 and specs/0093 |
| Affects | `engine/crates/anet-serve` (the model list, a runtime that adds card models to the engine, the card chat model, the service wiring), `engine/crates/anet-explain` (read-only access to the sampler's settings), `engine/crates/anet-npu-card` (protocol version 3; the worker on the chat library of specs/0093), `accelerators/scripts/build-npu-card-worker`, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23 ("Yes, start it") |

## Problem and outcome

The card worker can load a language model and generate (specs/0092), and the card's chat library continues conversations on the card (specs/0093), but `anet serve` cannot use either: its engine lists and runs GGUF models only. Worse, a signed chat bundle whose entry is a compiled card model, put in the store today, makes `GET /v1/models` fail for every model, because the list reads every chat model's entry as a GGUF header.

Outcome:
- A chat bundle whose entry is a compiled card model is listed like any chat model and answers `/v1/chat/completions`, `/v1/messages` and `/v1/responses`, streamed or not, through the card worker that `anet serve --npu-card-worker` names.
- A conversation continues on the card only for the same caller; any other caller, or changed template settings, starts from a cleared context.
- What the card cannot do is refused by name: constrained output (tools and response formats, which the engine enforces with a grammar), media, and counting tokens without generating.

## Intent

Serve the card's language models through anet's chat routes, with the card worker and its chat library behind the engine.

## Context

- **Read from source, 2026-11-23 (`anet-serve`):**
  - **The engine** is `ManagedEngine<R: ModelRuntime>`, one runtime per service (`InProcessRuntime` or `WorkerRuntime`, chosen in `service.rs`). A runtime loads a `ModelInfo` into a `ChatModel`, whose `complete` returns a `Completion`: a `started` one-shot carrying the prompt and cached token counts, and a stream of `WriteOutput` (`Token`, `Done`, `DoneAtContextLimit`, `Refused`, `Failed`, `ReasoningTokens`).
  - **The model list** (`catalogue` and `info_of`) keeps bundles whose role is a language model and reads each entry with the GGUF reader for the memory estimate and the media a model takes; an error for one bundle fails the whole list.
  - **Callers:** each request carries `owner` (the session's cache owner), which the engine uses to keep prefix caches per principal (specs/0063 PCH-8).
  - **Tools and response formats** become a JSON-schema grammar in the sampler; the card runtime has no grammar.
  - **The sampler's settings** (temperature, top-p, top-k, seed, greedy, grammar) are private to `anet-explain`'s `SamplerConfig`.
- **The card runtime** reports the tokens in its context (`get_context_usage_size`), which gives the prompt's and the cached tokens without a tokenizer on the host.

## Scope

In scope: listing, loading and chatting with card language models on the three chat routes; the worker on the chat library; refusals of what the card cannot do.

Out of scope: tool calls on the card through its own template (the chat library parses them; the API layer would need a path that does not build a grammar: a later spec); embeddings on the card; vision-language models; token counting for card models; the run on a Hailo-10H (owed).

## Requirements

| ID | Requirement |
|---|---|
| CCR-1 | The model list SHALL list a language-model bundle whose entry ends in `.hef` with its name, role, digest and version, an estimated memory of twice the entry's size, and no media, without reading it as GGUF; one bundle that cannot be read SHALL NOT fail the list of the others. |
| CCR-2 | WHEN a card chat model is loaded, the engine SHALL start a card worker as specs/0088 NPC-8 does, hand it the sealed copy, and reserve the estimate from the budget. IF the service was started without `--npu-card-worker`, or the bundle is an embedding model, THEN the load SHALL be refused naming why. |
| CCR-3 | WHEN a card chat model answers, the service SHALL send the conversation as chat messages with the request's template settings and sampling settings (greedy, temperature, top-p, top-k, seed, maximum tokens), stream each piece as a token, and end with the whole text, or at the token limit as capped. The prompt's and the cached token counts SHALL come from the card's context usage. |
| CCR-4 | The worker SHALL continue a conversation on the card only WHEN the request's owner and template settings equal the previous request's and its messages extend the previous conversation, as the chat library's rule says; otherwise it SHALL clear the context first. |
| CCR-5 | IF a request to a card chat model carries a grammar (tools or a response format) or media, or asks for a token count, THEN it SHALL be refused naming the card, before the worker is asked. |
| CCR-6 | IF the card worker fails or exits during an answer, THEN the answer SHALL end with the worker named, and the next request SHALL load the model again. |
| CCR-7 | Withdrawn 2026-11-23, replaced by CCR-9: the counts cannot wait for `Generated`, because a streamed answer reports them when it starts. |
| CCR-9 | The worker protocol SHALL be version 3: `Generate` carries the owner; `Prompted`, sent before the first piece, carries the prompt and cached token counts. |
| CCR-8 | `security/threat-model.md` SHALL record the per-owner continuation and the refusals. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CCR-1 | Unit test of the list with a GGUF and a card bundle; a bundle whose GGUF is broken leaves the others listed. | 2026-11-23, Linux arm64 in Docker: `card_models_are_listed_and_refused_without_the_worker` lists the card model (estimate twice its 96 MiB entry, no media) beside the GGUF test model, and a bundle with a broken GGUF is left out without failing the list. Passed. |
| CCR-2 | Linux test with the real line-5 worker: the chat route on a card model is answered 503 naming no card; without the option, refused naming it. | 2026-11-23: `the_real_worker_without_a_card_is_answered_503` with the line-5 worker built on the chat library and Llama 3.2 1B for Hailo-10H: 503 `card_refused`. Without `--npu-card-worker` the chat route is refused naming the option (first test). Passed. |
| CCR-3 | Linux test with a stub worker speaking protocol 3: streamed and whole answers on the three routes carry the stub's pieces and counts. | 2026-11-23: `the_card_answers_on_every_chat_route` with a stub worker speaking protocol 3: whole and streamed answers on `/v1/chat/completions`, `/v1/messages` and `/v1/responses` carry the stub's pieces and prompt count; the worker received the message, the owner, `max_tokens` 16, temperature 0 and no seed. Passed. |
| CCR-4 | Worker unit test of the continuation decision with owners and template settings; the chat library's rule tests (specs/0093). | 2026-11-23: `answer::tests::only_the_same_owner_with_the_same_settings_may_continue` (macOS and Linux); the route test shows one caller's six requests carry one owner; the chat library's rule tests of specs/0093. Passed. |
| CCR-5 | Tests: a tools request, a response-format request and a count on a card model are refused before the worker is asked. | 2026-11-23: `what_the_card_cannot_do_is_refused_before_the_worker_is_asked`: tools and a response format on chat completions and a count on `/v1/messages/count_tokens` answered 400 naming the NPU card, and the stub recorded no generation. Passed. |
| CCR-6 | Stub worker that exits mid-answer: the answer fails naming the worker, the next request succeeds. | 2026-11-23: `a_worker_that_dies_mid_answer_is_started_again`: the stub exits after its first piece, the answer fails naming the NPU card worker, the next request is answered by a new worker. Passed. |
| CCR-7 | Withdrawn. | — |
| CCR-9 | Protocol unit tests. | 2026-11-23: `protocol::tests` round-trip `Generate` with its owner and `Prompted`; the line-5 worker and the service build against version 3. Passed. |
| CCR-8 | Review. | 2026-11-23: `security/threat-model.md` section "Language models on the card behind the chat routes" and the chat library's continuation row. Reviewed. |

## Design

**A runtime that adds card models to any engine.** `WithCard<R>` wraps the service's runtime: a `.hef` chat model loads through the card worker, everything else through `R`. Its chat type is either `R`'s or the card's, so the engine, its budget, keep-alive, pins and caller bookkeeping stay one.

**Refuse, do not ignore.** The card cannot enforce a grammar, so a request that needs one is refused rather than answered unconstrained.

**Counts from the card.** The runtime reports how many tokens its context holds; the worker reads it before the answer and again at its first token, which gives the cached and the prompt tokens without a host tokenizer. They go to the service in `Prompted` before the first piece, because a streamed answer reports them when it starts.

## Risks and open questions

- **One generation at a time:** the card holds one model's context; the worker serves one answer at a time and the engine's queue waits.
- **No card here:** the end-to-end answer on a Hailo-10H is owed.

## Status log

- 2026-11-23: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-23: CCR-7 withdrawn while building and replaced by CCR-9: the counts travel in `Prompted` before the first piece, not in `Generated`, because a streamed answer reports them when it starts.
- 2026-11-23: Implemented; evidence above. Owed: the answer on a Hailo-10H.
