# 0012 Operator explanations

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The product description's loop: an unsure case goes to a person along with an explanation written by a small language model; AGENTS.md section 3 (explain every decision, log every decision with the model version, the operator always decides) and section 6 (Antinet never triggers machine actions); the explainer that specs/0011 left to a later spec |
| Affects | `anet-pipeline` (`lib.rs`, new `explainer.rs`, `Cargo.toml`, tests); `anet-explain` (`chat.rs`, `llm.rs`, `errors.rs`); `anet-records` (`records.rs`, `store.rs`, `lib.rs`, tests); `anet-trust` (`security_log.rs`); specs/0009 and specs/0011 (one term and two requirements withdrawn, see the status log) |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

An unsure case reaches the person as soon as its decision is recorded, and the explanation follows from the explanation model in a bounded, repeatable and recorded form that names the model that wrote it, so that the decision loop never waits on text generation, every explanation a person sees can be traced to its model and checked against its record, and no case's text can leak into the next case's prompt.

## Context

Each fact says whether it was measured, read from source or decided. All were checked on 2026-11-03.

### Our code

- Read from our code: `Pipeline::decide` (specs/0011) holds the pipeline's run lock from building the input to writing the decision record, and asks the explainer inside that lock. Every other decision on the pipeline waits while an explanation is generated. Generation speed on the CPU floor (specs/0001) was not measured, but a text of a hundred tokens takes seconds at any speed a small model reaches on four cores, which is more than the one-second decision the product promises, and an alarm flood (ten or more in ten minutes, AGENTS.md section 4) with several unsure cases would queue decisions behind explanations.
- Read from our code: the chat worker (`generate_response_until_done`) generates until the model's end-of-generation token or the stop flag; nothing caps the response length. When the context fills it drops old messages (`context_shift`), and with a single user message that fails with `ShiftError::Message("No deletable messages")`, which ends the worker, after which every request on the handle fails with `CompletionError::WorkerCrashed`.
- Read from our code: `ChatHandle::new` spawns the worker and returns at once; a worker that cannot start (a context refused by the budget under specs/0004 CAP-4, the idle class refused under CAP-6, a model without a chat template) is only reported through `tracing::error!`, and the handle looks alive until its first request fails.
- Read from our code: `anet_explain::llm::Model` carries no bundle digest or version, while `anet_decide::DecisionModel` carries both (specs/0011) so the records can name the model.
- Read from our code: `DecisionInput::explanation_digest` holds the SHA-256 of the explanation text (specs/0011, PIP-3), while specs/0009 defines the field as the explanation bundle digest. Neither the identity of the model that wrote the explanation nor the text's digest is recorded together, and the field is written inside the run lock, so it cannot hold a digest of a text that is written after the lock is released.
- Read from our code: `ChatHandle::get_chat_history` returns the messages after the system prompt, `set_chat_history` keeps the system prompt and replaces the rest without touching the KV cache, and the next request syncs the cache to the common prefix, so the system prompt's tokens are read once and kept.
- Read from `sampler_config.rs`: `SampleStep::Greedy` takes the most likely token, so the same context gives the same text on the same build and machine; `ShiftStep::Grammar` constrains every sampled token to a GBNF grammar; `ShiftStep::Penalties` is a deterministic transform of the logits.

### Third-party

- Read from the pinned llama.cpp (`llama-cpp-sys-2` 0.1.154, `src/llama-grammar.cpp`): GBNF supports bounded repetition `{m,n}` by expanding it into rules and refuses an expansion of 2000 rules or more (`MAX_REPETITION_THRESHOLD`); negated character classes `[^...]` are matched on decoded Unicode code points, with a partial UTF-8 sequence carried from one token to the next, so a class can exclude control characters while allowing every letter of every language.
- Read from the test model's GGUF chat template (Qwen3 0.6B): when `enable_thinking` is defined and false the template writes an empty think block before the answer, so the generated text starts with the answer and a grammar sees only the answer. A template that does not know the variable ignores it: minijinja treats an unknown name as undefined, so `is defined` is false.
- Cited, AGENTS.md: section 3 asks that every decision is logged with the model version and explained, and that the operator always decides; section 5 asks for calm screens with confidence shown the same way everywhere; section 7 asks that operator identifiers are stored pseudonymised.

### Decisions this spec takes

- **Decision first, explanation after.** The decision record is written under the run lock as before; the explanation is requested after the lock is released, by one worker thread per pipeline, in decision order, and the product gets the decision at once with a handle it waits on for the text.
- **The explanation is its own record.** An `explanation_recorded` record names the decision, the explainer's bundle digest and version, and the SHA-256 of the text or the error. The decision record loses `explanation_digest`.
- **Bounded, repeatable text.** Greedy sampling, thinking off, a grammar of one to three sentences without control or markup characters, a response token cap enforced by the chat worker, and a refusal before generation when the prompt plus the cap would not fit the context.
- **The site's language.** The product names the language the explanation is written in; the engine owns the prompt.
- **Nothing is simulated.** The explanation model's prompt and output quality are a model matter and stay out of scope (TODO.md: the Gemma 4 size and the prompt are tuned once the model is chosen); the tests check shape, bounds, repeatability and records on the test model, not wording.

## Scope

In scope: the pipeline's explanation path and handle, the explanation record, the explainer on the explanation runtime with its prompt and grammar, the response cap, the start-up error and the prompt token count on the chat runtime, and the model's identity.

Out of scope, recorded in TODO.md as goals: streaming the explanation to the screen token by token, the production model and prompt tuning, the asynchronous chat handle, and operator screens.

## Requirements

Written in EARS form. These terms are used:

- **The explainer** is any `Explainer`: it writes an explanation for an `ExplanationRequest` (the task's summary, the verdict and the threshold) and names its identity (the bundle digest and version of what writes the text).
- **The model explainer** is the `Explainer` on the explanation runtime (`anet-explain`), built from a loaded explanation model and an `ExplainerConfig` (the language, the context size in tokens and the response cap in tokens).
- **The explanation grammar** is one to three sentences separated by one space; a sentence is a first character that is not a space, a control character or sentence punctuation, then up to 239 characters that are not control characters (U+0000 to U+001F and U+007F) and not `*`, `#`, `` ` ``, `<`, `>` or `|`, then one of `.`, `!` or `?`.
- **An explanation record** holds the decision id, the time, the explainer's bundle digest and version, and either the SHA-256 of the text or the error text.
- **The handle** is a `PendingExplanation`; `wait` blocks until the explanation is recorded and returns the text or the error.

| ID | Requirement |
|---|---|
| EXP-1 | WHEN `decide` routes a case to a person, the pipeline SHALL return the decision with a handle as soon as the decision record is written, and SHALL NOT hold the run lock while the explanation is written. |
| EXP-2 | Explanations of one pipeline SHALL be written one at a time, in the order their decisions were recorded, by one worker the pipeline owns, and WHEN the pipeline is dropped it SHALL finish and record every explanation already queued before it is gone. |
| EXP-3 | WHEN an explanation is written or fails, the pipeline SHALL append an explanation record before the handle yields; IF the explainer fails, THEN the record SHALL carry the error and the handle SHALL yield an error naming the decision id and the cause; IF the record cannot be written, THEN the handle SHALL yield that error and not the text. |
| EXP-4 | The decision record SHALL carry no explanation digest; the records SHALL read an explanation record back with every field as written, sealed like a decision record, and SHALL report a shredded one with its plaintext fields only. |
| EXP-5 | WHEN a model explainer is built, it SHALL start its worker with the configured context size, greedy sampling, thinking off, the explanation grammar and the response cap, and IF the worker cannot start, THEN it SHALL return the worker's error instead of an explainer. |
| EXP-6 | Every explanation the model explainer returns SHALL match the explanation grammar. |
| EXP-7 | IF the rendered prompt plus the response cap would exceed the context, THEN the model explainer SHALL refuse the request naming both counts before any token is generated; IF generation reaches the cap, THEN it SHALL return an error, never a cut text. |
| EXP-8 | WHEN the model explainer is asked the same request twice on the same build and machine, it SHALL return the same text, and between requests its history SHALL hold only the system prompt. |
| EXP-9 | WHERE a chat is built with a response cap, the chat worker SHALL stop generating when the cap is reached, and `ChatBuilder::try_build` SHALL return the worker's start-up error when the worker could not start. |
| EXP-10 | `ChatHandle::rendered_token_count` SHALL return the number of tokens the current history plus a given user message render to, which is what the next `ask` of that message reads before generating. |
| EXP-11 | `anet_explain::llm::Model` SHALL expose the digest and the manifest version of the bundle it was loaded from. |
| EXP-12 | The explainer SHALL be asked for nothing but text: the explanation path SHALL expose no call that acts on equipment or a source system, and the system prompt SHALL tell the model that the operator decides. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| EXP-1 | A test with a stand-in explainer that blocks until released: `decide` returns while the explainer is blocked, the decision record exists and no explanation record does, a decision on another thread completes meanwhile, and after release the handle yields the text. | Planned: `the_decision_returns_before_the_explanation` in `anet-pipeline/tests/pipeline.rs`. |
| EXP-2 | Three unsure decisions with the blocked stand-in, released at once: the explanation records follow the decision order; a pipeline dropped with a queued explanation has the record written when the drop returns. | Planned: `explanations_follow_decision_order` and `a_dropped_pipeline_finishes_its_queue`. |
| EXP-3 | Tests read the explanation record back field by field, with the failing stand-in, and with a records stream whose log is blocked. | Planned: `explanations_are_recorded_with_their_writer`, `a_failing_explainer_is_recorded_and_reported`. |
| EXP-4 | The records tests round-trip an explanation record, with a reopen and after shredding; reading `DecisionInput` shows no explanation field. | Planned: `explanations_round_trip_sealed` in `anet-records/tests/records.rs`. |
| EXP-5 | On the test model: building with a context the budget cannot hold returns the budget's error; with a context above the model's training context returns `ContextExceedsModel`; with a good budget builds. | Planned: `a_refused_worker_is_an_error_not_an_explainer` in `anet-pipeline/tests/explainer.rs`. |
| EXP-6 | On the test model: explanations for several requests are checked by a grammar checker in the test (sentence count, characters, terminators). | Planned: `explanations_match_the_grammar`. |
| EXP-7 | On the test model: a summary longer than the context is refused with both counts and no record of generation; a cap of four tokens gives `ExplanationTooLong`. | Planned: `too_long_prompts_and_texts_are_refused`. |
| EXP-8 | On the test model: the same request twice gives equal text; a second, different request after the first gives the same text as when asked first (so no history leaks). | Planned: `explanations_are_repeatable_and_independent`. |
| EXP-9 | In `anet-explain`: a chat with a cap of five tokens answers with at most five tokens; `try_build` with a context above the training context returns the error. | Planned: `response_cap_stops_generation` and `try_build_reports_a_worker_that_cannot_start` in `chat.rs`. |
| EXP-10 | In `anet-explain`: the count for a message equals `context_used` minus one after asking it with a cap of one token. | Planned: `rendered_token_count_matches_what_ask_reads`. |
| EXP-11 | In `anet-explain`: the loaded test model's digest and version equal the bundle's. | Planned: assertion in the model load test. |
| EXP-12 | Reading the public API of `anet-pipeline`; the system prompt text is in `explainer.rs`. | Planned. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; tests on macOS and on Linux in Docker with the test model and the OpenVINO archive. | Planned. |

## Design

- **Records (`anet-records`, `anet-trust`).** `SecurityEventKind::ExplanationRecorded` (`explanation_recorded`, category `Decision`, outcome `Success`). `ExplanationInput { decision, time, explainer_digest, explainer_version, outcome }` with `ExplanationOutcome::Written { text_digest }` or `Failed { error }`; `DecisionRecords::record_explanation` seals it like a decision with the decision id and the event name as associated data; `ReadRecord::Explanation { seq, record }`. `DecisionInput::explanation_digest` is removed.
- **Pipeline (`anet-pipeline`).** `Explainer::explain(&ExplanationRequest) -> Result<String, ExplainError>` and `Explainer::identity() -> ExplainerIdentity { digest, version }`. `Route::ToPerson(PendingExplanation)`; `PendingExplanation::wait(self) -> Result<String, PipelineError>`. `Pipeline::new` spawns the explanation worker, a `std::thread` named after the task that receives `ExplanationJob { decision, time, request, reply }` on a channel, calls the explainer, writes the record, and sends the outcome on the job's one-shot channel. `decide` builds the input, runs the model, interprets, writes the decision record under the run lock, and if the case goes to a person queues a job after the lock is released and returns the handle. `Drop` closes the channel and joins the worker, so queued jobs finish. The `Explanation` error variant keeps the decision id and the cause; a records error on the explanation path is returned through the handle as `PipelineError::Records`.
- **Model explainer (`anet-pipeline/src/explainer.rs`).** `ModelExplainer::new(model: Arc<anet_explain::llm::Model>, config: ExplainerConfig) -> Result<Self, ExplainerSetupError>` builds the chat with `try_build`: the system prompt below, `enable_thinking` false, `SamplerPresets::grammar(EXPLANATION_GRAMMAR)` with `SampleStep::Greedy`, the context size and the response cap from the config. `explain` renders the user message (the summary, the answer, the confidence and the threshold as the site set them), checks `rendered_token_count + cap <= context` (else `PromptTooLong { prompt_tokens, cap, context }`), asks, counts tokens on the stream, and when the count reaches the cap returns `ExplanationTooLong`; afterwards `set_chat_history(vec![])` so only the system prompt stays. The worker's `CompletionError` and `GetterError` become `ExplainError` with their text. `identity` is the model's digest and version. The explainer is `Send + Sync` because `ChatHandle` is a channel to the worker.
- **System prompt.** "You write a short explanation for a factory operator. The decision system has looked at a case and is not sure of its answer. In {language}, in one to three plain sentences, say what the system's answer was, how sure it was against the site's threshold, and what in the case could explain the doubt. Do not tell the operator what to do: the operator decides. Do not use lists, headings, markup or line breaks." The user message: "Case: {summary}\nSystem answer: {real or not real}; urgency {urgency}; assignee {assignee or none}.\nConfidence: {confidence:.2}; the site's threshold is {threshold:.2}."
- **Grammar.** `root ::= sentence (" " sentence){0,2}` and `sentence ::= first body{0,239} end`, with `first ::= [^\x00-\x20\x7F.!?*#`<>|]`, `body ::= [^\x00-\x1F\x7F*#`<>|]` and `end ::= [.!?]`. The expansion is 239 rules for the body and 2 for the sentences, under the threshold of 2000.
- **Chat runtime (`anet-explain`).** `ChatConfig::max_response_tokens: Option<NonZeroU32>` and `ChatBuilder::with_max_response_tokens`; the generation loop counts tokens and breaks when the count reaches the cap, before the context-full check, so a prompt that leaves exactly the cap can never overflow. `ChatBuilder::try_build` waits for the worker's set-up result on a channel and returns `InitWorkerError`; `build` keeps today's behaviour. `ChatHandle::rendered_token_count(message)` renders the history plus the message and returns the count. `Model::digest` and `Model::version` are copied from the verified bundle in `get_model`.

Alternatives considered:

- **Explaining inside the run lock** (today): rejected, it stalls every decision on the pipeline behind text generation.
- **Explaining before the decision is recorded**: rejected, the decision must be recorded before anything else happens to it, and a crash during generation would lose the decision.
- **Keeping the text digest in the decision record**: rejected, the record is written before the text exists; a record of its own also names the writer, which the decision record never did.
- **Sampling with temperature**: rejected, two operators looking at the same case would read different texts and the record could not be checked against a repeat.
- **No grammar**: rejected, the model could write markup, lists, think tags or an unbounded text; the grammar bounds the shape and the cap bounds the tokens.
- **A crate of its own for the model explainer**: rejected, specs/0011's intent is that the pipeline joins the runtimes, and the trait stays for stand-ins.
- **Returning the text from `decide`** (today): rejected by the first alternative; a product that wants to block can call `wait` at once.

## Risks and open questions

- The wording and the language adherence of the explanation are the model's and the prompt's; they are tuned once the production model is chosen, and no test here judges them.
- The grammar bounds characters, not width; a screen must wrap a sentence of 240 characters.
- A decision whose process dies between the decision record and the explanation record leaves a decision sent to a person without an explanation record; an auditor sees the gap, and the product shows the case without a text.
- The response cap and the context size are the product's choice within the budget; the defaults in the tests (a context of 1024 and a cap of 160) are for the test model, not a recommendation.
- Windows: nothing has run there.

## Status log

- 2026-11-03: Draft written from the pipeline, the chat runtime, the records and the pinned llama.cpp grammar engine; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: the decision recorded before any text is generated and the run lock released, one explanation worker per pipeline in decision order, a record for every explanation naming its writer and failing closed, greedy sampling under a grammar with a worker-side cap, a refusal before generation when the prompt would not fit, and a start-up error instead of a dead worker. In consequence specs/0011 PIP-3 and PIP-4 are withdrawn and replaced by EXP-1 and EXP-3 here, and the specs/0009 term "the explanation bundle digest if one was used" leaves the decision record for the explanation record.
