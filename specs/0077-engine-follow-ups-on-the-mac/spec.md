# 0077 Engine follow-ups that run on the development Mac

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The open findings of TODO.md MVP items 11 and 12 that need no x86, Windows or GPU machine to build and check |
| Affects | `anet-explain` (failures, engine thread, prefix store), `anet-trust` (principal records), `anet-serve` (cache owners, usage, Messages route, worker priority), `anet-client` (usage), `anet-pipeline` (explainer), `anet-coverage` (chat checks), `specs/0064-engine-comparison` (no-thinking instruction, 4B run in turns), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-19, by instruction ("start the mvp items thats possible to do on this macos and finish em, note release gates should not be touched") |

## Problem and outcome

The language-model engine of specs/0063 and 0065 is built, but its last review left findings that a site would hit:

1. An answer that fails after it started reaches the caller as "Worker thread terminated before completing the response" from a worker process, and in process as an answer that ends with `finish_reason` `stop` and no error at all. A vendor cannot tell a failed answer from a short one.
2. A principal removed and created again under the same name within the service's one-second tick finds the old principal's cached prompts, and the drop on disable or remove has never been checked on a running service end to end.
3. The explainer of `anet-pipeline` and the checks of `anet-coverage` run on the single-conversation worker, which holds the process-wide inference lock for a whole answer (specs/0063 SCH-2), beside the engine every service path uses.
4. The Messages route reports no cached-token count, and the Rust client's `Usage` has none on any route, so a vendor on those paths cannot see a cache hit.
5. A schema answer from a model that always reasons can spend its whole output limit on reasoning and come back empty, with nothing in the usage to say where the tokens went.
6. The prompt store's limit is a fixed 512 MB whatever the model, a model with sliding-window layers finds a shared system prompt only from the third request, and on Windows the worker process keeps the idle priority class whatever `compute_priority` says.
7. After a run about 0.5 GiB of anet's footprint on macOS is freed state buffers the allocator keeps.
8. The engine thread can sleep with a waiting request no step can admit and nothing running; after the specs/0063 fix no such request can exist, but nothing checks that.
9. The comparison of specs/0064 gives Ollama no figure on Qwen3 0.6B because it reasons through the limit, and Qwen3 4B has not been run with the engines taking turns.

Outcome: every failed answer reaches the caller as a failure with its cause, on every route and in both engine modes; cached prompts never outlive the principal that owns them; no product path holds the inference lock longer than one step; usage tells a caller about cache hits and reasoning on every route and in the Rust client; the prompt store and the priority follow the model and the setting; and the comparison has fair 4B figures with every engine told the same thing about thinking.

## Intent

Close the Mac-checkable remainder of the engine work, so what is left of items 11 and 12 needs only the x86 floor machine, the Windows box or a GPU.

## Context

- Read from source: `ActiveRequest::fail` sends a typed failure only for the two `GenerationFailure` kinds; any other error after the prompt was read closes the stream with no terminal message (`anet-explain/src/engine_request.rs`). `TokenStreamAsync::completed` turns that into `CompletionError::WorkerCrashed` ("Worker thread terminated ..."), and the service's `Generation::next_text` ends it as `stop` with `failure()` empty when the engine runs in process (`anet-serve/src/api/stream.rs`).
- Read from source: cached prefixes are keyed by the principal's name (`CompletionRequest.owner`), and the service drops a gone principal's prefixes on its keep-alive tick (`anet-serve/src/cache_owners.rs`, `AccessControl::principal_is_enabled`). Principal records carry no identity beyond the name (`anet-trust/src/access/principals.rs`, format version 1).
- Read from source: `ModelExplainer` and `anet-coverage`'s model checks use `ChatBuilder`/`ChatHandle`, whose worker takes `GLOBAL_INFERENCE_LOCK` for a whole answer (`anet-explain/src/chat.rs`). `ModelEngine` takes it per step (`shared_steps.rs`).
- Cited: Anthropic's Messages usage has `input_tokens` (tokens after the last cache breakpoint, not read from the cache), `cache_read_input_tokens` and `cache_creation_input_tokens`; its `count_tokens` counts the whole prompt. OpenAI's usage has `completion_tokens_details.reasoning_tokens` on chat completions and `output_tokens_details.reasoning_tokens` on responses.
- Read from source: under a grammar the thinking gate withholds the thinking block from the answer's text and reports each of its tokens as an empty token, so usage counts them as output (specs/0063, GRD-5).
- Measured 2026-11-17 (specs/0064 TODO notes): a stored state costs 110 to 150 KB per position on the two Qwen3 models; a 512 MB store holds about 4,000 positions on 0.6B and 3,500 on 4B; the macOS allocator keeps about 0.5 GiB of freed state buffers after a run (`vmmap`, `MALLOC_LARGE (empty)`).
- Read from source: llama.cpp's sequence state of a model with sliding-window layers holds only the window, so a stored prefix longer than the window cannot be resumed at an earlier position (specs/0065, HPS notes).

## Scope

In: the nine findings above, each as far as this Mac can build and check it; the Windows priority change is built and linted with the Windows cross build here and its run goes to the Windows pass in TODO.md.

Out: the release gates (licence, security contact, Windows pass, x86 Linux run); the x86 floor measurements of specs/0063 (KVM-3 to KVM-5 and the rest); the GPU rack tier, larger CPU servers and the disk tier (own specs); reasoning formats other than `<think>` (added when a covered model uses one); a `reasoning_content` field in answers (a new API feature, its own spec).

## Requirements

| ID | Requirement |
|---|---|
| EFM-1 | IF an answer fails after its prompt was read, THEN the engine SHALL end its stream with a typed failure that carries the cause, in process and over the worker channel, and the service SHALL report it as an error on every route, never as a finished answer. |
| EFM-2 | IF a token stream ends with no terminal message, THEN the stream SHALL report a failure saying the engine ended the answer without finishing it. |
| EFM-3 | IF the engine has requests waiting, none running, and its plan admits none, THEN it SHALL fail those requests with a typed error naming the cause instead of waiting for a command. |
| EFM-4 | Withdrawn 2026-11-19, replaced by EFM-15: cached prefixes live in memory only and end with the process, so a number that lives as long as the process closes the window without a change to the principals file. |
| EFM-5 | WHEN a principal is disabled or removed on a running service, its cached prefixes SHALL be gone within two keep-alive ticks, shown by a request of a principal of the same name finding no cached tokens. |
| EFM-6 | `anet-pipeline`'s explainer and `anet-coverage`'s chat checks SHALL run on `ModelEngine`, the explainer in class Exact with a fresh context; the single-conversation chat worker and its per-answer lock SHALL be removed. |
| EFM-7 | WHEN the Messages route reports usage, it SHALL report `cache_read_input_tokens` as the prompt tokens kept from a cached prefix and `input_tokens` as the prompt tokens read anew, so the two add up to the route's `count_tokens` figure. |
| EFM-8 | The Rust client's `Usage` SHALL carry the cached prompt tokens and the reasoning tokens the service reports. |
| EFM-9 | WHEN an answer's thinking block was withheld under a grammar, the chat and responses usage SHALL report its tokens as reasoning tokens (`completion_tokens_details.reasoning_tokens`, `output_tokens_details.reasoning_tokens`), counted within the output tokens. |
| EFM-10 | WHERE `prefix_store_megabytes` is not set, the prompt store's limit SHALL be the state bytes of the model's context at the site's context size, capped by the engine's budget left after the model, so a store holds at least one whole context. |
| EFM-11 | WHERE a model has sliding-window layers, the engine SHALL also store a state at the end of the system prompt, so a second request with the same system prompt starts from it. |
| EFM-12 | WHERE the platform is Windows, the worker process's priority class SHALL follow `compute_priority` (idle class for `idle`, normal for `normal`). |
| EFM-13 | The engine SHALL reuse the state buffers it frees for later stores instead of handing them back to the allocator per store, and the footprint after a run SHALL be measured on macOS against the store's limit. |
| EFM-15 | Every principal SHALL get a number, new for each principal created or loaded in the service process, and cached prefixes SHALL be keyed by the principal's name and that number, so a principal created again under a removed one's name never finds its prefixes. |
| EFM-14 | The comparison SHALL send each engine its own no-thinking instruction where the run asks for no thinking, and SHALL record Qwen3 4B with the engines taking turns. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| EFM-1, EFM-2 | Unit tests on the stream and the request's failure path; a real-model test in which an answer fails mid-way, in process and with `ANET_TEST_ENGINE=worker`, reported as an error. | 2026-11-19: `anet-serve --test service`: `an_answer_that_fails_midway_is_an_error_on_every_route` passes: with the engine sending a failure with its cause, and with the channel closing unended, the chat, responses and Messages routes answer 5xx naming the cause, and the chat stream ends without `[DONE]` or a `stop`. The in-process stream used to end such an answer as `stop`. The worker channel carries the same text in its `Failed` message. |
| EFM-3 | A scheduler-level and an engine-level test with a request that no step admits. | 2026-11-19: no input reaches the case since the fix of 2026-11-17, so the check is a decision function with unit tests (`engine_steps` `stranded_tests`, 2 passed); the engine fails the stranded requests with `StrandedRequests` before it sleeps. |
| EFM-15 | Access tests: the same principal keeps its key across logins, a removed and recreated one gets a new key and the old key is no longer current; disable and enable move the key out of and back into current. | 2026-11-19: `anet-trust --test access`: `a_principal_created_again_is_a_new_cache_owner` and `principal_changes_need_a_security_admin_and_are_recorded` pass. |
| EFM-5 | A real-model service test: a principal's prompt is cached, an admin disables the principal, and after the tick its repeated prompt reports 0 cached tokens; the same with removal and creation again under the same name. | 2026-11-19, test model, in process: `a_disabled_or_recreated_principal_finds_no_cached_prompt` passes (cached tokens before disabling, 0 after 2.5 s disabled; cached again, 0 right after removal and creation again under the same name); `a_gone_principal_leaves_no_cached_prefix` still passes. |
| EFM-6 | The pipeline's explainer tests and `anet-coverage`'s checks pass on the engine; no code takes `GLOBAL_INFERENCE_LOCK` for more than one step (source read and build). | 2026-11-19: the single-conversation worker (`ChatBuilder`, `ChatHandle`, `ChatHandleAsync`, its message loop and per-answer lock) is removed; `GLOBAL_INFERENCE_LOCK` is taken only in `SharedStepContext::run_step`, `read_media` and one embedding decode. `anet-pipeline` (explainer on `ModelEngine`, class Exact, fresh context, one sequence, no stored prefixes): 15 passed, `explanations_are_repeatable_and_independent` and `explanations_match_the_grammar` among them. `anet-coverage` on Qwen3 0.6B: all 13 checks pass through the engine. `anet-explain`: 92 of 93 library tests pass with the grammar tests ported onto the step context (`constrained_answer_tests`, 12) and the budget tests on the engine; `log_hygiene` (1) and `vision` (2) pass on the engine. The one failure, `inputs_embedded_together_match_inputs_embedded_alone_and_take_less_time`, is its timing assertion under the parallel suite; it passed alone twice (TODO.md). Workspace `cargo check --all-targets` and clippy with `-D warnings` on the three crates are clean. |
| EFM-7 | A real-model test on the Messages route: a repeated request reports `cache_read_input_tokens` and `input_tokens` adding up to `count_tokens`, streamed and not. | 2026-11-19, test model, in process and with `ANET_TEST_ENGINE=worker`: `responses_and_counts_on_the_test_model` passes: the first Messages answer, the repeat (cache reads above 0) and the stream's `message_start` all report `input_tokens` plus `cache_read_input_tokens` equal to `count_tokens`; `messages_on_the_test_model` passes. |
| EFM-8 | `anet-client` tests on the parsed usage. | 2026-11-19: `anet-client --lib`, 12 passed, `usage_carries_cached_and_reasoning_tokens` among them (an answer and a usage chunk in the service's shape). |
| EFM-9 | A real-model test with a thinking model under a schema: reasoning tokens reported and within the output tokens. | 2026-11-19, test model, in process and with `ANET_TEST_ENGINE=worker` (worker protocol version 7 carries the count on `finished`): `a_thinking_model_answers_a_json_object_after_its_thinking_block` reports reasoning tokens above 0 and below the output tokens; `a_token_limit_inside_the_thinking_block_is_length_with_empty_content` reports all 8 output tokens as reasoning. `anet-serve --test worker`, 11 passed, with versions 1 to 6 and 8 refused at hello. The Responses route reports the same count in `output_tokens_details`. The worker protocol fuzz target ran 706,987 inputs in 61 s on version 7 without a finding (`finished` seed updated to the new fields). |
| EFM-10 | Unit test of the sizing; a serve test that the default follows the model. | 2026-11-19: `prefix_store_sizing_tests` (`anet-serve --lib`) and `the_prefix_store_limit_is_bounded` (`anet-trust --lib`) pass; on the test model `the_listing_estimates_what_a_load_reserves` passes with the listing equal to the load's reservation plus one context's key-value state (whole megabytes) and the status's reserved bytes equal to it. The setting is now optional; a site that stored 512 keeps 512. |
| EFM-11 | A real-model test on the sliding-window test model: the second request with a shared system prompt reports cached tokens. | 2026-11-19, Gemma 3 270M (`ANET_TEST_SLIDING_WINDOW_MODEL`): `a_sliding_window_model_starts_from_a_cached_prefix_longer_than_its_window` now asserts the second request with the shared system prompt starts from more cached tokens than the window (it read from 0 before); the 31 engine tests of `anet-explain` pass. The head's end is found by rendering the request with two probe user messages that differ from their first character. |
| EFM-12 | The Windows cross build and lint here; the run on the Windows PC goes to TODO.md. | 2026-11-19: `cargo xwin clippy --target x86_64-pc-windows-msvc -p anet-serve -p anet-explain -p anet-trust --all-targets -- -D warnings` is clean from a Vulkan-free copy; `only_the_expected_class_is_accepted` and `the_site_priority_names_the_class` compile there. The worker is created in the idle class as before and put in the setting's class before every load; a worker found in another class is still ended. The run on the Windows PC is owed (TODO.md, Windows pass). |
| EFM-13 | A unit test of buffer reuse; the macOS footprint after a run, before and after. | 2026-11-19: `buffers_of_evicted_states_are_reused_within_the_limit` passes on the test model: through twelve stores into a 24 MB store, what it holds plus its wiped spares never exceeds the limit, and after the owner is forgotten the spares remain within it; the other five store tests pass. The binding gains `state_seq_get_into` (capture into a kept buffer). Footprint after a run on macOS: owed to the comparison sitting of EFM-14. 2026-12-03, amended by specs/0128: the store now counts what its buffers hold and keeps held plus spare within its limit (PSA-1 to PSA-5); on macOS with 16 requests on Granite 3B-A800M the default store of 1,024 MiB adds 732 MiB to the peak private memory (PSA-7). |
| EFM-14 | The comparison's plan carries the instruction per engine; a 4B run in turns recorded under `specs/0064-engine-comparison/results/`, with a chart. | 2026-11-19: the plan carries each engine's own no-thinking field (`chat_template_kwargs` for anet and the llama.cpp servers, `reasoning_effort: "none"` for Ollama, measured to stop Qwen3 0.6B's reasoning on Ollama 0.40.14 where `/no_think` does not); `the_engines_no_thinking_fields_are_sent` and the 26 compare tests pass. The Qwen3 4B run in turns was started and stopped at the owner's word ("no need now"); it is owed with the macOS footprint of EFM-13 (TODO.md item 12). |

## Design

- EFM-1 and EFM-2: `GenerationFailure` gains a variant that carries the cause's text, so every failure after the start travels the existing `WriteOutput::Failed` path and the worker channel's `Failed` message. The stream treats a closed channel with no terminal message as such a failure. Alternative: keep the generic "worker terminated" error. Not chosen: it hides the cause and, in process, the failure itself.
- EFM-3: the strictest form is a check, not a timer: after the fix of 2026-11-17 the case cannot arise, so arising is a defect, and failing the requests loudly beats a thread that wakes to find nothing to do.
- EFM-15: a number per principal, held by the principal table in memory and copied into each session, closes the window without making the drop synchronous and without a file format change: every cached prefix ends with the process, so nothing the number guards outlives it. A persisted random number (EFM-4 as first written) and a creation timestamp were considered; the first changes the principals file for no gain, the second can repeat within the clock's resolution. Reversible: the key's form is internal to the service.
- EFM-6: moving both callers lets the single-conversation worker go, so SCH-2 holds in code and not only on the service's path. The engine's Exact class with a fresh context gives the explainer the same reproducibility it had (specs/0012, EXP-8).
- EFM-7: Anthropic's own meaning of `input_tokens` is followed, so a client that adds the fields gets the prompt's size; `cache_creation_input_tokens` is not sent, because anet does not charge for or separate cache writes.
- EFM-9 reports what happened to the output limit without a new answer field; whether a schema request should skip reasoning stays the caller's choice (the template's thinking setting), as the model's answer quality depends on it.
- EFM-10: a store smaller than one context cannot hold the prompt a site sends most, so the default is one context's state, within the budget.
- EFM-13: the store keeps freed buffers of the largest sizes for reuse, bounded by its own byte limit, so the footprint stays within what the limit reserves.

## Risks and open questions

- EFM-14's 4B run needs the machine otherwise idle for about two hours; a busy machine spreads the rounds and is recorded as such.
- EFM-12 is not run here.

## Status log

- 2026-11-19: Drafted and approved under the owner's instruction to do and finish the MVP items this Mac can do, leaving the release gates alone.
- 2026-11-19: EFM-4 withdrawn and replaced by EFM-15 while building, under the same delegation: the cache it guards is in memory only, so the incarnation number need not be written to the principals file.
- 2026-11-19: Built and checked on macOS arm64 as the evidence rows record: workspace 729 passed, 0 failed, 11 ignored; Windows clippy clean for the changed crates. Stays Approved, not Implemented: owed are the Qwen3 4B comparison in turns and the footprint read of EFM-13 (the owner stopped that sitting), and the Windows run of EFM-12.
- 2026-11-23: EFM-12 on the Windows box: the new test `the_worker_class_follows_the_compute_priority_setting` sets `compute_priority` through `/v1/settings` to normal, idle and normal again and loads each time; the worker read `NORMAL_PRIORITY_CLASS`, `IDLE_PRIORITY_CLASS` and `NORMAL_PRIORITY_CLASS` with `GetPriorityClass`. An unload ends its worker, so each load started one in the idle class and moved it before loading. `tests/worker.rs` passed 15 of 15. The changed `anet-host` memory module of EFM-13 compiles and lints natively (`cargo clippy --workspace --all-targets -- -D warnings`).
- 2026-12-03: EFM-13 amended by specs/0128 (the store's accounting) and its macOS footprint measured under PSA-7.
