# 0117 Prompt chunks: full size when nobody is answering, a fixed size beside answers

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | TODO.md item 12, "Several requests at once in deep contexts"; replaces specs/0063 SCH-5 |
| Affects | `engine/crates/anet-engine` (`scheduler.rs`, `scheduler_types.rs`, `scheduler_tests.rs`; `chunk_sizer.rs` removed), `engine/crates/anet-explain` (`engine_thread.rs`, `engine_timing_tests.rs`), `engine/crates/anet-trust/src/access/sessions.rs` (the default of `prompt_chunk_tokens` and its description), `engine/crates/anet-coverage/src/compare/` (two workloads and their rows), `specs/0063-inference-engine-layer/spec.md` (SCH-5 withdrawn), `specs/0064-engine-comparison/` (`run-tier1.sh`, results), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-28, with the default at 512 ("Approve, 512") |

## Problem and outcome

A site sends several long requests to one model at the same time: four operators each ask about a long document, or a product sends four cases with their histories. Today anet answers all four 45 to 65% later than llama-server does on the same machine and model, and the last of them waits almost twice as long for its first word. Alone, or with short prompts, anet is level or ahead, so the comparison of specs/0064, which only sends short prompts when several requests run together, never showed it.

Outcome: four requests at once, each about 2,000 tokens deep, are all answered within 10% of llama-server's time when the two take turns on the same machine, and every row the comparison already measures is no worse than before. The comparison measures the deep cases from now on.

## Intent

Read prompts in pieces large enough to be efficient: at the runtime's full piece size while no request is answering, and at one fixed site-set size while some request is.

## Context

All figures: development Mac (Apple M4, CPU only), Qwen3 0.6B Q4_K_M, 4 threads, 4 sequences of 4,096 tokens, 128 output tokens, every request with its own text so no prefix is reused, `compute_priority` normal, 2026-11-27.

- **Measured, engines in turns with the order rotating, 3 rounds, median.** Four requests each 2,100 tokens deep, until all are done: anet 91.1 s, llama-server with one cache per request (`-np 4 -no-kvu`, as the comparison starts it) 62.8 s, llama-server with one shared cache (`-kvu`) 55.1 s. The slowest first token: 81.3, 46.4 and 40.0 s. Four requests 1,080 deep: 29.7, 21.0 and 23.5 s. Level: one request alone 2,100 deep (14.2, 13.2, 15.1 s), four short requests at once (129, 126, 135 tokens/s), one short request after the busy period (80, 75, 76 tokens/s).
- **Measured, the same run:** llama-server loses nothing with a shared cache, so anet's shared cache (`kv_unified`) is not the cause. **Read from source (pinned llama.cpp, `ggml-cpu/ops.cpp`):** the CPU attention kernels skip masked cells, singly or by tile.
- **Read from source (`anet-engine/src/scheduler.rs`, `chunk_sizer.rs`):** a request alone in the model reads its prompt in pieces of the micro-batch (512 tokens). Once two requests run, one step reads at most `prompt_chunk_tokens` (256) prompt tokens for all of them together, and after 8 timed steps the limit shrinks with depth so a step takes about as long as a 256-token piece in an empty context (SCH-5), down to 16 tokens. This holds whether or not any request is decoding.
- **Measured, one traced run of the four 2,100-deep requests (106.4 s in that sitting):** 119 prompt steps read 8,589 tokens in 96.1 s, 11.2 ms a token. With no request decoding the pieces were 256 tokens for 8 steps, then 99, 81, 66, 53 and 34 tokens at depths 1,800 to 2,100. Beside decoding requests they fell from 241 tokens at depth 19 to 34 at depth 2,066, about 60 on average, each step taking about 0.68 s. Prompt tokens were read at 177 a second with no request decoding and at 89, 74 and 67 with one, two and three.
- **Measured, the same sitting, the shrink switched off by a temporary switch, one run each:**

  | Piece size beside answers | All four done | Per prompt token | Longest step beside an answer (median) |
  |---|---|---|---|
  | Today (shrinks with depth) | 106.4 s | 11.2 ms | about 0.7 s |
  | 128 tokens | 90.3 s | 9.2 ms | 1.97 s (1.38 s) |
  | 256 tokens | 78.5 s | 7.6 ms | 2.82 s (2.20 s) |
  | 512 tokens | 65.8 s | 6.1 ms | 4.12 s (3.32 s) |

- **Measured, anet with the limit at 4,096 against the default, in turns, 2 rounds:** the four 2,100-deep requests done in 62.7 s against 99.9 s, the four 1,080-deep in 27.9 s against 37.0 s, every other case unchanged.
- **Derived from the trace:** an answer that is decoding while three 2,100-token prompts are read gets about 105 tokens in 83 s today. With 512-token pieces it gets 12 tokens in 39 s and then decodes freely, so a 128-token answer ends near 45 s. Larger pieces finish every answer sooner, the protected one included; what gets worse is the longest pause between two of its tokens.
- **Read from source (`anet-explain/src/engine_timing_tests.rs`):** `a_long_prompt_arriving_mid_answer_is_read_in_chunks_between_the_answers_tokens` fails if the answer gets fewer than 4 tokens while a 1,970-token prompt is read or waits more than a quarter of the reading time. With 512-token pieces that prompt is 4 pieces, so the test's bounds must follow this spec.
- **Not measured:** the x86 Linux floor, and a 4B model, where one 512-token piece takes several times longer.

## Scope

In:
- How many prompt tokens a step reads, with and without a decoding request.
- The default of `prompt_chunk_tokens`.
- Two deep-concurrency workloads in `anet-coverage compare`.

Out:
- Which request's prompt a step reads first (admission order, unchanged).
- The shared cache, drafting, the prefix store and admission.
- A limit expressed in seconds (see Design).

## Requirements

| ID | Requirement |
|---|---|
| PRC-1 | WHILE no running request of a model is decoding, a step SHALL read up to the runtime's micro-batch of prompt tokens, as a request alone does today. |
| PRC-2 | WHILE at least one running request is decoding, a step SHALL read at most `prompt_chunk_tokens` prompt tokens in all, at every depth. |
| PRC-3 | The default of `prompt_chunk_tokens` SHALL be 512. A site SHALL be able to set it from 16 up, as today. |
| PRC-4 | WHILE a prompt is read beside a decoding request, every step SHALL carry that request's next token (specs/0063 SCH-4, unchanged), so the request gets one token for each piece of the prompt. |
| PRC-5 | The engine SHALL no longer fit the piece size to step timings: specs/0063 SCH-5 is withdrawn and `PromptChunkSizer` removed. |
| PRC-6 | `anet-coverage compare` SHALL measure, for every engine, 4 requests at once each about 1,000 tokens deep and each about 2,000 tokens deep, every request with its own text: the seconds until all are done and the slowest first token. |
| PRC-7 | WHEN anet and llama-server take turns over 3 rounds on the development Mac with Qwen3 0.6B, anet's median time until all four 2,000-deep requests are done SHALL be within 10% of llama-server's, and likewise at 1,000 deep. |
| PRC-8 | WHEN the same run is compared with the rows recorded before this change, anet's one-request rows and its 4 and 16 short requests at once SHALL be no worse than the spread between rounds. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PRC-1 | Scheduler unit tests over the simulated runtime: four requests admitted together read 512 tokens a step until the first one decodes. | 2026-11-28, `cargo test -p anet-engine`, 48 passed: `requests_admitted_together_read_at_the_runtime_size_until_one_decodes` (two steps of 512 with no request decoding, then 256 beside the first answer; the test settings hold 512 and 256 so the two sizes can be told apart) and `a_request_alone_in_the_model_reads_at_the_runtime_size`. |
| PRC-2 | Scheduler unit tests: with one request decoding, steps read `prompt_chunk_tokens` at depth 0 and at depth 3,000, after any number of timed steps. | 2026-11-28, same run: `beside_a_decoding_request_the_chunk_is_the_site_setting_at_every_depth` (a 3,500-token prompt beside an answer: 13 steps of 256 from depth 0 to 3,072 and a last one of 172, the answer's token in every step) and `an_exact_request_reads_its_prompt_by_the_same_rule`. The scheduler keeps no step timings any more. |
| PRC-3 | Unit test of the settings default; the existing bound test for 16. | 2026-11-28, `cargo test -p anet-trust --lib prompt_chunk`: `the_prompt_chunk_defaults_to_512_and_is_settable_from_16` (the default, settings that do not name the field, 16 accepted, 15 refused). There was no bound test before; this one holds it. |
| PRC-4 | `a_long_prompt_arriving_mid_answer_is_read_in_chunks_between_the_answers_tokens` on the test model, its bounds restated: the answer gets at least one token fewer than the prompt has pieces, and its longest wait is at most twice the reading time divided by the pieces. | 2026-11-28, debug build, test model, the test's engine at 256 tokens beside answers: a 1,970-token prompt (8 pieces) was read in 17.8 s beside a decoding answer, which got 9 tokens meanwhile and waited 2.78 s at most (bound 4.44 s). The same test under the fitted limit took 41.1 s (specs/0063 status log, 2026-11-17). Around it: `cargo test -p anet-explain --lib engine_` 32 passed (the three sliding-window tests with `ANET_TEST_SLIDING_WINDOW_MODEL`), and `cargo test -p anet-serve --test model -- --test-threads=1` 29 passed, 1 ignored. |
| PRC-5 | `chunk_sizer.rs` is gone and nothing names it; specs/0063 marks SCH-5 withdrawn with this spec as the reason. | 2026-11-28: the file is deleted in commit 294c960e and `git grep PromptChunkSizer` finds it in spec texts only; specs/0063 strikes SCH-5 and logs why (commit 7a32b282). `cargo clippy --no-deps -p anet-engine -p anet-coverage -p anet-explain -p anet-trust -p anet-pipeline --all-targets -- -D warnings` is clean. |
| PRC-6 | Unit tests of the workloads (distinct texts, the two figures per case) and a tier 1 run whose table and chart hold the new rows. | 2026-11-28, `cargo test -p anet-coverage compare`, 30 passed, among them `every_prompt_of_a_round_starts_with_a_word_of_its_own_and_the_deeper_case_is_longer`, `each_case_sends_four_requests_together_and_gives_its_two_figures`, `the_slowest_first_token_of_each_pass_is_the_one_counted` and `an_answer_that_ended_before_the_limit_gives_no_figure_and_the_cell_says_why`. The tier 1 run below wrote four new rows for anet, llama-server, the ik_llama.cpp server and Ollama into `specs/0064-engine-comparison/results/comparison.md` and `comparison.qwen3-0.6b.svg`; the engines counted 1,017 to 1,026 and 2,009 to 2,017 prompt tokens in each request. |
| PRC-7 | `run-tier1.sh` on Qwen3 0.6B, anet and llama-server, 3 rounds; table and chart. | 2026-11-28, `run-tier1.sh qwen3-0.6b … 3`, four engines in turns, the Mac on battery with Low Power Mode off before and after. Four requests each 2,000 deep, all answered: anet 33.4 s (30.1 to 33.6), llama-server 33.0 s (31.2 to 35.7): 1.3% behind. Each 1,000 deep: anet 14.1 s (13.1 to 14.7), llama-server 14.5 s (14.0 to 15.0): 2.8% ahead. The ik_llama.cpp server 60.9 and 19.6 s, Ollama 82.0 and 30.8 s. A first run the same day, which turned out to be in Low Power Mode throughout (every engine at about half speed), gave the same standing: 63.2 against 59.8 s (5.7% behind) and 28.0 against 29.2 s. |
| PRC-8 | The same run against `results/qwen3-0.6b.anet.json` as recorded on 2026-11-17. | 2026-11-28, the full-speed run against the 2026-11-17 record (median, then that record's median and range). One request: output 137 tokens/s (114, 55 to 139), first token 0.12 s (0.14), long prompt to first token 4.29 s (4.51), long prompt output 72 tokens/s (67), the same prompt again 0.07 s (0.07), under a schema 141 tokens/s (150, 103 to 152). 4 at once: 233 tokens/s (236, 144 to 257), first token median 0.31 s (0.28, 0.09 to 0.42). 16 at once: 228 tokens/s (237, 142 to 244), first token median 3.46 s (4.19). Every row is better or inside the earlier rounds' range. Beside it, anet built at the commit before the change and after it, in turns, 3 rounds, both in Low Power Mode for two rounds: one request 79.6 before and 78.2 after, 4 at once 116.7 and 116.1, 16 at once 115.8 and 116.0, under a schema 82.6 and 81.7 tokens/s, peak memory 3,909 MiB both; the deep cases 35.0 to 26.3 s and 95.4 to 60.7 s. Low Power Mode went off during the third round, so that run's first-token rows, which pool every round, are not comparable and are not used. |

## Design

**One rule in the scheduler.** `Scheduler::prompt_budget_at` loses its depth argument. Where no running request is decoding it gives the micro-batch (today's `lone_prompt_chunk`, which becomes the size for every step without a decoding request, not only for a request alone). Where one is decoding it gives the site's `prompt_chunk_tokens`. Exact-class requests use the same rule. The step still gives its whole budget to the first reader in admission order.

**The sizer goes.** `PromptChunkSizer`, its record call in `record_step` and its tests are removed. It aimed every step at the time of a 256-token piece in an empty context; the trace shows what that costs at depth: pieces of 34 to 60 tokens at 11 ms a token against 6 ms in pieces of 512.

**Default 512.** That is the runtime's micro-batch, so by default a prompt is read at the same efficiency with or without answers beside it, which is what llama-server does. A site that shows streamed answers to people and prefers shorter pauses over total time sets it lower; the table in Context is what it trades.

**Comparison workloads.** `at_once_4_deep_1000` and `at_once_4_deep_2000` in `compare/workloads.rs`, built like the existing long prompt but with a different first word for every request and pass, so no engine's prefix cache answers them. Their two figures go into the table and the chart beside the existing rows.

**Alternatives not chosen:**
- *Full size only while nobody decodes, the shrinking limit kept beside answers.* In the traced run only 12.8 of the 96.1 s of prompt reading had no decoding request, so this recovers about 5 s of 40.
- *A limit in seconds (the longest pause a running answer may see), fitted to step timings.* It is the machine-independent way to say what a site wants, but it is the fitted sizer again with another target: on a slow machine or a large model it would shrink pieces to the sizes measured as wasteful here. It can be added later beside the token limit if a site asks for bounded pauses.
- *Default 256.* Shorter pauses (2.8 s against 4.1 s here) for 19% more total time (78.5 s against 65.8 s), and still behind llama-server.
- *One cache per request instead of the shared cache.* Measured as not the cause.

**Trade-offs and reversibility.** A running answer pauses longer while another request's prompt is read: one token per 512-token piece instead of one per roughly 0.7 s. Every answer, that one included, ends sooner. The choice is one site setting: a site returns to short pieces by setting `prompt_chunk_tokens` to 64 or 128, though not to the old depth-fitted sizes.

## Risks and open questions

- **The default.** Decided at approval: 512. 256 was the alternative, with shorter pauses and a 19% longer total.
- **Slow machines and larger models.** On the x86 floor with a 4B model one 512-token piece may take tens of seconds, during which running answers get no token. Not measured; goes to `TODO.md` under "Not yet verified" with the floor machine, and the deployment guide must name the setting.
- **Figures from one desktop.** The Mac has no fan and wide spreads; PRC-7 and PRC-8 are judged on medians of rounds taken in turns.
- **Threat model.** Its line that a long prompt is read in bounded pieces between the others' tokens stays true; the bound is now the site's setting at every depth.
- **Stored settings.** A site that already set `prompt_chunk_tokens` keeps its value; only the default changes.

## Status log

- 2026-11-27: Drafted at Ibrahim Rayamah's request ("Write the spec"), after the measurements in Context.
- 2026-11-28: Approved by Ibrahim Rayamah with the default of `prompt_chunk_tokens` at 512 ("Approve, 512"). specs/0063 SCH-5 marked withdrawn there.
- 2026-11-28: Implemented (commit 294c960e). What differs from the design as written, none of it a requirement: (1) the two scheduler settings are renamed to say what they now are, `prompt_chunk_beside_answers` and `prompt_chunk_without_answers`, and the engine's setting follows, so the files that build those settings (`anet-coverage`'s `main.rs`, `speed.rs` and `speed_engine.rs`, `anet-explain`'s `budget.rs`, `lib.rs`, `engine_loop.rs`, its tests and example, `anet-pipeline`'s `explainer.rs`, `anet-serve`'s `worker/protocol.rs`) changed by that one name beyond the Affects row; `Scheduler::record_step` lost its seconds argument, which only the sizer read. (2) The deep cases live in `compare/deep_at_once.rs`. They run once in each round, after the round's other workloads and after the memory figure is taken, so that row still means the peak with the short requests; they have no warm-up pass of their own, since the engine is warm by then. Their prompts hold 61 and 123 filler sentences and each starts with a word of its own within the round; between rounds the engine is started anew. A case gives no figure where any answer ended before the output limit, because the time until all are answered compares engines only on answers of the same length. `run-tier1.sh` needed no change.
- 2026-11-28: Findings of the run, all in `TODO.md`. The last of four deep requests gets its first token 15% later than on llama-server at 2,000 deep (25.9 against 22.6 s) though all four are done level: anet reads the prompts in admission order and llama-server reads them side by side. A site whose settings file was written before this change keeps 256, because the file holds every field; only a site that sets 512 or is set up anew gets the default. anet's peak memory row reads 3,910 MiB against 3,339 on 2026-11-17, the same before and after this change. `cargo clippy -p anet-serve -- -D warnings` fails on `ManagedEngine::with_worker` (8 arguments), before this change as after. Not measured and owed on the floor machine: the pause a 512-token piece causes on the x86 floor and with a 4B model. The run before and after used a copy of the tool built at commit 7a32b282; its records were not kept in the repository.
