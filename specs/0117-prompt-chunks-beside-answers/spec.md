# 0117 Prompt chunks: full size when nobody is answering, a fixed size beside answers

| Field | Value |
|---|---|
| Status | Approved |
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
| PRC-1 | Scheduler unit tests over the simulated runtime: four requests admitted together read 512 tokens a step until the first one decodes. | |
| PRC-2 | Scheduler unit tests: with one request decoding, steps read `prompt_chunk_tokens` at depth 0 and at depth 3,000, after any number of timed steps. | |
| PRC-3 | Unit test of the settings default; the existing bound test for 16. | |
| PRC-4 | `a_long_prompt_arriving_mid_answer_is_read_in_chunks_between_the_answers_tokens` on the test model, its bounds restated: the answer gets at least one token fewer than the prompt has pieces, and its longest wait is at most twice the reading time divided by the pieces. | |
| PRC-5 | `chunk_sizer.rs` is gone and nothing names it; specs/0063 marks SCH-5 withdrawn with this spec as the reason. | |
| PRC-6 | Unit tests of the workloads (distinct texts, the two figures per case) and a tier 1 run whose table and chart hold the new rows. | |
| PRC-7 | `run-tier1.sh` on Qwen3 0.6B, anet and llama-server, 3 rounds; table and chart. | |
| PRC-8 | The same run against `results/qwen3-0.6b.anet.json` as recorded on 2026-11-17. | |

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
