# 0064 Measuring anet against other engines

| Field | Value |
|---|---|
| Status | Approved (CMP-12 and CMP-13 added 2026-11-17; Implemented before for tier 1) |
| Implements | A repeatable head-to-head measurement of anet against llama-server, Ollama, vLLM and SGLang |
| Affects | `anet-coverage` (a new `compare` mode and its load generator); `specs/0064-engine-comparison/results/`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-17, by delegation ("for now we measure against those which can run on cpu, and yes you can download the model ... be fair so we can see where we really stand") |

## Problem and outcome

A vendor choosing an engine asks one question first: is it faster than what I can already download? Today we cannot answer. specs/0063 recorded how much faster anet became than its own earlier build, on one Mac and one small model. It recorded nothing against another engine.

The owner's goal, stated on 2026-11-17, is that anet is the best and the fastest. A goal like that is only useful with a scoreboard that shows where it is not yet true.

Outcome: one command produces, for a named machine and model, a table and a chart of anet beside each other engine on the same workloads, with every engine's version and settings recorded. Every row where anet is not first becomes a numbered work item.

## Intent

Measure all five engines through the one interface they share, the OpenAI-style chat route over HTTP, with one load generator, so that no engine is timed by a different client or a different clock.

## Context

- Measured (specs/0063, development Mac, M4, 4 threads, Qwen3 0.6B Q4_K_M): anet decodes 114 tokens per second at depth 0 and 25 at depth 2,048, reads a 2,048-token prompt at 261, serves 4 requests at 1.35 times the output of 1, and answers a repeated 1,822-token prompt's first token in 0.21 s against 9.56 s.
- Read from source: anet, llama-server and Ollama all run llama.cpp underneath. On one request with the same file, threads and context their decode speed should be within a few percent, and a larger gap points at a setting, not at the engine. The differences worth measuring are in what sits around llama.cpp: scheduling of several requests, the prefix cache, grammar-constrained answers, load time and memory.
- Read from source and documentation: vLLM and SGLang are GPU servers built on PyTorch. They read safetensors weights, not GGUF, batch many requests continuously, and are built for CUDA. SGLang has no CPU mode. vLLM's CPU mode is x86 only and experimental. Neither can run a fair test on the development Mac.
- On this machine: Ollama 0.40.14 is installed. The llama.cpp source is in `vendor/llama.cpp` (commit ef6bc6f, 2026-11-16), from which llama-server can be built with no download. The vLLM and SGLang sources are in `vendor/`. 9.6 GB of disk is free.
- Not known: how anet's llama.cpp revision (the one `llama-cpp-2` 0.1.154 pins) differs in speed from ef6bc6f. The comparison records both revisions, and llama-server is also built at anet's pinned revision so one row isolates the engine from the runtime's age.

## Scope

In:

- A load generator in `anet-coverage` that drives any engine over the chat route, on a Unix socket or a loopback TCP port.
- Two tiers. Tier 1, the development Mac, CPU only and then with Metal: anet, llama-server, Ollama. Tier 2, a machine with a CUDA GPU: all five.
- The workloads and fairness rules below, the records, a results table and a chart.

Out:

- Changing anet to win a row. Each loss is a finding for a later spec.
- Answer quality. Every engine runs the same weights, so quality differs only by quantisation, which is recorded, not scored.
- Publishing any figure outside the repository.

## Requirements

| ID | Requirement |
|---|---|
| CMP-1 | The load generator SHALL send the same requests, in the same order and at the same concurrency, to every engine, over the chat route with streaming, and SHALL take every time from its own clock. |
| CMP-2 | The load generator SHALL connect only to a Unix socket or a loopback address, and SHALL refuse any other address before it sends anything. |
| CMP-3 | The load generator SHALL count output tokens from each engine's own usage report, and IF an engine reports none, THEN that engine's row SHALL say so and carry no tokens-per-second figure. |
| CMP-4 | Each run SHALL record, per engine: its name, version and source revision, its start command with every flag, the model file's SHA-256 or the weights' revision, the quantisation, the context size, the thread count, whether a GPU was used and which, and the machine. |
| CMP-5 | Withdrawn 2026-11-17, replaced by CMP-12: engines measured one after another on a machine without a fan get different temperatures, and the first one the coolest (status log). |
| CMP-6 | Every engine in a tier SHALL run with the same context size, thread count, output limit and temperature 0. WHERE two engines can read the same model file, they SHALL read the same file. |
| CMP-7 | The workloads SHALL be: (a) one request, short prompt: time to first token and output tokens per second; (b) one request, 2,048-token prompt: the same; (c) 4 and 16 requests at once, and 64 on tier 2: total output tokens per second and the median and 95th-percentile time to first token; (d) the request of (b) sent a second time: time to first token; (e) an answer under a JSON schema: output tokens per second, and whether every answer parses and validates; (f) time from start command to first answer, and the engine's peak memory during (c). |
| CMP-8 | IF an engine cannot run a workload (no schema support, no CPU mode, a refused request), THEN its cell SHALL name the reason. No cell is left empty and none is estimated. |
| CMP-9 | The run SHALL write one JSON record per engine and model under `results/`, holding every workload's figures, and SHALL regenerate from the records alone a table and a chart in which anet's rank in every row is stated. |
| CMP-10 | For every row in which anet is not first, the run's summary SHALL list the row, the leader and the gap, and each SHALL be entered in `TODO.md` as a finding. |
| CMP-11 | WHERE a tier uses a GPU, anet SHALL be measured with the weights offloaded, and vLLM and SGLang SHALL be measured on the same model's published weights, with the difference in quantisation stated beside the figures. |
| CMP-12 | The engines of a run SHALL take turns. A run SHALL be made of rounds; in each round every engine in turn SHALL be started alone on the machine, given one unrecorded warm-up pass and one recorded pass of every workload, and stopped before the next engine starts, with the same pause before each start. The order SHALL rotate by one engine each round. Each figure SHALL be the median over 5 rounds with the lowest and highest beside it, the start-up time and the peak memory of CMP-7 (f) included. |
| CMP-13 | IF an answer ends at the output limit with no answer text, THEN its cell SHALL say that the limit was spent before any answer text, whether or not the engine streamed reasoning text meanwhile. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| CMP-1, CMP-3, CMP-5 (withdrawn) | Unit tests of the load generator against a local stub server that answers at known times: order, concurrency, medians, a missing usage report. | 2026-11-17: `cargo test -p anet-coverage compare`, 17 passed. Against a stub engine on a loopback port (`compare/workloads_tests.rs`): `two_engines_get_the_same_requests_in_the_same_order_at_the_same_concurrency`, `times_are_taken_on_the_load_generators_clock_and_tokens_from_the_engines_usage`, `an_engine_that_reports_no_usage_gets_no_rate_and_the_cell_says_why`. Medians and the 95th percentile: four tests in `compare/record.rs`. The warm-up pass and the 5 recorded passes are in the tier 1 records. |
| CMP-2 | A unit test offers a non-loopback address and finds it refused before any connection. | 2026-11-17: `an_address_that_is_not_loopback_is_refused_before_any_connection`, `a_name_instead_of_an_address_is_refused` and `loopback_addresses_and_local_sockets_are_taken` pass (`compare/target.rs`). |
| CMP-4, CMP-9 | The tier 1 records and the regenerated table and chart are committed. | 2026-11-17: ten records (five engine set-ups, two models), `comparison.md` and one chart per model in `results/`, regenerated from the records by `anet-coverage compare table`. Each record names the engine's version, revision, start command, the file's SHA-256, quantisation, context, threads, GPU use and machine. Unit tests of the table: `every_row_anet_does_not_lead_is_listed_with_its_leader`, `a_cell_without_a_figure_names_its_reason_and_is_left_out_of_the_ranking`. |
| CMP-6, CMP-7, CMP-8 | The tier 1 run on the development Mac: anet, llama-server, the ik_llama.cpp server, Ollama, and llama-server at background priority. | 2026-11-17, 06:42 to 10:25, Apple M4, CPU only: `run-tier1.sh` on Qwen3 0.6B and Qwen3 4B Q4_K_M, 5 recorded passes after a warm-up, both runs exit 0. Same file, 4 threads, 4,096 context tokens for each of 4 requests, 128 output tokens, temperature 0 for all. Every workload of CMP-7 has a cell for every engine; the two cells without a figure name their reason. The 2,048-token prompt of (b) is 1,820 to 1,822 tokens as the engines count it. llama-server at anet's pinned revision was not built (status log). |
| CMP-10 | The tier 1 summary and the matching `TODO.md` entries. | 2026-11-17: "Where anet is not first" in `results/comparison.md` lists 29 rows over the two models; `TODO.md` item 12 holds them as nine findings. |
| CMP-11 | The tier 2 run. It needs a CUDA machine and goes to `TODO.md` until one is at hand. | Not run: no CUDA machine. Listed in `TODO.md` item 12. |
| CMP-12 | Unit tests: two stub engines in a two-round plan are each started and stopped once per round, in rotated order, and get the same requests; a figure is the median over rounds. The tier 1 run of both models in turns. | Owed. |
| CMP-13 | Unit tests of the stream reader and of a cell: an answer at the limit with no text reads the same whether reasoning text was streamed or not. | Owed. |

## Design

- **One client for all.** The load generator is a mode of `anet-coverage`, which already loads models and times them. It speaks HTTP/1.1 with server-sent events over `tokio`, to a Unix socket for anet and a loopback port for the others. Alternative considered: each engine's own benchmark tool. Not chosen, because five tools mean five clocks and five definitions of a token.
- **anet is measured as a vendor would use it:** through `anet serve`, signed model, access control and logging on. Alternative considered: timing the engine in process. Not chosen, because the others are timed through their servers and a vendor pays for ours too.
- **llama-server twice.** Once at `vendor/llama.cpp`'s revision, once at the revision anet pins. The first is what a user downloads today; the second separates our engine layer from the age of the runtime under it.
- **Ollama reads the same file** through a model definition that points at it. It keeps a copy in its own store, which is removed after the run.
- **Models.** Tier 1 uses the test model (Qwen3 0.6B Q4_K_M) and one model near the size a factory would deploy (proposed: Qwen3 4B Q4_K_M, about 2.5 GB). Tier 2 uses the larger model in GGUF and its published weights.
- **The chart** is one bar group per workload with anet first and the others in a fixed order, generated as SVG from the records.
- Trade-off made on purpose: tokens are counted by each engine's own usage report. Engines that tokenize the same model the same way agree; where they do not, the difference is small and the record shows it. Counting with our tokenizer for all would hide an engine that under-reports.
- Reversible later: the workload list and the models. The record format is versioned.

## Risks and open questions

- **Tier 2 will probably show anet behind.** vLLM and SGLang batch continuously on a GPU and were built for many requests at once. A llama.cpp-based engine is not expected to match them at 16 or 64 requests on a GPU. If the run confirms it, being the fastest there needs a GPU tier of its own, which is a new spec and a large one. On a machine with no GPU, which is the floor every factory has, vLLM and SGLang hardly run at all, and that is where anet should already lead.
- **Tier 1 may show near-ties.** Three of the engines share one runtime. The value of tier 1 is in the rows around it: several requests, the repeated prompt, the schema.
- **For the owner:** which CUDA machine tier 2 runs on; whether the 2.5 GB model may be fetched to this Mac, which has 9.6 GB free; and whether results that name the other engines may sit in the repository.

## Status log

- 2026-11-17: Draft, written on the owner's instruction to benchmark against vLLM, Ollama, llama-server and SGLang.
- 2026-11-17: Approved by the owner for tier 1, the engines that run on a CPU. His answers: the larger model may be fetched; other model files and build outputs may be cleared to make room; the run must be fair; and the list is to hold other well-known engines beside the four named, so tier 1 adds every well-known engine that runs on this machine's CPU and names, with the reason, each one that does not (CMP-8). Tier 2 waits for a CUDA machine (TODO.md).
- 2026-11-17: Two requirements corrected while building, under the owner's delegation. CMP-5: start-up time and peak memory are taken once per run, because five cold starts of every engine add nothing the other rows need. CMP-9: one record per engine and model, holding all its workloads, since the workloads of one start belong together.
- 2026-11-17: Tier 1's engines. Run: anet; llama-server built from `vendor/llama.cpp`; the ik_llama.cpp server built from `vendor/ik_llama.cpp`, a fork known for CPU speed; Ollama 0.40.14 as installed. Also run, to explain a gap: llama-server at the operating system's background priority, which is where anet computes by design (specs/0004). Not run, with the reason (CMP-8): vLLM (a GPU server; its CPU mode is x86 only), SGLang (no CPU mode), MLX-LM (runs on the Apple GPU, so it belongs to a GPU tier), LM Studio (a closed desktop application over the llama.cpp and MLX runtimes already covered), and LocalAI, mistral.rs, llamafile and KoboldCpp (not on this machine; candidates for the next run, TODO.md). llama-server at the revision anet pins was not built: the pinned revision is not named in the crate, and matching it by file contents is listed in TODO.md.
- 2026-11-17: Every engine reads the same two files, the Q4_K_M GGUFs of Qwen3 0.6B and Qwen3 4B that Ollama had already fetched, so nothing was downloaded. Settings for all: 4 threads, no GPU layers, 4 requests served at once, 4,096 context tokens for each request, 128 output tokens, temperature 0, thinking switched off in the prompt text so that no engine's template option decides it.
- 2026-11-17: Tier 1 ran. anet is first alone in no row. Against llama-server it gives 22% fewer tokens per second on one request with the 0.6B model and 9% fewer with the 4B model, 19 to 31% fewer in total with 4 and 16 requests at once, reads a long prompt 15 to 35% slower, and holds about twice the memory on the 4B model. It reads a long prompt faster than Ollama and the ik_llama.cpp server, and its schema answers validate where Ollama's do not. The guess that the operating system's background priority explains the gap is wrong: llama-server at that priority falls to about a third of anet's speed. The causes are not known; `TODO.md` item 12 lists each gap.
- 2026-11-17: Two things about the run's fairness, both checked afterwards by sending the schema request by hand. (1) The 4B file reasons whatever the prompt says, so under the 128-token limit anet, llama-server and Ollama all returned an empty answer after 128 tokens of reasoning; only the ik_llama.cpp server, which constrains from the first token, answered. anet's cell reads "sent no token" and the others' "0 % valid" for the same behaviour, because anet streams no reasoning text during a schema answer and the tool counts reasoning text as a token arriving. Ollama does the same on the 0.6B file. (2) A system indexing process began using about 1.2 cores at 09:08, during the 4B passes of llama-server at background priority, the ik_llama.cpp server and Ollama. Their ratios to llama-server match the 0.6B run, which was clean (Ollama, one request: 0.83 on both; 4 at once: 0.82 and 0.81), so the records stand, with this note.
- 2026-11-17: Implemented for tier 1. Checks run on the development Mac: `cargo fmt --all`; `cargo clippy --workspace --all-targets -- -D warnings`, clean; `cargo deny check`, ok; `cargo test --workspace --no-fail-fast` with every model variable set, 689 passed, 0 failed, 12 ignored, before the three stub-engine tests were added, which then passed with the tool's other 14. Tier 2 (CMP-11) waits in `TODO.md` item 12 for a CUDA machine and does not hold this spec.
- 2026-11-17: Three corrections to the run, on the owner's instruction and under his delegation. One row for each engine: the row of llama-server at background priority is removed, and anet runs at normal priority, the site setting of specs/0065, as the others do. Peak memory (CMP-7 (f)) is now the private memory of the engine's processes, not their resident memory, which fell on this machine whenever idle pages were compressed and made the first run's memory row meaningless; the row's label says that the mapped model file is not counted. Qwen3 0.6B was run again in one sitting after specs/0065 and its records replace the first run's; the Qwen3 4B records are still the first run's, with the old memory measure, until that model is run again.
- 2026-11-17: Charts follow the style the owner set with a reference image: one ranked panel for each workload, the best engine first, the engine's name and a small logo tile before each bar and the figure at its end, the shade falling with the rank. The tool reads the logos from `specs/0064-engine-comparison/logos/<engine>.svg` or `.png` and writes an engine's first two letters when there is no file; the ik_llama.cpp server has none.
- 2026-11-17: A flaw in the method, found when Qwen3 4B was run again (anet, llama-server, the ik_llama.cpp server, Ollama, one after another, 20 seconds apart). The development Mac has no fan. The engine that runs first starts on a cool machine and the others on one that the engine before them has heated, and anet runs first. In that run llama-server's own log shows it giving 27 tokens per second on its first answers and 17 forty seconds later; llama-server started alone gives 26 on a rested machine and settles at 23 after a few minutes of load. The run put anet at 27 tokens per second against 18 for llama-server on one request and at 25 seconds against 35 on reading the long prompt. A check with anet, llama-server and the ik_llama.cpp server taking turns in short runs, five rounds, so that the heat falls on all alike, gives 15.8, 14.3 and 14.8 tokens per second on one request, 31.2, 28.5 and 21.5 with four at once, and 40.2, 40.5 and 41.1 seconds to read the long prompt: anet about a tenth ahead on output and level on reading. The records of that 4B run are therefore not kept, and the 4B records in `results/` are still the first run's. The 0.6B records were taken in the same order and may flatter anet in the same way. CMP-5 has to change so that the engines take turns within a run; that correction waits for the owner's approval (`TODO.md` item 12).
- 2026-11-17: CMP-5 withdrawn and CMP-12 and CMP-13 added, approved by the owner's instruction to do the open TODO items, which named this correction as the next fix. CMP-12: each round starts every engine in turn and the order rotates, so every engine meets the machine warm and cool alike; the start-up time and the peak memory become medians over the rounds, since every round starts each engine anew. A warm-up pass is kept in every round because every round starts the engine cold. Alternative considered: all engines loaded at once and passes taking turns. Not chosen: four engines holding a 4B model and its context at once do not fit this 16 GB machine without compression of idle pages, which would load the engine whose turn it is. CMP-13 makes anet, which streams no reasoning text during a schema answer, read the same as the engines that do. The figures of the earlier runs stay in git history; the records in `results/` are replaced by the run in turns.
