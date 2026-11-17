# 0064 Measuring anet against other engines

| Field | Value |
|---|---|
| Status | Approved |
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
| CMP-5 | Every engine SHALL be measured alone on the machine, after one unrecorded warm-up pass, and each figure SHALL be the median of 5 passes with the lowest and highest beside it. |
| CMP-6 | Every engine in a tier SHALL run with the same context size, thread count, output limit and temperature 0. WHERE two engines can read the same model file, they SHALL read the same file. |
| CMP-7 | The workloads SHALL be: (a) one request, short prompt: time to first token and output tokens per second; (b) one request, 2,048-token prompt: the same; (c) 4 and 16 requests at once, and 64 on tier 2: total output tokens per second and the median and 95th-percentile time to first token; (d) the request of (b) sent a second time: time to first token; (e) an answer under a JSON schema: output tokens per second, and whether every answer parses and validates; (f) time from start command to first answer, and the engine's peak memory during (c). |
| CMP-8 | IF an engine cannot run a workload (no schema support, no CPU mode, a refused request), THEN its cell SHALL name the reason. No cell is left empty and none is estimated. |
| CMP-9 | The run SHALL write one JSON record per engine and workload under `results/`, and SHALL regenerate from the records alone a table and a chart in which anet's rank in every row is stated. |
| CMP-10 | For every row in which anet is not first, the run's summary SHALL list the row, the leader and the gap, and each SHALL be entered in `TODO.md` as a finding. |
| CMP-11 | WHERE a tier uses a GPU, anet SHALL be measured with the weights offloaded, and vLLM and SGLang SHALL be measured on the same model's published weights, with the difference in quantisation stated beside the figures. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| CMP-1, CMP-3, CMP-5 | Unit tests of the load generator against a local stub server that answers at known times: order, concurrency, medians, a missing usage report. | |
| CMP-2 | A unit test offers a non-loopback address and finds it refused before any connection. | |
| CMP-4, CMP-9 | The tier 1 records and the regenerated table and chart are committed. | |
| CMP-6, CMP-7, CMP-8 | The tier 1 run on the development Mac: anet, llama-server at both revisions, Ollama. | |
| CMP-10 | The tier 1 summary and the matching `TODO.md` entries. | |
| CMP-11 | The tier 2 run. It needs a CUDA machine and goes to `TODO.md` until one is at hand. | |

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
