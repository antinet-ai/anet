# 0063 The inference engine layer on llama.cpp: shared steps, a prefix cache, structured output at plain speed and speculation

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The inference review of 2026-11-16 (TODO.md MVP item 11), items 1 to 7: everything that makes language models faster on the backend we ship today, from the 4-core floor to a GPU that llama.cpp offloads to. Supersedes specs/0062, whose work is step 1 here. The NVIDIA rack tier, the Intel tier and larger CPU servers are each their own later spec (Scope). |
| Affects | A new crate `anet-engine` (scheduler, prefix cache, constraint driver, speculation); `anet-explain` (`chat.rs`, `llm.rs`, `embed.rs`, `sampler_config.rs`, `errors.rs`, `memory/`: it becomes the llama.cpp backend of the engine layer and keeps templates, tokenization and model facts); `anet-serve` (`scheduler.rs` kept for embedding, decision and typed models only, `engine.rs`, `worker/protocol.rs`, `worker/child.rs`, `worker/supervisor.rs`, `api/bounds.rs`, `api/tools.rs`, `decisions.rs`); `anet-worker-channel` (protocol version); `anet-grammar` and `anet-grammar-macro` (emit the llguidance grammar format); `anet-pipeline` (`explainer.rs`); `anet-records` (new record fields); `anet-coverage` (`speed` mode); `engine/patches/llama-cpp-2`; `anet-sbom`; `deny.toml`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, with the open decisions delegated (status log) |

## Problem and outcome

A vendor runs several applications against one model on one box: an operator screen asking for explanations, a service asking for typed JSON, a search index asking for embeddings. Today they wait in line. The engine computes one request per model at a time and lets only one model in the process generate at a time. It remembers only the previous conversation, so two applications taking turns throw away each other's prompt and read it again. A JSON answer, the kind an application acts on, comes out three times slower than plain text. A thinking model asked for JSON answers `{}`.

Measured on 2026-11-16 (Apple M4, CPU only, 4 threads, Qwen3 0.6B Q4_K_M):
- JSON-constrained answers decode at 14 tokens per second, against 41 for plain answers.
- A thinking model asked for a JSON object answered `{}`.
- With weight repacking off, the floor default, prompt reading is 40% slower (140 against 244 tokens per second).

Outcome, each measured by `anet-coverage speed` on the development Mac and on the x86 floor machine:
- A JSON-constrained answer decodes at no less than 90% of the plain answer's speed (today 34%).
- Two applications alternating on one model with different system prompts both get their second prompt's shared part from the cache: time to first token on a hit is no more than 25% of the time on a miss for a 2,048-token prompt.
- A thinking model asked for JSON answers JSON with content.
- An answer that copies its input (a JSON answer quoting the request, an explanation quoting a record) comes out at more than one token per step, with the same text as without speculation.
- 32 embedding inputs in one call take less time than 32 calls of one.
- Whether several requests computed together are faster than the same requests in turn is measured before it is switched on (MEA-1), and it is on by default only where it is.

## Intent

One Rust engine layer owns scheduling, the prefix cache, constrained decoding and speculation, and drives llama.cpp through a narrow step interface. Every cache and index is bound to the caller that filled it, and requests that must be reproducible are computed alone.

## Context

Marks: **measured** (run here), **read** (read in the source, with the path), **claimed** (a project's own figure, on its hardware).

### Our engine today (read, 2026-11-16)
- **One sequence per model:** `anet-explain/src/llm.rs` adds every token to sequence 0 (`seq_ids = &[0]`), and `chat.rs` gives each loaded chat model one context.
- **One token at a time:** generation samples one token, then decodes a batch of one.
- **Global lock:** `GLOBAL_INFERENCE_LOCK` (`llm.rs`) is taken for a whole generation in `chat.rs` and for a whole embedding call in `embed.rs`, across every model in the process.
- **Queue:** `anet-serve/src/scheduler.rs` gives each model one turn at a time behind a FIFO queue and refuses a request when `max_queue` requests already wait.
- **Prefix reuse:** `chat.rs` keeps the part of the previous conversation that the new one starts with, whoever sent either (`find_chunks_prefix_difference`). Nothing binds that reuse to a caller.
- **Worker:** language models run in the worker process of specs/0028. Its protocol (`anet-serve/src/worker/protocol.rs`) carries one `Complete` at a time, and `Stop` names no request.
- **Callers:** an authenticated caller is a `Session` with a `principal` and a `PrincipalKind` (`anet-trust/src/access/sessions.rs`). There is no grouping of principals.
- **Grammars:** the chat, Messages and Responses routes accept `json_object`, `json_schema` and tools (`api/bounds.rs`, `api/tools.rs`); callers cannot send a grammar of their own. The decision route (`decisions.rs`) and the explainer (`anet-pipeline/src/explainer.rs`) use grammars built by `anet-grammar`. All are GBNF, run by llama.cpp's grammar sampler.
- **Grammar order:** the chat routes put the grammar first in the chain, so it walks the whole vocabulary every token. The decision route and the explainer use top-k 20, top-p 0.95, temperature, then the grammar, then greedy. When none of the 20 candidates fits, greedy picks one anyway and accepting it throws inside llama.cpp, a C++ exception crossing an `extern "C"` call. Read, not reproduced.
- **Thinking:** the chat routes set no template variable when a grammar applies. `decisions.rs` and the explainer set `enable_thinking` false.
- **Schema keywords:** `anet-grammar/src/json.rs` ignores `minLength`, `maxLength`, `minimum`, `maximum`, `multipleOf`, `minProperties`, `maxProperties` and `uniqueItems`, drops keywords beside the first it matches, and turns `email`, `uri`, `uuid` and unknown formats into any string.
- **Build:** x86 builds are pinned to AVX2 with every instruction set above it off (`engine/.cargo/config.toml`).
- **llama.cpp version:** commit 5f55650 (2026-07-30).

### What llama.cpp at our pin offers (read, `llama.h`, `src/llama-kv-cache.cpp`)
- **Sequences:** several per context (`n_seq_max`). With `kv_unified` they share the context's cells.
- **Sharing a prefix:** `llama_memory_seq_cp` between sequences of one unified cache copies no data; it marks the same cells as belonging to both (`llama_kv_cache::seq_cp`, "no data copy is necessary"). `llama_memory_seq_rm` removes a range.
- **Our binding** (`engine/patches/llama-cpp-2`) exposes `with_n_seq_max`, `with_kv_unified`, `kv_cache_seq_cp`, `kv_cache_seq_rm`, `state_seq_get` and `state_seq_set`, the token array and sampler calls check-first sampling needs (`token_data_array`, `apply_sampler`, `selected_token`, `LlamaSampler::apply` and `accept`), wrappers for same-model draft heads (`speculative.rs`), and an optional llguidance sampler (`llguidance_sampler.rs`).
  - That sampler discards errors (`let _ = ctx.matcher.consume_token(..)`, line 108; `let _ = ctx.matcher.reset()`, line 132) and applies no mask when computing one fails (line 118), against AGENTS.md. It is not used.
- **llama.cpp's own server** samples with the chain without the grammar, checks the chosen token against the grammar, and builds the full mask only when that token is refused (`common/sampling.cpp`, `common_sampler_sample`).

### Measured, 2026-11-16 (Apple M4, CPU only, 4 threads, Qwen3 0.6B Q4_K_M, vocabulary 151,936, two runs each)

| Run | Prompt reading | Decode |
|---|---|---|
| anet, repack off (the floor default) | 139 to 142 t/s | 38 to 39 t/s |
| anet, repack on | 235 to 247 t/s | 40 to 43 t/s |
| anet, repack on, JSON grammar | 231 to 260 t/s | 14.1 to 14.3 t/s |
| llama-bench at the pin, flash attention on, depth 512 | 244 t/s | 42.6 t/s |

- **Wrapper cost:** our decode is within 10% of llama-bench at the same depth.
- **Grammar cost:** about 46 ms per token.
- **Run-to-run spread:** up to 12% between two runs of one setting (38 to 43).
- **Flash attention** in llama-bench at the pin: +29% prompt reading, +34% decode.
- **Depth:** decode falls from 67 tokens per second at depth 0 to 21 at depth 2,048. Attention dominates long contexts on a CPU.
- **llama.cpp head (ef6bc6f) against our pin:** equal at short depth. At depth 2,048 head decodes slower (16.7 against 21.2).
- **Thinking under a grammar:** Qwen3 with the template's default thinking answered the single token `{}` and stopped. With `enable_thinking` false it wrote the object.

### Reasoned
- **Check-first is exact for greedy answers:** the most likely token is kept only when the grammar accepts it, otherwise the most likely accepted token is taken, which is what masking first gives.
- **Check-first for sampled answers:** drawing from the model's distribution and redrawing from the masked distribution on refusal gives the masked distribution exactly when no truncating step (top-k, top-p) runs before the check. With one, the first draw truncates the model's own distribution, not the grammar's.
- **Draft tokens from a lookup are exact for greedy answers:** a draft token is kept only if it equals the token the model chooses at that position.

### Claimed
- llguidance computes a token mask in about 50 µs on average for a 128k vocabulary (its own figure, one AMD EPYC core).

### Not measured
- Whether several sequences decoded in one step on a CPU are faster in total than the same sequences in turn. The depth figures above say memory traffic, not arithmetic, bounds decode on this machine, so the gain may be small. MEA-1 measures it before SCH-3 is switched on anywhere.
- Whether an answer computed in a step shared with other sequences equals, token for token, its answer computed alone. MEA-2 measures it. Until it is shown equal, REP-1 keeps reproducible requests alone.

## Scope

In, as six steps in this order. Each step is implemented and verified before the next starts, and gets its own status log entry and evidence. A check that needs the x86 floor machine goes to TODO.md "Not yet verified" without holding the spec.

1. **Benchmark and grammar at plain speed:** `anet-coverage speed` (BEN), check-first sampling, the typed error for a dead grammar and the reasoning gate (GRD-1 to GRD-6), on today's grammar sampler.
2. **Engine loop and scheduler:** the two measurements (MEA), the `anet-engine` crate, the worker protocol, shared steps (SCH, REP).
3. **Prefix cache** per caller, in memory (PCH).
4. **Batched embeddings and flash attention** (KVM-1, KVM-2).
5. **llguidance** in place of the GBNF sampler for every grammar (GRD-7 to GRD-10).
6. **Speculation without a draft model** (SPD), then the repack default and the llama.cpp upgrade gate (KVM-3, KVM-4).

Out, each its own spec:
- **A disk tier for the prefix cache.** It puts prompt tokens on disk, which needs a retention rule under AGENTS.md section 7 and a key design of its own.
- **Site adapters** in the cache key and in shared steps. They arrive with the training loop.
- **Thread binding to cores.** The worker's threads run in the idle scheduling class (specs/0004); pinning them to cores the vendor's software is using would starve them while other cores sit free. It belongs with NUMA placement on larger CPU servers.
- **A quantized KV cache.** It changes answers, and is a memory feature, not a speed one.
- **The NVIDIA rack tier, the Intel tier (CPU, GPU and NPU through OpenVINO's generation library), larger CPU servers (one engine per NUMA node, signed builds per instruction set), routing between engines and prompt reading and decoding on separate machines.** Decided in scope for the product on 2026-11-16. Before either backend spec is written, a spike answers the question this spec's review raised: both candidate engines keep scheduling, the cache and sampling inside themselves and offer only a request-level interface, so driving them from this engine layer means building on their kernels beneath their own engines. The spike records what that costs for each against writing our own executor.
- **Traffic between machines.** It waits for mutual TLS between machines (paused in TODO.md).

## Requirements

### Benchmark (BEN)

| ID | Requirement |
|---|---|
| BEN-1 | WHEN `anet-coverage speed <gguf>... --out <dir> [--threads <n>] [--no-repack]` runs, it SHALL sign, import, verify and load each model as a site does and record per model and setting the median and range of 5 runs of: prompt-reading tokens per second at 512 and 2,048 tokens; decode tokens per second over 128 tokens at depths 0, 512 and 2,048, plain and under a JSON schema. |
| BEN-2 | The same command SHALL record aggregate decode tokens per second and time to first token at 1, 2 and 4 concurrent requests; time to first token for a 2,048-token prompt on a prefix-cache miss and on a hit; and the speculative acceptance rate and tokens per step on a prompt whose answer copies its input. A figure whose feature is not built yet is absent from the record, never zero. |
| BEN-3 | Every record SHALL name the threads, device, repack setting, flash attention setting, the CPU's instruction sets, operating system, architecture, engine commit and llama.cpp commit. |
| BEN-4 | The benchmark SHALL write no prompt or answer text. |

### Measurements that decide defaults (MEA)

| ID | Requirement |
|---|---|
| MEA-1 | The default sequence count of a model SHALL be greater than 1 on a device class (CPU, GPU offload) only where BEN-2 records aggregate decode at 4 concurrent requests at least 1.3 times that at 1. Elsewhere the default SHALL be 1, and requests take turns step by step (SCH-2 still holds). |
| MEA-2 | A test SHALL compare, on every benchmarked model at temperature 0, an answer computed in steps shared with three other requests against the same answer computed alone, and record whether they are equal token for token. |

### Structured output (GRD)

| ID | Requirement |
|---|---|
| GRD-1 | WHEN a request has a grammar, and its sampling chain either ends in a greedy step or has no truncating step (top-k, top-p, min-p), the engine SHALL select each token with the chain over the full logits, keep it if the grammar accepts it, and otherwise mask the full logits with the grammar, run the chain again and select from that. |
| GRD-11 | WHEN a request has a grammar and its chain has a truncating step and does not end in a greedy step, the engine SHALL mask the full logits with the grammar before the chain on every token, so the answer is drawn from the grammar's distribution exactly. |
| GRD-2 | The engine SHALL advance the grammar and the chain exactly once per kept token, and SHALL keep only tokens the grammar accepts. |
| GRD-3 | WHILE the chain's final step is greedy, a constrained answer SHALL equal, token for token, the answer with the mask applied before every step. |
| GRD-4 | IF the grammar accepts no token of the vocabulary, THEN the request SHALL end with a typed error naming the grammar as the cause, and no token SHALL be passed to the grammar. |
| GRD-5 | WHEN a request applies a grammar to a model whose template opens a thinking block, the grammar SHALL start after the block's end marker. WHERE the request sets `enable_thinking` false, the grammar starts with the first token. |
| GRD-6 | IF the answer reaches its token limit before the thinking block ends, THEN the request SHALL finish with the reason `length` and empty content, never with partial structured output. Thinking tokens count toward the limit. |
| GRD-12 | WHILE the grammar waits for a thinking block (GRD-5), the block's text SHALL NOT be part of the answer's content, and each of its tokens SHALL count toward usage. |
| GRD-13 | IF the model ends its answer inside the thinking block, THEN the request SHALL end with a typed error naming the thinking block as the cause, never with empty content reported as a finished answer. |
| GRD-7 | Every grammar the engine applies (JSON objects, JSON schemas, tool calls, decision answers, operator explanations) SHALL be run by llguidance, called from our own sampler code that propagates every error. The GBNF grammar sampler SHALL no longer be used. |
| GRD-8 | Compiled grammars SHALL be cached per model by a hash of the grammar source and compiled off the engine thread. A request SHALL wait only for its own grammar's compile. |
| GRD-9 | IF a JSON schema uses a keyword or format that llguidance does not enforce, THEN the request SHALL be refused as invalid, naming the keyword. No keyword SHALL be ignored. |
| GRD-10 | On every benchmarked model, decode under a JSON schema recorded by BEN-1 SHALL be at least 90% of plain decode at the same depth. |

### Engine loop and scheduler (SCH)

Memory is counted in context cells: one cell holds one token position of one model's context. A model's context has the cells its site setting gives it, and `anet-explain`'s memory estimator already reserves their bytes.

| ID | Requirement |
|---|---|
| SCH-1 | The engine SHALL run each loaded model's scheduling on one engine thread that owns its requests, cache and batches. |
| SCH-2 | The engine SHALL NOT hold any lock across models for longer than one step. |
| SCH-3 | WHILE several requests to one model are active and its sequence count is greater than 1, the engine SHALL compute them in the same steps, one sequence per request, up to the sequence count. |
| SCH-4 | Each step SHALL serve every decoding request first, then prompt chunks no longer than the prompt chunk limit, so a long prompt never holds back another request's next token by more than one chunk. |
| SCH-5 | The prompt chunk limit SHALL start at a site setting and, once 8 of the model's own steps have been timed, SHALL be set so a chunk at the current depth takes about as long as the first-timed chunk did. |
| SCH-6 | Waiting requests SHALL be admitted in this order: requests of the decision route and the explainer before others; then the longest cached prefix; then arrival. |
| SCH-7 | A request that has waited longer than the site's waiting limit SHALL be admitted before any request that arrived after it, whatever SCH-6 says. |
| SCH-8 | IF a model already has as many requests waiting as the site's `max_queue`, beyond those a free sequence is ready for, THEN a new request SHALL be refused as today, with 429 `queue_full`. |
| SCH-9 | A request SHALL be admitted only when the free cells, after evicting cache entries no request is using, hold its uncached prompt plus its output reserve (its token limit, or the site's output reserve if that is smaller). Admission either takes all of these cells or none. |
| SCH-10 | IF a decoding request needs a cell and none is free or evictable, THEN the engine SHALL suspend the most recently admitted request that is not of the decision route or the explainer, record the suspension, keep its computed prefix as a cache entry, and resume it from that prefix when cells are free. |
| SCH-11 | WHEN a request is cancelled or its caller disconnects, the engine SHALL stop computing it within one step and free its sequence. |
| SCH-12 | IF one request fails, THEN that request alone SHALL end with its error, and every other request and the process SHALL continue. |
| SCH-13 | The worker protocol SHALL carry the request's number on every completion, token, stop and result packet, the engine's settings on a load and the request's owner on a completion, under a new protocol version that the hello exchange checks. |
| SCH-14 | WHEN an answer ends because no context cell could be freed for its next token, the caller SHALL be told so: the finish reason is `length`. |

### Reproducible requests (REP)

| ID | Requirement |
|---|---|
| REP-1 | A request that asks for a fresh context, as the service's explainer for the decision route does, SHALL be computed only in steps that hold no other request, and SHALL start from no cached prefix. |
| REP-2 | Every explanation record SHALL name the model digest, the sampler's seed, and whether a cached prefix and speculation were used for its text. The engine release is the one the security log's `serve_started` record names for the run. |
| REP-3 | A request computed alone that is allowed a cached prefix SHALL answer, token for token at temperature 0, as it does with the cache empty. |

### Prefix cache (PCH)

| ID | Requirement |
|---|---|
| PCH-1 | The engine SHALL keep, per model, the cached sequences of positions in parking sequences of the model's context, find for every new prompt its longest cached prefix by comparing positions exactly, up to the point where the sequences part, and start the prompt from it by sharing that prefix's cells with the request's sequence. |
| PCH-2 | Every cached sequence SHALL belong to the principal whose request computed it, and SHALL be found only by requests of that same principal on that same model digest. |
| PCH-3 | A cached prefix SHALL be reused only where its stored tokens, and the digest of every media item among them, equal the new prompt's. |
| PCH-4 | Eviction SHALL remove entries no request is using, least recently used first, and within an entry the answer's tokens before the prompt's. |
| PCH-5 | WHERE a model's memory cannot be cut at an arbitrary position (a sliding-window model without the full window kept, a recurrent model), the cache SHALL reuse a prefix only up to a position it can restore exactly, and otherwise read the prompt anew. |
| PCH-6 | The cache SHALL live in the model's context cells and in memory only. It SHALL add no memory beyond what the model's reservation already counts. |
| PCH-7 | Usage SHALL report the reused tokens as cached tokens on the chat, Messages, Responses and decision routes. |
| PCH-8 | WHEN a principal is disabled or removed, or a model is unloaded, the engine SHALL drop that principal's or that model's cache entries. |
| PCH-9 | On every benchmarked model, the time to first token BEN-2 records for a 2,048-token prompt on a cache hit SHALL be no more than 25% of the time on a miss. |
| PCH-10 | WHEN the cache has no free parking sequence, a principal's new entry SHALL replace that principal's own least recently used entry where it has one, so one principal cannot push another's cached prefixes out. |

### Speculation without a draft model (SPD)

| ID | Requirement |
|---|---|
| SPD-1 | The engine SHALL propose draft tokens from the longest earlier occurrence of the answer's last tokens in the request's own context, preferring the most recent among equally long matches. |
| SPD-2 | Drafts SHALL be verified in one step with the model. A greedy answer SHALL keep a draft token only if it equals the model's choice at that position. A sampled answer SHALL keep a draft token with the model's probability for it and otherwise draw from the model's remaining distribution, so the answer's distribution is unchanged. |
| SPD-3 | Draft length SHALL adapt per model from the measured acceptance rate and the measured cost of a longer step, and SHALL be zero while speculation does not pay. |
| SPD-4 | Rejected draft tokens SHALL be removed from the context and rolled back in the grammar before the next step. |
| SPD-5 | A greedy answer with speculation SHALL equal, token for token, the answer without it. |

### Kernels and settings (KVM)

| ID | Requirement |
|---|---|
| KVM-1 | Embeddings SHALL be computed several inputs per step, one sequence each, within the embedding context, without holding any lock across models for longer than one step. |
| KVM-2 | Flash attention SHALL be set explicitly per device class, on where BEN-1 records it faster, and the setting SHALL appear in the loaded model's facts. |
| KVM-3 | The llama.cpp pin SHALL move for speed only when, on the x86 floor machine, no BEN-1 figure of the candidate is slower than the pin's by more than 5% of the median and outside the range of the pin's 5 runs. The development Mac's figures SHALL be recorded beside them and do not decide. Every move SHALL carry our patches. |
| KVM-4 | WHEN the pin moves to fix a security defect, KVM-3's speed condition does not apply, and the BEN-1 figures before and after SHALL be recorded in the release's change report. |
| KVM-5 | The default between weight repacking and, where the pin has them, repack-free kernels SHALL be the setting with the higher BEN-1 prompt-reading speed on the x86 floor machine that still fits the floor's memory budget. Until that run exists the default stays as it is today. |

### Security (ESC)

| ID | Requirement |
|---|---|
| ESC-1 | `security/threat-model.md` SHALL cover the prefix cache (what one principal can learn about another's prompts from timing, which PCH-2 answers), the shared steps (what timing reveals about other requests' load), and schemas from callers reaching llguidance. |
| ESC-2 | The path from a caller's JSON schema to a compiled grammar SHALL have a fuzz target that runs with the other fuzz targets. |
| ESC-3 | llguidance SHALL be built with its default features off and with no feature that downloads a tokenizer or opens a connection, and SHALL appear in the SBOM. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| BEN-1 to BEN-4 | Run `anet-coverage speed` on the test model on the development Mac after each step. Check the record's fields, that absent features give absent figures, and that the output directory holds no prompt or answer text (the COV-10 check of specs/0021). The x86 floor run goes to TODO.md. | 2026-11-17, development Mac (M4 CPU, 4 threads, Qwen3 0.6B Q4_K_M), engine commit c8647a3, `results/speed.md`: every BEN-1, BEN-2 and BEN-3 figure is recorded for repack on and off, with no figure marked not measured; the llama.cpp commit is given as the locked binding version (`llama-cpp-sys-2 0.1.154`, commit 5f55650). BEN-4: a search of the results for the prompt texts finds nothing. Owed: the x86 floor run (TODO.md) |
| MEA-1 | The BEN-2 record on the development Mac (CPU, and Metal offload) decides those defaults. x86 goes to TODO.md, default 1 until then. | 2026-11-17, development Mac (M4 CPU, 4 threads, Qwen3 0.6B Q4_K_M), engine commit c8647a3, `results/speed.md`, through the engine thread: repack on, 98.6 tokens per second with 1 request, 114.4 with 2, 133.2 with 4, so 1.35 times at 4; repack off, 76.9, 91.6 and 97.3, so 1.27 times. Earlier runs gave 1.68 and 1.19. On the context directly: 1.42 and 1.32 times. The bound of 1.3 is met with repack on and not with repack off, so `sequences_per_model` stays 1 by default and may be raised on this machine with repack on. Owed: at depth, Metal offload, x86 (TODO.md) |
| MEA-2 | The named test on the test models. Its result is written here and decides whether the reviewer may later relax REP-1. | 2026-11-16: with repack on, a sequence's 128 greedy tokens were **not** the same alone and in steps shared with three others; with repack off they were. Through the engine thread, `an_exact_request_answers_the_same_alone_and_among_other_requests` reports the standard-class result and requires the exact-class one. REP-1 is needed |
| GRD-1, GRD-2 | `anet-explain` tests on the test model: a JSON answer parses; a counting wrapper sees one grammar advance per kept token; a grammar that refuses the model's first choice takes the mask path. | 2026-11-16: `constrained_answer_tests` in `anet-explain`, 10 passed on the test model: `json_answer_parses_and_advances_the_grammar_once_per_token`, `refused_first_choice_is_replaced_from_the_masked_vocabulary`, `two_grammar_steps_are_refused` |
| GRD-3 | Temperature 0, three prompts, JSON and explanation grammars: equal to a mask-first chain built in the test. | 2026-11-16: `greedy_check_first_answers_equal_mask_first_answers`, three prompts, the JSON grammar and a sentence grammar of the explanation grammar's shape, passed |
| GRD-11 | A unit test builds a sampled chain with top-k and a grammar and finds the grammar applied before the chain on every token; the answer validates. | 2026-11-16: `sampled_chain_with_a_truncating_step_masks_before_every_token` and `grammar_order_is_check_first_only_where_it_is_exact` passed |
| GRD-4 | A grammar that accepts nothing after its first token ends with the typed error and the process stays up. The explanation grammar at its length limit no longer reaches the throw. | 2026-11-16: `dead_grammar_ends_the_answer_with_a_typed_failure_and_the_worker_stays_up` passed, with a constraint that refuses every token. A grammar written as text could not be made to die on this model: its byte-level vocabulary always offers some token, so the explanation grammar's old throw came from top-k running before the grammar, which no longer happens (`grammar_order_is_check_first_only_where_it_is_exact`) |
| GRD-5, GRD-6 | `anet-serve` tests: Qwen3 with default thinking answers a `json_object` request with a non-empty object after its thinking block. A token limit inside the thinking block gives `length` and empty content. | 2026-11-16: `anet-serve --test model`, 19 passed, with `a_thinking_model_answers_a_json_object_after_its_thinking_block` and `a_token_limit_inside_the_thinking_block_is_length_with_empty_content`; engine tests `thinking_model_answers_json_after_its_thinking_block`, `token_limit_inside_the_thinking_block_gives_empty_content` and `thinking_gate_follows_the_generation_prompt` |
| GRD-12 | The thinking tests under GRD-5: content holds no thinking text, and `completion_tokens` equals the token limit when the limit falls inside the block. | 2026-11-16: passed with the GRD-5 and GRD-6 tests |
| GRD-13 | A unit test of the failure path. | Owed: the failure is raised where the end token arrives inside the block, but no test model ends its answer there, so the path is read, not run |
| GRD-7 to GRD-9 | Tests: every grammar kind validates its answer under llguidance. A sampler error injected in a test reaches the caller. The second request with the same schema compiles nothing. Each keyword in the "Schema keywords" list of Context is either enforced (a violating answer cannot be produced) or refused by name. | 2026-11-16 and 2026-11-17: every grammar runs through llguidance 1.9.1 (`anet-explain/src/grammar_engine.rs`); llama.cpp's grammar sampler is no longer called. `grammar_engine` tests, 4 passed: the keywords the old converter ignored are accepted for enforcement, `uniqueItems` and an unknown format are refused by name, a schema that brings the grammar engine's own options is refused, and `a_schema_is_compiled_once_per_model`. `an_error_of_the_grammar_engine_reaches_the_caller` passed. `anet-serve --test model` 21 passed (JSON schema, tool calls, the thinking gate), `--test decisions` 1 and `anet-pipeline` explainer 5 with the explanation grammar in the new format. A new grammar is compiled on its own thread while the engine keeps stepping, which is read, not timed |
| GRD-10 | The BEN-1 record after step 1, and again after step 5. | 2026-11-17, development Mac (M4 CPU, 4 threads, Qwen3 0.6B Q4_K_M), engine commit c8647a3, `results/speed.md`, after step 5: with repack on, schema decode is 99%, 98% and 101% of plain at depths 0, 512 and 2,048. With repack off it is 96%, 111% and 89%; the last is one percentage point under the bound, on figures whose two columns differ by more than that between runs (the evening run gave 99%, 99% and 112%). Met with repack on; within the measurement's spread of the bound with repack off. Owed: x86 |
| SCH-1 to SCH-5 | Scheduler unit tests over a simulated backend: step contents, chunk limits and the fitted chunk length. On the test model: two models generate at once; a 2,048-token prompt arriving mid-answer delays the other answer's next token by no more than one chunk's time. | 2026-11-16 and 2026-11-17: `anet-engine` tests over a simulated runtime (step contents, chunk limits, the fitted chunk length, a request alone reading in larger chunks). On the test model through the engine thread: `four_requests_are_answered_together` and `two_engines_generate_at_once`; through the service: `four_requests_at_once_are_all_answered`. Owed: the delay a long prompt causes another answer and the chunk timing, measured on a real model. Known gap: the single-conversation worker that `anet-pipeline`'s in-process explainer and `anet-coverage` use still holds the lock for a whole answer (TODO.md) |
| SCH-6 to SCH-10 | Unit tests over the simulated backend: admission order, the waiting limit overriding it, the queue refusal, all-or-nothing admission, the suspension order and its record. Then on the test model, a context too small for two answers: the later one is suspended and finishes complete. | 2026-11-16: `anet-engine` scheduler tests, 21 passed, over a simulated runtime. On the test model: `a_request_suspended_for_cells_is_resumed_and_finishes` (a context too small for two answers; the later one is suspended and finishes complete), `a_request_beyond_the_waiting_limit_is_refused_as_queue_full`, and through the service `a_request_beyond_the_queue_is_refused_as_queue_full` and `a_full_queue_of_the_models_engine_is_429` |
| SCH-11, SCH-12 | A dropped connection frees its sequence within one step. A request whose grammar is dead ends alone while another finishes. | 2026-11-16: `a_cancelled_request_frees_the_only_sequence_for_the_next` on the test model; the scheduler tests `a_cancelled_request_frees_its_sequence_in_the_next_step` and `a_cancelled_waiting_request_never_runs`. A failing request ends alone: `dead_grammar_ends_the_answer_with_a_typed_failure_and_the_worker_stays_up` on the single-conversation worker. Owed: the same failure through the engine thread beside another request |
| SCH-13 | Protocol tests and the existing protocol fuzz target on the new version. A worker of the old version is refused at hello. | 2026-11-16 and 2026-11-17: protocol version 4. `anet-serve --test worker`, 10 passed, with versions 1 to 3 and 5 refused at hello and `both_engines_give_the_same_answer`. The protocol fuzz target ran 725,356 inputs in 61 s on version 4 without a finding |
| SCH-14 | A request that fills the context alone ends as told. | 2026-11-16: `a_request_that_fills_the_context_alone_ends_at_the_context_limit` on the test model; the service maps it to `length`. Owed: a service-level test |
| REP-1 to REP-3 | A test observes the steps of a decision request among chat requests and finds it alone in each. Records carry the new fields. Cached and uncached decision answers are equal on the test model. | 2026-11-16: `an_exact_request_answers_the_same_alone_and_among_other_requests`, `a_request_for_a_fresh_context_starts_from_no_cached_prefix` and `an_exact_request_answers_the_same_from_a_cached_prefix_as_from_none` on the test model; the scheduler test `an_exact_request_is_alone_in_each_of_its_steps_and_takes_turns_with_the_rest`. Explanation records carry the seed, cached-prefix and speculation facts (`anet-records` 12 passed, `anet-pipeline` 15 passed, `anet-serve --test decisions` 1 passed), and the service's explainer fails an explanation whose prompt came from a cached prefix |
| PCH-1 to PCH-4 | On the test model: two principals alternating with different system prompts both report cached tokens on their second requests. The same text from another principal reports zero. A prompt differing in one media item reuses nothing past it. Eviction order in a unit test. | 2026-11-16: on the test model, `two_principals_taking_turns_both_keep_their_cached_prefix`, `the_same_prompt_from_another_principal_reuses_nothing`, `a_grown_conversation_starts_from_the_earlier_turns`; `anet-engine` `prefix_cache` tests, 8 passed (longest prefix at the exact point, another owner finds nothing, eviction order with the answer before the prompt); the service's `the_prefix_is_reused_for_repeated_and_grown_conversations` still passes. Owed: a prompt that differs in one media item |
| PCH-10 | A unit test fills the cache from one principal and looks for another's entry. | 2026-11-16: `a_principal_that_fills_the_cache_replaces_its_own_entry_not_anothers` passed |
| PCH-5 | A sliding-window model (Gemma 3) answers the same from a cached prefix as from none. | Owed: a model with recurrent layers gets no parking sequences, so nothing is cached for it, which is read, not run; the sliding-window run on Gemma 3 is not done |
| PCH-6 to PCH-8 | The estimator's reservation is unchanged with the cache full. Usage fields on the four routes. Disabling a principal drops its entries. | 2026-11-16: llama.cpp's log shows the cache memory unchanged by the number of sequences (448 MiB for 4,096 cells with 1 and with 4); the load plan and the listing estimate count the extra output rows (`the_listing_estimates_what_a_load_reserves`, and the worker's reservation within the service's plan). Usage reports cached tokens on the chat and Responses routes (existing tests pass). PCH-8: the cache ends with the model's engine, and `a_forgotten_principal_has_nothing_cached` shows the engine dropping a principal's entries, but nothing calls it yet when a principal is disabled or removed, because the access store does not tell the running service (TODO.md) |
| PCH-9 | The BEN-2 record on the development Mac. x86 goes to TODO.md. | 2026-11-17, development Mac (M4 CPU, 4 threads, Qwen3 0.6B Q4_K_M), engine commit c8647a3, `results/speed.md`: for a 1,822-token prompt the first token came 9.56 s after a miss and 0.21 s after a hit with repack on (2.2%), and 11.70 s against 0.19 s with repack off (1.6%); 1,807 of the 1,822 tokens came from the cache. Owed: x86 |
| SPD-1 to SPD-5 | Tests: greedy answers are identical with speculation on and off, plain and under a grammar. Acceptance is above zero on an answer that copies its input. Draft length falls to zero on a prompt with nothing to copy. The context and grammar after a rejection equal those of a run without the draft. | 2026-11-16 and 2026-11-17: `anet-engine` `draft` tests, 8 passed (the longest and most recent earlier occurrence; the draft length grows with acceptance, falls to zero where drafts are refused or longer steps cost too much, and probes now and then); scheduler tests for the draft budget, 3 passed. On the test model: `an_answer_that_copies_its_input_has_drafts_accepted`, `little_is_drafted_where_the_answer_copies_nothing`, and `a_drafted_answer_is_the_models_own_choice_plain_and_under_a_grammar`, in which the drafted and undrafted greedy answers were equal, plain and under a JSON grammar. development Mac (M4 CPU, 4 threads, Qwen3 0.6B Q4_K_M), engine commit c8647a3, `results/speed.md`: a copying answer decodes at 79.0 tokens per second without drafts and 124.2 with them (87% of drafts accepted, 3.27 tokens a turn) with repack on, and at 86.9 against 90.3 (88%, 1.34 a turn) with repack off, where the tuner keeps drafts short because a longer step costs more. SPD-5's equality is measured, not proved: a step that verifies drafts decodes several tokens together, which can round differently from one at a time |
| KVM-1 | 32 embeddings in one call match 32 single calls within 1e-4 and take less time. | 2026-11-16: `inputs_embedded_together_match_inputs_embedded_alone_and_take_less_time` on bge-small-en-v1.5 q8_0: 32 inputs took 0.041 s in one call against 0.060 s one by one. The vectors are not within 1e-4: a batch of eight sequences rounds differently from one, and the lowest cosine between the two was 0.99988 (largest component difference 0.0024), so the test requires a cosine of 0.9995. `an_inputs_vector_does_not_depend_on_its_companions` shows the difference is not one input reading another: a vector is the same beside seven copies of itself and beside seven unrelated inputs. The service and the worker send a call's inputs in one message (`anet-serve --test embeddings`, 4 passed alone) |
| KVM-2 | The setting appears in the loaded facts, and matches the BEN-1 record that chose it. | 2026-11-16: flash attention is switched on for CPU contexts, on the llama-bench measurement in Context, and the `model_loaded` record and the benchmark record name the setting. Owed: the same comparison through `anet-coverage speed`, and a GPU measurement; until then a GPU context keeps llama.cpp's own choice, which the record states as such |
| KVM-3 to KVM-5 | BEN-1 on the x86 floor machine, pin against candidate, repack on and off. | Owed (x86, TODO.md) |
| ESC-1 to ESC-3 | Threat model updated and reviewed. The fuzz target runs. `cargo deny` and the SBOM list llguidance with the features named. `cargo test --workspace` with every test setting in place (specs/0017), since the workspace gains a crate and a dependency. | 2026-11-17: `security/threat-model.md` has a section for the engine thread, shared steps and the prefix cache, and three new gaps; it awaits the owner's review. The fuzz target `json_schema_grammar` (`anet-serve/fuzz`) ran 122,054 inputs in 121 s without a finding. llguidance is built with default features off and `lark` only; `cargo deny check bans licenses sources` passed. `cargo test --workspace --no-fail-fast` with every test setting: 707 passed, 0 failed, 13 ignored. Owed: a check that an unsigned kernel or tuning bundle is refused, which belongs to the later tiers and has nothing to test here |

## Design

- **Shape:** `anet-engine` holds the scheduler, the prefix tree, the constraint driver, speculation and their records, with no llama.cpp types in it. It drives a backend through one trait: run a step given a list of (sequence, tokens, positions, wants logits); read a row's logits; share, remove or cut a sequence's cells. `anet-explain` implements the trait on a llama.cpp context with a unified cache. A simulated implementation in the tests lets every scheduling rule be checked without a model. The trait exists for those tests and for this backend; later tiers are not promised to fit it (Scope).
- **Where it runs:** inside the worker process of specs/0028, and in process for `InProcessRuntime`. The service keeps authentication, bounds and the queue refusal, and sends the principal and the route class with each request. `anet-serve/src/scheduler.rs` goes away: ordering moves to the engine thread, which is the only place that knows the cache.
- **Threads:** one engine thread per model plans a step, hands it to the model's context, and reads results. Grammar compiles and masks run on a small pool. Models take turns on the device step by step instead of generation by generation, which is what replaces `GLOBAL_INFERENCE_LOCK`.
- **Cells:** the cache is not a second store. Cached prefixes are cells of the model's own context held by parking sequences, and starting a request from one shares those cells without copying. So the floor pays nothing extra for the cache: a context with room left over caches, a full one evicts.
- **Floor behaviour:** on the 4-core, 2 GB floor the context is small, the sequence count is 1 unless MEA-1 says otherwise, and the gains are the grammar speed, the per-caller cache within the cells the site already gave the model, speculation, and batched embeddings.
- **Site settings:** `sequences_per_model` (default 1, raised where MEA-1 allows), `cached_prefixes_per_model` (4), `waiting_limit_seconds` (30), `output_reserve_tokens` (512) and `prompt_chunk_tokens` (256), beside the existing `max_queue` and `context_tokens`. A model's context has one sequence per request it computes at once and one parking sequence per cached prefix.
- **The cache index:** the cached sequences are at most as many as the parking sequences, so the longest cached prefix is found by comparing a prompt with each, position by position. A tree over them would find the same prefix and add nothing at that size. A position is a token or one position of a medium named by its SHA-256.
- **Constraint driver:** one interface (does the grammar accept this token, mask the logits, advance, roll back) with two implementations over the life of this spec: llama.cpp's grammar sampler in step 1, llguidance from step 5. Check-first stays with llguidance, since checking one token is cheaper than any mask. Rollback is needed only by speculation, which comes after llguidance.
- **The thinking block:** a model has one when its vocabulary holds `<think>` and `</think>` each as a single token. The engine reads where an answer starts from the generation prompt alone (the tokens after the last control token): after an opening marker the answer is inside the block; after a closing marker, or when the request set `enable_thinking` false, the grammar applies at once; otherwise the answer may open the block with its first token. Marker text inside a message cannot move this. A model that marks its reasoning another way is treated as having no thinking block, and the grammar applies from its first token as before.
- **Grammars:** `anet-grammar` and its macro keep their builder interface and emit llguidance's grammar format instead of GBNF. JSON schemas go to llguidance's own schema compiler, which removes `json.rs`'s converter and its ignored keywords.
- **Trade-offs made on purpose:**
  - *Reproducible requests run alone (REP-1).* An operator's explanation and a decision are slower under load than they could be, in exchange for an answer that does not depend on who else was asking.
  - *The cache is per principal, not per site (PCH-2).* Two applications with the same system prompt each read it once. In exchange, no caller can learn from timing what another sent.
  - *Speculation draws only on the request's own context.* An index of earlier answers would find more to copy, and would let one request's speed depend on another's answer.
- **Alternatives:**
  - *Keep GBNF and only add check-first.* Closes the measured gap, but leaves the ignored schema keywords and a grammar engine with no rollback for speculation.
  - *llguidance first, check-first never.* One step fewer. Not chosen: step 1 needs no new dependency and removes the largest measured loss at once.
  - *A llama.cpp fork with faster CPU kernels.* Not chosen: its API lacks functions our binding uses, it supports fewer model architectures, and its model parsing is less tested. It is a yardstick only.
  - *Shifting cached cells to reuse a prompt's middle.* Not chosen: answers differ from a fresh run.
  - *Saving and restoring sequence state as the cache.* Works across contexts, but copies the whole state on every hit. Sharing cells copies nothing.
- **Reversible:** the sequence count, the cache, speculation and flash attention are settings that return today's behaviour when set to 1 or off. The constraint driver can go back to the grammar sampler. The protocol version cannot go back without a release.

## Risks and open questions

- **Decided, 2026-11-16 (delegated by the reviewer, the strictest option that can be verified in each case):**
  - *Reproducible requests.* REP-1 stays whatever MEA-2 shows. A measurement on some models cannot prove equality on every model a site may load. MEA-2 is still run and recorded.
  - *Cache owner.* The principal (PCH-2). A wider owner would need a grouping the access model does not have, and would let callers time each other.
  - *Sampled answers.* Check-first is used only where it is exact (GRD-1). A sampled chain with a truncating step masks first (GRD-11) and stays at today's speed.
  - *Defaults.* Waiting limit 30 seconds (SCH-7), output reserve 512 cells (SCH-9), starting prompt chunk limit 256 tokens (SCH-5), MEA-1's factor 1.3 and PCH-9's share 25%. Each is a site setting or a recorded threshold, and changes with a status log entry when a measurement says so.
- **Unverified:**
  - Settled in step 5: llguidance enforces every keyword in the "Schema keywords" list but `uniqueItems`, which is refused by name, and its grammar format expresses the explanation grammar's bounded repetition.
  - The cost of `llama_memory_seq_rm` on a partial range for hybrid models (PCH-5).
  - The 5% threshold of KVM-3 against the x86 machine's own run-to-run spread, which is not yet measured.
- **Other reasoning formats.** Only the `<think>` marker pair is recognised (Design). A model with another reasoning format gets the grammar from its first token, which is today's behaviour and gave `{}` on Qwen3. Recorded in TODO.md.
- **Figures drift between runs of the benchmark.** Two runs of the same setting an hour apart gave decode at depth 0 of 108 and 122 tokens per second and prompt reading of 360 and 411, a spread of 13%, wider than the range of the 5 runs inside either. KVM-3 compares a pin and a candidate, so both must be measured in one sitting, alternating, and the gate's threshold checked against this spread.
- **For the owner: the grammar builder.** `anet-grammar`'s builder, composer and macro still emit GBNF, which the engine no longer runs, and nothing in the workspace calls them or its schema converter any more. They are left as they were. Port them to the new grammar format, or remove the crate?
- **The engine thread is about 10% slower than the single-conversation worker for one request** (63 against 70 tokens per second in the same run, depth 0). Not investigated.
- **Cached prefixes are not free in time.** They live in the model's context, and llama.cpp's attention runs over every cell in use, masked or not, so parked prefixes slow every step. Seen, not isolated: a 1,822-token miss reads at about 190 tokens per second through the engine with two prefixes parked, against 261 for the single-conversation worker with an empty context, and one request decodes at 98.6 against 114.3. The Design's claim that the floor pays nothing for the cache holds for memory only. To do: measure it on its own, and bound the cached cells by what they cost.
- **Shared steps may not pay on CPUs.** If MEA-1 keeps the default at 1 everywhere measured, steps 2 and 3 still remove the global lock and the cross-caller cache eviction, and the shared-step code stays for GPU offload.
- **Size.** This is six steps. If a step shows the spec is wrong, the spec is corrected and approved again before the step continues.

## Status log

- 2026-11-16: Draft, from the inference review and the measurements in Context. Supersedes the specs/0062 draft.
- 2026-11-16: Rewritten after review as the llama.cpp tier only. The review found that the backend interface did not fit the two engines named for the other tiers, that the upgrade gate contradicted the measurements, that verification asserted answers equal where the risks said they might differ, that the cache owner did not exist in the access model, and that one spec for four tiers could reach Implemented with most of it never run. The other tiers move to later specs behind a spike. The disk tier, thread binding, adapters and the quantized KV cache are out.
- 2026-11-16: Approved by Ibrahim Rayamah, who delegated the open decisions ("make the decisions and start"). The decisions are recorded under Risks and open questions. GRD-11 added for sampled chains with a truncating step.
- 2026-11-16: Step 1 implemented (BEN-1, BEN-3, BEN-4, GRD-1 to GRD-6, GRD-11). GRD-12 and GRD-13 added under the same delegation, because holding the grammar back for a thinking block left open what happens to the block's text and to a model that never leaves it. Suites run on the development Mac with the test model: `anet-explain` 66 passed with `ANET_TEST_EMBEDDING_MODEL` set for the embed tests; `anet-serve` model 19, worker 10, decisions 1, embeddings 4, lib 60; `anet-pipeline` explainer 5, pipeline 10; `anet-cli` cli 1; clippy with `-D warnings` on the four touched crates. Not run: the stub-engine `service` suite, which the change does not reach, and the Windows lint (TODO.md).
- 2026-11-16: The benchmark's figures are higher than the throwaway harness figures in Context (decode at depth 512: 54 against 38 to 43; prompt reading with repack on: 360 against 235 to 247). Not investigated; the recorded tool's figures are the baseline from here on.
- 2026-11-16: Step 2 started. `anet-explain/src/shared_steps.rs` is the llama.cpp context for several sequences in one step with a unified cache; llama.cpp's own log confirms the memory plan (448 MiB of cache for 4,096 cells with 4 sequences, the same as with 1, and the same compute buffer). First MEA-1 and MEA-2 figures are in the Verification table: shared steps give 1.66 times the aggregate decode at 4 sequences on the M4, and they change greedy answers.
- 2026-11-16: Step 2, second part: the `anet-engine` crate holds the scheduler (SCH-3 to SCH-12 and REP-1 as a state machine that plans steps and counts cells) and the prompt chunk sizer (SCH-5), tested over a simulated runtime, 17 tests. Not yet done in step 2: the engine thread that runs the scheduler's plans on the shared-step context with a token selector per request, the worker protocol with request identifiers (SCH-13), the service routes on top of it, the record fields (REP-2), and the removal of `scheduler.rs` and the global lock from the chat path. Until then requests are still served one at a time by the chat worker of step 1.
- 2026-11-16: Step 2 done but for the items its evidence rows name as owed, and step 3 done but for PCH-5's run and PCH-8's trigger. The service and its worker process now serve language models through the engine thread (`anet-explain` `engine_loop`, `engine_thread`, `engine_keeper`, `engine_request`; `anet-engine` scheduler and prefix cache). Changes to requirements, under the same delegation, each because the work showed the first wording wrong or incomplete: SCH-8 (a request a free sequence is ready for does not count as waiting), SCH-13 (the packets already carried request numbers), SCH-14 added, REP-1 (the reproducible requests are those that ask for a fresh context, and they start from no cached prefix, as specs/0023 VEN-8 already required), REP-2 (the record a language model produces is the explanation record), REP-3, PCH-1 (an index over the parking sequences, not a tree), PCH-10 added. `anet-serve/src/scheduler.rs` stays for the models an engine thread does not serve.
- 2026-11-16: Step 4 done: an embedding context has eight sequences and a call's inputs are decoded together, through the service and the worker; flash attention is explicit for the CPU and recorded. KVM-1's bound of 1e-4 between batched and single vectors was a guess and is wrong; the measured cosine is in the evidence row.
- 2026-11-16: Step 5 done but for the two tests its row names. A JSON answer's whitespace is bounded (nothing, a space, or a newline with up to 20 spaces or tabs), because llguidance's default lets a model fill its answer with newlines, which the first run did. A schema may not carry llguidance's own options key, one of which switches enforcement off. A request's grammar is found by `SamplerConfig::grammar_source`; the sampler's grammar step now holds a schema or a grammar text, not GBNF.
- 2026-11-16: Defect found by the benchmark and fixed: the prompt chunk sizer aimed at the time of the first step it timed, and when that step read a short prompt every later chunk shrank to 16 tokens, so a 1,822-token prompt was read at about 97 tokens per second. It now aims at the time of a starting-limit chunk in an empty context on the fitted line (`a_short_first_step_does_not_shrink_later_chunks`). The benchmark figures in `results/` were taken before the fix.
- 2026-11-16: The benchmark run of this evening is slower throughout than the afternoon's (plain decode at depth 0: 70 against 108 to 122 tokens per second), on the same code path. Only ratios within one run are used above.
- 2026-11-16: Step 6 done: drafts from the request's own context, verified in one step (`anet-engine/src/draft.rs`, `anet-explain/src/engine_steps.rs`). SPD-4 holds without a rollback: the token selector advances by the model's choices only, so a refused draft was never given to the grammar, and its cells are removed. Reproducible requests are never drafted, so an explanation record's `speculation_used: false` is true. Site setting `draft_tokens`, 8 by default.
- 2026-11-17: A request that is alone in the model reads its prompt in chunks of the runtime's micro-batch, since the short chunks of SCH-4 protect other requests' tokens and there are none. This brought a 1,822-token miss from 14.5 s to 9.6 s.
- 2026-11-17: Where the spec stands. Every step is built, and every check that the development Mac can run has run, but for these, which keep the spec at Approved: PCH-8's trigger (nothing drops a principal's cached prefixes when the principal is disabled or removed), PCH-5's run on a sliding-window model, a prompt that differs in one media item (PCH-3), a service-level test of SCH-14, a unit test of GRD-13's path, and the two timing checks of SCH-4 and SCH-5 on a real model. Waiting for another machine, and so not holding the spec: every x86 floor figure (BEN, MEA-1, GRD-10, PCH-9, KVM-3 to KVM-5), Metal offload, the Windows lint. For the owner: the threat model review, and whether `anet-grammar` is ported or removed.
