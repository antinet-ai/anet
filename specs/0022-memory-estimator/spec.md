# 0022 An exact memory estimate in place of the flat reservation

| Field | Value |
|---|---|
| Status | Approved |
| Implements | AGENTS.md section 2 (cap the engine's CPU and memory so it can never slow the vendor's software) with a reservation that is exact instead of a guess; specs/0004 CAP-3 and CAP-4 (the model and context reservations) and specs/0012, whose factor of two this spec replaces; specs/0021 finding 1 |
| Affects | `anet-explain` (`memory.rs`, `llm.rs`: the estimator and the reservation), a new GGUF header reader with a fuzz target (`anet-explain/src/gguf.rs`, `fuzz/`), `anet-host` (CPU feature detection for the repack set), `anet-trust` (`ServeSettings`: repack on or off), `anet-coverage` (a check of the estimate against llama.cpp's own accounting), specs/0004 (CAP-3, CAP-4 withdrawn and replaced), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-06 ("Approve and build"; choices delegated under the strictest-verifiable rule) |

## Problem and outcome

A site's machine has a fixed amount of memory for the engine, about 2 GiB on the floor, and the vendor's software must never be slowed by the engine growing past it. Today the engine claims twice a model file's size plus a context estimate before it loads, a rule set on one model in specs/0004. Measured on ten models in specs/0021 against llama.cpp's own accounting, that claim is 5 to 24 percent above what the load takes, so a model that would fit is refused, and nothing says by how much, or why. A vendor who asks "will this model run on this machine" gets a number nobody can derive.

The outcome: the engine computes, before loading and without allocating, what a model will take from the GGUF file's own header and the machine's CPU, reserves that with a stated margin, and the coverage tool proves on every model it records that the estimate covers llama.cpp's allocations and stays within the margin. A site can read the estimate from the records and from the service, and a vendor can size a machine from it.

## Intent

Reserve what the load will take, derived from the file and the CPU, with a margin the records justify, and never again a factor.

## Context

Every fact names its source. Read on 2026-11-06 unless marked otherwise.

### What the memory is made of, from llama.cpp's source

Read from llama.cpp at commit cd959ba (2026-11-04) and from the copy our bindings pin, commit 5f55650 (2026-07-30); the two agree on everything below unless marked.

- **Weights are exact from the header.** `llama_model_size` is the sum of `ggml_nbytes` over every tensor the GGUF lists (`src/llama-model-loader.cpp:596-597`). `ggml_nbytes` of a contiguous tensor is `ggml_row_size(type, ne0) × ne1 × ne2 × ne3`, and `ggml_row_size = type_size × ne / block_size` (`ggml/src/ggml.c:1315, 1356`). The GGUF header gives every tensor's name, dimensions, type and offset (`ggml/src/gguf.cpp:677-727`; the GGUF specification, `ggml/docs/gguf.md`), and the block sizes come from the static asserts in `ggml/src/ggml-common.h:180-447`: Q4_0 18 bytes per 32 values, Q8_0 34 per 32, Q4_K 144 per 256, Q5_K 176, Q6_K 210, F16 2 per value, and so on. A "Q4_K_M" file is a recipe: each tensor carries its own type, so the sum is per tensor.
- **With memory mapping the weights exist once.** A tensor in the default CPU buffer type is wrapped in place over the mapping (`src/llama-model.cpp:2022-2042`, `llama-model-loader.cpp:1736`). PR #613 (jart, 2023) introduced this; discussion #638 records the maintainers' point that the whole model is still needed, so mapping moves pages into the page cache rather than saving them. On Linux our sealed copy is a memory file (specs/0002), so the mapped pages are that copy, which the kernel cannot reclaim; on macOS and Windows the store's file is mapped and its pages are reclaimable. Without mapping (`load_mode` none) llama.cpp allocates the full sum and reads into it, so the weights would exist twice beside our copy.
- **The CPU repack is a full second copy of every repackable tensor.** The repack buffer type allocates `ggml_nbytes` per tensor and copies from the mapping (`ggml/src/ggml-cpu/repack.cpp:5155-5186, 5251`); the mapped source pages stay. PR #9921 (2024-11) introduced online repacking for Arm, PR #10446 (2024-12) generalised it and added AVX2; issue #11204 (2025-01) records a 121 GiB mapped plus 121 GiB repacked DeepSeek load, which the maintainer called expected. Which tensors are repacked depends on the type and the CPU (`repack.cpp:4930-5146`): on x86 with AVX2, Q4_0, Q4_K, IQ4_NL and MXFP4; AVX-512 adds Q2_K; Q5_K, Q6_K and Q8_0 are repacked only on Arm with i8mm or dotprod, and on RISC-V. Only two-dimensional matrix-multiplication weights whose second dimension is a multiple of eight (or four) qualify; the token embedding never does (`repack.cpp:5196-5230`). It is on by default (`GGML_CPU_REPACK`, model parameter `use_extra_bufts`, flag `--no-repack`).
- **A tied output embedding may be copied too.** When the output weight is the token embedding loaded a second time and the two land in different buffer types, a full second copy is made (`llama-model-loader.cpp:1179-1181, 1384-1396`); `llama_model_size` does not count it.
- **The KV cache has a closed form.** Per layer with attention, `K = row_size(type_k, n_embd_head_k × n_head_kv(layer)) × kv_size` and `V = row_size(type_v, n_embd_head_v × n_head_kv(layer)) × kv_size` (`src/llama-kv-cache.cpp:164-249`); `n_ctx` is padded to a multiple of 256 (`src/llama-context.cpp:423`); `n_head_kv` may be a per-layer array and the head sizes come from `attention.key_length` and `value_length`, defaulting to `n_embd / n_head` (`llama-model.cpp:1557-1602`). Sliding-window layers (Gemma 2 and 3, a 5:1 pattern) use `min(kv_size, n_swa + n_ubatch)` padded to 256 (`llama-kv-cache-iswa.cpp:69-81`); MLA models (DeepSeek 2 and 3) store K only; recurrent layers hold a state of `4 × (n_embd_r + n_embd_s)` bytes per sequence that does not grow with the context (`llama-memory-recurrent.cpp:102-104`). The same per-token formula is in Kwon et al. 2023 (PagedAttention, SOSP) and Sheng et al. 2023 (FlexGen, ICML).
- **The compute buffer has no closed form.** It is the peak of the graph allocator over a prompt graph of `min(n_ctx, n_ubatch)` tokens and a generation graph (`llama-context.cpp:791-922`), dominated by the attention scores without flash attention, the feed-forward activations and the logits. llama.cpp's own fitting feature (PR #16653, `common/fit.cpp`) does not estimate it: it loads the model with `no_alloc` and `load_mode` none, creates a context, and reads `llama_get_memory_breakdown`, a C++ API in `src/llama-ext.h` that the C header does not expose. Both the dry run and the breakdown exist in the pinned copy; `common_fit_measure` and the server's measuring role do not. The fitting code skips the repack buffer on CPU-only machines (`fit.cpp:89-108`), which the maintainers' breakdown rows list separately (PR #15860).
- **Three allocations sit outside the breakdown:** the output buffer `(n_vocab + n_embd) × max(n_outputs, n_seq_max) × 4` bytes, the CPU work buffer sized by `ggml_graph_plan` at compute time, and the graph metadata; each is small next to the rest.

### What others do

- Read from Ollama's source (commit e9fde36, 2026-11-03): on CPU-only machines it turns memory mapping off, so the weights are a private copy; its pre-load estimate is the file size plus a KV formula that assumes F16 and uniform heads, "intentionally conservative"; it does no memory check at all before a CPU-only load, and it reads the real sizes back from llama-server's buffer log lines (`llm/llama_server.go:2872-3022`). Its own test fixture shows a Llama 3.2 load as 1918 MiB mapped plus 1299 MiB repacked. Docker Model Runner calls `gguf-parser-go`'s estimate but does not use it for admission.
- Read from the papers: Kwon et al. 2023 give the KV cache per token as `2 × layers × kv heads × head dim × bytes`; Pope et al. 2022 (MLSys 2023) show the KV cache can exceed the weights at long contexts; Yuan et al. 2024 and Zhou et al. 2024 (surveys) treat peak memory as weights plus KV cache and leave activations unmodelled; Banerjee 2026 (arXiv 2608.15117, not peer-reviewed) fits llama.cpp Q4_K_M loads with weights plus KV plus a measured activation term to within 2.2 to 4.4 percent, against 17 to 53 percent for the file size alone; Kim et al. 2024 (LLMem, IJCAI) reach under 2 percent for fine-tuning only by modelling the allocator's rounding. No peer-reviewed paper validates an inference memory predictor for llama.cpp on x86 CPUs.

### What we measured

Read from the coverage runs of specs/0021 on this Mac (Apple M4, Arm with i8mm, so the repack set is the Arm one: Q4_K, Q6_K and Q8_0 all repack), context 2048, llama.cpp's own log lines against the engine's reservation and the process's growth; sizes in MiB:

| Model file | File MiB | CPU_Mapped | CPU_REPACK | KV (2048) | Compute | llama.cpp total | Reserved | Reserved / total | Private growth | Resident growth |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf | 1066 | 870 | 934 | 56 | 303 | 2163 | 2628 | 1.22 | 1158 | n/a |
| Llama-3.2-1B-Instruct-Q4_K_M.gguf | 770 | 763 | 763 | 64 | 258 | 1848 | 2111 | 1.14 | 983 | n/a |
| Mistral-7B-Instruct-v0.3-Q4_K_M.gguf | 4170 | 4170 | 4096 | 256 | 118 | 8640 | 9044 | 1.05 | 4412 | n/a |
| Qwen_Qwen3-0.6B-Q4_K_M.gguf | 462 | 333 | 372 | 224 | 301 | 1230 | 1460 | 1.19 | 755 | 1112 |
| Qwen_Qwen3-1.7B-Q4_K_M.gguf | 1223 | 967 | 1050 | 224 | 305 | 2546 | 3159 | 1.24 | 1351 | n/a |
| SmolLM2-1.7B-Instruct-Q4_K_M.gguf | 1007 | 1005 | 1005 | 384 | 104 | 2498 | 2749 | 1.10 | 1445 | n/a |
| gemma-3-1b-it-Q4_K_M.gguf | 769 | 762 | 463 | 44 | 519 | 1788 | 2196 | 1.23 | 710 | n/a |
| granite-3.3-2b-instruct-Q4_K_M.gguf | 1474 | 1463 | 1393 | 160 | 104 | 3120 | 3459 | 1.11 | 1581 | n/a |
| microsoft_Phi-4-mini-instruct-Q4_K_M.gguf | 2376 | 2342 | 2368 | 256 | 417 | 5382 | 5688 | 1.06 | 2807 | n/a |
| qwen2.5-1.5b-instruct-q4_k_m.gguf | 1066 | 877 | 934 | 56 | 303 | 2170 | 2628 | 1.21 | 1052 | n/a |

- The reservation is 1.05 to 1.24 times llama.cpp's own total. The private growth is the repacked copy plus the KV cache plus the compute buffer, because `private_memory_bytes` counts no mapped pages (specs/0021 finding 1); the resident growth of Qwen3 0.6B, 1112 MiB, is llama.cpp's total less the part of the mapping never touched.
- The current compute bound `n_ubatch × 4 × (n_vocab + 32 × n_embd + n_ctx × n_head)` holds on all ten models at 1.2 to 4.5 times the real compute buffer; the KV formula is exact where the model has uniform heads and no sliding window, and the Gemma 3 record (44 MiB against the 448 MiB a uniform formula gives) shows why the per-layer and sliding-window rules matter.
- On an x86 floor with AVX2 only, Q6_K and Q8_0 tensors are not repacked, so the repack term is smaller than on this Mac; the Windows pass measures it.

### Decisions this spec takes

- **An estimator from the header, not a factor.** The engine reads the GGUF header itself (name, dimensions, type and offset per tensor, and the metadata keys the KV formula needs), sums exact tensor bytes, applies llama.cpp's repack rule for the CPU it runs on, adds the tied-output copy where it applies, the KV cache per layer with the sliding-window, MLA and recurrent cases, and a compute bound. The reservation is that sum plus a margin.
- **The compute term stays a bound, validated per model.** llama.cpp's dry run is the exact way, but its result is reachable only through a C++ API in an internal header; binding it means carrying a shim against code that changes weekly. The bound already holds on ten models with room, and the coverage tool now checks it on every model it records, so a model that breaks it is caught before a site meets it. The dry run is the reversible upgrade if llama.cpp exposes the breakdown in its C API.
- **The margin is stated and small.** 32 bytes of alignment per tensor, the output and work buffers bounded by their formulas, and 3 percent of the sum for the graph metadata and the allocator; the coverage check is that the estimate covers llama.cpp's total and is at most 1.10 times it.
- **Repack is a setting a site can turn off.** It halves the weight memory at a cost in speed; the default stays on, the estimator counts it either way, and the coverage tool records both.
- **Weights count once and in full.** On Linux the sealed copy is the mapping and cannot be reclaimed; elsewhere the mapped file pages can be, but the strictest verifiable rule counts them, since a load that depends on the page cache being evictable is a load that can stall the vendor's software.
- **The header reader is fuzzed.** It reads a file a site brings in, so AGENTS.md section 1 applies; it is written to never allocate from a size the file states before checking it against the file's length.

## Scope

In scope: the header reader, the estimator, the replaced reservations, the repack setting, the coverage check, the fuzz target, the amendments to specs/0004. Out of scope: GPU and NPU loads (specs/0004 keeps its GPU factor until a GPU machine exists), the dry run through llama.cpp's C++ API, flash attention and quantised KV caches (the estimator takes F16 for both today, which is what the runtime uses), and any change to what the chat runtime allocates.

## Requirements

| ID | Requirement |
|---|---|
| MEM-1 | WHEN a GGUF file is read for its memory estimate, the engine SHALL parse its header (magic, version 2 or 3, metadata key-values, tensor infos) without reading tensor data, SHALL check every length and count against the file's size before allocating for it, and SHALL refuse a header that does not fit the file with a typed error. |
| MEM-2 | The weights estimate SHALL be the sum over every tensor of `row_size(type, ne0) × ne1 × ne2 × ne3` with llama.cpp's block sizes, each tensor padded to 32 bytes, and SHALL equal `llama_model_size` of the loaded model for every model in the coverage records. |
| MEM-3 | The repack estimate SHALL be the sum of the bytes of every two-dimensional matrix-multiplication weight whose type is in the repack set of the running CPU (x86: Q4_0, Q4_K, IQ4_NL, MXFP4 with AVX2, plus Q2_K with AVX-512; Arm: those plus Q5_K, Q6_K and Q8_0 with i8mm or dotprod) and whose second dimension is a multiple of eight, excluding the token embedding, plus the token embedding's bytes when the model has no separate output weight and the embedding's type is in the set; and SHALL be zero when the repack setting is off. |
| MEM-4 | The KV estimate SHALL be the per-layer sum of `row_size(F16, n_embd_head_k × n_head_kv(layer)) × cells + row_size(F16, n_embd_head_v × n_head_kv(layer)) × cells`, with `cells` the context padded to 256 for full-attention layers and `min(cells, n_swa + n_ubatch)` padded to 256 for sliding-window layers, no V for MLA layers, and the recurrent state formula for recurrent layers, reading per-layer head counts and key and value lengths from the metadata. |
| MEM-5 | The compute estimate SHALL be `n_ubatch × 4 × (n_vocab + 32 × n_embd + n_ctx × n_head)` bytes plus the output buffer `(n_vocab + n_embd) × 4 × n_seq_max`, and the coverage tool SHALL fail a model whose real compute buffer exceeds it. |
| MEM-6 | The model reservation SHALL be weights plus repack plus 3 percent, and the context reservation SHALL be KV plus compute plus 3 percent, replacing CAP-3 and CAP-4 of specs/0004 for CPU loads; GPU loads keep the factor of one until a GPU machine measures them. |
| MEM-7 | The coverage tool SHALL record, per model, the estimate's parts beside llama.cpp's logged mapped, repacked, KV and compute sizes and the resident growth, and SHALL fail a model whose estimate is below llama.cpp's total or above 1.10 times it. |
| MEM-8 | The site settings SHALL carry `repack` (default on), passed to the model load as `use_extra_bufts`, and the estimate SHALL follow it. |
| MEM-9 | The header reader SHALL have a fuzz target that runs in CI on arbitrary bytes and never panics, allocates beyond the input's length, or reads past it. |
| MEM-10 | The service's `GET /v1/models` SHALL carry each model's estimated bytes at the site's context size, so a vendor reads the number the engine will reserve. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| MEM-1 | Unit tests on hand-built headers (truncated, oversized counts, bad magic) and the fuzz target of MEM-9. | |
| MEM-2 | `anet-coverage` compares the sum with `Model::tensor_bytes` on every model; the ten records of specs/0021 rerun. | |
| MEM-3 | On this Mac (Arm) and in the Windows pass (x86), the repack sum against the `CPU_REPACK model buffer size` log line per model. | |
| MEM-4 | The KV sum against the `llama_kv_cache: size` line per model, including Gemma 3 (sliding window) and DeepSeek-R1-Distill (uniform); an MLA and a recurrent model are added to the coverage set when disk allows. | |
| MEM-5 | The compute bound against the `CPU compute buffer size` line per model, in the coverage check. | |
| MEM-6 | The budget tests of specs/0004 rerun with the new reservations; CAP-3 and CAP-4 marked withdrawn in favour of MEM-6. | |
| MEM-7 | The coverage check over the ten records; its failure path on a model with a forced wrong estimate. | |
| MEM-8 | A coverage run with repack off records no `CPU_REPACK` buffer and a smaller estimate; the setting round-trips through `set_settings`. | |
| MEM-9 | `cargo fuzz run gguf_header` for a bounded time in the release checks, seeded with the ten headers. | |
| MEM-10 | The service test lists the estimate for the test model and it equals the engine's reservation. | |

## Design

The header reader is a small module with no dependency beyond `std`: it reads the magic and version, the tensor and key-value counts, each key-value (every GGUF value type, arrays included, with strings and arrays bounded by the file length), and each tensor info, and exposes the metadata as typed lookups and the tensors as `(name, dims, type, offset)`. Type sizes are a table transcribed from `ggml-common.h` with a unit test that pins every row. The reader is also how the coverage tool and the service list a model's architecture without loading it.

The estimator takes the parsed header, the CPU's repack set from `anet-host` (reading `is_x86_feature_detected!` for AVX2 and AVX-512, and the Arm features from `std::arch` and the kernel's auxiliary vector), the context size, the micro-batch and the sequence count, and returns the parts. `get_model` reserves weights plus repack plus the margin; the chat worker reserves KV plus compute plus the margin, as today, with the new numbers.

Alternatives considered: calling llama.cpp's dry run through a shim over `llama_get_memory_breakdown` (exact, but bound to an internal header that moves weekly; kept as the upgrade path); parsing the header through `gguf_init_from_file` (ties the reader to llama.cpp's allocator and is not fuzzable on its own); a smaller flat factor (would still be a guess that the next model family breaks); turning memory mapping off as Ollama does (doubles the weights on every platform and loses the shared sealed copy on Linux).

## Risks and open questions

- The repack rule is transcribed from llama.cpp and changes when upstream adds types or CPUs; the coverage check catches a divergence on the next run, and the pinned copy is what ships.
- The compute term is a bound, not an estimate; a model with an unusual graph could break it, which the coverage check reports rather than a site.
- Quantised KV caches and flash attention change the KV formula; both are off in the runtime today and out of scope here.
- Whether `repack` off is worth its speed cost on the floor is a measurement for the Windows pass.

## Status log

- 2026-11-06: Draft written from source reads of llama.cpp (two commits), Ollama and Docker Model Runner, the GGUF specification and ggml's block definitions, the maintainers' PRs #613, #9921, #10446, #15860 and #16653 and issue #11204, the papers of Kwon et al. 2023, Sheng et al. 2023, Pope et al. 2022, Yuan et al. 2024, Zhou et al. 2024, Kim et al. 2024 and Banerjee 2026, and the ten coverage records with llama.cpp's own buffer sizes extracted from the run logs. The user asked on 2026-11-06 for research from papers and code before this is solved; the draft waits for review.
- 2026-11-06: Approved by Ibrahim Rayamah ("Approve and build"). Implementation choices are delegated under the strictest-verifiable rule and recorded below as they are taken.
