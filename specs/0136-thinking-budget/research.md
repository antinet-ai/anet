# Research log: faster decoding of a small MoE on the floor machine

The record of the research behind specs/0136 (standardnet `research/method.md`, RES-16, RES-17).

| Field | Value |
|---|---|
| Question | How far can batch-1 answers from LFM2.5-8B-A1B (Q4_0, 24 blocks, 32 experts, top-4) on the floor machine (Ryzen 5 4500U, single-channel DDR4-3200, 5 engine threads) get faster than the measured 18.1 tokens/s, and at what cost to the answers? |
| Decision it serves | Which speed work goes into the engine next for small mixture-of-experts language models on CPU-only sites. A method that measures at least 1.2× on the floor machine with unchanged answers would be built; one under 1.05× or one that changes answers without the requester asking would not. |
| Out of scope | GPUs and NPUs; batches above one request; training new draft heads; changing the model the owner chose. |
| Stops when | Each of the three directions (more tokens per weight pass, fewer bytes per token, system limits) has a primary source or a "not found", and the best candidate of each has been measured on the floor machine. |
| Researcher | Claude for Ibrahim Rayamah, 2026-12-05 |

## Layers searched

| Layer | Where | Queries | Result |
|---|---|---|---|
| Preprints | arXiv | speculative decoding mixture of experts batch one; expert union verification cost; activation sparsity training-free decode; adaptive top-k routing; low-bit expert quantization; vocabulary head reduction | Found; claims C-4 to C-15 |
| Scholarly proceedings | ICLR, ACL, EMNLP, NeurIPS, MICRO, SOSP, EuroSys pages | the same topics | Found; peer-reviewed rows below |
| Code and its history | The language-model runtime's source in `engine/patches/llama-cpp-sys-2` and the reference copies in `vendor/`; their public issue trackers and pull requests | draft types, rollback of convolution state, CPU expert grouping, repack coverage, thinking budget | Found; C-3, C-16 to C-19 |
| Vendor documents | The model publisher's model cards, configs and draft-head announcement | vocabulary, draft heads, acceptance | Found; C-2, C-3 |
| Community record | Issue threads with measurements | CPU decode bandwidth efficiency; dual-channel decode | Found; C-20, C-21 |
| Patents, funding, standards, filings | Not searched | Not relevant to a decode-speed question | — |

## Claims

Labels: measured by us, independently reproduced, published and peer reviewed, vendor claim only, unverified (RES-9). All read 2026-12-05.

| ID | Claim | Primary source and version | Origin | Label | Confidence | What would change it |
|---|---|---|---|---|---|---|
| C-1 | The model reads 974 MiB of weights per decoded token: 454 MiB shared (205 MiB of it the Q6_K tied embedding and output head over a 128,000-token vocabulary) and 520 MiB of routed experts (4 of 32). | Tensor table of `LFM2.5-8B-A1B-Q4_0.gguf` (SHA-256 `48ed1465…e715`) read by a script | us | measured by us | high | — |
| C-2 | The floor machine reads memory at 12.8 GB/s with 1 thread, 20.1 with 3, 20.7 with 5 and 21.3 with 6 (AVX2 read loop over 1 GiB, best of 8 passes). | Floor machine, 2026-12-05 | us | measured by us | high | A second DIMM |
| C-3 | At 18.1 tokens/s the engine reads 18.5 GB/s, 89% of the 5-thread bandwidth; software that reads the same bytes can reach about 20 tokens/s at most. | C-1, C-2 | us | measured by us | high | — |
| C-4 | The best published CPU decode efficiencies of this runtime family are 86–95% of measured bandwidth. | Public discussion threads of the runtime (2025-02-18); a CPU vendor's roofline learning path | forum author; CPU vendor | unverified; vendor claim only | medium | A published >95% |
| C-5 | The model family has no small draft model with the target's 128,000-token vocabulary; the publisher's 230M–1.2B models use a 65,536-token vocabulary. | The publisher's `config.json` files | publisher | vendor claim only | high | A new release |
| C-6 | The publisher released a 328M-parameter draft head for this exact model, sharing its embedding and output head, and reports 6.95 of 10 drafted tokens accepted at batch 1 greedy on a BF16 target, with 1.18× on an M4 Max and 2.54× on an H100. | The publisher's model card and announcement (2026-08-20, updated 2026-10-27) | publisher | vendor claim only | medium | C-24 |
| C-7 | Verifying k drafted tokens on a mixture-of-experts model reads the union of their experts; the CPU expert multiply groups tokens by expert, so cost follows that union. | `ggml-cpu.c` and `repack.cpp` of the runtime | code | measured by us (code read) | high | — |
| C-8 | Next-token expert reuse is about 0.49 for a 32-expert top-4 router (uniform routing would give 0.125). | arXiv 2610.34440v1 (2026-10-25) | author | unverified | medium | A measurement on this router |
| C-9 | n-gram speculation on an 8-expert model costs up to 3× in verification and slows math prompts at every draft length. | arXiv 2506.20675v1 (MICRO 2025) | authors | published and peer reviewed | high | — |
| C-10 | A plain draft model on a hybrid target ran at 0.41–0.60× of baseline because of state checkpoint and replay. | Runtime issue tracker, three reporters (2026-11-22) | three users | independently reproduced | high | A fix upstream |
| C-11 | Training-free activation sparsity gives 1.1–1.6× on GPUs for dense models; no CPU kernel for block-quantized weights was found, and a 1B-active MoE tolerates only about 26% sparsity at 95% accuracy. | arXiv 2408.14690v3 (ICLR 2025); arXiv 2605.08575v1 | authors | peer reviewed; unverified | medium | A CPU kernel for quantized weights |
| C-12 | Lighter expert and head quantization would read about 26% fewer bytes per token (estimate +36%) at a quality cost measured only on other models. | arXiv 2406.08155v2; the runtime's perplexity documentation | authors; maintainers | unverified; vendor claim only | medium | A measurement on this model |
| C-13 | Adding a second DIMM raised decode by 52–58% at 4 threads on a DDR4 desktop. | A practitioner measurement (2026-08-11) | one author | unverified | medium | A measurement on Zen 2 |
| C-14 | The runtime's reference server caps thinking by forcing the end of the thinking block after a token budget. | `common/reasoning-budget.cpp` of the reference copy in `vendor/` | code | measured by us (code read) | high | — |
| C-15 | The engine already tracks whether an answer is inside a thinking block (`ThinkingGate` in `anet-explain/src/token_selection.rs`) and counts the thinking tokens it withholds (`reasoning_tokens`), but no request field limits them; the Messages API ignores an Anthropic `thinking` field and the Responses API refuses `reasoning`. | `anet-explain/src/token_selection.rs`, `anet-serve/src/api/messages.rs`, `api/responses/request.rs` at `1e09aff3` | code | measured by us (code read) | high | — |
| C-16 | The reference engine decodes the model at 18.9 tokens/s and a performance fork at 19.4 (128 tokens, 5 threads, `tg128`). | Floor machine, 2026-12-05 | us | measured by us | high | — |
| C-17 | The draft head on the floor machine: 18.7 tokens/s plain; 19.3 at 4 drafted (52% accepted); 16.6 at 6 (43%); 16.2 with the 8-bit draft at 6 (44%); 12.6 at 9 (32%). Six threads gave 18.7. | Floor machine, reference server, 8 prompts × 256 tokens greedy, 2026-12-05 | us | measured by us | high | — |
| C-18 | Thinking length and time on the floor machine (8 prompts, greedy, up to 2,048 tokens): unlimited thinking averaged 295 tokens and 15.8 s before the answer began, 217 s for all 8; budgets of 256, 128, 64 and 0 gave 192, 171, 124 and 174 s; with no thinking the answers grew longer. | Floor machine, reference server `--reasoning-budget`, 2026-12-05 | us | measured by us | high | More prompts |
| C-19 | On the two prompts with one checkable answer, unlimited, 256 and 128 got the timetable wrong (14:22) and 64 and 0 got it right (13:22); all budgets got the tank right (160 min). | C-18 run | us | measured by us | low (two prompts) | A larger graded set |

## Evidence against

| Claim | Queries | What was found |
|---|---|---|
| C-6 | Draft head speedup on bandwidth-bound hardware; MoE verification overhead | Its publisher's own figure on the nearest bandwidth-bound engine is 1.18× (C-6); per-slot engines lose (C-8, C-9); our run gave +3% at best (C-17). |
| C-12 | Low-bit quantization of small MoEs | Plain 2-bit collapses MoEs; quality figures come from 16–35B models, not 1B-active ones (C-11, C-12). Dropped by the owner on 2026-12-05 because it changes the model's answers. |
| C-13 | Dual channel decode gain | Gains fall to 17–22% at 2 threads; no Zen 2 figure found. |
| C-18, C-19 | Effect of capping thinking on answer quality | Two checkable prompts are too few to show quality holds; a budget changes the answer by design, so the requester must ask for it. |

## Conclusions

- Verified: decode is bound by memory bandwidth on the floor machine at 89% of it (C-1 to C-3); kernel work is worth under 12%.
- Verified: the publisher's draft head gives at most +3% here and slows decoding at 6 or more drafted tokens (C-17), so it is not built now.
- Verified: six threads give nothing over five (C-17).
- Verified: capping thinking cuts the wait before the answer from 15.8 s to 3.4 s at a 64-token budget and the time for all 8 answers from 217 s to 124 s (C-18). Whether answers stay as good is plausible only (C-19).
- Plausible: a second DIMM gives about 1.5–1.8× with unchanged answers (C-13); it is the owner's purchase, not engine work.

## Not found and not done

- A graded set large enough to show a thinking budget keeps answer quality: owed, tracked in specs/0136 TBG-8.
- A Zen 2 measurement of single versus dual channel: owed when the owner adds the DIMM.
- A CPU kernel for activation sparsity on block-quantized weights: not found.
- The expert union of this router measured directly: not done.
