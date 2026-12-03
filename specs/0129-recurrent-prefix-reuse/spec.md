# 0129 Prefix reuse for models whose memory cannot be cut

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | `TODO.md`, "Prefix reuse is off for every model with recurrent layers" (found 2026-12-02 in the specs/0126 comparison); amends specs/0063 PCH-5 and specs/0065 HPS-4 |
| Affects | `engine/crates/anet-engine` (`prefix_cache.rs`), `engine/crates/anet-explain` (`prefix_store.rs`, `shared_steps.rs`, `engine_thread.rs`, `engine_steps.rs`, `engine_keeper.rs`, `engine_request.rs`, tests), `specs/0064-engine-comparison/results/`, `specs/0063-inference-engine-layer/spec.md` (PCH-5 evidence), `security/threat-model.md` (the prefix store row), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03, by instruction ("copy their strategy and make it … better … without spoiling other functionality, dont ask me further questions solve it") |
| Model change | No |

## Problem and outcome

A site that sends the same instructions with every request, or continues a conversation, expects the second request to start answering at once, because the engine already read that text. On every model with recurrent layers (LFM2, the Qwen3.5 hybrids, Granite hybrid, Mamba, RWKV) anet reads the whole prompt again each time: the same 2,302-token prompt sent again to LFM2-8B-A1B took 15 to 21 s on the M4 against 0.05 to 0.07 s on llama-server, a gap of about 300 times, and it is the largest gap between anet and any other engine in the comparison of specs/0064. These are the families the newest small and expert models come from, on CPUs and GPUs alike.

Outcome: on such a model a repeated prompt, a continued conversation and a shared system prompt start from what is stored, the repeated prompt's first token arrives in under a second on the M4, and what the store holds stays within its limit.

## Intent

Treat a recurrent model as what it is, a model whose stored state continues at its end only, which the engine already serves for sliding-window models, and add a small rewind point so that one stored state also serves the prompt it answered.

## Context

- **Measured (macOS arm64, M4, 4 threads, LFM2-8B-A1B Q4_K_M, 2026-12-02 and 2026-12-03, `specs/0064-engine-comparison/results/`):** same long prompt again, first token: anet 15 s (14 to 17) with its default settings and 21 s with the stores off; llama-server 0.05 s with its cache on.
- **Read from source (`anet-explain/src/engine_thread.rs`, `EngineThread::new`):** where any layer is recurrent the prefix store's byte limit is set to 0, so nothing is stored or restored, and drafting is off (specs/0120 LCS-16).
- **Read from source (`anet-engine/src/prefix_cache.rs`, `Continuation::AtItsEndOnly`; `anet-explain/src/prefix_store.rs`, `restore`):** for sliding-window models the index already restores a stored state only where the prompt contains all of it, the engine stores a state where the conversation's head ends (specs/0077 EFM-11) and where a prompt parts from a stored one (specs/0065 HPS-11), and a restore that cannot be continued exactly leaves the sequence empty.
- **Read from source (the pinned language-model runtime, `llama-memory-recurrent.cpp` `seq_rm`, `llama-memory-hybrid.cpp` `seq_rm`, `state_write`, `state_read`):** a recurrent memory refuses a cut that falls at or before its last position and accepts one past it; a hybrid memory cuts its attention cells only where the recurrent part accepts; a sequence state taken with the partial flag holds only the part that cannot be cut (the recurrent state, or the window cells of a sliding-window model), and reading one replaces that part of the sequence and leaves its attention cells.
- **Read from source (`engine/patches/llama-cpp-2/src/context/session.rs`):** `state_seq_get_into` takes the partial flag, and a `SeqState` restores with the flags it was taken with.
- **Why a second full state does not do:** the store's limit is one context's state (specs/0077 EFM-10). A full state one position before the end of a 2,302-token prompt and the full state at the end of its answer together pass the state of 4,096 tokens, so the first is evicted when the second is stored and the repeated prompt is read anew every time.
- **Not known:** how large a partial state is on each family (measured in RPR-4's test for the test model), and whether a partial state restores exactly on a sliding-window model (tested under RPR-3; the feature stays off for a family whose test fails).
- **Open-source search:** llama-server keeps checkpoints of the uncuttable state per slot inside its context and restores the nearest one; the idea is taken, the code is not, because anet keeps finished sequences outside the context (HPS-1) and its index is its own.

## Scope

In:
- The prefix store on models with recurrent layers.
- A rewind point one position before a prompt's end, on models with recurrent layers.
- Its accounting within the store's limit (specs/0128).
- The comparison's repeated-prompt and memory rows on LFM2-8B-A1B.

Out:
- Rewind points at other positions, and drafting on recurrent models (LCS-16 stays).
- Models that continue at any position, which are unchanged.
- ik_llama.cpp's lead in CPU kernels and memory (`TODO.md`, its own trace).

## Requirements

| ID | Requirement |
|---|---|
| RPR-1 | WHERE a model has recurrent layers, the engine SHALL keep its prefix store and continue a stored state at its end only, as for a sliding-window model. |
| RPR-2 | WHERE a model has recurrent layers and no sliding-window layer, the engine SHALL save a rewind point while a request's prompt is read: the part of the sequence's state that cannot be cut, taken one position before the prompt's end, and kept with the state stored when the request ends or is suspended. |
| RPR-3 | WHEN a request's prompt holds every position up to a stored state's rewind point and at least one more, the engine SHALL start it from the rewind point: the stored state is restored, the rewind point is put over it and the positions after it are removed. The logits it then computes SHALL equal, bit for bit, those of a sequence that read the same positions in steps of the same shape. A rewind that cannot be continued exactly SHALL leave the sequence empty. |
| RPR-4 | A rewind point SHALL count toward the store's byte limit at its buffer's capacity from the moment it is saved, and room SHALL be made for it as for a stored state, so specs/0128 PSA-1 and PSA-2 hold with rewind points. |
| RPR-5 | A rewind point SHALL be dropped and wiped with its stored state, and the rewind point of a request that is cancelled or fails SHALL be dropped and wiped when its sequence ends. |
| RPR-6 | Models without recurrent layers, sliding-window models among them, SHALL save no rewind point and behave as before; drafting SHALL stay off for recurrent models. |
| RPR-7 | On LFM2-8B-A1B on the M4 the first token of the same long prompt sent again SHALL arrive in under 1 s, and anet's peak private memory with its store SHALL exceed its peak with the store off by no more than the store's limit (specs/0128 PSA-7 on a recurrent model). |

## Verification

| ID | Check | Evidence |
|---|---|---|
| RPR-1 | Engine test on the recurrent test model (`ANET_TEST_RECURRENT_MODEL`, Qwen3.5 0.8B): a second request with the same system prompt and a continued conversation both report cached tokens. | macOS arm64 (M4), 2026-12-03, Qwen3.5 0.8B Q4_K_M: `a_shared_system_prompt_is_read_once_on_a_recurrent_model` passes (the second question starts from more than 600 cached tokens) and `a_continued_conversation_starts_from_what_is_stored` passes (809 cached tokens after a first prompt of 831: the model's template renders an answered turn's opening differently from an open one, so the stored head serves it, not the rewind point). |
| RPR-2 | Index unit tests of an entry with a rewind point; engine test: after one request the store holds one state with a rewind point. | 2026-12-03: the eight tests of `anet-engine/src/prefix_cache_rewind_tests.rs` pass; on the recurrent model `rewind_points_are_counted_within_the_limit` finds one rewind point for each stored state. |
| RPR-3 | Context-level test on the recurrent test model and on the sliding-window test model: logits after restore, rewind and the last token equal, bit for bit, the logits of a straight read in the same step shapes. Engine test: the same prompt sent again reports all but one prompt token cached and gives the same answer under greedy selection. | macOS arm64 (M4), 2026-12-03, Qwen3.5 0.8B Q4_K_M: `a_recurrent_model_continues_exactly_from_a_rewind_point` passes, the logits equal bit for bit at position 640 of a 681-position state; `the_same_prompt_again_reads_only_its_last_token` passes, 830 of 831 prompt tokens cached on the second and the third request with the same answer. On the sliding-window test model (Gemma 3 270M) the context-level test failed, largest logit difference 2.4960098, and so did a whole-state restore without a rewind point; such models keep no rewind points (RPR-6) and the restore fault is in `TODO.md`. |
| RPR-4 | Store test: held capacity equals charged bytes with rewind points, and held plus spare stays within the limit through stores and evictions. | macOS arm64 (M4), 2026-12-03, Qwen3.5 0.8B Q4_K_M, a 96 MiB store of four entries: `rewind_points_are_counted_within_the_limit` passes through 16 stores, charged bytes equal to held capacity and held plus spare within the limit after each. |
| RPR-5 | Store test: a cancelled request's rewind point leaves the count; an evicted state's rewind point leaves with it. | macOS arm64 (M4), 2026-12-03, Qwen3.5 0.8B Q4_K_M: `a_rewind_point_leaves_with_its_request_or_its_state` passes: a dropped pending rewind point returns the count to zero, a state pushed out takes its rewind point with it, and forgetting the owner leaves nothing held or charged. |
| RPR-6 | The existing engine, store and window tests pass unchanged on the dense test model; `a_model_whose_memory_cannot_be_cut_drafts_nothing` passes. | macOS arm64, 2026-12-03: `models_without_recurrent_layers_keep_no_rewind_points` passes on the dense and the sliding-window test model; the `anet-explain` library suite passes, 131 tests, and `anet-engine`, 56 tests, `a_model_whose_memory_cannot_be_cut_drafts_nothing` among them; `cargo clippy -p anet-engine -p anet-explain --all-targets -- -D warnings` is clean. |
| RPR-7 | `run-tier1.sh` on LFM2-8B-A1B, anet and llama-server in turns, 3 rounds, table and chart in `specs/0064-engine-comparison/results/`; the x86-64 floor run goes to `TODO.md`. | Met, macOS arm64 (M4, CPU, 4 threads), 2026-12-03, all four engines in turns in one sitting, median of 3 rounds, on power with Low Power Mode off. The same long prompt sent again reaches its first token in 0.08 s (0.08 to 0.09) with 2,044 prompt tokens reported as cached, against 15 s (14 to 17) before this spec; llama-server takes 0.10 s (0.10 to 0.12), ik_llama.cpp 0.11 s (0.10 to 0.11) and Ollama 0.12 s (0.10 to 0.14). Peak private memory with 16 requests is 5,264 MiB (5,237 to 5,268) with the run's store of 128 MiB, 125 MiB above the 5,139 MiB measured with the store off (specs/0128 PSA-7), within the limit. Every engine ran slower in this sitting than on 2026-12-02 (anet 39 tokens/s on the short prompt against 62), the machine having been charging, so the table compares the engines with each other and not with earlier sittings. Table and chart: `specs/0064-engine-comparison/results/comparison.md`, `comparison.lfm2-8b-a1b.svg`. An interim run of anet alone on battery gave 0.07 s and 5,263 MiB. |

The engine tests also run on Linux arm64 in Docker. Linux arm64 (Docker Desktop on the M4, Debian 12, CPU-only copy), 2026-12-03: the 20 `prefix_cache` tests of `anet-engine` pass, and of `anet-explain` the four rewind tests, the eight `prefix_store` tests, the six engine store tests, the three window tests and the budget's store test pass, 22 of 22.

## Design

The index (`PrefixCache`) gains an optional rewind position per entry. For a model that continues at its end only, an entry now serves a prompt in two ways: at its end, where the prompt holds all of it, as before; and at its rewind position, where the prompt holds every position up to it and one more. The longer of the two is used, and where an entry equals the whole prompt the rewind point is preferred, because the last position is always read for its logits. A fork checkpoint (HPS-11) is no longer asked for where a rewind point already serves the run.

The store keeps the rewind point's partial state beside the entry's state under the same handle and charges both to the entry. A rewind point saved while its request still runs is held by the store under the request, counted in the index as pending bytes for which room is made by the same eviction order as a store. When the request's sequence ends the pending rewind point moves to the new entry, or is dropped if the request was cancelled, its state is not kept, or it ended before the rewind position.

The engine thread sets the rewind position, one before the prompt's end, when a request takes its sequence. The step that reaches the prompt's end is split there: the tokens before the position are read in a step of their own, the partial state is saved, and the last token joins the shared step. A request restored exactly to that position saves it without reading anything.

Restoring at a rewind point is three runtime calls: the full state, the partial state over it, and a cut after the position, which the recurrent part accepts because the position is now its last. The existing check that the sequence holds what the next token attends to runs after it.

Trade-off: one more runtime step per request (the last prompt token alone) and a partial state per stored entry, against a repeated prompt that reads one token instead of all. Reversible: the rewind position is set in one place and nothing on disk or on the wire changes.

## Risks and open questions

- A partial state may not restore exactly on some family. RPR-3's bit-for-bit test decides per test model; a family that fails keeps today's behaviour and the failure is recorded. Decided 2026-12-03 for sliding-window models: on Gemma 3 270M the logits after a rewind differed from a straight read by up to 2.50, and the same difference shows after restoring a whole state at its end with no rewind point, so the fault is in restoring a sliding-window state, not in the rewind point. Sliding-window models keep no rewind points (RPR-2, RPR-6), and the restore fault, which the shipped path of specs/0077 EFM-11 shares, is recorded in `TODO.md` for its own spec.
- A conversation continues at the stored end only where the template renders the stored answer token for token; where it does not, the rewind point still serves the prompt before the answer.
- The x86-64 floor and a GPU run are owed; nothing in the design depends on the device.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-03 | Approved | Ibrahim Rayamah | Written and approved under the owner's instruction to close the gaps to other engines without further questions; the design choices above were made under that delegation |
| 2026-12-03 | Approved | Claude | RPR-2 and RPR-6 narrowed to models with recurrent layers under the same delegation, after the bit-for-bit test failed on the sliding-window test model (largest logit difference 2.50, also without a rewind point); recorded in `TODO.md` |
| 2026-12-03 | Approved | Claude | Built and checked on macOS arm64 as the evidence rows record. Stays Approved: RPR-7's three-round run against llama-server, the Linux arm64 run and the x86-64 floor run are owed (`TODO.md`) |
| 2026-12-03 | Implemented | Claude | RPR-7 measured with all four engines in one sitting and met; the rewind, store and index tests pass on Linux arm64. Owed: the x86-64 floor and GPU runs (`TODO.md`) |
