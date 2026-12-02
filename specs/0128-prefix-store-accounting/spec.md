# 0128 The prefix store stays inside the memory it reserves

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The store overrun found while tracing specs/0126 MOE-22 (`TODO.md`, "The prefix store holds more than it reserves"); amends specs/0077 EFM-13; replaces specs/0126 MOE-22 |
| Affects | `engine/crates/anet-explain` (`prefix_store.rs`, `engine_thread.rs` stats, `engine_store_tests.rs`), `engine/crates/anet-coverage` (`compare serve-anet`), `specs/0064-engine-comparison/run-tier1.sh` and `results/`, `specs/0077-engine-follow-ups-on-the-mac/spec.md` (EFM-13 evidence), `specs/0126-mixture-of-experts/spec.md` (MOE-22 withdrawn), `security/threat-model.md` (the prefix store row), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-03 ("Approve, build it") |
| Model change | No |

## Problem and outcome

A site gives Antinet an engine budget so that it never takes memory the site's own software needs. Each model's prefix store, which keeps finished prompts so a repeated prompt answers in a fraction of a second, reserves its byte limit from that budget when the model loads (specs/0065 HPS-2). On Granite 3B-A800M the store reserved 1,024 MiB and the engine's peak private memory rose by 1,137 MiB when the store was on, so the store held about 113 MiB that no reservation covered. The budget promised the site something the engine did not keep, on every model and every machine.

The same trace showed that specs/0126 MOE-22 compares anet with its store against llama-server without its prompt cache, which measures the store rather than the engine.

Outcome: with the store on, anet's peak memory exceeds its peak with the store off by no more than the store's limit, measured, and MOE-22 is replaced by a comparison of like with like.

## Intent

Count the store's memory as what is allocated, never as what was asked for, and free spare buffers before the store grows past its limit.

## Context

- **Measured (macOS arm64, M4, Granite 3B-A800M Q4_K_M, 4 threads, 4 × 4,096 context tokens, 2026-12-02, `TODO.md`):** peak private memory, anet with its default store 4,155 MiB, anet with the store off 3,018 MiB, llama-server with its default prompt cache 4,108 MiB, llama-server with `--cache-ram 0` 3,017 MiB. anet's store limit there is 1,024 MiB (specs/0077 EFM-10, one context's state). The store-off figures come from one round per engine.
- **Read from source (`anet-explain/src/prefix_store.rs`, `store`):** the index is charged `sequence_state_bytes`, the size of the state; the state is then saved into the smallest spare buffer whose capacity is at least that size. The difference between the buffer's capacity and the state's size is held and never counted.
- **Read from source (`anet-engine/src/prefix_cache.rs`, `PrefixCache::store`):** the index makes room by evicting until its held bytes plus the new state fit the limit; spare buffers are not part of that count. Spares are admitted only within the room left (`keep_spare`), but when a later state is saved into a new buffer the held bytes grow and the spares already kept are never trimmed, so held plus spares can pass the limit.
- **Read from source (`anet-explain/src/engine_store_tests.rs`, `buffers_of_evicted_states_are_reused_within_the_limit`):** the EFM-13 test checks the index's held figure plus the spares' capacity against the limit, so neither hole above shows in it, and its prompts only grow, so a large spare never holds a small state.
- **Read from source (`engine/patches/llama-cpp-2/src/context/session.rs`, `state_seq_get_into`):** the buffer is cleared and resized to the state's size, which keeps its capacity where it is already large enough and otherwise allocates.
- **Read from source (Rust standard library, `RawVec::grow_amortized`):** resizing an empty `Vec<u8>` to n bytes (n ≥ 8) allocates exactly n, so a new buffer's capacity is the state's size. PSA-1's test asserts this rather than relying on it.
- **Read from source (`security/threat-model.md`, the prefix store row):** the threat model states that the store is bounded by its reserved limit (HPS-2, HPS-3, HPS-8), which the two holes break.
- **Not known:** how the 113 MiB splits between the two holes, and how much freed memory the macOS allocator keeps in the footprint after the store frees a buffer.
- **Open-source search:** none applies; this corrects the accounting of our own store. llama-server's host prompt cache was compared by measurement only.

## Scope

In:
- The store's accounting, its choice of buffer and the freeing of spares.
- The engine's reported stored-prefix bytes.
- A way for the comparison to run anet and llama-server with their prompt stores off, recorded apart from the default comparison.
- The replacement of MOE-22, the EFM-13 evidence and the threat-model row.

Out:
- The default store limit of specs/0077 EFM-10, which stays one context's state.
- Prefix reuse for models with recurrent layers (`TODO.md`, its own spec).
- The x86-64 floor run of specs/0126, which stays owed there.

## Requirements

| ID | Requirement |
|---|---|
| PSA-1 | The prefix store SHALL count each state it holds at the capacity of the buffer that holds it. |
| PSA-2 | After every store and every forget, the capacities of the states the prefix store holds and of its spare buffers SHALL add up to no more than its byte limit. |
| PSA-3 | WHEN the prefix store saves a state, it SHALL reuse the smallest spare buffer whose capacity holds the state and is at most a quarter larger than it, and otherwise a new buffer of exactly the state's size. |
| PSA-4 | WHEN the prefix store is about to save a state into a new buffer, it SHALL first free spare buffers, smallest first, until the states it holds, the new one counted, and the remaining spares fit within its byte limit. |
| PSA-5 | IF the prefix store does not keep a state, or saving it fails, THEN the buffer taken for it SHALL return to the spares where they stay within the limit and SHALL be freed otherwise. |
| PSA-6 | The engine's `stored_prefix_bytes` SHALL report the capacity of the buffers of the states the store holds. |
| PSA-7 | On the runs of specs/0126 MOE-21, anet's peak private memory with its default prefix store SHALL exceed its peak with the store off by no more than the store's limit. |
| PSA-8 | Replaces specs/0126 MOE-22: on the runs of MOE-21, anet's peak private memory on the CPU with its prefix store off SHALL be no greater than llama-server's with its host prompt cache off. |
| PSA-9 | WHERE the comparison is asked to run without prompt stores, it SHALL start anet with a store limit of 0 and llama-server with `--cache-ram 0`, and SHALL record the results in a directory of their own, outside the default comparison's table. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PSA-1 | Test model: after each store, the sum of the held buffers' capacities equals the store's charged bytes. | |
| PSA-2 | Two test-model tests written to fail on today's code, run and recorded failing before the fix: `a_large_spare_is_not_charged_as_a_small_state` (a long prompt stored and evicted, then short ones) and `spares_are_freed_when_held_states_grow` (spares kept, then a larger state saved into a new buffer). Both, and the EFM-13 test, assert held capacity plus spare capacity within the limit after each request and after the owner is forgotten. | |
| PSA-3 | Test model: a spare more than a quarter larger than the state is not taken, one within it is. | |
| PSA-4 | Covered by `spares_are_freed_when_held_states_grow`: the spare count drops before the new state's buffer is allocated, and the limit holds after it. | |
| PSA-5 | Test model: a store refused by the index returns its buffer to the spares within the limit. | |
| PSA-6 | The tests above read the capacity through the engine's stats. | |
| PSA-7 | `run-tier1.sh` on Granite 3B-A800M and LFM2-8B-A1B with the default stores and again without stores, 3 rounds each, macOS arm64; the x86-64 floor run goes to `TODO.md`. | |
| PSA-8 | The no-store run of PSA-7, anet against llama-server. | |
| PSA-9 | `anet-coverage` compare tests for the new `--prefix-store-megabytes` option; the runner's no-store run writes under `results/no-prompt-stores/`. | |

The `anet-explain` engine tests also run on Linux arm64 in Docker. The tests touch no worker protocol, file format or dependency, so no workspace-wide run is required.

## Design

The store picks its buffer before the index is charged, so the charge is the buffer's capacity:

1. Ask the state's size.
2. Take the best-fitting spare within a quarter of the size (PSA-3), or none.
3. Charge the index the spare's capacity, or the size for a new buffer. If the index refuses, the spare goes back (PSA-5).
4. Put the buffers of the entries the index dropped among the spares.
5. Free spares, smallest first, until the held charges plus the spares fit the limit (PSA-4).
6. Save the state into the spare, or into a new buffer, which then allocates exactly the size.

Memory grows only in step 6, and by then the invariant of PSA-2 already holds with the new buffer counted, so the store never passes its limit even for the moment of a save. The spare is taken from the buffers kept before this store, not from the ones it is about to drop. That loses little: the entry a new state replaces is the shorter state it extends, so its buffer is too small for the new one anyway.

Alternatives considered:
- **Shrink a reused buffer to the state's size.** Not chosen: shrinking is a `realloc`, whether it frees the tail in place or copies the whole buffer depends on the allocator, and a copy briefly holds the state twice.
- **Stop reusing buffers.** Not chosen: it brings back the allocator retention EFM-13 removed (about 0.5 GiB of freed state buffers in anet's macOS footprint after a run).
- **Best fit with no bound.** Not chosen: correct accounting would then charge a 144 MiB buffer for a 50 MiB state, and the store would keep fewer prompts for the same memory.

The quarter bound is a judgement, not a measurement, and can be tuned later without changing any interface. PSA-7 measures the outcome a site cares about, while PSA-2 is what the code enforces.

On MOE-22: two replacements were considered, both stores off (PSA-8) or both at the same limit. Both stores off is chosen because it compares the engines alone, and PSA-7 already bounds what anet's store adds. A same-limit comparison would also depend on how llama-server counts its own cache, which this spec does not control.

## Risks and open questions

- The macOS allocator may keep freed large buffers in the footprint, so PSA-7 could fail with the accounting exact. The run would then show it, and the cause would be recorded before any change.
- LFM2-8B-A1B keeps no store, so PSA-7 is only tested on Granite until recurrent prefix reuse exists.
- For the reviewer: approve replacing MOE-22 with PSA-8 (both prompt stores off), or name the other wording.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-02 | Draft | Claude | Written from the MOE-22 trace and a code read of the store, its index and the binding; no code changed |
| 2026-12-03 | Approved | Ibrahim Rayamah | "Approve, build it": PSA-8 (both prompt stores off) replaces MOE-22 |
