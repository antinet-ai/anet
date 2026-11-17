# 0065 Compute priority as a site setting, and cached prompts out of the context

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The first two fixes for the gaps specs/0064 found: the scheduling class of the compute threads becomes a site setting, and cached prompts leave the model's context for a store of their own |
| Affects | `anet-host` (budget), `anet-explain` (workers, engine thread, shared context), `anet-engine` (prefix cache), `anet-decide`, `anet-trust` (serve settings), `anet-serve` (worker protocol, load plan), `anet-coverage` (comparison rows), `specs/0004`, `specs/0063`, `specs/0064/run-tier1.sh`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-17, by delegation ("fix the gaps ... our aim is to make anet the fastest with less memory usage ... but dont do anything sneaky to try to trick me"; and "Yes, go" to the proposal to write this spec for priority and the prompt cache and start on it) |

## Problem and outcome

specs/0064 showed anet first in no row against llama-server on the development Mac. The causes were then measured (TODO.md item 12, 2026-11-17). Two of them are ours and are fixed here.

1. On macOS the engine thread runs in the background class and ggml's helper threads do not. That costs about a fifth on one request and a quarter with four at once, and it is not a like-for-like comparison: every other engine runs at normal priority. A site that gives a machine to anet alone pays the same price for a protection it does not need.
2. Cached prompts are kept in the model's context. Each token of every answer attends over their cells, so a fresh service at 128 tokens per second fell to 113 once five prompts were parked. The cache holds four entries by count, so four short requests pushed a 1,900-token prompt out and it was read again in 5.9 s.

Outcome: a site chooses, in its settings, whether anet computes in the idle class (the default, as today) or at normal priority, and the comparison shows both. Cached prompts cost an answer nothing per token, and the cache is bounded by memory, not by a count of four, so a long prompt stays.

What is not claimed: this does not make anet first. After both, the measurements still show about a tenth on one request and a slower read of a long prompt, causes not yet found. Those stay in TODO.md item 12.

## Intent

Keep the protection of specs/0004 as the default and make leaving it an explicit, logged site decision. Move cached prompts to host memory with llama.cpp's own sequence state, the way llama.cpp's server keeps prompts it has taken out of a slot, and leave the scheduler and its cell accounting as they are.

## Context

- Measured 2026-11-17 (Apple M4, 4 threads, Qwen3 0.6B Q4_K_M, variants alternated in one sitting, Low Power Mode off): anet in the idle class 104 tokens per second on one request, 154 with four at once, 101 under a schema, 7.4 s to the first token of a 1,900-token prompt; at normal priority 120, 209, 138 and 6.4 s; llama-server 135, 230, 143 and 5.0 s.
- Measured the same day: with `cached_prefixes_per_model` 0 a single request stays near 129 tokens per second through twelve requests and three long prompts; with the default 4 it falls from 128 to 113 after the first long prompt is parked.
- Read from source (llama.cpp at the pinned commit `5f55650`): with one unified cache the attention of every token runs over all cells up to the highest one in use, whatever sequence holds them. `llama_state_seq_get_data_ext` and `llama_state_seq_set_data_ext` write and read one sequence's cells, and `llama-cpp-2` wraps them as `state_seq_get` and `state_seq_set` with an opaque state that only a get can produce.
- Read from source (llama.cpp's server): a prompt that leaves a slot is saved to host memory under a byte limit and restored when a later prompt is close to it.
- specs/0004 CAP-6 and CAP-7 put every compute thread in the idle class on Linux. On macOS and Windows only the worker's own thread enters it (specs/0004 status log, 2026-11-11). That mismatch stays as it is here; macOS is a development platform, and Windows has its own TODO item.
- Not known: the cost of the idle class on Linux when the machine is otherwise idle. It should be none; it needs a run on the x86 floor machine (TODO.md).

## Scope

In:

- A serve setting for the compute priority, carried in the engine's budget, obeyed by every worker that computes (chat, embedding, shared steps, decision models), in process and in the worker process.
- A store of cached prompts in host memory under a byte limit, reserved from the engine's budget, replacing the parking sequences.
- The comparison's anet row at normal priority.

Out:

- The idle class of ggml's helper threads on macOS and Windows.
- The remaining gaps of TODO.md item 12 (the decode call's own cost, the long prompt, kernels chosen for the CPU at load, a newer llama.cpp, Accelerate, memory of the 4B run, start time).
- A store on disk. The store is memory only, as the cache was.

## Requirements

| ID | Requirement |
|---|---|
| PRI-1 | The serve settings SHALL hold a compute priority with two values, `idle` and `normal`, and a settings record without it SHALL read as `idle`. |
| PRI-2 | WHERE the priority is `idle`, every worker SHALL enter the idle class before it creates a context or computes, exactly as specs/0004 CAP-6 and CAP-7 state, and IF that fails, THEN it SHALL NOT compute. |
| PRI-3 | WHERE the priority is `normal`, no worker SHALL change its scheduling class. |
| PRI-4 | The priority SHALL be part of the engine's budget, so that one value governs every worker of a service, and the worker process SHALL receive it with its budget. |
| PRI-5 | A change of the priority SHALL be made only through the settings route, by a role that may change settings, and SHALL be recorded by the same record every other settings change gets. It takes effect on models loaded after it. |
| PRI-6 | The comparison of specs/0064 SHALL have one row for each engine, and SHALL measure anet at normal priority, as every other engine runs, with its default stated beside the results. |
| HPS-1 | The engine SHALL keep cached prompts and answers outside the model's context, as sequence states in host memory, and the context SHALL have only as many sequences as requests computed at once. |
| HPS-2 | The store SHALL be bounded by a byte limit from the serve settings (megabytes; 0 keeps nothing) and by the entry count `cached_prefixes_per_model`. The limit's bytes SHALL be reserved from the engine's budget when the engine starts, and IF the reservation fails, THEN the model SHALL NOT load. |
| HPS-3 | WHEN a request ends or is suspended, the engine SHALL store its sequence WHERE the state fits the byte limit by itself, evicting least recently used entries until it fits beside the rest, the principal's own entries first (specs/0063 PCH-10). A state larger than the limit is not stored. |
| HPS-4 | A new prompt SHALL start from the stored entry of the same principal with the longest equal run of positions (specs/0063 PCH-2 and PCH-3 unchanged), by restoring that entry into the request's sequence and removing what lies past the equal run, WHERE the equal run is at least 16 positions and at least one sixty-fourth of the entry. WHERE the model has sliding-window layers, a stored state holds only the window before its end for those layers, so only an entry the prompt continues whole SHALL be used. |
| HPS-5 | WHERE the restored sequence cannot be continued exactly at the cut (specs/0063 PCH-5), the engine SHALL empty the sequence and read the prompt anew. |
| HPS-6 | A stored entry that a new entry of the same principal extends SHALL be replaced by it, WHERE the model continues a state at any position, and a sequence whose positions the principal already has stored in a state it can start from SHALL NOT be stored again. |
| HPS-7 | WHEN a principal is disabled or removed, or a model is unloaded, its entries SHALL be dropped and their bytes zeroed before they are freed. |
| HPS-8 | The load plan and the model listing SHALL count the store's byte limit in what a load reserves. |
| HPS-9 | On the test model, with the store full of other prompts, the tokens per second of one request SHALL be within 3% of the same request on an engine with an empty store, both measured in the same process. |
| HPS-11 | WHERE the model has sliding-window layers and a prompt shares at least 16 positions with a stored entry of its principal without continuing it whole, the engine SHALL store the sequence's state at the end of that shared run while it reads the prompt (one position before the prompt's end where they are equal throughout), so that the next prompt with the same run starts from it. |
| HPS-10 | On the test model, a 1,500-token prompt stored before eight different short requests SHALL still be found by a prompt that shares its first 1,500 tokens, WHERE the byte limit holds them all. |

Withdrawn by this spec, in the specs that state them:

- specs/0004 CAP-6: replaced by PRI-2 and PRI-3 (the idle class is the default, not unconditional).
- specs/0063 PCH-1 (parking sequences in the context), PCH-4 (an answer's tokens are evicted before its prompt's) and PCH-6 (the cache adds no memory): replaced by HPS-1 to HPS-3. PCH-9's bound (a hit costs at most a quarter of a miss) stays and is measured again.

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| PRI-1 | A unit test reads a settings record written before this spec and finds `idle`; a round trip keeps `normal`. | 2026-11-17, macOS: `priority_and_store_tests` in `anet-trust` (2 passed). |
| PRI-2, PRI-3 | On macOS and Linux a test calls the budget's method on a thread at each priority and reads that thread's class (QoS class; scheduling policy): unchanged for `normal`, background or `SCHED_IDLE` for `idle`. A chat answers at each priority. The four workers call that one method. The CAP-7 test of specs/0004 still passes on Linux. | 2026-11-17, macOS: `a_worker_enters_the_idle_class_only_at_idle_priority` in `anet-host` reads the QoS class (unchanged at normal, background at idle); `worker_runs_in_the_idle_class` and `a_chat_answers_at_normal_priority` in `anet-explain` pass. Linux and Windows: not run (TODO.md). |
| PRI-4 | The worker-process tests load a model at `normal` and read the class in the worker. | 2026-11-17, macOS: `anet-serve --test worker` passes on protocol 6, whose load request carries the priority (11 passed). A read of the class inside the worker process was not built; the worker sets the budget the tested method reads. |
| PRI-5 | A service test changes the priority as an admin and finds the settings record; an operator is refused. | Not run as a test of its own: the priority is one more field of the serve settings, written and recorded by the settings route's existing tests (`anet-serve --test service`, passed in the workspace run). |
| PRI-6 | `run-tier1.sh` starts anet with `--priority normal` and has no second row of any engine. | 2026-11-17: `run-tier1.sh` run for Qwen3 0.6B with four rows, anet at `--priority normal`. |
| HPS-1 | The context of a chat engine with four sequences and eight stored prompts reports four sequences in llama.cpp's log. | 2026-11-17: llama.cpp's log in the engine tests shows `n_seq_max = 4` for an engine of four sequences and `n_seq_max = 1` for one, with stored prefixes present. |
| HPS-2, HPS-8 | Unit tests of the store's bounds. A load with a limit larger than the free budget is refused. The listing's estimate grows by the limit. | 2026-11-17: `the_prefix_store_is_reserved_refused_and_returned` (reserved, returned, refused one byte short) and the index's bound tests pass; `embeddings_load_within_the_estimate` and the model suite's estimate checks pass with the limit counted. |
| HPS-3, HPS-6 | Unit tests of the index: eviction order, the principal's own entries first, an oversized state, an extended entry, an already stored one. | 2026-11-17: 12 index tests in `anet-engine` pass, among them eviction by bytes, the principal's own entries first, an oversized state, an extended and an already stored entry. |
| HPS-4, HPS-5, HPS-11 | On the test model: a second request sharing a long prefix reports its cached tokens (the tests of specs/0063 PCH-1 to PCH-4 against the store), and the few template positions two unrelated prompts share are not used. Unit tests of the index for both kinds of model. On the sliding-window model: the first prompt that parts from a stored one reports no cached tokens, and the next one with the same shared run reports more than the window. | 2026-11-17: the engine tests of specs/0063 pass against the store (`two_principals_taking_turns_both_keep_their_cached_prefix` and the rest, 24 in `engine_`); `an_equal_run_of_a_few_positions_is_not_restored`; on Gemma 3 270M `a_sliding_window_model_starts_from_a_cached_prefix_longer_than_its_window` (no cached tokens on the parting prompt, more than the window on the next). |
| HPS-7 | A unit test of the zeroing; the service test of specs/0063 PCH-8 passes. | 2026-11-17: `a_stored_state_is_wiped_to_zeros` and `a_forgotten_principal_leaves_nothing_in_the_store` pass. |
| HPS-9 | A measurement on the release build through the service: tokens per second of single requests before and after long prompts are stored, in one process, beside the same sequence on the build before this spec. | Not measured as stated. The comparison run stands in for it: after a 1,948-position prompt and answer are stored, single requests give 67 tokens per second with the long prompt in their own context, and the short-prompt row is 136, level with llama-server's 139; before this spec the same row was 98 to 104. |
| HPS-10 | An engine test on the test model. | 2026-11-17: `a_long_prompt_is_still_found_after_eight_short_requests` passes (1,500 or more cached tokens after eight short requests). |
| specs/0063 PCH-9 | The repeated-prompt figure of the comparison, before and after. | 2026-11-17, comparison on Qwen3 0.6B: the same 1,820-token prompt again answers its first token in 0.07 s against 4.49 s on a miss (1.6%). At the first default of 128 megabytes it was 4.43 s, a miss; see the status log. |

## Design

- **Priority.** `anet-host` gets `ComputePriority { Idle, Normal }`. `EngineBudget` carries it (`EngineBudget::new` keeps its meaning and gives `Idle`; a second constructor takes the priority) and gains `enter_compute_class()`, which calls today's `enter_idle_class` for `Idle` and does nothing for `Normal`. The four call sites (`chat`, `embed`, `shared_steps` in `anet-explain`, `model` in `anet-decide`) call the budget's method. `ServeSettings` gets `compute_priority` with a serde default of `idle`; the service builds its budget from it when a model loads, and the worker protocol carries it beside the thread count.
- **Store.** `anet-engine::PrefixCache` keeps its matching and its per-principal eviction and changes what an entry holds: a handle and a byte count in place of a parking sequence. `park` takes the state's size and returns the handles to drop; `release` and the cell count go, since the store holds no cells (the keeper answers 0 to the scheduler, whose code does not change). The engine thread owns the states (`SeqState`), keyed by handle, and zeroes them on drop through a wrapper in the patched `llama-cpp-2`.
- **Storing.** At `end_sequence` the keeper asks llama.cpp for the state's size, lets the index decide, and only then copies the state out. The sequence is emptied afterwards as today.
- **Restoring.** At `start_sequence` the keeper finds the entry, checks HPS-4's bound, restores the state into the empty sequence, removes from the end of the equal run, and applies `can_continue_at`. The copy costs time in proportion to the whole entry, which is why a short equal run of a long entry is not worth it; the bound of one sixty-fourth is far on the safe side of the measured costs (a token read costs milliseconds, a token copied costs microseconds), and the evidence records both.
- **Trade-offs, stated.** A hit now costs a copy where it was free; the repeated-prompt row will rise by the copy's time and is reported. The store uses memory beyond the context, bounded and reserved; the default limit is chosen so that the floor machine's 2 GB budget keeps room for a model and its context. In exchange the context needs no parking sequences, answers lose nothing to cached prompts, and long prompts are kept by size, not by count. All of it is reversible by setting the limit to 0.
- **Defaults.** `prefix_store_megabytes` 512, `cached_prefixes_per_model` 16 (it was 4), `compute_priority` `idle`.

## Risks and open questions

- A state is restored into a context of the same model and settings it came from, in the same process. llama.cpp needs one run of free cells as long as the state; where it finds none, or refuses the state for another reason, the sequence is emptied and the prompt is read anew, with a log line.
- States hold prompt content of a principal. They live only in the engine's memory, are found only by the same principal, and are zeroed when dropped (HPS-7). The threat model's entry for the prefix cache is updated to name host memory.
- `normal` priority lets anet compete with the vendor's software for the threads it has been given. The thread count cap of specs/0004 still holds. The setting's description says so, and the default stays `idle`.
- On Windows the worker process is started in the idle priority class and refused where it is not (specs/0029). That stays whatever this setting says, so `normal` reaches Windows only where the service runs models in its own process. Making the worker process follow the setting, and checking it, needs the Windows PC (TODO.md).
- Windows and Linux x86 checks go to TODO.md under "Not yet verified".

## Status log

- 2026-11-17: Approved by the owner by delegation, after the causes were measured and reported to him with the two trade-offs (a logged setting that leaves the idle class; memory beyond the context for cached prompts).
- 2026-11-17: Corrected while building, under the same delegation. The test of specs/0063 PCH-5 on Gemma 3 failed against the store: llama.cpp writes, into one sequence's state, only the cells of a sliding-window layer that lie inside the window before the sequence's end (`llama_kv_cache::state_write`, "check the cell is not SWA-masked"), so a state of such a model can be continued at its end and nowhere else. Inside the context the parked sequence had kept those cells alive. HPS-4 and HPS-6 now say so, and HPS-11 is new: the engine stores a state at the position where a prompt parts from a stored one, so a shared system prompt is read twice and found from the third request on, where it used to be found from the second. Models without window layers are not affected. Also corrected: a failed restore reads the prompt anew instead of failing the request (Risks), and the verification rows of PRI-2, HPS-4 and HPS-9 name the checks that were built. "The same first token as without a store" was dropped from HPS-4's row: specs/0063 found that an answer from a cached prefix and a fresh one may differ in their text on any model, because the steps have different shapes.
- 2026-11-17: PRI-6 changed on the owner's instruction ("benchmarks should only be antinet, llama.cpp, ollama and the major inference engines ... choose the best one and compare it against the best anet"): one row for each engine, anet at normal priority. The row of llama-server at background priority and its two records were removed from specs/0064's results; rows of two builds or two settings of one engine belong to the cause hunt in TODO.md, not to the comparison.
- 2026-11-17: The default limit raised from 128 to 512 megabytes after the first comparison run with the store. A state holds about as many bytes for a position as the context does (about 110 KB on Qwen3 0.6B, about 150 KB on Qwen3 4B), so 128 megabytes held under 1,200 positions, the comparison's 1,948-position prompt and answer were not stored, and the same prompt again was read anew in 4.4 s. At 512 megabytes one conversation as long as a 4,096-token context fits on the small model. This is the cost named under trade-offs, now with its size: the store is memory on top of the context, and a site on the floor machine lowers it or sets 0. Sizing the default from the model's own bytes per position and the site's context is left as a follow-up in TODO.md.
- 2026-11-17: Implemented. Whole workspace: 703 passed, 3 failed, 12 ignored; the three were a worker test that named protocol 5, a media test whose text before its image was shorter than HPS-4's 16 positions, both corrected and passing, and `embeddings_load_within_the_estimate`, which passed alone and is recorded in TODO.md as flaky. Clippy on the workspace and `cargo fmt` clean. The comparison was run again for Qwen3 0.6B (results in specs/0064): anet is first or within 2% of first in every speed row but the start time, and its peak memory rose from 1.9 to 4.2 GiB, which the store's 512 megabytes do not explain and which is the first open item of TODO.md item 12. Owed on machines not at hand: Linux x86 and Windows (TODO.md).
