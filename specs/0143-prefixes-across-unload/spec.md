# 0143 Stored prefixes outlive their model's unload

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's instruction of 2026-12-09 to finish the open engine work, the home-box finding "Saved prompt prefixes are lost whenever a model unloads" among it ("finsih these work and push all decsions are on you including critical ones"); `TODO.md` "Cached prefixes are lost on every unload" |
| Affects | `engine/crates/anet-explain` (`prefix_park.rs`, new; `prefix_store.rs`: parking and wiping on drop; `engine_loop.rs`: `ModelEngine::start_with_park`; `engine_thread.rs`; `engine_store_tests.rs`), `engine/crates/anet-trust` (`access/sessions.rs`: `serve.prefix_park_seconds`), `engine/crates/anet-serve` (`engine.rs`: the in-process runtime's park, room made from it first, a gone principal's and an old store's prefixes dropped; `npu_card/runtime.rs`, `worker/runtime.rs`; `tests/model.rs`), `docs/engine.md`, `security/threat-model.md` |
| Approved by | Ibrahim Rayamah, 2026-12-09, by the instruction quoted above |
| Model change | No |

## Problem and outcome

A person who comes back to a conversation after the model was unloaded waits for the model to load and then for the whole conversation to be read again: on the home floor box a 1,400-token conversation took 17.7 s from the start against 0.6 s with its prefix kept. specs/0138 keeps a model loaded for two hours, so any pause longer than that, a lunch break or the next shift, still costs the re-read.

Outcome: after an unload, the next load of the same model with the same settings starts with the prefixes the model had stored, so a conversation continued after any pause up to a day reads only its new part.

## Intent

Keep a chat model's prefix store in host memory, under its existing reservation, while the model is unloaded, and hand it to the model's next matching load.

## Context

- **Measured** (floor box, 2026-12-06, specs/0138): 17.7 s to read a 1,401-token conversation from the start, 0.6 s with 1,400 tokens cached; a reload took 9.3 s.
- **Read from source** (`prefix_store.rs` at `6c72af47`): the store holds each finished sequence as a llama.cpp sequence state in host memory, outside the model's context, under a reservation taken from the engine's budget when the engine starts; a state restores into any context of the same model and configuration.
- **Read from source** (`engine_loop.rs`): unloading drops the engine handle, which shuts the engine thread down; the store went with it, and its states were freed without being wiped, although they hold the prompts' content.
- **Read from source** (`engine.rs`): only the in-process runtime holds stores in the service's process; worker processes hold theirs in their own process.
- **Measured** (floor box, specs/0138): the store of the floor model holds about 1 GB at most, against about 5 GB of weights freed by the unload.

## Scope

In: the in-process runtime's chat models; one parked store, of the model unloaded last.

Out: worker processes (their store ends with their process); keeping prefixes across a service restart, which would put prompts on disk and needs its own key and retention design (`TODO.md` item 11.10).

## Requirements

| ID | Requirement |
|---|---|
| PRK-1 | WHEN an in-process chat model's engine shuts down, it SHALL park its stored prefixes, with their memory reservation, tagged with the model's digest and the engine settings; the rewind points of requests that never ended and the spare buffers SHALL be wiped and freed. |
| PRK-2 | WHEN a chat model loads with a tag equal to the parked store's, its engine SHALL start with that store. |
| PRK-3 | WHEN a chat model loads with another tag, the parked store SHALL be dropped before the load reserves memory; WHEN any load is refused for memory, the parked store SHALL be dropped and the load tried again before an idle model is unloaded. |
| PRK-4 | WHEN a principal is disabled or removed, its parked prefixes SHALL be dropped as its loaded models' are. |
| PRK-5 | The parked store SHALL be dropped once it has waited `serve.prefix_park_seconds` (default 86,400, at most 604,800, 0 parks nothing). |
| PRK-6 | Every stored state and rewind point SHALL be wiped before its memory is freed, whether its store ends with the engine or leaves the park. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| PRK-1, PRK-2 | Engine test on the test model: an engine with a park answers, ends, its prefixes are parked; the next engine of the same tag starts with them and reads the same prompt again at its last token only. Service test: `keep_alive_seconds` 0, a request, the idle unload, the same request after the reload reads one token. | Passed 2026-12-09 on macOS arm64: `stored_prefixes_outlive_their_engine_in_the_park` (`anet-explain`), `a_reloaded_model_starts_from_the_prefixes_it_parked` (`anet-serve/tests/model.rs`, two loads, the second request cached all but one input token). |
| PRK-3 to PRK-5 | Engine test: another tag gets nothing and `release_unless` drops the store; `forget_owner` drops one owner's prefixes; `expire` keeps a fresh store and drops one past its wait. Code read of the load's room making and the timer. Settings bound unit test. | Passed 2026-12-09 on macOS arm64: `a_parked_store_goes_to_its_own_tag_only_and_leaves_when_told`; code read of `ManagedEngine::load`, `forget_owners` and `unload_idle`; `prefix_park_seconds` bounded in `ServeSettings::validate`. |
| PRK-6 | Code read: `Drop for PrefixStore` wipes every state and rewind point; `drop_pending_rewind_point` wipes. The existing `a_stored_state_is_wiped_to_zeros` passes. | Passed 2026-12-09 on macOS arm64. |

## Design

`anet_explain::prefix_park::PrefixPark` holds at most one parked store with its tag and the time it was parked. `ModelEngine::start_with_park` takes the park and the tag; the engine thread takes a matching store out of the park before it starts, instead of reserving a new one, and on shutdown moves its store into the park after dropping what only running requests needed. The store keeps its `MemoryReservation`, so the budget counts parked prefixes exactly as it counted them while the model was loaded, and `/v1/status` shows them in the reserved bytes.

The in-process runtime owns one park. A chat load drops a parked store of another tag before it loads, so a different model never waits on memory a store holds; a load refused for memory drops the park before unloading an idle model, since nothing uses parked prefixes. The service's timer drops a store past its wait, and the sweep that drops a gone principal's cached prefixes drops its parked ones too. The worker and card runtimes have no park.

Alternatives:
- **An encrypted store on disk**: survives restarts, but puts prompt content at rest, needs a key and retention design and writes up to a gigabyte per unload; not needed for pauses within a day.
- **Not unloading the model**: keeps 5 GB on the floor box for hours; the weights are what the unload is for.
- **Several parked stores**: alternating models would keep each other's stores, but on the 8 GB floor only one fits beside a model.

## Risks and open questions

- Up to a day of conversations stays in host memory after the model unloads. It is wiped on release, dropped for a gone principal, bounded by the store's own limit and by `prefix_park_seconds`, which a site can set to 0.
- On a machine near its memory cap the first load of another model pays for dropping the park, which is a free of host memory and costs no measurable time.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-09 | Draft | Claude for Ibrahim Rayamah | Written from the home-box finding of 2026-12-06. |
| 2026-12-09 | Approved | Ibrahim Rayamah | By the instruction of 2026-12-09 quoted in the header. |
| 2026-12-10 | Implemented | Claude for Ibrahim Rayamah | Every requirement passed on macOS arm64 on 2026-12-09 (owner's instruction of 2026-12-10 to finish the specs that need no floor box). |
