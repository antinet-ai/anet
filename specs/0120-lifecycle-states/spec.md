# 0120 Lifecycles keep one stated set of states

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The lifecycle state findings of 2026-11-30 (`TODO.md`, "Lifecycle state findings") |
| Affects | Part A: `engine/crates/anet-serve` (`scheduler.rs`, `engine.rs`, `decisions.rs`, `npu_card/chat.rs`), `anet-pipeline`, `anet-records` (`store.rs`), `anet-explain` (`engine_thread.rs`), `anet-client`, `anet-client-c`, `anet-host-helper` (`apply.rs`). Later parts are added by amendment and name their own files. |
| Approved by | Ibrahim Rayamah, 2026-11-30 ("record and solve them, consider the entire project as context in order not to create a new problem while solving one") |

## Problem and outcome

A site runs anet for months without a restart. Several of its lifecycles are not written down as states: a request's place in a queue is a counter raised before a wait and lowered after it, a loaded model is a map entry beside a lock and three fields, an explanation is an enum with an `Option` inside it, a day of records is a key that is either in a map or not. Each of these lets the code reach a combination nobody meant, and the site sees it as a model that answers "queue full" for ever after a few dropped connections, an answer cut off by the idle sweep, an explanation that can never be read again, or records that read back as shredded after a full disk.

Outcome: every lifecycle in scope has its states stated in one place and changes them at one point, each unmeant combination found on 2026-11-30 is either unreachable or handled, and a test that reaches for it shows so. Nothing a site relies on today changes except where this spec says so.

## Intent

Fix the lifecycle defects found by reading the code on 2026-11-30, the highest risk first, each with a test that fails before the fix, without changing any behaviour the fix does not need.

## Context

- The findings come from a full read of the first-party crates and the SDKs on 2026-11-30. Read from source, not run. The eleven high-risk ones were read a second time before this spec was written.
- axum drops a handler's future when its HTTP/1 client disconnects. Cited (hyper's connection dispatcher); the tests of LCS-1 and LCS-8 drop the future themselves, which is the same event.
- `ManagedEngine::load` holds the `loading` mutex for the whole of a load and calls `ensure_ready` on a model that is already loaded (`engine.rs`). Read from source.
- A card chat answer holds its worker's mutex from its first message to its last (`npu_card/chat.rs`, `Answer::run`). Read from source.
- `PendingExplanation::wait` takes the handle by value and checks `ReadExplanation` before it waits, so a refusal uses the handle up (`anet-pipeline/src/lib.rs`). Read from source.
- The day keys of the decision records are one JSON file, `day-keys.json`, replaced whole by a rename (`anet-records/src/store.rs`, `write_key_file`). Read from source. Its reader ignores fields it does not know.
- A model with recurrent layers cannot have its memory cut at a position; the engine already keeps no stored prefixes for one (specs/0063 PCH-5). Read from source.
- A fresh `Command::Complete` always arrives with `grammar_is_ready: false`; only the grammar thread sends one with `true` (`engine_loop.rs`, `engine_thread.rs`). Read from source.
- A person's session belongs to its connection: the service ends it when the connection closes (specs/0015). So a client whose connection ended cannot continue, by design; what this spec changes is how it gets there and what it says.
- The host helper's programs are named by path and replaced by scripts in its tests (`anet-host-helper/tests/helper.rs`). No NetworkManager is at hand here.
- Another session is implementing specs/0119 in `anet-serve/src/service.rs`, `listener.rs` and `anet-trust/src/security_log.rs`. The three findings in those files are Part B and wait for that work to be committed.

## Scope

In, Part A (this approval):
- The queue's waiting count.
- A loaded model's unload against requests in flight and a load in progress, and the listing's `loaded` mark.
- A card chat model's readiness check and an answer stopped before it starts.
- An explanation's slot.
- The day keys of the decision records.
- Drafting on a model whose memory cannot be cut.
- A cancel while a request's grammar compiles.
- The Rust and C clients' streams, their token, and a call from inside a stream callback.
- The host helper's address change through `nmcli`.

In, added by amendment before their code is written:
- Part B: the service's start and stop sequence, the security log's directory, the network connection's first-request deadline.
- Part C: the medium-risk findings.
- Part D: the low-risk findings that are defects.

Out:
- An explicit unload (`reason: requested`) of a model with requests in flight. It ends those answers today and keeps doing so: the person who asked for it decided.
- A card answer that its caller left after it started. The card finishes it, bounded by its token limit (specs/0094 CCR), because the worker protocol has no stop message; for that tail the model can count as idle.
- Reconnecting a client whose connection ended.
- The imported sub-engines, the Python tools and the Windows-only files, which were not read.

## Requirements

| ID | Requirement |
|---|---|
| LCS-1 | WHEN a request stops waiting for a model's turn for any reason, including its future being dropped, the queue SHALL no longer count it as waiting. |
| LCS-2 | The engine SHALL unload a model for idleness or for room only if, under the same lock that removes it, the model is unpinned and has no request in flight, and for idleness only if it is still idle past its keep-alive. |
| LCS-3 | WHILE a model is being loaded or a model's runtime is being released, the engine SHALL NOT start another load or release. |
| LCS-4 | The model listing SHALL mark a bundle `loaded` only when the bundle with that digest is the one in memory. |
| LCS-5 | WHEN the engine checks that a loaded card chat model is ready and its worker is busy with an answer, the check SHALL return at once without waiting for that answer. |
| LCS-6 | IF the caller of a card chat answer has stopped it before the answer reached its worker, THEN the answer SHALL send nothing to the worker. |
| LCS-7 | The explanation slot of a decision SHALL be in exactly one of four states: advice, pending with its handle, waiting, or done. |
| LCS-8 | WHEN a reader starts the wait for an explanation, the wait SHALL finish and store its outcome whether or not that reader is still there, and every later reader SHALL get that outcome. |
| LCS-9 | IF the wait is refused because the reader's session may not read the explanation, THEN the slot SHALL return to pending with its handle and the reader SHALL get the refusal. |
| LCS-10 | IF the wait itself fails to finish, THEN the slot SHALL be done with a failure that says so, and SHALL NOT stay waiting. |
| LCS-11 | The records SHALL hold a day key in memory only after the key file that contains it is on disk, and SHALL forget one only after the key file without it is on disk. |
| LCS-12 | A day of records SHALL be in one of four states kept in the key file: never keyed, keyed, shredded with its event owed, shredded. |
| LCS-13 | IF a record is stamped into a shredded day, THEN the records SHALL refuse it and SHALL NOT make a key for that day. |
| LCS-14 | WHEN `shred_day` is called for a day that is shredded with its event owed, the records SHALL record `records_shredded` for it and mark it shredded. |
| LCS-15 | A key file written before this spec SHALL open with no day shredded, and SHALL keep its day keys. |
| LCS-16 | WHERE a model's memory cannot be cut at a position, the engine SHALL draft no tokens for it. |
| LCS-17 | WHEN a request is cancelled, or every request is cancelled, while its grammar compiles, the engine SHALL drop the request when the compile returns and SHALL NOT run it. |
| LCS-18 | WHEN a chat stream of the Rust client returns a connection error, a timeout or a cut, every later call to `next` SHALL return `None`. |
| LCS-19 | The Rust client SHALL offer a way to read a chat stream to its end without its chunks, and the C client SHALL use it when a chunk cannot be read or written, so that the connection and its session outlive the failed call. |
| LCS-20 | IF a C client function is called from inside a stream callback on the same thread, THEN it SHALL return an error that says so, and SHALL NOT block or abort. |
| LCS-21 | WHEN `logout` is answered with a refusal that says the session has ended, the Rust client SHALL forget its token. |
| LCS-22 | WHEN the host helper changes an interface's address through `nmcli`, it SHALL bring the new profile up before it removes the old one. |
| LCS-23 | IF the new profile cannot be added or brought up, THEN the host helper SHALL remove it, SHALL bring the old profile up again where one existed, and SHALL report the failure. |
| LCS-24 | The DNS servers set for an interface through `nmcli` SHALL survive a later address change of that interface. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| LCS-1 | Unit test in `scheduler.rs`: hold the turn, start `max_queue` waits, drop them, release the turn; `waiting()` is 0 and a new request gets its turn. | Owed |
| LCS-2 | Unit tests in `engine.rs` with a stub runtime: a model with a request in flight survives `unload_idle` at keep-alive 0 and a load that needs room; it is unloaded once the request ends. | Owed |
| LCS-3 | Unit test in `engine.rs`: a runtime whose release blocks; a load of the same name started meanwhile begins only after the release ended. | Owed |
| LCS-4 | Unit test in `engine.rs`: load version 1, import version 2; the listing shows version 2 with `loaded: false`, and `loaded()` still names the model. | Owed |
| LCS-5, LCS-6 | Unit tests in `npu_card/chat.rs` on the slot: `ensure_ready` returns while the slot is held; an answer stopped before `run` leaves a stand-in worker unasked. | Owed |
| LCS-7 to LCS-10 | Tests in `decisions.rs` with a stub pipeline: a reader dropped mid-wait, then a second reader gets the text; a refused reader, then a permitted one gets the text; a wait whose explainer is gone gives a failure, twice. | Owed |
| LCS-11 | Unit test in `anet-records`: the key file's folder made unwritable, an append fails, and after the folder is writable again the same day appends and reads back. | Owed |
| LCS-12 to LCS-14 | Unit tests: a record stamped into a shredded day is refused; a key file with a day marked owed gets its event on the next `shred_day` and a second call is `NotShreddable`. | Owed |
| LCS-15 | Unit test: a key file in the old format opens and reads its records. | Owed |
| LCS-16 | Unit test of the function that sets the scheduler's draft limit; no model with recurrent layers is at hand, so the run on one is owed. | Owed |
| LCS-17 | Engine test with the test model: a request with an uncompiled grammar is cancelled at once; its stream ends and the engine's statistics show no request run. | Owed |
| LCS-18, LCS-19, LCS-21 | Tests in `anet-client/tests` against the stub service: after a cut stream `next` is `None`; after `finish` a second request on the same connection answers; a refused logout clears the token. | Owed |
| LCS-20 | Test in `anet-client-c`: a callback that calls `anet_client_chat` on its own client gets an error and the outer call still completes. | Owed |
| LCS-22 to LCS-24 | Tests in `anet-host-helper/tests/helper.rs` with stand-in programs: the order of commands on success, the commands after a failed `up`, and the DNS servers carried into the new profile. A run against NetworkManager is owed (`TODO.md`). | Owed |
| All | `cargo fmt --all`; `cargo clippy --all-targets -- -D warnings` and `cargo test` on every crate touched. | Owed |

## Design

One rule runs through every fix: the lifecycle's state lives in one value, and it changes at one point that is held for the whole of the change. Where that needs a new type it is a small enum or a guard beside the code that uses it, not a shared state-machine library; nothing here is common enough to share.

**The queue (LCS-1).** `turn` takes a guard that raises the count when it is made and lowers it when it is dropped, so the count follows the wait itself. Alternative: lower the count in the caller's own drop. Rejected: three callers would each have to remember.

**The loaded model (LCS-2 to LCS-4).** The sweep and the load's room-making pick a model and remove it under one hold of the `loaded` lock, with the idle test inside it; they release the runtime after the lock is dropped, as today. Every load and every release runs under the `loading` mutex, which the idle sweep and an explicit unload now take as well; the lock order is `loading`, then `loaded`, and no path takes them the other way. The listing compares digests. Trade-off: the idle sweep waits behind a load in progress, which takes seconds; it runs on its own timer and loses nothing by it. Alternative: a per-model state `Loading`/`Loaded`/`Unloading` in the map. Rejected for now: it changes every reader of the map, and the mutex already is that state for the engine as a whole.

**The card chat model (LCS-5, LCS-6).** `ensure_ready` tries the slot's lock: a held slot means an answer is running on the worker, and that answer starts a worker itself if it finds none. An answer checks its stop flag after it gets the slot and before it sends its first message. Without LCS-5, LCS-3 would make things worse: one card answer would hold up every unload as well as every load.

**The explanation slot (LCS-7 to LCS-10).** `SlotState` becomes `Advice`, `Pending(handle)`, `Waiting`, `Done(outcome)`. The first reader starts a task of its own that owns the slot's lock, moves the handle out, waits and stores the outcome; the reader awaits that task, so a reader that leaves does not take the transition with it. While the wait runs the slot holds `Done(Failed(..))` with a text that says the wait did not finish, which is what stays if the wait panics. The pipeline gains `PendingExplanation::try_wait`, which hands the handle back with a refusal; `wait` keeps its signature and calls it. Alternative: `wait(&self)`. Rejected: a second call after the outcome was read would report the explanation lost.

**The day keys (LCS-11 to LCS-15).** The key file gains `shredded`, a map from a day to whether its event is recorded, read as empty when absent. A change is made on a copy, written, and only then put in memory. `shred_day` writes the day as owed, records the event, then writes it as recorded; a retry finishes what was cut off. Trade-off: an engine rolled back to a release before this spec rewrites the file without `shredded` and so forgets which days were shredded; their keys stay gone. Reversible: the field can be dropped by a later format change.

**Drafting (LCS-16).** The draft limit handed to the scheduler is 0 where the memory cannot be cut.

**Cancel while compiling (LCS-17).** The engine thread keeps the ids whose grammar is compiling. A cancel removes the id; a command that comes back from the grammar thread is run only if its id is still there.

**The clients (LCS-18 to LCS-21).** A stream sets `finished` on every error that ends the body. `ChatStream::finish` reads to `[DONE]` and drops the chunks. The C client marks the thread while a callback runs and refuses a call made under that mark; a lock that is merely held by another thread still waits, as today. Alternative: `try_lock` in every call. Rejected: two threads sharing one client would get errors where they wait today.

**The address change (LCS-22 to LCS-24).** The new profile is added as `anet-<interface>-next` (any stale one is deleted first), with the DNS settings of the old profile read through `nmcli -g` and carried over. It is brought up; then the old profile is deleted and the new one renamed to `anet-<interface>`. A failure before the rename deletes the new profile and brings the old one up again. Alternative: `connection modify` on the old profile. Rejected: a failed `up` leaves the stored profile changed with no record of what it was.

## Risks and open questions

- Nothing here was found by a failing run, so each fix's test is written to fail on the code as it is; a test that passes before its fix is a finding of its own and is recorded.
- The `nmcli` sequence is checked against stand-in programs only.
- LCS-16 is not run on a model with recurrent layers.
- The other session's uncommitted work shares the `anet-serve` crate; every change here is made so the crate compiles at each step, and Part B waits for specs/0119 to be committed.

## Status log

- 2026-11-30: Drafted and approved. Ibrahim Rayamah's instruction after the findings were reported: "record and solve them, consider the entire project as context in order not to create a new problem while solving one". Choices delegated by that instruction and taken here: one spec in parts; an explicit unload keeps ending the answers in flight; a client whose connection ended is not reconnected.
