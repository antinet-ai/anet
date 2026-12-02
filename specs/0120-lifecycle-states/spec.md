# 0120 Lifecycles keep one stated set of states

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The lifecycle state findings of 2026-11-30 (`TODO.md`, "Lifecycle state findings") |
| Affects | Part A: `engine/crates/anet-serve` (`scheduler.rs`, `engine.rs`, `decisions.rs`, `npu_card/chat.rs`), `anet-pipeline`, `anet-records` (`store.rs`), `anet-explain` (`engine_thread.rs`), `anet-client`, `anet-client-c`, `anet-host-helper` (`apply.rs`). Part B: `engine/crates/anet-serve/src/service.rs`. Part C1: `engine/crates/anet-trust/src/access` (`mod.rs`, `principals.rs`, `sessions.rs`). Part C2: `engine/crates/anet-serve` (`sessions.rs`, `api/mod.rs`, `api/stream.rs`, `api/model_import.rs`, `api/typed.rs`, `api/signed_bundle.rs`, `service.rs`), `engine/crates/anet-trust/src/store.rs`. Later parts are added by amendment and name their own files. |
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
- The security log refuses a log whose last line is cut off, and never truncates a record file (specs/0003 LOG-9, LOG-10, and its test of a truncated last line). Read from that spec on 2026-11-30, after the finding was reported as a defect: it is the specified behaviour. What is missing is a way for a site to recover such a log, which is a decision about a security control and is not taken here (`TODO.md`, "Decisions needed").
- axum's graceful shutdown waits for every open connection. `/v1/vision/events` and a camera's live stream end only when the vision worker ends them (`api/vision.rs`). Read from source.
- axum 0.8's `serve` exposes none of hyper's connection timers, so a deadline for a connection's first request means replacing it with an accept loop of our own. Read from source. That is Part C, with research.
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
- Part B (added 2026-11-30): the service's start and stop sequence.
- Part C1 (added 2026-11-30): a person's lockout, login and credential changes.
- Part C2 (added 2026-11-30): the connection's cached program session, a streamed answer's place in flight, an import's staging directory.
- Part C, further: the other medium-risk findings.
- Part D: the low-risk findings that are defects.

Out:
- The security log's cut-off last line and its unfinished creation: specified by specs/0003, see Context. The unfinished creation is closed from the other side in Part C, where `anet setup` builds a site beside its place and moves it in whole.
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
| LCS-25 | WHEN the service is told to stop, it SHALL stop the vision worker at once, beside the wait for its open connections, so that a stream only that worker ends does not hold the stop back. |
| LCS-26 | IF a step of the service's start fails after `serve_started` is recorded, THEN the service SHALL stop what it had started, remove its socket, record `serve_stopped`, and return that step's failure. |
| LCS-27 | The service SHALL stop what it started in one place, in one order, whether it stops because it was told to or because its start failed. |
| LCS-28 | WHEN a person gives a wrong current password to change their own, the engine SHALL count it as a failed login under specs/0014 ACC-8: the fifth within the window locks the principal, records `principal_locked` and ends its sessions. |
| LCS-29 | WHEN a login's password has been checked, the engine SHALL open the session only if, under the same lock that opens it, the principal is still enabled, still not locked, and still holds the password that was checked; otherwise it SHALL refuse the login and count nothing against the principal. |
| LCS-30 | WHEN a SecurityAdmin sets a person's password or registers a program's keys, the engine SHALL end that principal's sessions, and WHEN a person changes their own password it SHALL end that person's other sessions, each with `session_ended` and the reason `credential_changed`. A session that changes its own principal's password stays open. |
| LCS-31 | The listing of principals SHALL show a lock only while it holds. |
| LCS-32 | WHEN a request arrives on a connection whose cached program session the access layer has ended, the service SHALL forget that session and log the peer in again for the same request, whatever route it is for. |
| LCS-33 | The service SHALL forget a connection's cached program session only when that session has ended. |
| LCS-34 | WHILE a chat answer started over the API is being generated, streamed or not, the service SHALL count its request among its session's requests in flight. |
| LCS-35 | WHEN an import over the connection ends, by success, by refusal or by its request being dropped, the service SHALL remove that import's staging directory. |
| LCS-36 | IF the model store refuses or fails an import after it began copying the bundle, THEN it SHALL remove the copy from its staging directory. |
| LCS-37 | WHERE a chat request has tools in effect and stop strings, the service SHALL apply the stop strings to the reply text of the answer, and SHALL NOT apply them to the JSON the answer is generated as. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| LCS-1 | Unit test in `scheduler.rs`: hold the turn, start `max_queue` waits, drop them, release the turn; `waiting()` is 0 and a new request gets its turn. | macOS arm64, 2026-11-30: `a_wait_that_is_dropped_is_no_longer_counted` failed on the code as it was (the count stayed at 2) and passes with the guard; `a_full_queue_refuses_and_counts_only_those_waiting` passes. |
| LCS-2 | Unit tests in `engine.rs` with a stub runtime: a model with a request in flight survives `unload_idle` at keep-alive 0 and a load that needs room; it is unloaded once the request ends. | macOS arm64, 2026-11-30: `room_is_made_from_the_longest_idle_model_and_never_from_one_in_use` and `the_idle_sweep_leaves_a_model_with_a_request_in_flight` pass on the table functions with a stub runtime. |
| LCS-3 | Unit test in `engine.rs`: a runtime whose release blocks; a load of the same name started meanwhile begins only after the release ended. | macOS arm64, 2026-11-30: by review: `load`, `unload`, `unload_idle` and `unload_one_idle` are the only paths that load or release, and each holds `loading`; `tests/model.rs` (29 passed) and `tests/worker.rs` (11 passed) load, unload and make room through them. No unit test: it would need a signed store. |
| LCS-4 | Unit test in `engine.rs`: load version 1, import version 2; the listing shows version 2 with `loaded: false`, and `loaded()` still names the model. | macOS arm64, 2026-11-30: `a_bundle_is_loaded_only_when_its_own_digest_is_in_memory` passes. |
| LCS-5, LCS-6 | Unit tests in `npu_card/chat.rs` on the slot: `ensure_ready` returns while the slot is held; an answer stopped before `run` leaves a stand-in worker unasked. | Linux arm64 container, 2026-11-30: `a_readiness_check_does_not_wait_for_a_busy_worker`, `a_readiness_check_starts_a_worker_where_there_is_none` and `an_answer_stopped_before_it_reaches_the_worker_starts_nothing` pass (13 card chat unit tests passed). |
| LCS-7 to LCS-10 | Tests in `decisions.rs` with a stub pipeline: a reader dropped mid-wait, then a second reader gets the text; a refused reader, then a permitted one gets the text; a wait whose explainer is gone gives a failure, twice. | macOS arm64, 2026-11-30: five tests in `decisions.rs` pass: a reader that leaves mid-wait, a refused reader, a lost explanation, a wait that panics, advice. They were written with the new slot, so none ran against the old one; the old slot's stuck state was read, not run. |
| LCS-11 | Unit test in `anet-records`: the key file's folder made unwritable, an append fails, and after the folder is writable again the same day appends and reads back. | macOS arm64, 2026-11-30: `a_day_key_that_could_not_be_written_seals_nothing` failed on the code as it was (the key stayed in memory after the failed write) and passes now. |
| LCS-12 to LCS-14 | Unit tests: a record stamped into a shredded day is refused; a key file with a day marked owed gets its event on the next `shred_day` and a second call is `NotShreddable`. | macOS arm64, 2026-11-30: `a_record_stamped_into_a_shredded_day_is_refused` and `a_shredding_cut_off_before_its_event_is_finished_by_a_retry` failed on the code as it was and pass now; `a_key_file_with_a_day_both_keyed_and_shredded_is_refused` passes. The whole suite: 18 passed. |
| LCS-15 | Unit test: a key file in the old format opens and reads its records. | macOS arm64, 2026-11-30: `a_key_file_from_before_opens_with_its_keys` passes. |
| LCS-16 | Unit test of the function that sets the scheduler's draft limit; no model with recurrent layers is at hand, so the run on one is owed. | macOS arm64, 2026-11-30: `a_model_whose_memory_cannot_be_cut_drafts_nothing` passes; the run on a model with recurrent layers is owed (`TODO.md`). |
| LCS-17 | Engine test with the test model: a request with an uncompiled grammar is cancelled at once; its stream ends and the engine's statistics show no request run. | macOS arm64, 2026-11-30: `a_request_cancelled_while_its_grammar_compiles_is_never_run` on Qwen3 0.6B failed on the code as it was (the request ran) and passes now; `anet-explain` 108 passed. |
| LCS-18, LCS-19, LCS-21 | Tests in `anet-client/tests` against the stub service: after a cut stream `next` is `None`; after `finish` a second request on the same connection answers; a refused logout clears the token. | macOS arm64, 2026-11-30: against a scripted service in `anet-client/src/lifecycle_tests.rs`: `a_stream_that_is_cut_ends_after_its_error` and `a_logout_refused_because_the_session_ended_forgets_the_token` fail with their fix taken out and pass with it; `a_stream_finished_after_a_bad_chunk_leaves_the_connection_usable` and `a_logout_that_failed_for_another_reason_keeps_the_token` pass. |
| LCS-20 | Test in `anet-client-c`: a callback that calls `anet_client_chat` on its own client gets an error and the outer call still completes. | macOS arm64, 2026-11-30: `a_call_from_inside_a_stream_callback_is_refused_until_the_callback_returns` passes: the refusal, on a client call and before the client is read, and its end with the callback. |
| LCS-22 to LCS-24 | Tests in `anet-host-helper/tests/helper.rs` with stand-in programs: the order of commands on success, the commands after a failed `up`, and the DNS servers carried into the new profile. A run against NetworkManager is owed (`TODO.md`). | macOS arm64, 2026-11-30: `an_address_change_brings_the_new_profile_up_before_it_removes_the_old`, `a_new_profile_that_does_not_come_up_is_undone`, `a_first_profile_that_does_not_come_up_is_removed` and `a_change_that_stopped_before_its_rename_is_finished_first` pass with stand-in programs (8 passed in all). A run against NetworkManager is owed (`TODO.md`). |
| LCS-25 | Service test in `tests/vision.rs` (Linux, cgroup container): with `/v1/vision/events` open, the service is told to stop and returns within seconds, with `serve_stopped` recorded. | Linux arm64 cgroup container, 2026-11-30: `a_stop_is_not_held_by_an_open_events_stream` failed on the code as it was ("the stop waited for the open events stream: Elapsed") and passes now in 7 s. Part C2 later changed `service.rs` only in the import staging directory, which this test does not reach. |
| LCS-26, LCS-27 | Service test in `tests/service.rs`: a network listener asked for on a port already in use; `run` returns the bind failure, the socket file is gone, and the log holds `serve_started` followed by `serve_stopped`. | macOS arm64, 2026-12-02: `a_start_that_fails_after_serve_started_is_torn_down` failed on the code as it was and passes now. |
| LCS-28 | `wrong_current_passwords_lock_the_principal` in `anet-trust/tests/access.rs`. | macOS arm64, 2026-11-30: passes; the access suite 30 passed. |
| LCS-29 | `a_principal_disabled_during_its_login_gets_no_session`: three other logins queued first hold the login in its password check while the principal is disabled; the refusal recorded is the new one. | macOS arm64, 2026-11-30: passes. |
| LCS-30 | `a_credential_change_ends_the_sessions_of_the_old_credential`: a person's own change, an administrator's reset and a program's new keys. | macOS arm64, 2026-11-30: passes. |
| LCS-31 | `a_lock_that_ran_out_is_not_listed`, with the test clock. | macOS arm64, 2026-11-30: passes. |
| LCS-32, LCS-33 | Service test `a_program_whose_session_ended_is_logged_in_again_by_its_next_request`: the bound program's principal is disabled and enabled again under the running service; its next requests on the same connection answer 200. | macOS arm64, 2026-12-02: failed on the code as it was and passes now. |
| LCS-34 | Service test `a_streamed_answer_is_in_flight_until_it_ends`: a browser session with two endless streams open is refused a third request as `too_many_in_flight`, and gets one once a stream's reader has left. | macOS arm64, 2026-12-02: on the code as it was the third request never came back (the test was still running after 60 s and was stopped); it passes now. |
| LCS-35 | Unit test `a_staging_directory_is_removed_however_its_import_ends`; the import suites (`tests/bundles.rs`, `tests/typed.rs`, `tests/model.rs`). | macOS arm64, 2026-12-02: the unit test passes; bundles 1, typed 3 (5 need models not here and are ignored), model 29 passed. |
| LCS-36 | `source_changed_after_signing_is_refused_on_import` in `anet-trust/tests/store.rs`, extended: after the refusal the store's staging directory is empty. | macOS arm64, 2026-12-02: passes; the store suite 28 passed. |
| LCS-37 | Service test `a_stop_string_with_tools_cuts_the_reply_and_not_its_json` (the stop string `}`); unit tests `a_matcher_whose_stops_were_taken_emits_everything` and `a_reply_is_cut_at_the_stop_string_that_comes_first`. | macOS arm64, 2026-12-02: the service test failed on the code as it was and passes now; both unit tests pass. |
| All | `cargo fmt --all`; `cargo clippy --all-targets -- -D warnings` and `cargo test` on every crate touched. | macOS arm64, 2026-12-02: `cargo fmt --all -- --check` clean; clippy with `-D warnings` clean on anet-serve, anet-trust, anet-access, anet-records and anet-pipeline (Part A crates on 2026-11-30); anet-serve: lib 102, service 39, model 29, worker 11, decisions 2, media 3, embeddings 3, typed 3, bundles 1 passed, none failed. Linux-only card and vision suites as in their rows. |

## Design

One rule runs through every fix: the lifecycle's state lives in one value, and it changes at one point that is held for the whole of the change. Where that needs a new type it is a small enum or a guard beside the code that uses it, not a shared state-machine library; nothing here is common enough to share.

**The queue (LCS-1).** `turn` takes a guard that raises the count when it is made and lowers it when it is dropped, so the count follows the wait itself. Alternative: lower the count in the caller's own drop. Rejected: three callers would each have to remember.

**The loaded model (LCS-2 to LCS-4).** The sweep and the load's room-making pick a model and remove it under one hold of the `loaded` lock, with the idle test inside it; they release the runtime after the lock is dropped, as today. Every load and every release runs under the `loading` mutex; the lock order is `loading`, then `loaded`, and no path takes them the other way. An explicit unload waits for the mutex, so its route runs it off the request threads, as a load is run. The idle sweep runs on the service's timer, which must not wait minutes for a load: it tries the mutex and, while a load runs, skips its turn; the next sweep finds the same idle models. The listing compares digests. Alternative: a per-model state `Loading`/`Loaded`/`Unloading` in the map. Rejected for now: it changes every reader of the map, and the mutex already is that state for the engine as a whole.

**The card chat model (LCS-5, LCS-6).** `ensure_ready` tries the slot's lock: a held slot means an answer is running on the worker, and that answer starts a worker itself if it finds none. An answer checks its stop flag after it gets the slot and before it sends its first message. Without LCS-5, LCS-3 would make things worse: one card answer would hold up every unload as well as every load.

**The explanation slot (LCS-7 to LCS-10).** `SlotState` becomes `Advice`, `Pending(handle)`, `Waiting`, `Done(outcome)`. The first reader starts a task of its own that owns the slot's lock, moves the handle out, waits and stores the outcome; the reader awaits that task, so a reader that leaves does not take the transition with it. The task holds the lock through a guard that, if it is dropped while the slot is still `Waiting` (the wait panicked), stores a failure that says the wait did not finish. An explanation whose record could not be written is done with a failure that says so; its first reader gets the error itself. The pipeline gains `PendingExplanation::try_wait`, which hands the handle back with a refusal; `wait` keeps its signature and calls it. Alternative: `wait(&self)`. Rejected: a second call after the outcome was read would report the explanation lost.

**The day keys (LCS-11 to LCS-15).** The key file gains `shredded`, a map from a day to whether its event is recorded, read as empty when absent. A change is made on a copy, written, and only then put in memory. `shred_day` writes the day as owed, records the event, then writes it as recorded, all under the key file's lock; a retry finishes what was cut off. If only the last write fails, the retry records the event a second time, which over-reports and loses nothing. A key file that names a day as both keyed and shredded is refused. Trade-off: an engine rolled back to a release before this spec rewrites the file without `shredded` and so forgets which days were shredded; their keys stay gone. Reversible: the field can be dropped by a later format change.

**Drafting (LCS-16).** The draft limit handed to the scheduler is 0 where the memory cannot be cut.

**Cancel while compiling (LCS-17).** The engine thread keeps the ids whose grammar is compiling. A cancel removes the id; a command that comes back from the grammar thread is run only if its id is still there.

**The clients (LCS-18 to LCS-21).** A stream sets `finished` on every error that ends the body. `ChatStream::finish` reads to `[DONE]` and drops the chunks. The C client marks the thread while a callback runs and refuses a call made under that mark; a lock that is merely held by another thread still waits, as today. Alternative: `try_lock` in every call. Rejected: two threads sharing one client would get errors where they wait today.

**The address change (LCS-22 to LCS-24).** The new profile is `anet-<interface>-next`: a copy of the old profile made with `nmcli connection clone` and given the new address, so every other setting of the old one, its DNS servers among them, carries over; where there is no old profile it is added fresh. It is brought up; then the old profile is deleted and the new one renamed to `anet-<interface>`. A failure before that deletes the new profile and brings the old one up again. The two names give four states at the start of a change, each handled: neither profile, only the old one, both (an earlier change stopped before its new profile was up: the leftover is deleted), only the new one (an earlier change stopped before its rename: the rename is finished first). Alternative: `connection modify` on the old profile. Rejected: a failed `up` leaves the stored profile changed with no record of what it was. Alternative: read the old DNS settings with `nmcli -g` and set them on a fresh profile. Rejected: the helper would have to parse a program's output and would carry over only the settings it knows.

**The service's start and stop (LCS-25 to LCS-27).** What the service starts after `serve_started` is kept in one value as it is started: the session closer, the vision worker, the keep-alive task, the network listener and its certificate watcher. Serving runs in a function that may fail at any step; whatever it returns, one teardown then stops what that value holds, in the order used today, removes the socket and records `serve_stopped`. When the stop signal comes, the vision worker is stopped at once, beside the listeners' wait for their connections; the teardown finds it stopped. Trade-off: a vision request in flight at that moment is answered with the worker's end instead of its answer, as when the worker fails. Alternative: give the two long-lived streams a stop signal of their own. Rejected: every later stream would have to remember it, and the worker ending is the signal they already have.

**A person's password (LCS-28 to LCS-31).** The count of a wrong password is one function, called by the login and by the change of one's own password. After a password check, which is done without the store's lock because it takes a tenth of a second or more, the store is read again under the lock: the session opens, the count rises or the new password is stored only if the principal is still enabled, unlocked and holding the password that was checked. A changed credential ends the sessions opened with the old one, with a reason of its own, `credential_changed`, added to the reasons of specs/0014 ACC-13. Alternative: keep the lock across the check. Rejected: every other access decision would wait behind each login's password check.

**The cached program session (LCS-32, LCS-33).** The cache is checked against the access layer where it is read, in `authenticate`, so no route has to remember to forget an ended session; the hand-written forgetting in some thirty places stays and is now harmless where it was missing. Forgetting asks the access layer first and leaves a session that is still open alone.

**A request in flight (LCS-34).** The in-flight slot moves from the started chat, which the handler drops when it returns the response, into the generation, which lives until the answer has ended. Connection-bound sessions cannot have a second request beside a stream, since HTTP/1 has one answer at a time; a browser session, which spans connections, can, and this is where the limit was not applied.

**An import's staging directory (LCS-35).** The directory is a value that removes itself when dropped; the path that answers the caller removes it explicitly to report a failure. Not changed: the one-import lock is still released when a dropped request's handler goes, while its blocking import may run a little longer on its own staging directory; and the typed route takes no lock, since the store's own version gate refuses the second of two imports of one version.

**The store's staging copy (LCS-36).** The copy, the version record and the move into place run as one step whose failure removes the staging copy before the refusal is returned. A retry of the same bundle after a cut-off import still works: it starts from an empty staging directory, as it did before.

**Stop strings with tools (LCS-37).** A tool answer is generated as JSON under a grammar and is readable only whole. The stop strings are taken out of the generation before the answer is collected and applied to the reply text after it is parsed: the reply is cut at the stop string that comes first and the route reports that stop string as it does for a plain answer. Tool calls are not text and take no stop strings. Alternative: refuse a request that has both. Rejected: the OpenAI and Anthropic APIs accept both, and clients send both.

## Risks and open questions

- Nothing here was found by a failing run, so each fix's test is written to fail on the code as it is; a test that passes before its fix is a finding of its own and is recorded.
- The `nmcli` sequence is checked against stand-in programs only.
- LCS-16 is not run on a model with recurrent layers.
- The other session's uncommitted work shares the `anet-serve` crate; every change here is made so the crate compiles at each step, and Part B waits for specs/0119 to be committed.

## Status log

- 2026-12-02: Implemented. Every row has a run recorded; the runs owed on hardware not here (LCS-16 on a model with recurrent layers, LCS-22 to LCS-24 against NetworkManager) are in `TODO.md`. The findings not covered by LCS-1 to LCS-37 stay open in `TODO.md` for the next spec.
- 2026-11-30: Part C2 added under the same instruction, before its code is committed: LCS-32 to LCS-37.
- 2026-11-30: Part C1 added under the same instruction, before its code is committed: LCS-28 to LCS-31. Not taken up from the same finding: a program may hold `SecurityAdmin`, but the last-admin guards count people only, so a program never stands in for the last person; and a locked principal is refused before the decoy check, which specs/0014 ACC-8 asks for ("without verifying the password").
- 2026-11-30: Part B added under the same instruction, before its code. The security log's cut-off last line was found to be specified (specs/0003) and moved out of scope as a decision for Ibrahim Rayamah; the connection deadline moved to Part C. Part A design text brought in line with what was built, no requirement changed: the idle sweep skips its turn while a load runs; the slot keeps `Waiting` behind a guard; the address change copies the old profile. Verification of LCS-3 is by review and the service suites, since a unit test would need a signed store; LCS-5 and LCS-6 run on Linux only, where the card modules are compiled; LCS-20 is a unit test of the refusal.
- 2026-11-30: Drafted and approved. Ibrahim Rayamah's instruction after the findings were reported: "record and solve them, consider the entire project as context in order not to create a new problem while solving one". Choices delegated by that instruction and taken here: one spec in parts; an explicit unload keeps ending the answers in flight; a client whose connection ended is not reconnected.
