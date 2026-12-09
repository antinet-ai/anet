# 0144 The lifecycle findings left open by specs/0120

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's instruction of 2026-12-09 to finish the open engine work, the findings of the lifecycle review among it ("finsih these work and push all decsions are on you including critical ones i wont be around finsh everyting"); `TODO.md` "Lifecycle state findings (found 2026-11-30, specs/0120)", medium and low risk, and the threat-model finding on the NTP test request |
| Affects | `engine/crates/anet-trust` (`access/mod.rs`, `access/sessions.rs`, `access/bindings.rs`, `access/program_login.rs`, `store.rs`), `engine/crates/anet-records` (`store.rs`), `engine/crates/anet-cli` (`setup.rs`, `service/`, `release/install.rs`), `engine/crates/anet-sign`, `engine/crates/anet-serve` (`listener.rs`, `api/stream.rs`, `api/messages.rs`, `api/responses/`, `api/model_import.rs`, `api/typed.rs`, `api/signed_bundle.rs`, `api/tasks.rs`, `decisions.rs`, `certificate_reload.rs`, `vision/supervisor.rs`, `board/`, `worker/supervisor.rs`, `worker/child.rs`, `typed/mod.rs`, `transcription.rs`), `engine/crates/anet-explain` (`tokenizer.rs`, `engine_steps.rs`, `engine_request.rs`), `engine/crates/anet-lm-worker`, `engine/crates/anet-npu-card`, `engine/crates/anet-decide` (`runtime.rs`), `engine/crates/anet-pipeline`, `engine/crates/anet-alarms` (`record.rs`, `opcua.rs`), `engine/crates/anet-micro-link`, `engine/crates/anet-host` (`process.rs`), `engine/crates/anet-coverage` (`compare/client.rs`), `engine/crates/anet-sbom`, `vision/` (the NTP test request), `sdk/python`, `sdk/node`, `sdk/dotnet`, their tests |
| Approved by | Ibrahim Rayamah, 2026-12-09, by the instruction quoted above |
| Model change | No |

## Problem and outcome

The review of 2026-11-30 read every first-party crate for lifecycles kept as flags, options, map entries, strings and files instead of one stated set of states, and found faults where a step that fails, a caller that leaves or an order of events nobody planned leaves the engine in a state it cannot leave: a model listing that fails for every caller because one bundle went bad, an operator action recorded for a decision that never existed, a network peer that holds a connection slot for ever without sending a request, a board that keeps generating for a reply nobody waits for. specs/0120 fixed the high-risk ones. Each of the rest is a way for a site to need a restart, a reinstall or a person to read the code.

Outcome: each finding below is fixed in the code with a test that would fail without the fix, or, where a test cannot reach it, a code read recorded here.

## Intent

Close every open lifecycle finding of specs/0120's review and the NTP egress finding, each as one testable requirement.

## Context

- **Read from source** (2026-11-30 review, recorded in `TODO.md`): the findings below, with their files. Nothing was run to find them.
- **Read from source** (specs/0120): the high-risk findings and parts of four medium ones were fixed there; this spec takes the rest as written in `TODO.md` on 2026-12-09.

## Scope

In: every open finding under "Lifecycle state findings" in `TODO.md`, and "The NTP test request bypasses the egress gate".

Out: "Move off `chrono`", which waits for the policy engine's dependency; reporting the ONNX external-data read upstream, which is an action outside the repository; anything Windows-only that this machine cannot build, which goes to the Windows pass.

## Requirements

Medium risk:

| ID | Requirement |
|---|---|
| LCF-1 | WHEN an access-control change is made, the store SHALL write the changed file first, then change the state in memory, then record the event; IF the write fails, THEN the state in memory SHALL be unchanged and the change SHALL fail. |
| LCF-2 | IF an operator action names a decision id that was never recorded, or a decision already closed by a `confirm` or `dismiss`, THEN the records store SHALL refuse it with an error naming the case; a `reassign` SHALL leave the decision open, so its assignee can still confirm or dismiss it. |
| LCF-3 | WHEN the model store lists its bundles and one no longer verifies, the listing SHALL leave that bundle out, record a security event naming it, and list the others. |
| LCF-4 | A person with the store-changing permission SHALL be able to remove a stored bundle by its digest; the removal SHALL be recorded, and a loaded bundle SHALL be refused removal until it is unloaded. |
| LCF-5 | `anet setup` SHALL build the site in a private folder beside its place and move it into place only after the auditor's keys were written out; IF any step, the printing of the keys included, fails, THEN nothing of the site SHALL be left at its place. |
| LCF-6 | WHEN the vision tier's active model set changes while its worker starts, the change SHALL be applied once the start ends; the state text SHALL be derived from the same state `serving()` reads; IF the worker's greeting fails, THEN its child process SHALL be stopped. |
| LCF-7 | The engine SHALL report a board model loaded only while the board serves that model; a link found dead on the load path SHALL be dropped; IF a board answer's finish fails, THEN the conversation SHALL not advance. |
| LCF-8 | IF a language worker dies between its load reply and its registration, THEN its memory reservation SHALL be released; a worker's failure SHALL be handled without waiting for a reload in progress. |
| LCF-9 | WHEN a network connection has completed its TLS handshake, the service SHALL close it if its first request has not arrived within 10 seconds. |
| LCF-10 | A generation's finish reason SHALL be a typed value, never compared as text; IF a worker refuses a request after its answer started, THEN the answer SHALL end with that error, not as finished. |
| LCF-11 | An import's one-at-a-time lock SHALL be held until the blocking import ends, whether or not its request is still connected; the typed-model import route SHALL take the same lock. |
| LCF-12 | The tokenizer SHALL count a medium's chunk in the context cells it takes, never in positions where the two differ. |
| LCF-13 | An alarm record SHALL apply latching when it leaves suppression; a repeated activation while suppressed SHALL keep its acknowledgement; a snapshot SHALL never build `Normal` with the acknowledged flag unset; a shelving SHALL be compared with the event's own time. |
| LCF-14 | WHEN the engine gives up on a board's reply, it SHALL tell the board to stop and drop what the board sends for that request; IF an error frame's sequence number is not the request's, THEN the frame SHALL be refused. |
| LCF-15 | The service SHALL count as installed only when every part the install writes is in place; IF an install, update or uninstall step fails, THEN the steps before it SHALL be undone. |
| LCF-16 | IF a release folder has no install record, THEN a later install SHALL treat it as a cut-off install, name it, and replace it, not refuse every later install. |
| LCF-17 | WHEN the Python, Node or .NET client reconnects, it SHALL drop the old token, and `logout` SHALL clear the token whatever the answer. |
| LCF-18 | The vision tier's NTP test request SHALL be refused while host changes are refused, as the timer is, and recorded as a refused egress. |

Low risk:

| ID | Requirement |
|---|---|
| LCF-19 | A tool stream SHALL notice a client that left and stop its answer, on the Chat Completions, Messages and Responses routes. |
| LCF-20 | A task SHALL not be unloaded while a reader holds it; the unload SHALL wait for the reader or be refused. |
| LCF-21 | Vision settings SHALL be written under the models lock. |
| LCF-22 | IF the security log fails while a certificate reload is recorded, THEN the reload SHALL not take effect. |
| LCF-23 | Abandoned vision requests SHALL be removed from the supervisor's callers. |
| LCF-24 | Typed and speech model listings SHALL mark loaded only the version that is loaded; the speech load SHALL check whether the model is loaded before taking its lock. |
| LCF-25 | The worker child SHALL refuse an `Unload` of a name whose `Load` is in progress, naming it. |
| LCF-26 | Expired sessions SHALL be swept, and a session displaced by the session limit SHALL end under that reason; a binding SHALL be removed with its principal; the challenge table SHALL never evict a pending challenge to make room, refusing a new one instead; `anet-sign keygen` SHALL leave nothing a retry refuses. |
| LCF-27 | An accelerator worker SHALL drop its model after a `Failed`; a card answer without a final event SHALL drop its conversation key; the decision runtime SHALL tell a load in progress from a failed one; the engine loop SHALL not repeat a plan for a decoding request with no chosen token; a request's partial-character buffer SHALL be flushed at its end. |
| LCF-28 | A decision SHALL not be recorded as sent to a person when its explanation thread is gone; a board upload cut off SHALL leave the slot's previous model in place; the frame parser SHALL resynchronise on a start marker after a broken frame; device states SHALL be typed values; `ProcessWatch` SHALL refuse a wait after its event was consumed; the comparison client SHALL count a cut stream as failed; the SBOM's two files SHALL be written so a reader never sees one new and one old. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| LCF-1 to LCF-28 | A test per requirement that fails without the fix, in the crate that owns it, or a code read recorded here where the state cannot be reached from a test; the touched crates' suites and clippy. | Not run. |

## Design

Each fix replaces the flag, option, string or file that stood for a state with a typed state and its transitions, or orders the steps so a failure leaves the earlier state. The design of each is recorded in the status log when it is built, with what a test could not reach.

## Risks and open questions

- The review read code and ran nothing; a finding that turns out wrong on a closer read is recorded here with the reason and left as it is.
- LCF-4 adds removal to the store, a new operation under an existing permission; it is recorded and refused for loaded bundles.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-09 | Draft | Claude for Ibrahim Rayamah | Written from the lifecycle findings in `TODO.md`. |
| 2026-12-09 | Approved | Ibrahim Rayamah | By the instruction of 2026-12-09 quoted in the header. |
| 2026-12-09 | Approved | Claude for Ibrahim Rayamah | LCF-2 amended under the delegation: a reassigned decision stays open for its assignee, since refusing every second action would block the hand-over a `reassign` exists for. |
