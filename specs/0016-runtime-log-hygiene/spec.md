# 0016 Runtime log hygiene and the findings of specs/0015

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | AGENTS.md section 7 (operator data stays on site and only what training needs is kept) and specs/0015 SRV-24 (no prompt, answer, password or token in any log, file or tracing output at any level) for every caller of the chat runtime, not only the service; the standing rule of 2026-11-04 that every failing thing found during work is recorded in the repository and fixed in the next spec |
| Affects | `anet-explain` (`chat.rs`, `template.rs`, a new `tests/log_hygiene.rs`); `anet-test-support` (`SignedModelSite::open`); `.gitignore` and `TODO.md`; this spec's status log as the record of the findings |
| Approved by | Ibrahim Rayamah, 2026-11-04, by the instruction that every failing thing found is recorded and fixed in the next spec, with the choices delegated under the strictest-verifiable rule |

## Problem and outcome

Three things were found failing while specs/0015 was built, and one of them was left only half fixed. The chat runtime writes the text of prompts, system prompts, rendered templates, every generated token and every whole answer into its tracing output at `info`, `debug` and `trace` levels. A vendor who turns on `debug` diagnostics on a factory machine would collect operators' questions and the model's answers in a log file that nothing encrypts, which breaks section 7 of AGENTS.md and the promise the service makes in SRV-24. The `cargo deny` release gate had been failing before specs/0015 began, because the decision runtime's deliberate loading of the signed OpenVINO bundle was never listed as allowed; that was fixed inside specs/0015 and is recorded here. And the file the process names for parked work, `TODO.md`, is ignored by git, so every "owed" check written there since specs/0001 has never left this machine. The same ignore list hides `AGENTS.md` and `CLAUDE.md`, the project's own rules.

The outcome: a test that captures tracing at `trace` level during a real chat and finds no prompt or answer in it; `TODO.md` tracked, so what is owed travels with the repository; and this spec's status log holding every finding of the previous spec with what was done about it.

## Intent

No message content ever reaches a log from the chat runtime, at any level, through any entry point, and the findings of specs/0015 are recorded and closed.

## Context

Each fact was read from our code on 2026-11-04 unless marked otherwise.

- `anet-explain/src/chat.rs`: `process_worker_msg` logs every worker message at `info` with its `Debug` form (`info!(?msg, "Worker processing:")`); the `Debug` of `ChatMsg` prints the prompt of `Ask`, the system prompt of `ResetChat` and `SetSystemPrompt`, and the message of `Tokenize`; `generate_response_until_done` logs every token's text at `trace` twice and the whole answer at `debug` (`debug!(%full_response, "Sending out")`). The `Complete` message added by specs/0015 prints sizes only, so the service's own path was clean at `info`, but the `debug` answer line is shared by both paths, so SRV-24 did not hold at `debug` for the service either.
- `anet-explain/src/template.rs`: `ChatTemplate::render` logs the whole rendered conversation at `trace`.
- `anet serve` installs a subscriber at `info`, so none of the `debug` or `trace` lines are emitted by the shipped service today; the defect is reachable by any embedding vendor's subscriber and by `RUST_LOG`-style configuration.
- `.gitignore` lists `/TODO.md`, `/AGENTS.md` and `/CLAUDE.md`. `README.md` names `TODO.md` as the file of "open work, checks not yet run and decisions still needed", and every spec since 0001 points owed checks at it. `git ls-files` shows none of the three.
- `engine/deny.toml` at the start of specs/0015 banned `libloading` with `clang-sys` as the only wrapper, while `anet-decide` and `openvino-sys` depend on it directly by the design of specs/0005; `cargo deny check bans` failed on it. specs/0015 added both as wrappers with the reason in place.
- Measured: clippy for `x86_64-pc-windows-msvc` under cargo-xwin reported `result_large_err` and unused imports that native clippy on macOS did not, because error sizes and `cfg` branches differ per platform. specs/0015 fixed each; the lesson is recorded in the Windows build recipe.

### Decisions this spec takes

- **Log sizes, never text.** Every log line that carried message content now carries a byte count or a token id. The `Debug` of a worker message is content-free by construction, so a future log line that prints a message cannot leak through it.
- **A test captures tracing at `trace`.** The chat runtime's own suite installs a subscriber that records everything at `trace` into memory during a real `ask` and a real `complete` with marker strings, and searches the capture. This is the check SRV-24 lacked.
- **`TODO.md` is tracked.** The ignore line goes; the file is committed. `AGENTS.md` and `CLAUDE.md` stay as they are until the user decides, since they may be held out of the repository on purpose; the status log records the question.

## Scope

In scope: the log lines of `anet-explain`; the capture test; tracking `TODO.md`; recording the findings. Out of scope: the security log, which never held content; the vendor's own tracing subscribers; log lines in other crates, which the capture test does not cover and which a later spec may extend it to.

## Requirements

| ID | Requirement |
|---|---|
| LOGH-1 | The chat runtime SHALL write no prompt, system prompt, history message, rendered template, generated token text or answer text to tracing output at any level, through `ask`, `complete` or any setter; a log line about one of these SHALL carry at most its size in bytes or tokens, or a token id. |
| LOGH-2 | The `Debug` form of a worker message SHALL contain no message text, so logging a message cannot leak content. |
| LOGH-3 | The repository SHALL track `TODO.md`, and every check a spec records as owed SHALL be in a tracked file. |
| LOGH-4 | Every failing check or defect found while a spec is implemented SHALL be recorded in that spec's status log with what was done, and fixed in that spec or the next, whether or not it is in scope. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| LOGH-1 | `anet-explain/tests/log_hygiene.rs`, `tracing_at_trace_level_holds_no_message_content`: a global subscriber at `trace` captures into memory while the test model answers an `ask` and a `complete` whose prompts, system prompt and history carry marker strings; the capture is searched for every marker and for the answers' text. | macOS arm64, 2026-11-04: `tracing_at_trace_level_holds_no_message_content` passes on the Qwen3 0.6B test model with llama.cpp's own logs routed into the capture; with the old `debug!(%full_response, ...)` line put back for one run, the same test failed on the ask marker, so the capture reaches the lines that mattered. `cargo test -p anet-explain --lib` (38 tests) still passes. |
| LOGH-2 | The same test logs every `ChatMsg` variant's `Debug` form through the worker and finds no marker; code review of the `Debug` impl. | The same test drives `Ask`, `Complete`, `SetSystemPrompt`, `ResetChat`, `SetChatHistory` and `Tokenize` through the worker's `info!(?msg)` line and finds no marker; the `Debug` impl prints `prompt_bytes`, `system_prompt_bytes`, `message_bytes` and counts only. |
| LOGH-3 | `git ls-files TODO.md` lists the file after this spec's commit; `.gitignore` no longer names it. | `.gitignore` no longer names `TODO.md`; the file is in the commit of this spec's implementation (`git ls-files TODO.md`). |
| LOGH-4 | This spec's status log lists the findings of specs/0015 and what was done with each; the rule is in the memory of the assistant and in specs/README.md's lifecycle. | The status log of this spec lists the six findings of specs/0015 with their outcomes; the rule is saved as the assistant's standing instruction. |

## Design

`ChatMsg`'s `Debug` prints `prompt_bytes`, `system_prompt_bytes` and `message_bytes` in place of the texts. The two `trace!` lines in generation print the token id and the byte length of its text; the `debug!` at the end prints `response_bytes`. `ChatTemplate::render` prints `rendered_bytes`. Nothing else about the runtime changes.

The test needs a loaded model outside the crate's `cfg(test)` helpers, so `SignedModelSite` in `anet-test-support` gains `open`, which reopens the site's log, access store and model store, logs the product program in with the keys the fixture kept, and returns the verified bundle's digest; the explanation runtime's `get_model` does the rest. The subscriber is `tracing_subscriber::fmt` at `TRACE` writing into an `Arc<Mutex<Vec<u8>>>`, installed as the global default of the test binary, which is why the test is its own integration test file.

Alternatives considered: a `tracing` layer that redacts fields by name (fragile: a renamed field leaks); keeping content at `trace` only (rejected: the requirement is any level, and `trace` is exactly what a vendor turns on when debugging a complaint).

## Risks and open questions

- `AGENTS.md` and `CLAUDE.md` are ignored by git; whether they belong in the repository is the user's call, recorded in the status log and TODO.md.
- The capture test covers `anet-explain` only. Lines in `anet-pipeline`'s explainer or in `anet-serve` that might print content would not be caught; today none print content by review, and the service test `log_and_stores_hold_no_content` covers files, not tracing.

## Status log

- 2026-11-04: Findings of specs/0015, recorded here as the rule asks. (1) `cargo deny check bans` was failing before specs/0015 on `libloading`, used by `anet-decide` and `openvino-sys` by the design of specs/0005; fixed in specs/0015 by naming both as wrappers with the reason in `deny.toml`. (2) The chat runtime logs message content at `info`, `debug` and `trace` (this spec, LOGH-1, LOGH-2). (3) `TODO.md` is ignored by git, so no owed check since specs/0001 was ever in the repository (this spec, LOGH-3). (4) `AGENTS.md` and `CLAUDE.md` are ignored too; left for the user to decide. (5) Clippy under cargo-xwin finds lints native clippy does not (`result_large_err`, unused imports behind `cfg`); fixed in specs/0015 and recorded in the Windows build recipe. (6) A first draft of the site import test used the person's token on a second connection and was refused, which is SRV-6 working as specified; the test was corrected, no product change.
- 2026-11-04: Drafted and approved under the user's instruction of the same day that every failing thing is recorded and fixed in the next spec; the choices (sizes instead of text at every level, a capture test at `trace`, tracking `TODO.md`, leaving the rules files to the user) taken under the strictest-verifiable rule.
- 2026-11-04: Implemented. Every log line that carried text now carries a size; the capture test passes and was shown to fail on the old code; `TODO.md` is tracked; clippy passes natively, the Windows cross-check runs under cargo-xwin. Still owed: nothing that can run here; the Windows pass re-runs the capture test on the PC.
