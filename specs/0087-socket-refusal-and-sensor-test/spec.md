# 0087 Socket refusals named as they come, and the sensor socket test's floor

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | TODO.md "A refused socket blamed the path length (found 2026-11-19)" and "The sensor socket test sends a sensor with no reference floor (found 2026-11-21)" |
| Affects | `engine/crates/anet-serve/src/service.rs` (the bind error), `engine/crates/anet-serve/tests/decisions.rs` (the explainer phase), `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23, by delegation ("finish your duties, there are many stuff to do") |

## Problem and outcome

Two findings recorded in TODO.md, both in `anet-serve`:

- **The bind error blames the wrong thing.** When binding the service socket was refused with `EPERM` (from a sandbox), `anet serve` said a Unix socket path must stay under about 100 bytes, though the path was 68 bytes. An engineer setting up a site then shortens a path that was never the problem.
- **A test fails because of an unrelated change.** `the_decision_loop_runs_over_the_socket` fails at its explainer phase. That phase sends a decision for a sensor named `"valve " × 300`, to fill the explanation prompt. Since commit 2f836b3 (2026-11-20) the sensor task refuses a sensor with no reference floor, so the decision is answered 400 before the explainer is reached.

Outcome:
- A refused bind names the refusal as the system gave it. Only a path too long for a socket address gets the length hint, with the path's length.
- The sensor socket test passes again and still checks what it was written for: an explanation that cannot fit its context fails with the context named.

## Intent

Make the bind error say what actually happened, and give the test's long sensor the floor the task now requires.

## Context

- **Read from source, 2026-11-23:**
  - `bind` in `anet-serve/src/service.rs` added the length hint to every bind error.
  - tokio's `UnixListener::bind` builds the address through mio and the standard library's `SocketAddr::from_pathname`. That refuses a path too long for `sun_path` with `ErrorKind::InvalidInput` before any system call. A refusal by the system (`EPERM`, `EACCES`, `EADDRINUSE`) arrives with its own kind.
  - `sun_path` holds 104 bytes on macOS and 108 on Linux, with the terminating zero.
  - The explainer phase of `tests/decisions.rs` is the last phase on the running service, so a floor it adds reaches no other phase.
- **Measured, 2026-11-21 (TODO.md):** the test fails with 400 "the site settings give no reference for sensor …; add it under floors".

## Scope

In scope: the bind error message; the test's settings.

Out of scope: the floor rule itself (a sensor without its own reference is refused on purpose), and the socket path limit.

## Requirements

| ID | Requirement |
|---|---|
| SOK-1 | IF binding the service's Unix socket fails, THEN `anet serve` SHALL name the path and the error as the system gave it, keep the error's kind, and add the length hint, with the path's length in bytes, only WHEN the error is the address refusal of a too-long path (`InvalidInput`). |
| SOK-2 | `the_decision_loop_runs_over_the_socket` SHALL give its long sensor a reference floor in the site settings and SHALL still assert that its explanation fails with the context of 512 tokens named. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SOK-1 | Unit tests `a_too_long_socket_path_names_its_length` (a real bind of a 210-byte path) and `a_refused_socket_is_named_without_the_length_hint`. | 2026-11-23, macOS arm64: `cargo test -p anet-serve --lib socket` passed both (2 of 2). |
| SOK-2 | `cargo test -p anet-serve --test decisions` with the decision-site settings of the workspace suite. | 2026-11-23, macOS arm64, with `TEST_MODEL`, `ANET_TEST_OPENVINO_DIR`, `ANET_TEST_SENSOR_MODEL_DIR` and `ANET_TEST_EMBEDDING_MODEL` set: `the_decision_loop_runs_over_the_socket` passed (106 s), its explainer phase refused at the 512-token context. `cargo clippy -p anet-serve --all-targets -- -D warnings` clean. |

## Design

**Kind, not length.** The hint is chosen by the error's kind, not by comparing the path with a limit. The limit differs by platform, and the standard library has already decided the path is too long when it returns `InvalidInput`.

**The floor in the test.** The alternative was to assert the 400. That would drop the test's purpose, the context refusal, so the floor is added instead.

## Risks and open questions

None.

## Status log

- 2026-11-23: Drafted and approved under Ibrahim Rayamah's instruction of that day.
- 2026-11-23: Implemented; both checks run.
