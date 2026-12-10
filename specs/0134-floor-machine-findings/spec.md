# 0134 Findings of the first suite on the x86-64 floor machine

| Field | Value |
|---|---|
| Status | Approved |
| Implements | Ibrahim Rayamah's request of 2026-12-05 to fix the two real problems the floor machine's first run found, as one spec ("do all four in that order and finsh them no excuses"); the standing rule that every failure found is recorded and fixed in the next spec; specs/0022 MEM-10 and specs/0126 MOE-19 on Linux |
| Affects | `engine/crates/anet-explain` (`memory/estimate.rs`, `llm.rs`, the test helpers in `lib.rs`), `engine/crates/anet-trust` (`store.rs`: whether model files are handed as sealed copies), `engine/crates/anet-serve` (`engine.rs` listing, `board/decide.rs`, test clients and fixtures), `engine/crates/anet-client` (`connection.rs`), `engine/crates/anet-coverage` (`main.rs` workspace, `compare/client.rs`), `engine/crates/anet-test-support` (a private temporary directory), the tests of the crates that create store, log or key directories, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-12-05 ("do all four in that order and finsh them no excuses im off .. be cautious") |

## Problem and outcome

The first full run of the engine's suite on the x86-64 floor machine (2026-12-05, Ryzen 5 4500U, Ubuntu 24.04, `TODO.md` "First full suite on the x86-64 floor machine") failed in places a site or a vendor would feel:

- On Linux the model listing tells an administrator that a model will take about 211 MiB more than it does once loaded (Qwen3 0.6B: listed 2,195,866,705 bytes, held 1,974,729,892), so a site sizes its machine and budget on a figure the engine never reserves.
- A person who builds and tests the engine on Ubuntu, whose default umask for a person is 002, gets 351 failing tests: the store, the security log and the key files rightly refuse a directory whose ancestor the group can write to, and the tests made their temporary directories with the umask's permissions. The coverage tool, which builds a store in a temporary directory beside the model, fails the same way for that person.
- The Rust SDK (`anet-client`) can fail a request with `connection was not ready` when a program sends requests one after another on one connection while the machine is busy; the same race failed `a_bound_client_certificate_is_its_program` once in the full run.
- `cargo clippy -D warnings` fails on Rust 1.100.1 (the floor machine's stable toolchain) in `anet-serve`, so a reviewer on a current toolchain sees red.

Outcome: on the floor machine the listing equals what the loaded model holds; the suite gives the same result under umask 002 and 022; requests on a reused connection wait until it is ready; clippy is clean on 1.100.1 and on the development Mac's toolchain.

## Intent

Make the listing, the test fixtures, the HTTP/1 senders and the lints right on Linux x86-64, as the floor machine showed them, without changing what any requirement already approved promises.

## Context

- **Measured** on the floor machine, 2026-12-05: `the_listing_estimates_what_a_load_reserves` lists 2,195,866,705 estimated bytes and `/v1/status` reports 1,974,729,892 reserved after the load; the difference, 221,136,813 bytes, is the repacked tensors' stored bytes with the 3 percent margin of specs/0022.
- **Read from source** (`anet-trust/src/store.rs`, `FileGuardKind` and `verify_bundle_file`): on Linux and Android every model file is handed to the loader as a sealed in-memory copy; elsewhere it stays in the store and is mapped.
- **Read from source** (`anet-explain/src/llm.rs`, `plan_weights`): a CPU load of a sealed copy with repacked weights reads the copy instead of mapping it, and the loaded model then holds each weight once, at its repacked size where it is repacked (specs/0126 MOE-17, MOE-19); a mapped load holds the file and the repacked copies (`ModelMemory::reservation`). The worker's reservation shrinks to the held figure (`worker/child.rs`, `worker/runtime.rs`).
- **Read from source** (`anet-serve/src/engine.rs`, the listing): `estimated_bytes` is `LoadEstimate::reservation()` plus the prefix store, the mapped figure on every platform.
- **Measured** on the floor machine: the user's umask is 002; `tempfile::tempdir()` makes `/tmp/.tmpXXXX` with mode 0775 (509), and `SecurityLog::create` refuses it with `UnprotectedAncestor` (`anet-trust/tests/store.rs:39`). The same suite under umask 022 has none of these failures.
- **Read from source** (tempfile 3.27.0, `Builder::permissions`): a temporary directory can be created with an exact mode, which the umask can only narrow.
- **Read from source** (hyper 1.12.0, `client/conn/http1.rs`): `SendRequest::send_request` fails at once with `Canceled, "connection was not ready"` when the connection task has not yet marked the connection ready again after the previous response; `SendRequest::ready` waits for that. `anet-client`'s `Connection::send`, `anet-coverage`'s compare client and the `anet-serve` test clients call `send_request` without waiting.
- **Measured** on the floor machine: `a_bound_client_certificate_is_its_program` passed 40 of 40 runs alone and failed once in the full suite, which loads the machine; consistent with the race above, not shown to be it.
- **Measured** on the floor machine: `cargo clippy --workspace --all-targets -- -D warnings` with Rust 1.100.1 reports four `chunks_exact_to_as_chunks` errors in `anet-serve/src/board/decide.rs` and nothing else; the Mac's 1.98.0 does not have that lint.

## Scope

In scope:
- The listing's estimate on platforms that hand sealed copies.
- Private temporary directories in the tests and in the coverage tool's workspace.
- Waiting until an HTTP/1 connection is ready before each request, in the Rust SDK, the coverage tool and the test clients.
- The four lints.
- The suite on the floor machine with every test input at hand.

Out of scope:
- What a load reserves while it loads (the sealed copy plus the held figure, MOE-19): unchanged.
- Relaxing the store's ancestor check for a group with one member: the check stays as it is.
- The other SDKs, which do not use hyper.

## Requirements

| ID | Requirement |
|---|---|
| FLR-1 | The service's `GET /v1/models` SHALL carry, as each chat model's `estimated_bytes` at the site's context size, what the loaded model keeps reserved on that platform: on a platform whose store hands sealed copies, each weight once at its repacked size where it is repacked, the context, the prefix store and the margin of specs/0022; elsewhere the mapped figure as before. The listing and the load SHALL compute it with one function. |
| FLR-2 | Every temporary directory a test creates SHALL be made with mode 0700 by one shared helper, whatever the umask, and the coverage tool's workspace SHALL be made with mode 0700, so the suite and the tool give the same result under umask 002 as under 022. |
| FLR-3 | WHEN the Rust SDK, the coverage tool or a test client sends a request on an HTTP/1 connection, it SHALL first wait until the connection is ready, within the request's time bound where it has one, and IF the connection has closed, THEN the request SHALL fail with the connection's error. |
| FLR-4 | `cargo clippy --workspace --all-targets -- -D warnings` SHALL pass with Rust 1.100.1 on Linux x86-64 and with the development Mac's toolchain. |
| FLR-5 | The engine's suite SHALL be run on the floor machine with every test input that exists in the repository's model folders, and every failure SHALL be fixed or recorded in `TODO.md` with its cause. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| FLR-1 | `the_listing_estimates_what_a_load_reserves` compares the listing with the held figure the load reports and `/v1/status`; unit test of the shared function for a sealed and a mapped load. | macOS arm64, 2026-12-10 (`a9a8718d`): `the_kept_reservation_follows_how_the_weights_are_held` passes, and `the_listing_estimates_what_a_load_reserves` passes on the mapped load. Linux arm64 in Docker, same day: the listing gives 1,975,793,252 bytes against the 1,974,729,892 the test expects; the difference, 1,063,360 bytes, is one 1 MiB chunk and 462 chunk digests, which specs/0137 CVL-5 adds so the listing shows the load's peak. The two requirements disagree on Linux (kept figure here, load peak there); the owner's decision is owed before this row can pass. |
| FLR-2 | The suite on the floor machine under umask 002 has no `UnprotectedAncestor` failure; `git grep` finds no `tempfile::tempdir()` or `TempDir::new()` in test code outside the helper. | macOS, 2026-12-10: `git grep` on `a9a8718d` found one test outside the helper, `anet-trust/src/verified_chunks.rs` (added by specs/0137 after this spec's code), now on `private_temp_dir`; its six tests pass on Linux arm64 in Docker (`anet-trust` library 109 passed). The run under umask 002 on the floor machine is owed (`TODO.md`, "Not yet verified"). |
| FLR-3 | `anet-client` unit and SDK tests; `anet-serve --test service` in the full suite on the floor machine. | macOS arm64, 2026-12-10: `cargo test -p anet-client` 17 passed (outside the command sandbox, which refuses local sockets). The floor machine's full suite is owed (`TODO.md`). |
| FLR-4 | Clippy on the floor machine (1.100.1) and on the Mac (1.98.0). | 2026-12-10: `cargo clippy --workspace --all-targets -- -D warnings` clean on macOS arm64 with Rust 1.98.0 and on Linux arm64 in Docker with Rust 1.100.0. Rust 1.100.1 on the floor machine is owed (`TODO.md`). |
| FLR-5 | The floor machine's full run, its counts recorded in this spec and in `TODO.md`. | Owed: the floor machine was off the network on 2026-12-10 (`TODO.md`, "Not yet verified"). |

## Design

**One kept figure.** `ModelMemory` gains `kept_reservation(reads_sealed_copy)`: the held figure (`with_margin(held_once())`) when the load reads a sealed copy and repacks something, otherwise `reservation()`. `plan_weights` uses it for `held_bytes`, the test helpers use it, and `LoadEstimate::kept_reservation` adds the context. `anet-trust` states as a constant whether its model files are sealed copies, next to the code that makes them, and the listing passes it. Alternative: report both the load peak and the kept figure in the listing. Rejected for now: MEM-10's test reads the kept figure from `/v1/status`, and a second field is an API change no requirement asks for. Reversible: a peak field can be added later.

**Private test directories.** `anet-test-support` gets `private_temp_dir()` and `private_temp_dir_in(parent)`, built on `tempfile::Builder::permissions(0o700)`, and every test that made a temporary directory uses them; crates whose tests do not yet depend on `anet-test-support` take it as a dev-dependency. Alternatives: set the umask in each test binary (a process-wide side effect that races between tests), or let the store accept a group-writable ancestor when the group has one member (weakens a security check to suit tests). Both rejected.

**Ready before sending.** `Connection::send` awaits `sender.ready()` and then `send_request`, both inside the same `tokio::time::timeout`, so the time bound still covers the whole request. The test clients and the coverage tool do the same. Alternative: retry on `Canceled`: rejected, because a retry could send a request twice.

**Lints.** `tensor_value` reads words with `as_chunks::<N>()`, which keeps the same behaviour: trailing bytes that do not make a whole word are ignored, as `chunks_exact` did.

## Risks and open questions

- The single full-suite failure of the certificate test is attributed to the readiness race by reading hyper's source, not by reproducing it; FLR-5's rerun shows whether it returns.
- The `ANET_TEST_F16_GGUF` input is not in the repository's model folders (it was deleted on the Mac) and would have to be downloaded and converted; it is not part of FLR-5 and stays recorded in `TODO.md`.

## Status log

- 2026-12-05: Drafted from the floor machine's first runs and approved by Ibrahim Rayamah's instruction quoted above (delegated choices taken as the strictest verifiable option: the security check is not relaxed, and requests are never retried).
