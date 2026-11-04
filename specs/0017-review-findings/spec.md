# 0017 Findings of the 2026-11-04 review

| Field | Value |
|---|---|
| Status | Approved |
| Implements | specs/0006 SBOM-4 (no package reached only through development dependencies is listed); specs/0016 LOGH-4 (every failing thing found is recorded and fixed in the next spec); AGENTS.md "Testing" and section 1 (evidence of tests that were actually run) |
| Affects | `anet-sbom` (`graph.rs`, `tests/sbom.rs`); `anet-test-support` (`lib.rs`); `anet-pipeline` (`tests/explainer.rs`, `tests/pipeline.rs`); `anet-decide` (`src/tests.rs`); `anet-sensors` (`tests/pattern.rs`); `anet-access` (a new `tests/commands.rs`, `Cargo.toml` development dependencies); `specs/README.md` (lifecycle step 5); specs/0006 (one evidence line); `vendor/openvino-runtime/` (ignored by git, the test archive) |
| Approved by | Ibrahim Rayamah, 2026-11-04 |

## Problem and outcome

A review of the whole repository on 2026-11-04 ran every test suite at once for the first time since specs/0013 and found four things wrong that no single spec's checks had caught. The release bill of materials lists test code, so the document a factory's security team receives names a crate and a library that are not in the product. Every run of the test suites leaves copies of models and runtimes on disk, 9.4 GB so far on this Mac. One administration tool has commands no automated test runs. And a test run without one of its settings reports dozens of "poisoned" errors, which hides the one line that says what is missing. Each of these makes the evidence the specs record less true than it reads.

The outcome: `cargo test --workspace` passes on this Mac with every test setting in place; a full run leaves the test model's directory and the system temporary directory holding exactly what they held before; every `anet-access` command is run by an automated test; a run with a setting missing names that setting in every test that needs it; and the lifecycle in `specs/README.md` makes a whole-workspace run part of finishing any spec that changes the workspace.

## Intent

Close every finding of the review with a fix and an evidence row, and change the process so the same kind of regression is caught by the spec that causes it.

## Context

Each fact was read from our code or measured on this Mac on 2026-11-04 unless marked otherwise.

- Measured: `cargo test --workspace` with `TEST_MODEL` set and no OpenVINO archive gave 304 passes and 38 failures. 37 failures are in `anet-decide`, `anet-pipeline` (`tests/pipeline.rs`) and `anet-sensors` (`tests/pattern.rs`), which need `ANET_TEST_OPENVINO_DIR`; the archive was unpacked in a session scratchpad on 2026-11-03 and was deleted with it. The 38th is `document_describes_the_engine_its_crates_and_its_bundles` in `anet-sbom/tests/sbom.rs`, which fails on "a development dependency was listed".
- `anet-sbom/src/graph.rs` walks the dependency graph from every workspace member, following normal and build edges. `anet-test-support`, added in commit `0c46027` (specs/0014), is a workspace member that every other member uses only as a development dependency, and it depends on `tempfile` as a normal dependency. `cargo tree -e normal,build -i tempfile --workspace` shows `anet-test-support` as the only path. So the document lists `anet-test-support` and `tempfile`, against SBOM-4. specs/0014 and specs/0015 ran the tests of the crates they touched, not `anet-sbom`'s.
- Measured: the test model's directory `models/test/qwen3-0.6b` held 8 leftover `.tmp*` workspaces of 924 MB each by `du` (a hard link to the model and a 462 MB store copy), 4.1 GB with the model. Every one carries a signed bundle of version 2, which only `anet-pipeline/tests/explainer.rs` signs. Its fixture keeps the `TempDir` inside `static MODEL: LazyLock<…>`. Rust never drops a static, so the directory outlives every run of that test binary; the run of 2026-11-04 left one more.
- Measured: the system temporary directory held 57 leftover `.tmp*` workspaces, 5.3 GB. By their layout, 43 come from the `anet-decide` fixture (`source-0`, `store`), 7 from `anet-pipeline/tests/pipeline.rs` (`quality-model`, `other-model`) and 6 from `anet-sensors/tests/pattern.rs` (`sensor-source`), each held by a static: `RUNTIME`, `LOOP` and `LOADED`. These fixtures load the decision runtime from the store and load models from it for as long as the binary runs, so the workspace cannot be deleted before the last test ends.
- Cited, the Rust standard library documentation for `std::process::exit` (read 2026-11-04): `exit` runs the handlers registered with `atexit`, and returning from `main` also calls `exit`; Rust asks that such handlers be safe to run at any time. The test harness returns from `main` on success and calls `std::process::exit` on failure, so a handler runs at the end of every test binary that is not killed or aborted.
- `anet-explain`'s own shared model fixture already drops its workspace right after loading on Unix, because the model is memory-mapped, and keeps it on Windows, where the loaded model pins its file.
- Measured: with `ANET_TEST_OPENVINO_DIR` unset, 25 `anet-decide` tests failed with "LazyLock instance has previously been poisoned" and 8 named the setting. The shared statics read the setting inside their initialiser; the first test that touches one panics there with the right message, the static is poisoned, and every later test reports the poisoning.
- `anet-access` gained `site-key create` and `binding list|set|remove` in commit `510e7cb` after the first hands-on run of the service, exercised by hand only. The crate has no `tests` directory and two unit tests; none of its commands is run by a test. The underlying operations are tested in `anet-trust/tests/access.rs`. The tool reads passwords from standard input without touching the terminal when standard input is not a terminal (`terminal.rs`), so a test can pipe them.
- Cited, Intel's package index `storage.openvinotoolkit.org/filetree.json` (read 2026-11-04): the release archive for macOS arm64 is `repositories/openvino/packages/2026.4.1/macos/openvino_toolkit_macos_12_6_2026.4.1.22982.07f9c262b05_arm64.tgz`, 44,412,254 bytes, with a `.sha256` file beside it. `vendor/` is ignored by git and survives sessions.

## Scope

In scope: the SBOM walk; every test fixture that lives for a whole test binary; tests for every `anet-access` command; the error a missing test setting gives; the OpenVINO test archive's place on this machine; lifecycle step 5; deleting the leftover workspaces this spec's checks find.

Out of scope: tokenising message content with special-token parsing on (TODO.md, operator explanation goals), which changes the chat runtime and is the next spec; the Windows and Linux runs, which stay in TODO.md.

## Requirements

| ID | Requirement |
|---|---|
| REV-1 | The SBOM SHALL NOT list a workspace member that other workspace members reach only through development dependencies, nor any package reached only through such a member. |
| REV-2 | WHEN a test process of the engine exits normally, every temporary workspace a fixture held for the whole process SHALL be deleted; IF the deletion fails, THEN the process SHALL report the directory and the error on standard error. |
| REV-3 | A full `cargo test --workspace` run with every test setting in place SHALL leave the test model's directory and the system temporary directory without any workspace the run created. |
| REV-4 | Every `anet-access` command SHALL be run by an automated test of the built binary, covering its success path, and for `site-key create` and `binding set|remove` the refusals of a second site key, a binding to a person, a binding to an unknown program, removing a binding that does not exist and a wrong administrator password, together with the security log record of each change. |
| REV-5 | IF a setting a test needs is not set, THEN every test that needs it SHALL fail with a message naming the setting, including tests that share a fixture built once per test binary. |
| REV-6 | The OpenVINO archive the tests use SHALL be checked against the SHA-256 Intel publishes beside it before it is unpacked, and SHALL be kept under `vendor/openvino-runtime/`. |
| REV-7 | A spec that adds or removes a crate, adds, removes or changes a dependency, or changes the workspace manifest SHALL record a run of `cargo test --workspace` with every test setting in place before it is marked Implemented. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| REV-1 | `document_describes_the_engine_its_crates_and_its_bundles` checks that neither `tempfile` nor `anet-test-support` is listed, and that every member a shipped crate depends on still is. | Not yet run. |
| REV-2 | Code review of `anet_test_support::delete_at_exit`; the check of REV-3. | Not yet run. |
| REV-3 | The `.tmp*` entries of `models/test/qwen3-0.6b` and of the system temporary directory are listed before and after a full workspace run with every setting in place. | Not yet run. |
| REV-4 | `anet-access/tests/commands.rs` runs the binary built by Cargo with passwords piped to it. | Not yet run. |
| REV-5 | A run of `cargo test -p anet-decide -p anet-pipeline -p anet-sensors` with `ANET_TEST_OPENVINO_DIR` unset, searched for "poisoned". | Not yet run. |
| REV-6 | `shasum -a 256 -c` against Intel's file before `tar` runs. | Not yet run. |
| REV-7 | `specs/README.md` step 5 states the rule; this spec's own evidence includes the run. | Not yet run. |

## Design

**The SBOM walk.** The walk still starts from the workspace members, minus every member that is the target of at least one edge from another member while none of those edges is a normal or build edge. The rule comes from the graph, so a future test-only crate is left out without a marker anyone has to remember. A member nothing depends on stays a starting point, since it is a shipped binary or library. Alternatives considered: listing the shipped members by hand in the tool (a new crate would be missed silently); marking test crates with `[package.metadata]` (a marker can be forgotten); moving `anet-test-support` out of the workspace (it would lose the workspace lints and lock).

**Workspaces of shared fixtures.** `anet-test-support` gains `delete_at_exit`, which takes a `TempDir`, keeps its path and registers one `atexit` handler per process that deletes every kept path when the process exits, writing any failure to standard error. Every fixture held in a static (`anet-decide`'s `RUNTIME`, `anet-pipeline`'s `LOOP` and `MODEL`, `anet-sensors`' `LOADED`) hands its workspace to it. This replaces the narrower plan described before approval, which dropped the explainer fixture's workspace after loading and gave its second-load test its own store: the review then found the same defect in three more fixtures that must keep their files until the end, and one mechanism for all four is less code. `anet-explain`'s fixture stays as it is, since it already deletes its workspace after loading on Unix. A test process that is killed or aborts still leaves its workspace; that is accepted, since nothing in a process runs then. Alternatives considered: a fixed workspace path per binary wiped at the next start (two runs at once would delete each other's files); leaving cleanup to the operating system (Windows never cleans its temporary directory, and the test model's directory is never cleaned).

**Missing settings.** Each shared static gets an accessor that reads the settings its initialiser needs before touching the static, and the tests use the accessor. A missing setting then panics in each test with its own message, and the static is never initialised.

**The `anet-access` tests.** One integration test file, Unix only, because a binding names a Unix user id there (the Windows pass covers `--sid`). A fixture creates a security log with the library, keeps its initial key, writes a site key file readable by its owner only, and runs `anet-access init`. Each test runs the binary from `CARGO_BIN_EXE_anet-access` with the administrator's password piped to it, then checks the command's output, the store's state through the next command, and the access log's records through `export_records`. The last check of the binding test verifies the whole log against its initial key.

**Process.** `specs/README.md` step 5 gains the rule of REV-7.

Reversible: the starting-point rule of the walk, and the exit handler, which can be dropped for a test-harness feature if Rust's harness gains one.

## Risks and open questions

- The exit handler deletes directories that worker threads of a still-running fixture may have open. On Unix an open or mapped file stays readable after deletion; on Windows the deletion of a pinned file fails and is reported, which the Windows pass will see.
- The 57 workspaces in the system temporary directory were created by these test suites; deleting them was not part of the approval and is asked for separately.

## Status log

- 2026-11-04: Findings of the review, recorded as LOGH-4 asks. (1) SBOM-4 has failed since commit `0c46027` because `anet-test-support` and `tempfile` are listed (REV-1). (2) The pipeline explainer fixture leaks a 462 MB store copy into the test model's directory on every run, 8 so far (REV-2, REV-3). (3) The decide, pipeline and sensor fixtures leak their workspaces into the system temporary directory, 57 so far and 5.3 GB (REV-2, REV-3). (4) `anet-access` has no test of any command (REV-4). (5) A missing test setting shows as "poisoned" in 25 tests (REV-5). (6) The OpenVINO test archive was kept in a session scratchpad and is gone (REV-6). (7) specs/0014 and specs/0015 did not run the whole workspace, which let (1) through (REV-7).
- 2026-11-04: Approved by Ibrahim Rayamah, including the download of the OpenVINO archive and the deletion of the 8 leftover workspaces in the test model's directory.
