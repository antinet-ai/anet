# 0010 General roles and input references

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The product decision of 2026-11-03 that Antinet is the infrastructure for running AI offline in a factory and alarms are only its first application: nothing alarm-specific may live in the shared engine |
| Affects | `anet-trust` (`manifest.rs`, `store.rs`, `errors.rs`, `sign.rs`, tests), `anet-explain` (`llm.rs`, `errors.rs`, tests), `anet-decide` (`model.rs`, `runtime.rs`, `errors.rs`, `tests.rs`), `anet-sbom` (`bundles.rs`, `document.rs`, tests), `anet-sign` (`main.rs`), `anet-records` (`records.rs`, tests) |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

A model bundle's role is a name the vendor chooses for what the model is for, not an entry in a list the engine owns, and a decision record points at its input by task name, reference and hash, not by alarm fields, so that a quality model, a maintenance model or a document model is signed, stored, loaded, listed and recorded exactly like the alarm models that come first.

## Context

Each fact says whether it was measured or read from source. All were checked on 2026-11-03.

- Read from our code: `ModelRole` in the signed manifest is a closed enum of `Explanation`, `AlarmDecision`, `SensorPattern` and `InferenceRuntime`, serialised in kebab-case. The store keys its anti-rollback state by role, kind and signer and requires an adapter's base to share its role; the explanation runtime accepts only `Explanation`; the decision runtime accepts only `AlarmDecision` and `SensorPattern`; the runtime loader accepts only `InferenceRuntime`; the store chooses in-place verification for `InferenceRuntime`; the SBOM names bundle components by the role and makes the runtime a `library` and every other role a `machine-learning-model`; `anet-sign` parses `--role` through the same serde names. Four uses of each variant exist across the crates and their tests.
- Read from our code: `InputReference` in `anet-records` is an enum of `Alarm` (source, condition name, branch, transition index) and `SensorWindow` (sensor, from, to), and the decision id is hashed over it.
- Read from our code: `anet-alarms` depends on nothing in the engine but `chrono`, `serde` and `thiserror`, so it is already an application crate; the leak is only in the two places above.
- Measured: the stored manifests, state files and security log records of existing test stores serialise roles as the strings `explanation`, `alarm-decision`, `sensor-pattern` and `inference-runtime`, so a string-valued role reads every file written so far unchanged.

## Scope

In scope: the two generalisations and every caller. Out of scope: new applications; the task pipeline that will use the general role (specs/0011).

## Requirements

Written in EARS form.

| ID | Requirement |
|---|---|
| GEN-1 | A model role SHALL be a name of 1 to 64 characters from lower-case letters, digits and hyphens, neither starting nor ending with a hyphen and without two hyphens in a row, and IF a manifest, a signing command or a trust state file carries any other name, THEN it SHALL be refused naming the text. |
| GEN-2 | The engine SHALL know exactly two role names: `explanation`, which only the explanation runtime loads, and `inference-runtime`, which only the runtime loader loads and which the store verifies in place; every other name SHALL be loadable by the decision runtime, with no list of allowed names anywhere in the shared crates. |
| GEN-3 | Manifests, state files and security log records written before this change SHALL read unchanged, and roles SHALL appear in records, errors and the SBOM by their name, never by a Rust variant name. |
| GEN-4 | A decision record's input reference SHALL be a task name, an opaque reference the task defines, and the SHA-256 of the input the task built, and the decision id SHALL be hashed over all three, the model digest and the time. |
| GEN-5 | Withdrawn 2026-11-04, replaced by specs/0013 SEN-11, which names every application crate. Was: no crate other than `anet-alarms` SHALL contain the words `alarm` or `sensor` in code, other than in comments that name the first application as an example. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| GEN-1 | Unit tests on `ModelRole::new` with valid names, the empty name, upper case, a leading hyphen, a trailing hyphen, a double hyphen, a space, an underscore and 65 characters, and on serde refusing a bad name. | macOS arm64, 2026-11-03: `roles_are_bounded_kebab_case_names` in `anet-trust` passes; `anet-sign` parses `--role` through the same serde path. |
| GEN-2 | The explanation, runtime and decision loaders' existing refusal tests, rerun with roles that are strings, plus decision models loaded under role names that did not exist before (`quality-check`, `vision-defects`). | macOS: the `anet-decide` suite (25 tests) loads models under `quality-check` and `vision-defects`, refuses the `explanation` bundle as a runtime and the `inference-runtime` bundle as a model; the `anet-explain` suite (35 tests) still refuses non-explanation bundles. No list of application names remains in the shared crates. |
| GEN-3 | The existing store tests, which read manifests and state files whose roles are kebab-case strings; a security log record and an SBOM component read back show the name. | macOS: the `anet-trust` suites (51 unit, 15 log, 25 store) pass unchanged on the same serialised names; the SBOM test reads `anet-quality-check` from the role string; security events carry the role as a text field. |
| GEN-4 | The records tests, rewritten to the general reference; a test shows two references that differ only in the hash give different ids. | macOS: `decision_ids_bind_the_input_hash` and the rewritten records suite (8 tests) pass. |
| GEN-5 | `grep -riw "alarm\|alarms\|sensor"` over `engine/crates`, excluding `anet-alarms`, shows only comments naming the example. | 2026-11-03: the grep over code lines outside `anet-alarms` shows only the role validator's own unit test, which uses `alarm-decision` and `sensor-pattern` as example names (8 lines in `manifest.rs`), and comments naming the first application as an example. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; every crate's tests on macOS and on Linux in Docker. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for the whole workspace on macOS arm64 and, for every crate but `anet-explain` (which needs the Vulkan-free copy), for `x86_64-linux-android` and `x86_64-pc-windows-msvc`; every crate's tests pass on macOS arm64 (the explanation runtime with the real model) and on Linux arm64 in Docker (all but `anet-explain`). Nothing has run on Windows. |

## Design

- `ModelRole` becomes a validated string newtype with `new`, `explanation()`, `inference_runtime()`, `as_str`, `is_explanation` and `is_inference_runtime`, serialised through `TryFrom<String>` so a bad name in a file is a `ManifestError::InvalidRole`. It is no longer `Copy`; callers that need the value clone it.
- The decision runtime refuses `explanation` and `inference-runtime` bundles and takes any other name; its error says so.
- `InputReference { task, reference, digest }` replaces the enum; `anet-alarms` gains nothing, since the pipeline spec will build the reference for an alarm transition from the alarm record.
- Errors and events format roles with `Display`.

Alternatives considered: keeping an enum with an `Other(String)` variant, rejected because the shared code would still special-case the two application names; a registry of role names the vendor loads at start, rejected because nothing in the engine needs to know the names in advance.

## Risks and open questions

- A vendor can now misname a bundle and have the decision runtime accept it; the task pipeline (specs/0011) binds a task to the role it expects, which is the right place for that check.

## Status log

- 2026-11-03: Draft written from the code; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choice: a validated name rather than free text, two engine-known names only, and a grep as a test of the boundary.
- 2026-11-03: Implemented across six crates; the test role names are now application-neutral (`quality-check`, `vision-defects`). Evidence recorded above; the spec stays Approved until the Windows run, like the specs it touches.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: the Windows run of the six crates it touches. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-04: GEN-5 withdrawn and replaced by specs/0013 SEN-11: a second application crate, `anet-sensors`, carries the word `sensor` by design, so the rule now names the application crates instead of one crate. Approved under the same delegation.
