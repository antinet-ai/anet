# 0098 The `chrono` advisory

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0019 (threat model findings); the finding recorded by specs/0097 |
| Affects | `engine/deny.toml`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-24 ("finish everything") |

## Problem and outcome

Every change runs `cargo deny check` (AGENTS.md section 1), and since RUSTSEC-2026-0543 was published its advisories check fails for every change, so the check no longer tells a reviewer anything: a new vulnerable crate would fail the same way.

Outcome: `cargo deny check` passes again, with the one advisory the engine cannot act on today excepted by ID, with its reason written beside it, and the work that would remove it recorded.

## Intent

Except RUSTSEC-2026-0543 by name with its reason, keep every other advisory failing the check, and record the migration that would remove the exception.

## Context

- **Read 2026-11-24 (`cargo deny check advisories`):** RUSTSEC-2026-0543 says the `chrono` crate is unmaintained, all versions are affected, and no upgrade fixes it. It is an unmaintained notice, not a vulnerability: no flaw is reported. It recommends `jiff` or `time`.
- **Read from source (`cargo tree -i chrono`):** `chrono` 0.4.45 is used by 12 engine crates (timestamps in the security log, the decision records, sessions and the SBOM) and by `cedar-policy-core` 4.14.1, the policy engine of the access layer (specs/0014).
- **Read from the crate's manifest:** `cedar-policy` 4.14.1 depends on `cedar-policy-core` with its default features, which include `datetime = [dep:chrono]`. `anet-trust` already turns `cedar-policy`'s own defaults off, but Cargo features only add up, so `chrono` stays in the tree whatever the engine sets. The latest release, 4.15.0, has the same features.

## Scope

In scope: the exception and its reason; the TODO item for the migration.

Out of scope: migrating the engine's 12 crates to `jiff` now (the exception would remain while the policy engine needs `chrono`, and the security log's timestamps are part of its hash chain, so their format must be shown unchanged byte for byte: a spec of its own); patching `cedar-policy`.

## Requirements

| ID | Requirement |
|---|---|
| CHA-1 | `deny.toml` SHALL except RUSTSEC-2026-0543 by its ID, with a reason naming the unmaintained notice, the policy engine's dependency and the condition to remove it. |
| CHA-2 | `cargo deny check` SHALL pass, and every other advisory SHALL still fail it. |
| CHA-3 | `TODO.md` SHALL record the migration to a maintained time crate and the removal of the exception once the policy engine no longer needs `chrono`. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CHA-1 | Review of `deny.toml`. | 2026-11-24: `deny.toml` excepts `RUSTSEC-2026-0543` with the reason and the removal condition beside it. Reviewed. |
| CHA-2 | `cargo deny check` passes; the exception list holds this ID only. | 2026-11-24: `cargo deny check`: advisories, bans, licences and sources ok; the `ignore` list holds this ID only. Passed. |
| CHA-3 | Review of `TODO.md`. | 2026-11-24: TODO.md "Move off `chrono` (specs/0098)" under the threat model findings. Reviewed. |

## Design

**An exception by ID, not a weaker policy.** Turning off unmaintained notices, or every advisory of a crate, would hide the next one; an ID exception hides exactly this notice.

**Trade-off:** the engine keeps running on an unmaintained time crate until the policy engine moves; no flaw is reported against it, and its use is formatting and arithmetic on timestamps the engine itself makes. Reversible by deleting one line.

## Risks and open questions

- A vulnerability later found in `chrono` would be a new advisory with its own ID, which still fails the check.

## Status log

- 2026-11-24: Drafted and approved by Ibrahim Rayamah's instruction of 2026-11-23 ("finish everything").
- 2026-11-24: Implemented; evidence above.
