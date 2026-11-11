# 0009 Decision records

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | AGENTS.md section 3: log every decision with a reference to the input, the model version, the confidence, the answer and the operator's action, and keep test cases apart from training; section 2: encrypt stored labels and records; section 7: store operator identifiers pseudonymised, keep only what training needs, delete old records on a schedule. The EU AI Act's Article 12 record-keeping and Article 19 retention duties, and the GDPR's definition of pseudonymisation |
| Affects | New crate `anet-records`; `anet-trust` (`security_log.rs` event kinds and category); `engine/Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

Every decision the engine makes and every operator action on it is written once, on site, into a tamper-evident record stream whose contents are encrypted at rest, with the operator named only by a pseudonym, so that the site can prove afterwards what the system advised and what a person did, training can read its labels, held-out cases never train, and old records become unreadable on the site's schedule without breaking the chain that proves nothing else was altered.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

### Duties

- Cited, Regulation (EU) 2024/1689 (the AI Act), Article 12(1): high-risk AI systems "shall technically allow for the automatic recording of events (logs) over the lifetime of the system"; Article 12(2): logging shall enable the recording of events relevant for identifying situations that may present a risk, for post-market monitoring and for monitoring operation. Article 19: providers keep the automatically generated logs, to the extent under their control, for a period appropriate to the intended purpose "of at least six months, unless provided otherwise in the applicable Union or national law".
- Cited, Regulation (EU) 2016/679 (the GDPR), Article 4(5): pseudonymisation is processing "in such a manner that the personal data can no longer be attributed to a specific data subject without the use of additional information, provided that such additional information is kept separately and is subject to technical and organisational measures". Article 4(1): an identifier such as a name or an identification number makes a person identifiable, so an operator identifier is personal data.
- Cited, AGENTS.md: section 3 asks for the decision log fields and for test data kept apart from training data; section 2 asks for encrypted labels and records at rest; section 7 asks for pseudonymised operator identifiers, keeping only what training needs, and deleting old records on a schedule, with all data on site. Türkiye's KVKK is named alongside the GDPR; this spec meets the GDPR definition and leaves the KVKK review to the site's lawyers.

### Our code

- Read from our code: the security log (specs/0003) is an append-only, hash-chained, forward-secure record stream in JSON Lines with rotation, a once-exported initial key, fail-closed recording, `verify` with an exported head, and `export_records`; `anet-audit` verifies and exports it. Its records carry a kind, a source and named fields, and `SecurityEventKind` is a closed list with categories. A second instance in its own directory gives the decision stream the same guarantees without putting thousands of decisions a day into the security chain.
- Read from our code: `anet-alarms` identifies an alarm by source, condition name and branch, and numbers its transitions in the record's history; `anet-decide` names a model by its bundle digest and the runtime by its bundle digest; a bundle's version comes from its manifest. Those are the references a decision record points at.
- Read from `aws-lc-rs` 1.19 (already a dependency): `aead::AES_256_GCM` with a randomized nonce key seals in place and appends a 16-byte tag, and opens with the nonce and the same associated data; `hkdf::HKDF_SHA256` derives keys from a secret with a salt and context; `hmac::HMAC_SHA256` is what the security log already uses.

### Decisions this spec takes

- **Reuse of the security log.** The decision stream is a `SecurityLog` in a `decision-log` directory with two new event kinds, `decision_recorded` and `operator_action_recorded`, and a third, `records_shredded`, so chain, rotation, verification, export and the audit tool apply unchanged. Only the fields differ.
- **Encryption at rest with daily keys and crypto-shredding.** Each record's sensitive content is sealed with AES-256-GCM under a random key for the record's UTC day; the day keys are kept in a key file sealed under the site data key the vendor's product gives the engine at start. Retention removes a day's key, after which that day's records cannot be read by anyone, while their hashes stay in the chain. This is how "delete old records on a schedule" is met without deleting a record, which the chain forbids and the AI Act's six months would conflict with for the plaintext parts.
- **Pseudonyms by keyed hash.** An operator identifier is stored as HMAC-SHA-256 under a pseudonym key derived from the site data key, so the same operator gets the same pseudonym within a site, no one without the site key can reverse it, and the key is the separately kept "additional information" the GDPR names.
- **Held-out cases chosen at decision time.** One in ten decisions, chosen by the low bits of the decision's own hash, is marked held out; training exports carry the mark and must leave them out, so a test case can never train.

## Scope

In scope:

- Writing decision and operator action records, reading them back for audit and training, verifying the stream, and shredding days past retention.
- The site data key as an input; the pseudonym key derived from it.

Out of scope, recorded in TODO.md as goals:

- Where the site data key lives between restarts (the TPM-sealed site key of the signing design); until then the vendor's product holds it.
- The training export format for the Python job and the test gate, which wait for the training spec and the Python-on-site decision.
- Linking a record to the explanation text shown to the operator beyond the explanation bundle digest.

## Requirements

Written in EARS form. These terms are used:

- **A decision record** holds: the decision id (SHA-256 of the sealed input reference, the model digest and the time), the time, the input reference (the alarm id and the index of the alarm transition the decision was made on, or a named sensor window), the decision model bundle digest and version, the runtime bundle digest, the answer (real or not, urgency, assignee), the confidence, the threshold the site set, whether the case went to a person, and whether the case is held out. Until 2026-11-03 the list also named the explanation bundle digest if one was used; specs/0012 moved the explanation into a record of its own, which names its writer and the text's digest.
- **An action record** holds: the decision id it answers, the time, the operator pseudonym, the action (confirm, dismiss, or reassign with the new assignee), and an optional comment.
- **Sealed** means encrypted with AES-256-GCM under the day key of the record's UTC day, with the decision id and the record kind as associated data; the plaintext fields of a record are only the kind, the time, the decision id and the day.

| ID | Requirement |
|---|---|
| REC-1 | WHEN a decision is recorded, the crate SHALL append a `decision_recorded` record whose sealed body holds every field of the decision record, and SHALL return the decision id; IF the record cannot be appended, THEN the error SHALL be returned and nothing else written. |
| REC-2 | WHEN an operator action is recorded, the crate SHALL append an `operator_action_recorded` record with the operator identifier replaced by its pseudonym before anything is sealed or written, and the identifier SHALL appear nowhere in the files. |
| REC-3 | The pseudonym SHALL be the same for the same identifier under the same site key and different under another site key, and SHALL not be reversible without the key. |
| REC-4 | WHEN records are read back with the site key, the crate SHALL return each record's fields as written, with the chain verified first, and IF a record's day key has been shredded, THEN that record SHALL be reported as shredded with its plaintext fields only, not as an error. |
| REC-5 | IF a sealed body, its associated data or the key file is changed by one byte, THEN reading SHALL refuse that record naming the cause. |
| REC-6 | WHEN a day is shredded, the crate SHALL remove that day's key from the key file, append a `records_shredded` record naming the day, and refuse to shred the current day or a day within the retention period the site set. |
| REC-7 | One in ten decision ids SHALL be held out, chosen from the id's own bytes, and the mark SHALL be part of the sealed body and of what reading returns. |
| REC-8 | The site data key SHALL be 32 bytes given by the caller and never written; the day keys and the pseudonym key SHALL exist only sealed under it or in memory, zeroised on drop. |
| REC-9 | Records SHALL be verifiable by `anet-audit verify` with the stream's initial key, and `anet-audit export` SHALL export them, with their sealed bodies, like any security log. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| REC-1 | A test records a decision and reads it back field by field; a test blocks the log and checks the error. | macOS arm64, 2026-11-03: `decisions_and_actions_round_trip_sealed` reads back every field equal to the input, after a reopen too; `a_blocked_log_refuses_the_decision` gets `RecordsError::Log`. |
| REC-2 | A test records an action and searches every file under the directory for the identifier's bytes, the alarm source, the comment and the site key. | macOS: none of them appears in any file; the pseudonym read back equals `pseudonym("operator jane.doe@plant")`. The audit demo's export of a real stream holds neither `jane` nor `TIC-101`. |
| REC-3 | Tests compare pseudonyms across identifiers and keys, and check the pseudonym is 64 hex characters that do not contain the identifier. | macOS: `pseudonyms_are_keyed_hashes` passes, stable across a reopen. Reversal without the key is the HMAC-SHA-256 property, not tested. |
| REC-4 | A test reads back after shredding one of two days. | macOS: `shredding_a_day_leaves_only_plaintext_fields` reads the shredded day's record as `Shredded` with its event, time, decision id and day, the other day's record in full, and the `records_shredded` note, after a reopen too. |
| REC-5 | Tests change a byte in a record body, in the day key file, and read with another site key. | macOS: `changed_bytes_and_other_keys_are_refused` passes: another site key and a changed key file give `Unreadable` naming the day key; a changed record body is refused by the security log's own chain at open, before any body is read. |
| REC-6 | Tests shred a past day, then try the current day and a day inside retention. | macOS: the same test refuses today, a day within the two-day retention and an already shredded day, each with its reason. |
| REC-7 | A test records many decisions and checks the held-out share lies near one in ten and is stable for the same inputs. | macOS: `one_in_ten_decisions_is_held_out` passes over 400 decisions; the mark read back equals the mark computed from the id, and the same inputs give the same id. |
| REC-8 | Reading the types shows `Zeroizing` on every key; a test checks no file under the directory holds the site key bytes. | `SiteKey` and `DayKey` wrap `Zeroizing` arrays; the derived keys are `aws-lc-rs` key objects that zeroise on drop; the round-trip test finds no file holding the 32 site key bytes. |
| REC-9 | A test calls the `export_records` and `verify` functions that `anet-audit` wraps; `anet-audit` itself is run on a real stream. | macOS: `the_stream_verifies_as_a_security_log` passes. On 2026-11-03 a throwaway example wrote a stream (a decision and an action), `anet-audit export` exported 3 records and `anet-audit verify` with the initial key and the head accepted records 1 to 3 (head hash `1cedef22...`). |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; tests on macOS and on Linux in Docker. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for `anet-records`, `anet-trust` and `anet-audit` on macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the 7 integration tests and the sealing unit test pass on macOS arm64 and on Linux arm64 in Docker, with the trust crate's suites unchanged. Nothing has run on Windows. |

## Design

- **Crate `anet-records`**, depending on `anet-trust`, `aws-lc-rs`, `chrono`, `serde`, `serde_json`, `zeroize`. `DecisionRecords::create(directory, site_key, retention_days)` creates the inner `SecurityLog` and an empty key file and returns the initial key for the auditor; `open` reopens both. `record_decision(DecisionInput) -> DecisionId`, `record_action(ActionInput)`, `read(from, to) -> Vec<ReadRecord>`, `shred_day(day, now)`.
- **Keys.** `SiteKey([u8; 32])` in `Zeroizing`. The pseudonym key is `HKDF-SHA256(site key, salt "anet records v1", info "operator pseudonym")`; the key-file key is the same with info "day key file". The key file is JSON: a map from day (`YYYY-MM-DD`) to the day key sealed under the key-file key with the day as associated data, written by write-sync-rename. A day key is created on first use of a day.
- **Record bodies.** The security event carries the plaintext fields and `sealed` (base64 of nonce, ciphertext and tag). Reading parses the exported JSON Lines through `export_records`, verifies the chain with `verify` from the first record, opens each body, and returns `ReadRecord::Decision`, `ReadRecord::Action` or `ReadRecord::Shredded { day, kind, time, decision_id }`.
- **Event kinds** added to `SecurityEventKind`: `DecisionRecorded` and `OperatorActionRecorded` (category `Decision`, outcome `Success`) and `RecordsShredded` (category `Decision`, outcome `Success`).

Alternatives considered:

- **Deleting old record files.** Rejected: the chain and the AI Act's retention of the automatically generated logs both argue for keeping the hashes; shredding the key deletes the personal data while the proof of what happened stays.
- **Encrypting the whole stream with one key.** Rejected: retention would then be all or nothing.
- **A random salt per pseudonym.** Rejected: training needs the same operator to stay the same pseudonym within a site; the keyed hash gives that and the key is what the GDPR requires to be kept apart.
- **Choosing held-out cases at training time.** Rejected by AGENTS.md section 3: the choice must be made before anyone trains, and a mark in the record is the only way to show that.

## Risks and open questions

- The site data key's storage between restarts is not solved here; until the TPM work, the vendor's product keeps it, and a product that stores it next to the records would void the encryption.
- A one-in-ten held-out share is a choice; the training spec may set another, and the mark is a boolean so the share can change without changing records.
- Shredding leaves the plaintext time and decision id of old records, which are not personal data; a site that considers timing sensitive needs file deletion too, which this spec does not do.

## Status log

- 2026-11-03: Draft written from the AI Act Articles 12 and 19, the GDPR Article 4, AGENTS.md and the engine's own security log; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: encryption of every sensitive field, pseudonyms by keyed hash under a derived key, held-out marks at decision time, crypto-shredding instead of file deletion, and the audited security log as the carrier.
- 2026-11-03: Implemented as `anet-records` on top of the security log, with three new event kinds and the `Decision` category in `anet-trust`. One wording clarified under the same delegation: REC-4's "chain verified first" is met by reading through the live log, which only opens and serves a chain it found whole, and by `anet-audit verify` with the initial key for the full MAC check (REC-9); the engine itself never holds the initial key. Evidence recorded above; the spec stays Approved until the Windows run and the site key's TPM home; the goals are in TODO.md.
- 2026-11-03: The decision record's explanation field left for the explanation record of specs/0012; REC-1 is unchanged in form, its field list is one field shorter. `explanation_recorded` is the fourth event kind the crate writes.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: the Windows run of `anet-records`; the site key's TPM home is a goal for a spec of its own, not a check of this one. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `anet-records` 1 of 1 unit and `tests/records.rs` 10 of 10; the no-plaintext check skips lock files, whose locked byte range Windows refuses to read.
