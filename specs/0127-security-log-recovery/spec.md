# 0127 The security log recovers from a cut-off write

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The decision "Recovering a security log with a cut-off last line" (`TODO.md`, found by specs/0120) |
| Affects | `engine/crates/anet-trust` (`security_log.rs`, `errors.rs`, `tests/security_log.rs`), `security/threat-model.md`, `specs/0003-security-log/spec.md` (LOG-9 and LOG-10 withdrawn here) |
| Approved by | Ibrahim Rayamah, 2026-12-02 ("decide on this … the customer is the priority") |

## Problem and outcome

A power cut or a full disk while the engine appends a security record leaves part of a line at the end of the newest record file. Today every later start refuses the log (specs/0003 LOG-9), and nothing may truncate a record file (LOG-10), so the site's engine stays down until someone edits a protected file by hand, which no procedure describes and which itself destroys evidence. On a factory machine a power cut is ordinary; an engine that stays down after one is a support call and a line without its advisor.

Outcome: after a power cut or a full disk that has since been cleared, the engine starts by itself on its next start, with no step by anyone. No complete record is lost, no byte of the cut-off write is removed, the log still verifies end to end against its initial key, and the recovery itself is a record that says what was cut off. A log whose complete records were cut, edited or reordered is still refused.

## Intent

Treat bytes after the last line break of the newest record file, written by a write the engine never finished, as a failed write rather than as damage: keep them where they are, record them, and continue the chain in a new file.

## Context

- Read from our code (`anet-trust/src/security_log.rs`, 2026-12-02): `append` writes the whole line with one `write_all`, syncs the file, and only then stores the next record key. A record is durable only once its line break is on disk (`LineReader`), and the operation that caused it fails if any step fails (LOG-6), so nothing has relied on a record whose line is cut off.
- Read from our code: because the key is stored after the line, a cut-off line leaves the key state for that line's sequence number, that is one past the last complete record. A crash after a complete line and before the key store leaves it at the last complete record, which LOG-9 already repairs. A key state further ahead means a record that was complete has lost bytes since.
- Read from our code: the chain checker and the auditor's verifier follow sequence numbers and `prev` across files; a new file whose first record has the next sequence number and `prev` equal to the last complete record's hash verifies with no change to `verify`.
- Read from our code: `export_records` reads every file through the same line reader, so a file left with a cut-off tail must be readable to its last complete line for exports to keep working.
- Read from our code: a write cut off as the first line of a file (the first record of a new log, or a rotation's `log_rotated`) leaves a file holding no complete line. A new file for the next sequence number would have the same name.
- POSIX (`write(2)`): a write to a regular file may transfer fewer bytes than asked when the disk is full; a power cut may leave any prefix of unsynced data on disk.

## Scope

In: opening a log whose newest record file ends with a cut-off write; exporting a log that has been recovered; the `log_recovered` event.

Out: damage inside a file, a record cut after it was complete, a missing or edited key state, older record files with damage: all still refused. A signed checkpoint or external witness of the head (TODO.md). A repair command: none is needed, since recovery is automatic and only ever adds.

## Requirements

A **cut-off write** is the bytes after the last line break of a record file, or all of a record file's bytes when it holds no line break. Recovery never changes a byte of it.

| ID | Requirement |
|---|---|
| SLR-1 | WHEN the log is opened, the engine SHALL check that the newest record file's chain is intact up to its last complete line, that the last complete record's sequence number matches the key state, and that the key state has been evolved past that record; SHALL repair a key state left one step behind by a crash; SHALL recover a cut-off write as SLR-2 to SLR-4 state; and SHALL refuse to open the log on any other mismatch. (Replaces LOG-9.) |
| SLR-2 | WHEN the newest record file ends with a cut-off write after at least one complete record, and the key state is for the record after the last complete one or one step behind it, the engine SHALL leave that file as it is, create a new record file named after the next sequence number, and write as its first record a `log_recovered` record naming the file, the byte offset where the cut-off write starts, its length and its SHA-256. |
| SLR-3 | WHEN the newest record file holds a cut-off write and no complete record, and its name is the sequence number after the last complete record of the files before it (or 1 when there are none), the engine SHALL move it unchanged to `cut-off-<that number, 20 digits>-<n>.bytes` in the log directory, `n` being the lowest number from 1 not yet used, continue from the files before it as SLR-1 states, and write a `log_recovered` record naming the file, the name it was moved to, its length and its SHA-256. |
| SLR-4 | IF a record file ends with a cut-off write and the key state has been evolved past the record that write would have been, THEN the engine SHALL refuse to open the log with an error saying that a complete record was cut. |
| SLR-5 | WHEN the current record file has grown past the configured size, the engine SHALL start a new record file whose first record's `prev` is the `hash` of the previous file's last record. The engine SHALL NOT append to a record file that ends with a cut-off write, and SHALL NOT delete, truncate or rewrite any record file; the move of SLR-3 is the only rename, and it keeps every byte. (Replaces LOG-10.) |
| SLR-6 | WHEN records are exported, a record file that ends with a cut-off write SHALL be read up to its last complete line only IF the record file after it starts with a `log_recovered` record naming that file with the SHA-256 of that cut-off write; otherwise the export SHALL fail as before. The cut-off bytes are never exported. |
| SLR-7 | A log recovered by SLR-2 or SLR-3 SHALL verify with the auditor's verifier from its first record to its head, against its initial key and the expected head, with no change to the verifier. |
| SLR-8 | IF recovery cannot complete (the disk still full, say), THEN `open` SHALL fail with the error that stopped it, and a later `open` SHALL recover the log once the cause is gone. |
| SLR-9 | `log_recovered` SHALL be a security event of category `log` and outcome `failed`, so it reaches diagnostics at error level (LOG-13). |

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| SLR-1, SLR-4 | `reopening_checks_the_newest_file_against_the_key_state` changed: a complete record with bytes cut from its end is refused as a cut complete record; every other case as before. Added: `a_cut_complete_record_is_refused` in `tests/security_log_recovery.rs`. | macOS arm64 and the Linux arm64 container, 2026-12-02: both pass; on the code as it was the reopen test's cut was refused as `IncompleteLastRecord`, which a crash could also produce. |
| SLR-2, SLR-5, SLR-7 | `a_cut_off_write_is_recovered_in_a_new_file`: a log whose newest file ends with part of a line and whose key state is for that line opens; the cut-off file is byte for byte as it was; a new file named after the next sequence number starts with `log_recovered` carrying the offset, length and SHA-256; further records go to the new file; the whole log exports and verifies against the initial key and head. Also `a_recovered_log_rotates_and_verifies`. | macOS arm64 and the Linux arm64 container, 2026-12-02: both pass. |
| SLR-3, SLR-8 | `a_file_holding_only_a_cut_off_write_is_moved_aside`: the same after a rotation whose first line was cut; and a recovery whose own first line is cut is recovered again on the next open, with both cut-off writes kept. Also `a_recovery_cut_off_before_its_first_record_is_finished`: an empty file left by a recovery cut off before its first record takes the recovery record. | macOS arm64 and the Linux arm64 container, 2026-12-02: both pass; the second name for a moved file (`-2`) is taken when `-1` exists. |
| SLR-6 | `an_export_skips_a_cut_off_write_only_where_it_was_recorded`: an older file with bytes appended after its last line and no matching `log_recovered` fails to export; a recovered file exports. | macOS arm64 and the Linux arm64 container, 2026-12-02: passes; a newest file with a cut-off write not yet recovered also fails to export. |
| SLR-9 | Unit check of the kind's name, category and outcome in the recovery test. | macOS arm64 and the Linux arm64 container, 2026-12-02: every recovery record checked is `log_recovered`, category `log`, outcome `failed`. |
| All | `cargo fmt --all -- --check`; `cargo clippy -p anet-trust --all-targets -- -D warnings`; `cargo test -p anet-trust`; the crates that export logs in their tests (`anet-records`, `anet-access`, `anet-cli`, `anet-audit`). | macOS arm64, 2026-12-02: fmt clean; clippy clean on anet-trust and anet-audit; anet-trust lib 101, security_log 15, security_log_recovery 6, store 28, access 30; anet-records 18; anet-access 4 and 3; anet-audit 2 and 1, all passed. Linux arm64 container: security_log 15 and security_log_recovery 6 passed. `anet-cli`'s export tests not run here (they need the service set-up recipe); they call `export_records` on logs with no cut-off write, which reads as before. Windows owed (`TODO.md`). |

## Design

**Recognising a cut-off write.** `check_record_file` reads lines as before and, for the newest file only, takes bytes after the last line break as the file's cut-off write instead of refusing it, up to the record size limit. Every complete line still parses, hashes and chains, so damage before the last line break is refused as before.

**Deciding at open.** All checks run before anything is written or moved. With a cut-off write, the last complete record is N. The key state must be for N+1 (the cut-off line's key, never evolved) or N (the existing one-step repair). Any other key state is SLR-4's refusal: a complete record lost bytes, which a crash cannot do because the key is stored only after the line's sync.

**Continuing.** SLR-2 creates `security-<N+1>.jsonl` and writes `log_recovered` there with key N+1. The cut-off line had been made with the same key, but it is not a record (it has no line break) and HMAC under one key over two messages stays sound; forward security is unchanged, because key N+1 is the current key either way. SLR-3 is for a file whose name is N+1 and that holds no line: it is moved aside first, so the new file can take its name. If the file before it also ends with a cut-off write (a recovery whose own first line was cut), that write is recovered in the same open, and one `log_recovered` is written for each.

**Fields of `log_recovered`.** `file` (the record file's name), `cut_off_at_byte`, `cut_off_bytes`, `cut_off_sha256`, and for SLR-3 `moved_to`. The values describe the bytes without copying them; the bytes stay in the directory for anyone investigating.

**Export.** `export_records` accepts a cut-off write at the end of a file only after reading the first record of the next file and finding a `log_recovered` whose `file` and `cut_off_sha256` match. Bytes appended to an older file later, by anyone, therefore stop exports exactly as before.

**Alternatives considered.**
- *Truncate the cut-off bytes at open.* Simplest, but it destroys evidence and breaks the rule that no record file is truncated; rejected.
- *A repair command for a SecurityAdmin.* Keeps a person in the loop, but leaves the engine down until one is reached, which is the problem; rejected with the customer as the priority. Recovery only adds records, so nothing a person would decide is taken from them: the record tells them it happened.
- *Refuse as today and document a manual step.* Rejected for the same reason.

**Trade-off.** Someone with the engine's account could append bytes to the newest file to make the engine start a new file. That removes nothing: every complete record stays, the appended bytes are hashed into the log, and anyone with that account could already write records with the current key. Reversible: the recovery only adds files and records, so a later spec can change it without touching logs already recovered.

## Risks and open questions

- A file system that reorders the key state's rename before the line's sync could make a cut line look like a cut complete record (SLR-4) and keep the log refused. The engine syncs the line before writing the key state, and the deployment guide already requires a local journaled file system.
- An engine older than this spec still refuses a recovered log's older file only on export, never at open, because open reads the newest file only; a rollback to such an engine keeps starting but cannot export across the recovery.

## Status log

- 2026-12-02: Implemented. Every row has a run recorded on macOS and Linux; the Windows run is owed (`TODO.md`, "Not yet verified").
- 2026-12-02: Drafted and approved. Ibrahim Rayamah, asked to decide the recovery of a cut-off security log, answered "decide on this … the customer is the priority". Chosen: automatic recovery at open that keeps every byte and records it; refusal kept for every case a crash cannot produce. LOG-9 and LOG-10 of specs/0003 are withdrawn and replaced by SLR-1 and SLR-5.
