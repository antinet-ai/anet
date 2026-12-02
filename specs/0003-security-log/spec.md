# 0003 Tamper-evident security log

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The security logging rule in AGENTS.md section 2: log security events and every model change in logs that show tampering and can be exported |
| Affects | `anet-trust` (new `security_log.rs`, `store.rs`, `bundle.rs`, `errors.rs`, `lib.rs`, `Cargo.toml`), `anet-explain` (`llm.rs`, `lib.rs`), a new binary crate `anet-audit`, the workspace `Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03 |

## Intent

Every security event the engine produces must land in a log on site that shows any edit, insertion, removal or reordering of its records, that nobody short of an administrator can change through the file system, and that the customer can export and an auditor can check without trusting the machine it came from.

## Context

Each fact says whether it was read from our code, read from third-party source or documentation, cited from a standard or paper, or measured. All were checked on 2026-11-03.

### Our code

- Read from our code: seven security events exist today, all written with `tracing::info!` or `tracing::warn!` on the target `anet_trust::SECURITY_LOG_TARGET` (`anet::security`). In `store.rs`: `store_open_refused`, `bundle_imported`, `bundle_import_refused`, `bundle_verified` and `bundle_verification_failed`. In `anet-explain/src/llm.rs`: `model_load_refused` and `model_loaded`. Each carries an `event` field, the bundle digest, role, kind, version and signer where known, the paths involved, and the error on refusal.
- Read from our code: nothing subscribes to that target except the test subscriber in `anet-explain/src/lib.rs`, which prints to standard output. On a factory machine these events are lost unless the vendor's product installs a subscriber of its own.
- Read from our code: a `tracing` event cannot report a failure back to the code that emitted it. A subscriber that fails to write a record has no way to fail the import or model load that caused it.
- Read from our code: the store already has the pieces a log needs. `digest.rs` wraps SHA-256 from `aws-lc-rs`. `store.rs` checks that its root and entries belong to the engine's account and grant nothing to anyone else, on Unix by owner and mode and on Windows by owner and DACL (spec 0002), takes an exclusive `store.lock`, writes `state.json` by writing a temporary file, syncing it and renaming it over the old one, and syncs the directory afterwards on Unix.
- Read from `Cargo.lock`: `aws-lc-rs` 1.19.0 is a dependency of `anet-trust` and provides HMAC-SHA-256 (`aws_lc_rs::hmac`, with `Key::new`, `sign`, `Context` and `verify`) and a system random source. `chrono` 0.4.39 and `tracing-subscriber` 0.3.23 are in the lock file through `anet-explain`. No crate in the workspace depends on `zeroize`.

### Standards

- Cited, IEC 62443-4-2 as summarised by SEW-Eurodrive's conformance statement ([FR 2 fulfilment](https://download.sew-eurodrive.com/download/html/33095213/en-EN/58816599947.html)): CR 2.8 (auditable events) asks for records of access control, faulty requests, backup and restore, and configuration changes, each holding a timestamp, source, category, type, event ID and result. CR 2.9 RE(1) asks for a warning when audit storage reaches a threshold. CR 2.10 asks for a defined response when audit processing fails. CR 2.11 asks for timestamps. The standard's own text is paywalled, so these are secondary readings and the reviewer must check them against the standard before certification work relies on them.
- Cited, IEC 62443-4-2 as summarised by the CIP assessment pages ([FR 3](https://2025-cip.readthedocs.io/en/latest/iec-62443-assessment/iec-62443-4-2/iec-62443-4-2-fr-3.html)): CR 3.9 (protection of audit information) is shown by an unauthorised user failing to delete audit data, and its RE(1), audit records on write-once media, applies at SL-4 only.
- Cited, Regulation (EU) 2024/2847 (Cyber Resilience Act), Annex I Part I ([text](https://springlex.netlify.app/packages/cra/cra-regulation/annex-1)): point (2)(l) asks products to provide security related information by recording and monitoring relevant internal activity, with an opt-out mechanism for the user; point (2)(f) asks them to protect the integrity of stored data against unauthorised manipulation and to report corruption. Earlier drafts number the logging point (3)(j) ([draft text](https://www.european-cyber-resilience-act.com/Cyber_Resilience_Act_Annex_1.html)), so citations must name the adopted regulation.
- Cited, NIST SP 800-53 Rev. 5: AU-9 asks that audit information be protected from unauthorised access, modification and deletion, and AU-9(3) asks for cryptographic mechanisms to protect its integrity ([summary](https://ce.prod.cloudaware.com/frameworks/nist-sp-800-53-r5/au/09/)).

### Secure logging designs

- Cited: Schneier and Kelsey, "Secure Audit Logs to Support Computer Forensics" (ACM TISSEC 1999, [paper](https://www.schneier.com/academic/archives/1999/05/secure_audit_logs_to.html)) chain each record to the previous one with a hash, authenticate each with a MAC under a key that is replaced by a one-way function of itself after every record, and erase the old key. An attacker who later takes over the machine holds only the current key, so records written before the takeover cannot be changed or removed without detection by a verifier that holds the initial key.
- Cited: Ma and Tsudik ([paper](https://dl.ifip.org/index.html/db/conf/dbsec/dbsec2008/MaT08.pdf)) and Yavuz, Peng and Reiter ([paper](https://cse.usf.edu/~attilaayavuz/article/0613/TISSEC2012.pdf)) show that such a scheme does not detect truncation at the tail: an attacker holding the current key can discard the newest records and continue from an earlier point, and a verifier confirms only a prefix. Detecting truncation needs something outside the machine that remembers how far the log had got, such as an exported copy, a checkpoint signed by a key the attacker lacks, or a witness.
- Cited: on Linux a file opened with `O_APPEND` places every write at the end of the file as one atomic step ([write(2) semantics](https://xqzhang2015.github.io/post/arch/lightty)), and a file carrying the append-only attribute (`chattr +a`) can be opened for writing only with `O_APPEND` and never with `O_TRUNC`; setting that attribute needs `CAP_LINUX_IMMUTABLE`, which the engine's account does not hold ([kernel discussion](https://lore.kernel.org/lkml/CAG48ez0aKz8wedhNsW0CWk70-tUu8tmnOE4Yi4Cv5=uLghestA@mail.gmail.com/T/)).
- Documented by Microsoft: a Windows handle opened with `FILE_APPEND_DATA` and without `FILE_WRITE_DATA` cannot overwrite existing data in a local file ([File Access Rights Constants](https://learn.microsoft.com/windows/win32/fileio/file-access-rights-constants)). A DACL can grant `FILE_APPEND_DATA` alone, but the engine's own account holds full access to its directories under spec 0002, so the append-only guarantee on Windows comes from the handle the engine opens, not from the DACL.

## Scope

In scope:

- A security log on site: its records, chaining, authentication, storage, rotation and locking.
- Writing the seven existing security events and the log's own events through it.
- Failing the operation that caused an event when the event cannot be recorded.
- Exporting a range of records and verifying an export off site.
- The same directory protection the store has, on Unix and on Windows.

Out of scope:

- The decision log the EU AI Act asks for (input, model version, confidence, answer, operator action). It is a different record with personal data rules of its own and gets its own spec, which may reuse this chain.
- Checkpoints signed by the site key sealed in the TPM. The site signer is a later milestone; this spec leaves a place for it.
- Writing the log head into the operating system's event log (Windows Event Log, journald) as an external witness. That needs a Windows machine and a systemd host to verify, and gets its own spec.
- Reading the log from the operator screens, and the vendor product's user interface for exports.
- The opt-out mechanism the Cyber Resilience Act mentions, which belongs to the vendor's product and its contract with the site.

## Requirements

Written in EARS form. These terms are used:

- **The log** is the security log held in one directory, made of one or more record files and a key state file.
- **A record** is one line of JSON holding the members `v`, `seq`, `time`, `source`, `category`, `event`, `outcome`, `fields`, `message`, `prev`, `hash` and `mac` in that order.
- **The chain input** of a record is the bytes of the line from its first byte up to and including the closing quote of its `prev` member.
- **The initial key** is the 32-byte random secret made once when the log is created. **The record key** of record *n* is the initial key for *n* = 1 and otherwise HMAC-SHA-256 under the record key of *n* − 1 over the ASCII string `anet security log key evolution`.
- **A security event** is any of `store_open_refused`, `bundle_imported`, `bundle_import_refused`, `bundle_verified`, `bundle_verification_failed`, `model_load_refused`, `model_loaded`, `log_created`, `log_opened`, `log_rotated` and `log_storage_warning`.
- **The log directory checks** are the owner and permission checks `ModelStore::new` runs on its root, as spec 0002 defines them on Windows and the Unix rules in `store.rs` define them elsewhere.

| ID | Requirement |
|---|---|
| LOG-1 | WHEN a security event happens, the engine SHALL append one record for it holding a sequence number one above the previous record's, the UTC time in RFC 3339 form with millisecond precision, the crate that produced it, its category (`store`, `model` or `log`), its event name, its outcome (`success`, `refused` or `failed`), its fields as a JSON object, and its message. |
| LOG-2 | Each record SHALL carry `prev` equal to the `hash` of the previous record, or for the first record ever written the SHA-256 of the ASCII string `anet security log genesis v1`, and `hash` equal to the SHA-256 of its chain input. |
| LOG-3 | Each record SHALL carry `mac` equal to HMAC-SHA-256 under its record key over its `hash`, and WHEN a record has been written, the engine SHALL derive the next record key, store it, and erase the previous key from memory before it accepts another event. |
| LOG-4 | WHEN the auditor's verifier is given the initial key and a contiguous range of records, it SHALL accept the range exactly when every record's `hash`, `prev` and `mac` are what LOG-2 and LOG-3 define, and SHALL otherwise report the sequence number of the first record that fails and why. |
| LOG-5 | The engine SHALL append records through a handle that can only append (`O_APPEND` on Unix, `FILE_APPEND_DATA` without `FILE_WRITE_DATA` on Windows), and SHALL sync each record and the updated key state to disk before the operation that caused the event continues. |
| LOG-6 | IF a record cannot be appended or the key state cannot be updated, THEN the operation that caused the event SHALL fail with an error that names the log failure, and an import or model load that had not yet returned SHALL NOT hand its result to the caller. |
| LOG-7 | WHEN the log is opened, the engine SHALL run the log directory checks on the log directory and SHALL refuse to open the log if any fails, and WHEN the engine creates a file in the log directory, it SHALL create it with the same protection the store gives its own files. |
| LOG-8 | WHILE a process holds the log open, a second attempt to open it from any process SHALL be refused. |
| LOG-9 | **Withdrawn 2026-12-02 by specs/0127, replaced by SLR-1: a cut-off write is recovered, not refused.** WHEN the log is opened, the engine SHALL check that the newest record file's chain is intact, that its last record's sequence number matches the key state, and that the key state has been evolved past that record, SHALL repair a key state left one step behind by a crash, and SHALL refuse to open the log on any other mismatch. |
| LOG-10 | **Withdrawn 2026-12-02 by specs/0127, replaced by SLR-5: a file holding only a cut-off write may be moved aside unchanged, and no record is appended after a cut-off write.** WHEN the current record file has grown past the configured size, the engine SHALL start a new record file whose first record's `prev` is the `hash` of the previous file's last record, and the engine SHALL NOT delete, truncate or rewrite any record file. |
| LOG-11 | WHILE the record files together exceed the configured warning size, the engine SHALL write one `log_storage_warning` record per record file and SHALL keep accepting events. |
| LOG-12 | WHEN asked to export a sequence range, the engine SHALL write those records byte for byte as they are stored, in order, and nothing else. |
| LOG-13 | Each security event SHALL also be emitted as a `tracing` event on the target `anet::security` with the same fields, after its record is durable. |
| LOG-14 | WHEN the log is created, the engine SHALL return the initial key to the caller exactly once and SHALL NOT keep it anywhere after the first record key has been derived from it. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| LOG-1 | Unit tests on every platform parse the records written for every security event and check each member, including the sequence and time format. An integration test drives `ModelStore` through open, import, verify and refusal and reads the records back. | macOS and Linux (Docker): `store_operations_are_recorded_with_every_member` in `anet-trust/tests/security_log.rs` drives a real store through open, import, verification, a refused import and a failed verification and checks every member, their order, the time format and the sequence numbers. |
| LOG-2 | Unit tests recompute `prev` and `hash` from the raw lines, across a file rotation, and check the genesis value. | macOS and Linux: `hashes_chain_from_genesis_across_files` recomputes every hash from the raw line and every `prev` from the record before, across a rotation, starting from the genesis value. |
| LOG-3 | Unit tests recompute every record key from the initial key and check every `mac`, and check that after each record the previous key's bytes are no longer in the key state file or the `SecurityLog` value. | macOS and Linux: `keys_evolve_after_every_record_and_old_keys_are_gone` checks that no earlier key, nor the initial key, remains in the key state after each record, and that every MAC verifies from the initial key. The in-memory erasure is by review: the key is a `Zeroizing` array that `append` replaces, so the old one is wiped when dropped. No test reads process memory. |
| LOG-4 | Unit tests feed the verifier a correct range and ranges with one record edited, inserted, removed, reordered, and with a wrong initial key, and check the verdict and the reported sequence number. The `anet-audit verify` command runs the same on an exported file. | macOS and Linux: `verification_accepts_the_log_and_rejects_every_tampering` covers the correct range, an edited, inserted, removed and reordered record, a truncated range against an expected head, the wrong initial key, a range not starting at record 1, and an empty input. `create_export_and_verify_work_together` in `anet-audit` runs the same through the command line. |
| LOG-5 | Unit tests on Unix read the open flags of the handle through `fcntl(F_GETFL)` and check `O_APPEND`. On Windows: a test opens the file through the engine's handle and checks that a positioned write fails. Durability is shown by the `sync_all` calls on both files, read in review. | macOS and Linux: the unit test `record_files_are_opened_for_append_only` reads `F_GETFL` on the engine's handle after `create` and after `open` and finds `O_APPEND`. Windows: `record_files_cannot_be_overwritten_through_the_engine_handle` is written and compiles, not run. The `sync_all` calls on the record file and the key state are in `append` and `write_key_state`, read in review. |
| LOG-6 | Unit tests make the log directory unwritable mid-run and check that `import`, `verified_bundle` and `get_model` return the log error and that `get_model` does not return a model. On Linux in Docker, the same with the model file. | macOS and Linux: `operations_fail_when_the_log_cannot_record` blocks the key state's temporary file and checks that `import` returns the log error, that later calls return `Broken`, and that a refusal reports both failures. `model_is_not_handed_out_when_the_load_cannot_be_recorded` in `anet-explain` loads the real Qwen3 0.6B model and checks `get_model` returns `LoadModelError::SecurityLog` instead of a model, on macOS and on Linux in Docker. |
| LOG-7 | The `store.rs` tests that refuse a root with wrong owner or mode are repeated for the log directory on macOS and Linux. On Windows: the spec 0002 ACL tests are repeated for the log directory and its files. | macOS and Linux: `log_directory_reachable_by_others_is_refused` covers modes 770, 750 and 705, a writable ancestor with and without the sticky bit, and a missing directory; `every_log_file_is_private` checks mode 600 on every file after a rotation. Windows: `security_log_directory_granting_another_account_access_is_refused` and `security_log_creates_every_file_with_the_protected_dacl` in `tests/windows_store.rs` are written, compile and link, not run. |
| LOG-8 | A test opens the log twice from one process and once from a child process and checks the refusal. | macOS and Linux: `log_cannot_be_opened_twice` checks a second `open` and a `create` from the same process and an `open` from a child process, and that the log opens again once released. |
| LOG-9 | Unit tests reopen a log, a log with a truncated last line, a log whose key state is one step behind, and a log whose key state names another sequence number, and check the outcome of each. | macOS and Linux: `reopening_checks_the_newest_file_against_the_key_state` reopens a log and checks the `log_opened` record and head, then checks a key state two steps behind, one far ahead, a truncated last line, an empty newest file left by a cut-off rotation, a misnamed empty file, and a key state one step behind, which is repaired and then verifies from the initial key. |
| LOG-10 | A unit test with a small configured size writes across a rotation and checks the file names, the chain and that no file shrank. | macOS and Linux: `rotation_chains_files_and_never_shrinks_them` rotates at 600 bytes over 12 records, checks every file name against its first record, one `log_rotated` record per new file, that no file shrank between records, and that the whole log verifies. |
| LOG-11 | A unit test with a small warning size checks exactly one warning record per file. | macOS and Linux: `storage_warning_is_written_once_per_file` finds exactly one warning in each record file while over the warning size. |
| LOG-12 | A unit test compares an export with the concatenation of the stored lines for the range. | macOS and Linux: `export_is_the_stored_records_byte_for_byte` compares exports within and across files with the stored lines, and checks a range beyond the log and a range starting at 0 are refused. `failed_export_leaves_no_file` in `anet-audit` checks a failed export removes its partial file. |
| LOG-13 | A test subscriber captures the `anet::security` events and compares them with the records. | macOS and Linux: `events_are_repeated_on_the_tracing_target` captures the `anet::security` events with a process-wide subscriber and finds both records with their sequence numbers. |
| LOG-14 | A unit test checks that the initial key is returned from `create`, is absent from every file in the log directory, and that `open` never returns it. | macOS and Linux: `initial_key_is_returned_once_and_stored_nowhere` checks the key's hex is in no file of the log directory after the first record, that the `log_created` record carries the log id, and that `open` returns only the log. |
| All | `cargo fmt --all`, `cargo clippy -p anet-trust -p anet-explain -p anet-audit --all-targets -- -D warnings` on macOS, for `x86_64-linux-android` and for `x86_64-pc-windows-msvc` through `cargo-xwin`; the test suites on macOS and on Linux in Docker with the real test model. Windows runs wait for the machine spec 0002 also waits for. | 2026-11-03, final code: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for macOS arm64, `x86_64-linux-android` (all four crates) and `x86_64-pc-windows-msvc` through `cargo-xwin` (`anet-trust`, `anet-sign`, `anet-audit` from the repository, `anet-explain` from the Vulkan-free copy), and the Windows test binaries link. macOS: `anet-trust` 50 unit, 15 security log and 24 store tests, `anet-sign` 4, `anet-audit` 3, `anet-explain` 31 unit and 5 doc tests with the real model. Linux in Docker (`rust:1-bookworm`, as root, offline, locked): `anet-trust` 50 unit, 15 security log and 28 store tests, `anet-sign` 4, `anet-audit` 3, `anet-explain` 31 unit and 5 doc tests with the real model. Nothing has run on Windows. |

## Design

### Where the code lives

The log is a module of `anet-trust`, `security_log.rs`, because it reuses the crate's SHA-256 wrapper, its directory checks on both platforms, its Windows descriptor code and its durable-write pattern, and because the store and the verified bundle are the main writers. A new binary crate `anet-audit` holds the `create`, `export` and `verify` commands and depends on `anet-trust`. It is named for its role, as `anet-sign` is. `create` is what an installer runs: it prints the initial key once. `export` reads a stopped or running engine's directory without opening the log, and `verify` takes the initial key from a file, never from the command line, so the key does not land in process listings or shell history.

### Writing events

The seven `tracing` calls are replaced by calls on a `SecurityLog` handle whose `record` method returns a `Result`. `ModelStore::new` takes an `Arc<SecurityLog>` and keeps it; `VerifiedBundle` carries a clone of it, so `get_model` in `anet-explain` keeps its signature and records through the bundle. `record` appends the record, syncs it, evolves the key, syncs the key state, and only then emits the `tracing` event (LOG-13) and returns. A `store_open_refused` event is recorded by the store before it returns the refusal; if recording fails too, the returned `StoreError` names both failures.

Ordering inside an operation is chosen so that a failed record never leaves a successful result unlogged: an import records `bundle_imported` after its state change is durable and returns the log error if recording fails, because the state is already consistent and a later open will log the bundle's verification. A model load records `model_loaded` before `get_model` returns, and drops the model when recording fails (LOG-6).

### Record format

One line per record, UTF-8 JSON, no line breaks inside a record, members in the fixed order LOG-1 lists, serialised by `serde_json` without pretty printing. `fields` holds the event's own members (bundle digest, role, kind, version, signer, store, source, error) as strings, numbers or booleans. `v` is the record format version, 1. `prev`, `hash` and `mac` are lower-case hex. Because the serialiser escapes every quote inside a string, the byte sequence `,"hash":"` occurs exactly once per line, so the verifier finds the chain input without re-serialising anything.

### Chaining and keys

The hash chain (LOG-2) shows any change to a stored record to anyone with the file. The evolving MAC (LOG-3) adds what Schneier and Kelsey give: an attacker who gains the engine's account at some point holds only the record key current at that moment and cannot forge or remove any earlier record without the verifier noticing, because every earlier key has been erased. The initial key is 32 bytes from `aws_lc_rs::rand::SystemRandom`, returned once from `SecurityLog::create` (LOG-14); the vendor's product shows it to the installer, who stores it with the site's other secrets off the machine. Its SHA-256 is written as `log_id` in the `log_created` record and in the key state so the auditor can tell which initial key a log needs.

Key evolution uses HMAC-SHA-256 under the current key over a fixed string, which is a pseudorandom function and so one way. The key state file holds `log_id`, the sequence number the key is for and the key in hex, is replaced by write, sync and rename like `state.json`, and the in-memory copy is a `zeroize`-wrapped array.

Truncation at the tail is not detected by LOG-2 and LOG-3 on their own, as the context explains. What detects it is the `seq` and `hash` of the newest record the customer already holds: every export carries them, the `log_opened` record carries the head found at open, and the deferred signed checkpoint and operating-system witness specs anchor them further. The `verify` command therefore takes an optional expected head and reports whether the range reaches it.

### Storage

Record files are named `security-<first sequence number, 20 digits>.jsonl` and opened for append only (LOG-5): on Unix with `O_APPEND` and `0600`, on Windows with `FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE`, the share mode that allows only readers, and the file descriptor of spec 0002. The log directory must exist, like the store root, and passes the same checks (LOG-7). A `security.lock` file taken exclusively gives LOG-8, as `store.lock` does for the store. Rotation (LOG-10) starts a new file at a configured size, 16 MiB by default, and the engine never deletes a file. Capacity is the site's job: the warning record (LOG-11) tells the vendor's product to export and archive, and because a verifier with the initial key can recompute the record key for any sequence number, archived files that were exported can be removed from the machine by the site's procedure without breaking the verification of what remains.

### Opening

`open` reads the key state, then the newest record file, checks its chain from its first record to its last, and compares the last `seq` with the key state (LOG-9). A key state exactly one step behind means the process died between appending a record and storing the next key, so the key is evolved once more and stored. An empty newest file means the process died between creating a file (at creation or rotation) and writing its first record; the chain then continues from the file before it, or from the genesis value, and the empty file must be named after the next record. A `log_opened` record then records the head `seq` and `hash`, so a later reader can see where each run began. Any failure inside a `record` call, including a failed sync, leaves the log refusing every later event in that process, because a half-written line or an unevolved key must not be built upon; the engine is restarted and `open` checks what is on disk.

### Time

`time` comes from the system clock through `chrono`, formatted as `2026-11-03T14:05:09.123Z`. Factory machines are offline and their clocks drift, so `seq` is the order of record and `time` is informative. A clock that goes backwards is recorded as it is; a `time` earlier than the previous record's is reported by `verify` as a note, not a failure.

### Dependencies

`anet-trust` adds `chrono` 0.4.39 (already locked) with default features off and `clock` on, and `zeroize` 1.x for the key. `anet-audit` adds nothing beyond `anet-trust`.

### Alternatives considered

- **A `tracing_subscriber::Layer` that writes the chain, keeping the seven `tracing` calls as they are.** Rejected. A layer cannot fail the operation that emitted the event, so a log that stops working would go unnoticed while imports and loads continue, which CR 2.10 and LOG-6 forbid. The layer would also need its own copy of each field, typed only as strings.
- **A plain hash chain without the evolving MAC.** Rejected. Anyone who can write the files can recompute the chain, so it would show accidental damage and edits by other accounts but nothing done from the engine's own account, which is the account a successful attack on the engine runs as.
- **Signing each record with the site key.** Deferred. The site key sealed in the TPM does not exist yet; when it does, a signed checkpoint record every few hundred records gives the external anchor this spec lacks, and the chain stays as it is.
- **Refusing new events when storage is full.** Rejected. It would stop model loads on a full disk, which is CR 2.10's "stop" option, but the engine advises operators who still need explanations, and the warning record plus the site's archiving procedure meets CR 2.9 without that cost.
- **A binary record format.** Rejected. JSON Lines can be read by any tool the customer's SIEM already has and exported without conversion.
- **A separate `anet-audit` library crate holding the log.** Rejected. It would depend on `anet-trust` for the directory checks while `anet-trust` depends on it for recording, a cycle Cargo only allows through dev-dependencies.

## Risks and open questions

- The IEC 62443-4-2 wording is taken from vendor and assessor summaries, not from the standard. The reviewer or a later certification pass must check CR 2.8 to CR 2.11, CR 3.9 and CR 6.1 against the text.
- Overwriting the key state by rename leaves old versions of the file on journaled file systems and on SSDs until the blocks are reused, so forward security on disk is weaker than in memory. An attacker with raw disk access is outside the boundary, as in spec 0002.
- The initial key is only as safe as the installer's handling of it. If it is lost, the log stays readable and the hash chain stays checkable, but the MACs cannot be verified.
- Each security event costs two file syncs. Security events are rare (opens, imports, loads), so this is acceptable; a future decision log with one record per alarm needs batching and its own spec.
- `O_APPEND` writes are atomic on local file systems but not on network file systems, which the log directory checks already refuse on Windows and which the deployment guide must forbid on Linux.
- Whether a Windows handle with only `FILE_APPEND_DATA` behaves as documented on NTFS and ReFS is settled by the LOG-5 Windows test, which cannot run here. The same handle is also what `sync_all` flushes: Microsoft's `NtFlushBuffersFileEx` page says the call is refused only for a handle with neither write nor append access ([documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntflushbuffersfileex)), while older `FlushFileBuffers` pages ask for `GENERIC_WRITE`. If the Windows run shows the flush refused, the handle needs `FILE_WRITE_DATA` as well and LOG-5 then rests on the engine never seeking, which is a weaker guarantee and would need this spec amended.
- The LOG-13 test sets a process-wide tracing subscriber, because `tracing` caches each callsite's interest the first time any thread hits it and a scoped subscriber in a parallel test suite missed events; the test picks its own events out by log id.

Decisions made at review:

1. **Fail closed on log failure (LOG-6).** Yes, with the ordering given in the design. The alternative, to warn and continue, is allowed by CR 2.10 but lets an attacker who fills the disk make the engine run unlogged.
2. **Where the initial key goes.** Returned once from `create`, shown by the vendor's product to the installer and stored off the machine. Keeping it in a file for the engine to verify its own log was rejected, because it gives nothing a hash chain does not.
3. **Rotation and warning sizes.** Defaults of 16 MiB per file and 512 MiB in total, both configurable by the vendor's product.

## Status log

- 2026-11-03: Draft written from reading our code and from research into IEC 62443-4-2 audit requirements, the Cyber Resilience Act Annex I, NIST AU-9, the Schneier and Kelsey scheme and its truncation weakness, and append-only file handles on Linux and Windows.
- 2026-11-03: Approved by Ibrahim Rayamah, who accepted the recommended answer to each decision.
- 2026-11-03: Code written to match this spec and checked as recorded above. The review of the first version found two gaps that the design now covers: an empty newest file left by a cut-off rotation would have stopped the log from opening, and a failed command-line export left a partial file. The spec stays Approved, not Implemented, until the Windows rows of LOG-5 and LOG-7 run on a Windows machine.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: the Windows rows of LOG-5 and LOG-7. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). LOG-5: `record_files_cannot_be_overwritten_through_the_engine_handle` passes. LOG-7: `security_log_directory_granting_another_account_access_is_refused` and `security_log_creates_every_file_with_the_protected_dacl` in `anet-trust/tests/windows_store.rs` pass. Readers in tests skip `security.lock`, whose locked byte range Windows refuses to read. Both checks owed to the Windows pass have now run.
- 2026-12-02: LOG-9 and LOG-10 withdrawn by specs/0127, which replaces them with SLR-1 and SLR-5 so that a write cut off by a power cut or a full disk is recovered at the next open instead of keeping the engine down.
