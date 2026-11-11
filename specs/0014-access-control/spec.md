# 0014 Caller authentication and access rules

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | AGENTS.md section 2: ship no default passwords, every user and every program that calls Antinet must authenticate, roles such as operator, engineer and admin each with only the permissions it needs, security events logged with who did what; section 3: the operator always decides; the "who" of every model change. IEC 62443-4-2 FR 1 (identification and authentication) and FR 2 (use control) for a software application, at the level a site can verify on its own machine. The access layer the weekly training loop (next spec) runs under |
| Affects | `anet-trust` (new `access/` module tree with `access.cedarschema`, `base.cedar` and `blocklist.txt`, new `build.rs`, `keys.rs`, `envelope.rs`, `security_log.rs`, `store.rs`, `bundle.rs`, `digest.rs`, `errors.rs`, `lib.rs`, `Cargo.toml`, tests); `anet-records` (`keys.rs`, `store.rs`, `errors.rs`, tests); `anet-pipeline` (`lib.rs`, tests); `anet-explain` (`llm.rs`, `errors.rs`, `chat.rs` examples, `examples/chat.rs`, tests); `anet-decide` (`model.rs`, `runtime.rs`, `errors.rs`, tests); `anet-sensors` tests; a new binary crate `anet-access`; a new test-only crate `anet-test-support`; `engine/Cargo.toml`; `engine/deny.toml` (one build-time licence, see the status log); `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-04, who delegated the draft's review and accepted the recommended answer to each open question |

## Intent

Nothing the engine does for a person or a program happens without knowing who asked and checking a written rule that says they may, so that an operator's confirmation, an engineer's model change and the training job's weekly update each carry an authenticated identity, are refused when the rules say no, and leave a record that says who, when and under which rule.

## Context

Each fact says whether it was read from our code, read from third-party source or documentation, cited from a standard or guideline, or measured. All were checked on 2026-11-04.

### Our code

- Read from our code: no operation in the engine knows who called it. `Pipeline::act` takes the operator as a free `&str`, which `DecisionRecords::record_action` pseudonymises; `Pipeline::decide`, `Pipeline::explain`, `ModelStore::import`, `DecisionRecords::read` and `shred_day`, `SecurityLog::export_records`, `anet_explain::get_model`, `DecisionRuntime::load` and `DecisionModel::load` take no identity at all. The vendor's product, which embeds the engine as a library, is trusted for everything.
- Read from our code: `anet-trust` already holds the pieces an access layer needs. `keys.rs` has `SignerKeyPair` (Ed25519 and ML-DSA-65), `SignerPublicKeys` with key ids, `TrustAnchor` and `TrustAnchors`; `envelope.rs` signs and verifies DSSE envelopes with both signatures over a payload type, but `verify_envelope` only accepts a `TrustAnchors` set and a bundle kind; `digest.rs` wraps SHA-256; `store.rs` checks that its root belongs to the engine's account and grants nothing to anyone else (spec 0002, on Unix by owner and mode, on Windows by owner and DACL), takes an exclusive lock file, and writes `state.json` by temporary file, sync and rename; `security_log.rs` is the tamper-evident log of spec 0003 with a closed `SecurityEventKind` list and four categories.
- Read from our code: `anet-records/src/keys.rs` holds `SiteKey`, the 32-byte secret the vendor's product gives the engine at start, and derives the pseudonym key from it with HKDF-SHA256 (salt `anet records v1`, info `operator pseudonym`); `DecisionRecords::pseudonym` is HMAC-SHA256 of the operator identifier under that key, as 64 hex characters (spec 0009, REC-3). `anet-records` depends on `anet-trust`, so `anet-trust` cannot use that type where it is.
- Read from our code: `anet-trust` depends on `aws-lc-rs` 1.19 (Ed25519, ML-DSA-65, HKDF, HMAC, system random), `zeroize`, `serde`, `serde_json`, `chrono`, `thiserror` and `tracing`; `windows-sys` 0.61.2 and `libc` 0.2.186 are in the lock file. The toolchain here is Rust 1.98 (`cargo 1.98.0`), and the repository pins no toolchain.
- Read from `engine/deny.toml`: allowed licences are Apache-2.0, BSD-3-Clause, ISC, MIT, MIT-0, Unicode-3.0 and Zlib.

### Open source projects considered

The decision of 2026-11-04 is to adapt a mature open source project rather than write the rules engine from scratch. These were examined; the Design says which were chosen.

- Read from crates.io on 2026-11-04: `cedar-policy` 4.14.1 (Apache-2.0, updated 2026-11-02, MSRV 1.89) is the Rust implementation of the Cedar policy language, maintained by AWS. Its non-optional dependencies are `cedar-policy-core`, `cedar-policy-formatter`, `itertools`, `linked-hash-map`, `linked_hash_set`, `miette`, `ref-cast`, `semver`, `serde`, `serde_json`, `serde_with`, `smol_str` and `thiserror`; the core adds `educe`, `either`, `lalrpop-util`, `nonempty`, `regex`, `rustc-literal-escaper`, `stacker` and `unicode-security`. Every one is MIT, Apache-2.0 or both, so all fit `deny.toml`. The library does no I/O: `Authorizer::is_authorized(&self, &Request, &PolicySet, &Entities) -> Response` takes everything in memory.
- Read from `cedar-policy/cedar-spec` (`cedar-lean/README.md`): the Lean formalisation proves of the authoriser that "if some forbid policy is satisfied, then the request is denied", that a request is allowed only if a permit policy is satisfied, that requests not explicitly permitted are denied, and that "authorization produces the same result regardless of policy evaluation order or duplicates"; it also proves "sound type checking" of the validator. The Rust implementation is checked against the Lean model by differential random testing in the same repository.
- Read from the Cedar documentation (`docs.cedarpolicy.com/auth/authorization.html`): the default decision is `Deny`; a satisfied `forbid` overrides any satisfied `permit`; a policy that evaluates to an error "does not factor into the authorization response; it is skipped", and the response's diagnostics name the determining policies and any policy that errored. Roles are "implemented with groups": a principal lists a group as a parent and a policy matches `principal in Group::"..."`.
- Read from `docs.rs/biscuit-auth` 6.0.0 (Apache-2.0, Eclipse Foundation, released 2025-07-16): Biscuit is "an authorization token with decentralized verification and offline attenuation", signed in a chain with Ed25519 or ECDSA P-256, with a Datalog policy language. Its documentation says it "is not a new authentication protocol" and that revocation needs external state.
- Read from crates.io: `casbin` 2.20.0 (Apache-2.0) is the Rust port of Casbin, a PERM metamodel configured by model and policy files, with no formal model; `regorus` 0.14.1 (MIT, Microsoft) interprets Rego, the OPA language, which the Cedar paper (OOPSLA 2024) compares against and finds less analysable; Oso's open source library was deprecated by its authors in 2023.
- Cited, secondary (RamNode guide, 2026): Kanidm, the Rust identity server, "runs comfortably in under 1 GB of RAM" and ships as a container with an HTTPS API and its own database; Rauthy is a similar single-binary OpenID Connect server. Both are servers, not libraries.
- Read from crates.io and `docs.rs/argon2`: `argon2` 0.6.0 (RustCrypto, MIT or Apache-2.0, MSRV 1.85) hashes with Argon2id by default, produces PHC strings (`$argon2id$v=19$...`), verifies with the parameters stored in the hash, and takes a secret ("pepper") through `Argon2::new_with_secret`. `password-hash` 0.6.1 carries the PHC string types.
- Documented by tokio (`docs.rs/tokio`, `UnixStream::peer_cred` and `UCred`): a Unix domain socket server reads the connecting process's uid, gid and (on Linux, Android, macOS and the BSDs) pid. Documented by Microsoft: `GetNamedPipeClientProcessId` returns the client process id for a pipe handle "created by the CreateNamedPipe function", from which the client's token user SID follows through `OpenProcess`, `OpenProcessToken` and `GetTokenInformation`, the calls `windows_security.rs` already makes for the engine's own process.
- Read from crates.io: `rustls` 0.23.46, `rustls-webpki` 0.103.16 and `rcgen` 0.14.10 (all ISC, MIT or Apache-2.0) give mutual TLS with a site certificate authority; `rustls` uses `aws-lc-rs` by default, which the engine already links.

### Standards and guidelines

- Cited, OPC UA Part 3 (OPC 10000-3, v1.05, Table 2) as rendered by `reference.opcfoundation.org`: the well-known roles are Anonymous, AuthenticatedUser, TrustedApplication, Observer ("allowed to browse, read live data, read historical data/events or subscribe to data/events"), Operator (Observer and "allowed to write some live data and call some Methods"), Engineer ("allowed to browse, read/write configuration data, read historical data/events, call Methods or subscribe to data/events"), Supervisor (Observer and "call Methods"), ConfigureAdmin ("allowed to change the non-security related configuration settings") and SecurityAdmin ("allowed to change security related settings"). Part 18 lets roles be assigned to application certificates as well as to users. Industrial vendors already use these names.
- Cited, IEC 62443-4-2 as summarised by the CIP project pages (the standard's text is paywalled, so these are secondary readings the reviewer must check before certification work relies on them): CR 1.1 human user identification and authentication; CR 1.2 software process and device identification and authentication, RE(1) unique identification; CR 1.3 account management; CR 1.4 identifier management; CR 1.5 authenticator management; CR 1.7 strength of password-based authentication; CR 1.9 strength of public key-based authentication; CR 1.10 authenticator feedback (obscure it); CR 1.11 unsuccessful login attempts (limit their number); CR 2.1 authorization enforcement, RE(1) for all users including software processes, RE(2) permission mapping to roles, RE(3) supervisor override, RE(4) dual approval (SL-4 only); CR 2.5 session lock; CR 2.6 remote session termination; CR 2.7 concurrent session control; CR 2.12 non-repudiation. A 2026 draft amendment (EN IEC 62443-4-2:2019/prAA:2026) changes the wording of CR 1.1, CR 1.2 and CR 1.14.
- Cited, NIST SP 800-63B-4 (2025), section 3.1.1.2, password verifiers: "SHALL require passwords that are used as a single-factor authentication mechanism to be a minimum of 15 characters"; "SHOULD permit a maximum password length of at least 64 characters"; "SHALL NOT impose other composition rules"; "SHALL NOT require subscribers to change passwords periodically"; "SHALL compare the prospective secret against a blocklist" of commonly used, expected or compromised values, comparing "the entire password"; "SHALL implement a rate-limiting mechanism that effectively limits the number of failed authentication attempts"; "SHALL NOT permit the subscriber to store a hint"; passwords "SHALL be salted and hashed using a suitable password hashing scheme", the salt "SHALL be at least 32 bits", the cost factor "SHOULD be as high as practical"; verifiers "SHOULD perform an additional iteration of a keyed hashing or encryption operation" with a key that "SHALL be stored separately from the hashed passwords"; Unicode code points count as one character each and SHOULD be NFC-normalised before hashing.
- Cited, OWASP Password Storage Cheat Sheet: "Use Argon2id with a minimum configuration of 19 MiB of memory, an iteration count of 2, and 1 degree of parallelism"; a pepper is defence in depth, stored apart from the hashes; work factors are raised when the user next authenticates.
- Cited, AGENTS.md section 7: operator identifiers are stored pseudonymised, and only what training needs is kept.

### Decisions this spec takes

- **Rules are Cedar policies.** The engine's actions, principal and resource types are declared in a Cedar schema compiled into the crate; the vendor's base policies are compiled in too; a site may add policies of its own. Cedar was chosen because its authoriser has machine-checked proofs of exactly the properties an auditor asks about (default deny, forbid wins, order independence) and its validator refuses a policy that does not fit the schema before it can ever run.
- **Roles are the OPC UA well-known roles.** Observer, Operator, Engineer, Supervisor, ConfigureAdmin and SecurityAdmin, as groups in Cedar. AGENTS.md's "admin" is split into ConfigureAdmin and SecurityAdmin, as OPC UA does, so the person who changes models is not the person who changes accounts and rules (CR 2.1 RE(2)). Anonymous, AuthenticatedUser and TrustedApplication are not used: the engine has no anonymous access, and a program's permissions come from its purpose, not from a catch-all role.
- **Programs are principals too.** The vendor's product, the training job and the audit tool each log in with a key pair the engine already understands (`SignerKeyPair`, Ed25519 and ML-DSA-65), by signing a challenge as a DSSE envelope. No program is trusted by position alone, which is CR 1.2 and CR 2.1 RE(1).
- **People log in with a password held by the engine.** Argon2id at the OWASP minimum, peppered with a key derived from the site key, under the NIST 800-63B-4 rules. A site identity provider (Windows domain, OPC UA certificates) is a later spec; the Design says where it plugs in.
- **The access layer lives in `anet-trust`.** `ModelStore::import` and `SecurityLog::export_records` must take a session, and `anet-trust` cannot depend on a crate above it, so the layer is a module tree inside the crate that already holds keys, the store and the log. `SiteKey` and the pseudonym derivation move down into it, byte for byte, so the security log and the decision records write the same pseudonym for the same person.
- **Transport is the next spec.** This spec authenticates credentials presented in process and guards the engine's operations. Peer credentials over a local socket or named pipe, mutual TLS between machines and the service that exposes the engine to other processes go to the transport spec, which this spec is written to support without change.

## Scope

In scope:

- Principals (people and programs), the six roles, credentials, login, sessions and their limits.
- The Cedar schema, the base policies, site policies and the authorisation check.
- The access store on disk, its protection and its bootstrap with the first SecurityAdmin.
- Guarding every existing operation a caller drives, and declaring the actions the training loop will need.
- The security events of all of the above, and the `anet-access` tool.

Out of scope, recorded in TODO.md as goals:

- The transport: a local socket or named pipe with peer credentials, mutual TLS, and the service process that other programs call. Until it exists, in-process callers are the vendor's product and its own threads.
- A site identity provider (Windows domain accounts, OPC UA user certificates, a second authentication factor). CR 1.1 RE(2) multi-factor is not met by this spec.
- Dual approval (CR 2.1 RE(4), SL-4).
- A system use notification (CR 1.12), which belongs to the vendor's screens.
- Tools that read the engine's files directly (`anet-audit` verifying and exporting a stopped engine's log files). They run under the operating-system account that spec 0002 restricts the files to, and that account is the operating system's to authenticate.
- Operations the engine starts by itself (loading at start, the explanation worker, scheduled shredding by the product's timer). They run under the program session of the product, which is the caller.

## Requirements

Written in EARS form. These terms are used:

- *Principal*: a person or a program with an account in the access store. A principal has a name unique within the store, a kind (`Person` or `Program`), a set of roles and, for a program, a purpose (`product`, `training` or `audit`).
- *Role*: one of Observer, Operator, Engineer, Supervisor, ConfigureAdmin, SecurityAdmin.
- *Session*: the handle a successful login returns; every guarded operation takes one.
- *Guarded operation*: an engine operation that takes a session and asks the rules before it runs.
- *Security action*: `ManagePrincipals`, `ManageRoles`, `ChangePolicy`, `EndSession` on another principal's session, and `ExportSecurityLog`.
- *Access store*: the directory that holds principals, credentials, site policies and settings.
- *Pseudonym*: HMAC-SHA256 of a principal name under the pseudonym key of spec 0009, as 64 hex characters.

### Principals and roles

| ID | Requirement |
|---|---|
| ACC-1 | The engine SHALL know these roles and no others: Observer, Operator, Engineer, Supervisor, ConfigureAdmin and SecurityAdmin. A principal MAY hold any set of them. |
| ACC-2 | WHEN the access store is created, the engine SHALL create exactly one principal, a person with the SecurityAdmin role and the password given at that moment, and SHALL ship no credential of any kind in its code, its files or its defaults. |
| ACC-3 | IF an access store is opened and no enabled person holds the SecurityAdmin role, THEN the engine SHALL refuse to open it with `AccessError::NoSecurityAdmin`. |
| ACC-4 | WHEN a SecurityAdmin creates, removes, enables or disables a principal, assigns or revokes a role, sets a person's password or registers a program's keys, the engine SHALL check the SecurityAdmin's session under the rules of ACC-15, make the change durable, and record it with the acting principal's pseudonym and the subject's pseudonym. |
| ACC-5 | IF a change would leave no enabled person with the SecurityAdmin role, THEN the engine SHALL refuse it with `AccessError::LastSecurityAdmin`. |

### Credentials and login

| ID | Requirement |
|---|---|
| ACC-6 | WHEN a password is set, the engine SHALL NFC-normalise it, count its Unicode code points, refuse fewer than 15 or more than 256 with `AccessError::PasswordLength`, refuse a password found in the compiled-in blocklist or equal to the principal's name (case-insensitively) or containing `antinet` or `anet` with `AccessError::PasswordBlocked`, impose no other composition rule, never expire it, and store it as an Argon2id PHC string with a 16-byte random salt, at least 19 MiB of memory, 2 iterations and 1 lane, peppered with a key derived from the site key with HKDF-SHA256 (info `password pepper`). |
| ACC-7 | WHEN a person logs in with a name and a password, the engine SHALL verify the password against the stored hash with the pepper, and on success SHALL open a session and record `login_succeeded`; on any failure it SHALL return the single error `AccessError::LoginRefused`, whether the name is unknown, the principal is disabled or locked, or the password is wrong, and SHALL record `login_refused` with the real reason and the pseudonym of the name given. |
| ACC-8 | WHEN a person's fifth failed login within 15 minutes occurs, the engine SHALL lock the principal for 15 minutes, record `principal_locked`, and refuse every login during the lock without verifying the password. A SecurityAdmin MAY end the lock early through ACC-4. |
| ACC-9 | The engine SHALL verify at most one password at a time per process, so that the memory Argon2id takes counts once in the budget of spec 0004. |
| ACC-10 | WHEN a program asks for a challenge, the engine SHALL return 32 random bytes, their issue time and the engine's log id, keep the challenge for 60 seconds, and accept it at most once. |
| ACC-11 | WHEN a program logs in with its name and a DSSE envelope of payload type `application/vnd.anet.login+json` over the challenge and its name, the engine SHALL verify both signatures (Ed25519 and ML-DSA-65) against the keys registered for that principal, check the challenge is one it issued, unexpired and unused, and on success open a session and record `login_succeeded`; on any failure it SHALL return `AccessError::LoginRefused` and record `login_refused` with the reason. |
| ACC-12 | The engine SHALL hold every password, pepper, challenge and key in memory in zeroising containers, and SHALL never write a password, a pepper or a private key to the access store or the log. |

### Sessions

| ID | Requirement |
|---|---|
| ACC-13 | WHILE a session is open, the engine SHALL end it when it has been idle longer than the site's idle limit (default 15 minutes for a person, none for a program), when it is older than the site's lifetime limit (default 12 hours for a person, 24 hours for a program), when its principal is disabled, removed or locked, when the principal ends it, or when a SecurityAdmin ends it; and it SHALL record `session_ended` with the reason. A guarded operation given an ended session SHALL be refused with `AccessError::SessionEnded`. |
| ACC-14 | WHEN a person logs in while already holding the site's concurrent-session limit (default 2), the engine SHALL end that person's oldest session with reason `displaced` before opening the new one. |

### Rules

| ID | Requirement |
|---|---|
| ACC-15 | WHEN a guarded operation is called, the engine SHALL build a Cedar request from the session's principal (with its roles as parents and its kind and purpose as attributes, read from the store at that moment), the operation's action and resource, and the current time, evaluate it against the base policies and the site policies with the Cedar authoriser, and run the operation only on `Allow`. On `Deny` it SHALL return `AccessError::Refused { principal, action, resource }` and record `access_refused` with the determining policy ids. IF the response's diagnostics name any policy that errored, THEN the engine SHALL refuse as on `Deny` and record `policy_error` with the policy ids and errors. |
| ACC-16 | The engine SHALL declare its actions, principal types, resource types and context in a Cedar schema compiled into the crate, and SHALL validate the base policies against it in strict mode at open and in a unit test; a failure at open SHALL refuse to open with `AccessError::Policy`. |
| ACC-17 | The base policies SHALL permit exactly the table in the Design, and SHALL contain two forbids no site policy can remove: a `Program` principal is never permitted `ActOnDecision`, and a principal not in SecurityAdmin is never permitted a security action. |
| ACC-18 | WHEN a SecurityAdmin sets the site policies, the engine SHALL parse them, validate them against the schema in strict mode, refuse any that fails with `AccessError::Policy` naming the policy and the error, make the accepted text durable, record `policy_changed` with the SHA-256 of the new text, and use the new policies for the next request. |
| ACC-19 | WHEN a guarded operation of the administrative set in the Design is permitted, the engine SHALL record `access_permitted` with the principal's pseudonym, the action, the resource and the determining policy ids before the operation runs. `Decide`, `ReadExplanation`, `ReadDecisionRecords` and `ActOnDecision` are not recorded when permitted, since the decision records already carry them. |

### Access store

| ID | Requirement |
|---|---|
| ACC-20 | The engine SHALL keep the access store in a directory that passes the same ownership and permission checks as the model store root (spec 0002, `store.rs`), under an exclusive lock file, writing each file by temporary file, sync and rename, and SHALL refuse to open a store that fails those checks with `AccessError::Protection`. |
| ACC-21 | Each access store file SHALL carry an HMAC-SHA256 tag under a key derived from the site key with HKDF-SHA256 (info `access store`), computed over the file's content and name; IF a tag does not verify at open, THEN the engine SHALL refuse to open with `AccessError::Tampered { file }` and record `access_store_open_refused`. |
| ACC-22 | The engine SHALL store no principal name in plain form in the security log; every event names principals by pseudonym. The access store itself holds the names, since login needs them. |

### Guarded operations

| ID | Requirement |
|---|---|
| ACC-23 | These operations SHALL take a session and run as guarded operations with the named action and resource: `Pipeline::decide` (`Decide`, `Task`), `Pipeline::explain` (`ReadExplanation`, `Task`), `Pipeline::act` (`ActOnDecision`, `Task`; the operator identifier recorded is the session's principal name), `ModelStore::import` (`ImportBundle`, `Engine`), `anet_explain::get_model`, `DecisionRuntime::load` and `DecisionModel::load` (`LoadModel`, `Engine`), `DecisionRecords::read` (`ReadDecisionRecords`, `Engine`), `DecisionRecords::shred_day` (`ShredRecords`, `Engine`), `AccessControl::export_security_log`, which is the only path to `SecurityLog::export_records` for a running engine (`ExportSecurityLog`, `Engine`), and every ACC-4, ACC-18 and settings operation (`ManagePrincipals`, `ManageRoles`, `ChangePolicy`, `ChangeSettings`, `EndSession`, `ChangePassword`). |
| ACC-24 | The schema SHALL also declare `ExportTrainingData`, `PromoteModel`, `RollBackModel`, `ChangeThreshold` and `StartTraining`, reserved for the training-loop spec, which binds each to an operation; until then no operation uses them. |

## Verification

Checks that need a Windows machine go to TODO.md under the Windows pass, as spec 0003 did. Linux arm64 in Docker (`rust:1-bookworm`, 2026-11-04): `cargo test --offline --locked -p anet-trust -p anet-records -p anet-access -p anet-test-support` passes every suite named below (`anet-trust` 60, 24, 15 and 30, `anet-records` 10 and 1, `anet-access` 2), so each macOS evidence entry for ACC-1 to ACC-22 holds on Linux too.

| ID | How it is shown | Evidence |
|---|---|---|
| ACC-1 | `roles_are_the_six_well_known_ones` parses every role name and rejects any other. | macOS arm64, 2026-11-04: `roles_are_the_six_well_known_ones` in `anet-trust/tests/access.rs` passes. |
| ACC-2, ACC-3, ACC-5 | `create_makes_one_security_admin_and_nothing_else`; `open_refuses_a_store_without_a_security_admin` disables the only admin on disk and reopens; `last_security_admin_cannot_be_removed_disabled_or_demoted`. A grep test over the crate's source and data files for `password`, `secret` and PHC prefixes checks nothing is shipped. | macOS arm64: `create_makes_one_security_admin_and_nothing_else` (one principal, a person holding SecurityAdmin, and no complete PHC string in any source or data file of the module), `open_refuses_a_store_without_a_security_admin` (the only admin disabled on disk under a valid tag, reopened: `NoSecurityAdmin`) and `last_security_admin_cannot_be_removed_disabled_or_demoted` pass. |
| ACC-4 | `principal_changes_need_a_security_admin_and_are_recorded` performs each change as a SecurityAdmin and as every other role, and reads the log. | macOS arm64: `principal_changes_need_a_security_admin_and_are_recorded` performs nine changes and the listing as an Operator (ten `access_refused` records) and as the SecurityAdmin, and finds every change recorded with the actor's and the subject's pseudonyms. |
| ACC-6 | `password_rules_follow_nist` covers 14 and 15 code points, a 256 and 257 code point password, a combining-character password that normalises shorter, a blocklisted password, the principal's own name in another case, a password containing `anet`, a 64-character password with spaces and emoji, and checks the stored string starts with `$argon2id$v=19$m=19456,t=2,p=1$`. `pepper_is_required_to_verify` verifies under a different site key and expects refusal. | macOS arm64: `password_rules_follow_nist` covers 14 and 15 code points, 256 and 257, a combining-character password that normalises from 17 to 9, two blocklisted passwords (`123456789987654321`, `1qaz2wsx3edc4rfv`), a principal's own name in another case, `anet` and `Antinet` inside a password, and a 64-character password with spaces and an emoji, and reads `$argon2id$v=19$m=19456,t=2,p=1$` from the store. The pepper check is the unit test `hash_round_trips_under_the_same_pepper_only`: the same hash does not verify under another site key. |
| ACC-7 | `login_errors_are_indistinguishable` compares the error for an unknown name, a wrong password, a disabled and a locked principal, and reads the four different log reasons. | macOS arm64: `login_errors_are_indistinguishable` gets `LoginRefused` for an unknown name, a wrong password, a disabled person, a locked person and a program, and reads the five different reasons and the pseudonyms from `login_refused` records. |
| ACC-8 | `fifth_failure_locks_for_fifteen_minutes` with a test clock; `locked_logins_do_not_hash` measures that a refused login during the lock takes under a millisecond. | macOS arm64: `fifth_failure_locks_for_fifteen_minutes` with the test clock: four failures spread over more than the window do not lock, the fifth within it does (`principal_locked`, the person's sessions ended with `principal_locked`), a refused login during the lock takes under 20 ms (so it did not hash; a hash takes over 100 ms in a debug build), the lock ends after 15 minutes, and a SecurityAdmin ends it early. |
| ACC-9 | `password_verification_is_serialised` runs 8 logins on 8 threads and checks, through a counter inside the hashing section, that at most one is inside at a time. | macOS arm64: the unit test `password_verification_is_serialised` holds the hashing lock for 300 ms while four verifications wait, and none finishes before it is released. |
| ACC-10, ACC-11 | `program_login_with_signed_challenge` signs with a registered `SignerKeyPair`; `program_login_refuses_replay_expiry_wrong_key_and_wrong_name` covers a reused challenge, a challenge 61 seconds old, an unregistered key, one signature missing, and an envelope whose payload names another principal. | macOS arm64: `program_login_with_signed_challenge` and `program_login_refuses_replay_expiry_wrong_key_and_wrong_name` pass: a reused challenge, one 61 seconds old, another key pair, a missing signature, a payload naming another principal, a challenge of another log, a person's name and an unknown name are each refused with their reason recorded. |
| ACC-12 | `secrets_are_zeroising_types` is a compile-time check that the credential types wrap `Zeroizing`; `store_files_hold_no_secret` reads every store file after a password set and a key registration and searches for the password, the pepper bytes and the private key bytes. | macOS arm64: `Password` and the pepper are `Zeroizing` by construction, the hash's working memory is wiped before it is unmapped, and `store_files_hold_no_secret` finds neither the three passwords nor the pepper nor any private-key field in any store file after a password change and a key registration. |
| ACC-13 | `sessions_end_on_idle_lifetime_disable_remove_lock_logout_and_admin` with a test clock, one case per reason, each reading the `session_ended` reason and checking a guarded call then returns `SessionEnded`. | macOS arm64: `sessions_end_on_idle_lifetime_disable_remove_lock_logout_and_admin` passes with one case per reason, each reading the `session_ended` reason and session id and checking a guarded call then returns `SessionEnded`; `own_password_change_needs_the_current_one` and `settings_are_bounded` pass. |
| ACC-14 | `third_session_displaces_the_oldest`. | macOS arm64: `third_session_displaces_the_oldest` passes, with the limit lowered to one afterwards and both older sessions displaced. |
| ACC-15 | `refusals_name_the_policy_and_are_recorded`; `roles_are_read_at_check_time` revokes a role after login and checks the next call is refused; `erroring_policy_refuses` installs a site policy that dereferences a missing entity and checks the refusal and the `policy_error` record. | macOS arm64: `refusals_name_the_policy_and_are_recorded` (the forbid `forbid-program-acting-on-decisions` named in the record, an empty policy list for a plain deny, `engineer-engine` for a permit), `roles_are_read_at_check_time` and `erroring_policy_refuses` (a site policy whose `context.time + i64::MAX` overflows: refused, `policy_error` recorded with the policy id and the overflow, other principals untouched) pass. |
| ACC-16, ACC-17 | `base_policies_validate_against_the_schema` in strict mode; `base_permissions_match_the_table` evaluates every (role or purpose, action) pair and compares with the table in the Design; `forbids_beat_site_permits` adds a site policy permitting a program `ActOnDecision` and an Operator `ManagePrincipals` and checks both stay refused. | macOS arm64: the unit tests `base_policies_validate_against_the_schema`, `base_permissions_match_the_table` (every role and purpose against every action on the engine and on a task), `sessions_and_passwords_follow_ownership` and `forbids_beat_site_permits` pass. |
| ACC-18 | `site_policy_change_validates_records_and_applies` with a valid and an invalid policy text. | macOS arm64: `site_policy_change_validates_records_and_applies` passes: an unknown action is refused naming it, a valid policy is recorded with its digest, applies at once, is refused to an Observer to read or set, and survives a reopen; the unit test `invalid_site_policies_are_refused` covers a wrong attribute, an unknown action and a text above 64 KiB. |
| ACC-19 | `administrative_permits_are_recorded_and_decisions_are_not` runs one of each action and counts `access_permitted` records. | macOS arm64: `administrative_permits_are_recorded_and_decisions_are_not` passes: four permitted decision-path checks add no record, five administrative ones add one each. |
| ACC-20 | The spec 0002 protection tests repeated for the access store directory on macOS and Linux; `store_cannot_be_opened_twice`. Windows: the DACL cases, in the Windows pass. | macOS arm64: `store_directory_protection_is_the_model_stores` passes: a second opener gets `InUse`; modes 770, 705 and 750 on the directory and 640 on `principals.json` are refused with `Protection`. Windows: the DACL cases, in the Windows pass. |
| ACC-21 | `edited_store_file_is_refused` flips one byte in `principals.json` and in `policies.cedar`, and renames a tagged file. | macOS arm64: `edited_store_file_is_refused` passes: a flipped byte under the old tag is `Tampered { principals.json }` with `access_store_open_refused` recorded, and a correctly tagged file under another file's name is `Tampered { policies.cedar }`. |
| ACC-22 | `log_holds_pseudonyms_only` reads every access record after a full scenario and searches for each plain name. | macOS arm64: `log_holds_pseudonyms_only` passes over a full scenario with eleven names, including a refused login of an unknown name. |
| ACC-23 | Each guarded crate's existing tests pass with sessions; `guarded_operations_refuse_wrong_roles` in each crate calls the operation with an Observer session and a program session and checks the refusal; `act_records_the_session_principal` checks the pseudonym in the decision record is the session's. On Linux in Docker, the real-model tests of `anet-explain` and `anet-decide` with a product program session. | macOS arm64: `import_needs_the_import_permit` (`anet-trust/tests/store.rs`), `reading_and_shredding_need_their_permits` (`anet-records/tests/records.rs`) and `security_log_export_needs_the_permit` pass; `actions_are_recorded_against_the_decision` in `anet-pipeline` finds the operator session's pseudonym in the action record. With `TEST_MODEL`, `ANET_TEST_OPENVINO_DIR` and `ANET_TEST_SENSOR_MODEL_DIR` set, `cargo test --workspace` passes with sessions on every guarded call: `anet-decide` 28, `anet-explain` 38 and 5 doc tests, `anet-pipeline` 10 and the explainer's 4, `anet-sensors` 7 and 8, `anet-records` 10 and 1, `anet-trust` 60, 24, 15 and 26, `anet-access` 2. Linux arm64 in Docker, 2026-11-08: `anet-decide` 44, `anet-explain` 55 and 5 doc tests, `anet-pipeline` 10 and 5, `anet-sensors` 8 and 7 pass with sessions, as the status log records. |
| ACC-24 | `reserved_actions_are_in_the_schema_and_unused` lists the schema's actions and checks each reserved one appears and has no permit for a person outside the table. | macOS arm64: the unit test `reserved_actions_are_in_the_schema_and_unused` passes. |
| All | `cargo fmt --all`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo deny check licenses` after the new dependencies. | macOS arm64, 2026-11-04: `cargo fmt --all` clean, `cargo clippy --workspace --all-targets -- -D warnings` clean, `cargo deny check licenses` passes once `Apache-2.0 WITH LLVM-exception` is allowed for the build-only `ar_archive_writer`. |

## Design

### Module layout

`anet-trust/src/access/` with `mod.rs` (the `AccessControl` type and `Session`), `principals.rs` (principal records, roles, purposes), `passwords.rs` (rules, blocklist, Argon2id), `program_login.rs` (challenges and envelope verification), `sessions.rs` (the session table, limits, a clock trait for tests), `policy.rs` (schema, base policies, site policies, the Cedar request), `store.rs` (files, tags, lock, protection) and `events.rs` (the events of this spec). `keys.rs` gains `SiteKey` with `derive(info)` and `pseudonym(name)`, moved from `anet-records` with the same salt and info so existing records keep their pseudonyms; `anet-records` re-exports `SiteKey` and keeps `key_file_key` on top of `derive`. `envelope.rs` gains `verify_envelope_with_keys(envelope, payload_type, &SignerPublicKeys)`, which `verify_envelope` calls after it has picked the anchor, so bundle verification does not change.

### Types

- `AccessControl::create(config, first_admin_name, first_admin_password) -> Result<Arc<AccessControl>, AccessError>` and `AccessControl::open(config)`. `AccessConfig` holds the store directory, the `SiteKey`, the `Arc<SecurityLog>` and the clock.
- `Session`: a cheap handle (`Arc` inside) that is `Send + Sync`, with `id()`, `principal()` and `kind()`. It carries no roles; roles are read at check time (ACC-15).
- `Action` is a closed enum mirroring the schema; `Resource` is `Engine`, `Task(&str)` or `Principal(&str)`. `authorize(&session, action, resource, now) -> Result<Permit, AccessError>`; `Permit` is a value the guarded operation needs and only `authorize` makes.
- Guarded operations take `&Session` and hold the `Arc<AccessControl>` they were built with: `Pipeline::new` gains it, as do `ModelStore::new`, `DecisionRecords::create` and `open`. The log is created first and the access control holds it, so the log cannot hold the access control back; the guarded export therefore lives on `AccessControl` (`export_security_log(&session, range, writer)`), and `SecurityLog::export_records` becomes `pub(crate)`, reachable from a running engine only through it. Construction order on site is: log, access control, store, records, pipeline.

### The schema

Principal types `Person` (attributes: none) and `Program` (attribute `purpose: String`), both members of `Role`. Resource types `Engine`, `Task` and `Principal`. Context `{ time: datetime }`. Actions as in the table. The schema file is `access/access.cedarschema`; the base policies are `access/base.cedar`; both are `include_str!` into the crate.

### The permission table (ACC-17)

| Action | Resource | Permitted to |
|---|---|---|
| `LoadModel` | Engine | Program `product`, Engineer, ConfigureAdmin |
| `Decide` | Task | Program `product` |
| `ReadExplanation` | Task | Program `product`, Observer, Operator, Supervisor, Engineer |
| `ActOnDecision` | Task | Operator, Supervisor (never a Program) |
| `ReadDecisionRecords` | Engine | Observer, Supervisor, Engineer, ConfigureAdmin, Program `audit` |
| `ExportTrainingData` | Engine | Engineer, Program `training` (reserved) |
| `ImportBundle` | Engine | Engineer, ConfigureAdmin, Program `training` |
| `PromoteModel` | Engine | Engineer, ConfigureAdmin, Program `training` (reserved; the training spec's gate decides) |
| `RollBackModel` | Engine | Supervisor, Engineer, ConfigureAdmin (reserved; Supervisor is CR 2.1 RE(3)) |
| `ChangeThreshold` | Task | Engineer, ConfigureAdmin (reserved) |
| `StartTraining` | Engine | Engineer, Program `training` (reserved) |
| `ShredRecords` | Engine | ConfigureAdmin, Program `product` |
| `ChangeSettings` | Engine | ConfigureAdmin |
| `ExportSecurityLog` | Engine | SecurityAdmin, Program `audit` |
| `ManagePrincipals`, `ManageRoles`, `ChangePolicy` | Engine | SecurityAdmin |
| `EndSession` | Principal | SecurityAdmin on any; every principal on itself |
| `ChangePassword` | Principal | every person on itself; SecurityAdmin through `ManagePrincipals` |

The administrative set recorded under ACC-19 is every action except `Decide`, `ReadExplanation`, `ReadDecisionRecords` and `ActOnDecision`.

### Login of programs

The product's installer registers each program's `SignerPublicKeys` through a SecurityAdmin (ACC-4). At start the program calls `challenge()`, signs `{ "challenge": <base64 nonce>, "issued": <time>, "log_id": <hex>, "principal": "<name>" }` with `sign_envelope` under the payload type of ACC-11, and calls `login_program(name, envelope, now)`. Challenges live in a bounded table (1,024 entries; the oldest is dropped when full) so an unauthenticated caller cannot grow memory.

### Passwords

The blocklist is the 100,000 most common passwords from SecLists (MIT), NFC-normalised and lower-cased at build time into a sorted array the crate includes; comparison lower-cases the candidate and binary-searches. Verification runs under a process-wide mutex (ACC-9). The work factor is raised later by re-hashing at the next successful login, as OWASP describes; the parameters live in the PHC string, so old hashes stay verifiable.

### Store files

`principals.json` (every principal: name, kind, purpose, roles, enabled, lock state, credential: PHC string or public keys JSON), `policies.cedar` (site policies), `settings.json` (idle, lifetime and concurrency limits), each with a sibling `<file>.tag` holding the HMAC of ACC-21, and `access.lock`. The directory is created by `create` with the mode and ACL `store.rs` uses, and checked by `open` with the same functions.

### The `anet-access` tool

`anet-access init <dir> --site-key-file <path> --admin <name>` reads the password from the terminal twice and calls `create`. `anet-access principal|role|key|policy ...` subcommands open the store with the lock, log in as a SecurityAdmin (password from the terminal) and perform ACC-4 and ACC-18 operations, for installers and sites without the vendor's screens. The site key file must be readable by the engine's account only, checked like a store file.

### Where the transport spec plugs in

A service process will accept a connection, read the peer's uid or SID or verify its client certificate, map that to a principal name through a binding table a SecurityAdmin keeps (a fourth credential kind), and call `login_bound(name, peer)`; everything after login is this spec unchanged. Mutual TLS is `rustls` with a site CA made by `rcgen`.

### Alternatives considered

- **Casbin (`casbin` 2.20.0).** Rejected. Its model is a configuration file with no formal semantics or validator; a wrong model fails open at runtime rather than at load.
- **Regorus (Rego).** Rejected. Rego is a general-purpose policy language whose analysability the Cedar paper found weaker; the engine needs a small, checkable rule set, not a programmable one.
- **Biscuit tokens.** Not chosen for this spec. Biscuit is a token format for distributed systems with offline attenuation; the engine authorises in one process against a live store, where revocation and role changes must apply at once (ACC-13, ACC-15), which Biscuit itself leaves to "external state". It stays a candidate for the transport spec if a vendor needs to hand attenuated tokens to remote screens.
- **Kanidm or Rauthy as the identity provider.** Rejected. Both are servers with their own database and HTTPS API, which breaks "open only the local ports that are needed" and spends a large share of the 2 GB engine budget on an identity server a factory machine does not need. A site that already runs a directory plugs it into the transport spec's binding table.
- **Writing the rules engine ourselves.** Rejected. A hand-written role matrix has no proof of default deny or of forbid overriding permit, and every later action would widen it by hand.
- **A separate `anet-access` crate.** Rejected for the library. `ModelStore::import` and `SecurityLog::export_records` must take a session, and a crate above `anet-trust` cannot be depended on by it; a `Permit` type minted below and used above would need a public constructor, which defeats it. The tool keeps the name.
- **Logging every permitted check.** Rejected. `Decide` runs per alarm and would double the decision log; the decision records of spec 0009 already carry the decision, the pseudonym and the action.
- **Argon2id with more memory than 19 MiB.** Not chosen. The engine's budget is about 2 GB beside the vendor's software (spec 0004) and the factory CPU is a 4-core N100 class part; 19 MiB and 2 iterations is the OWASP minimum and runs in well under a second there. The PHC string lets a site raise it later.
- **Telling a locked-out person they are locked.** Rejected under CR 1.10; the security log tells the SecurityAdmin.

## Risks and open questions

- **In-process enforcement is only as strong as the host.** The vendor's product links the engine and can call any function; the guard stops a correct product from skipping a check by accident and gives every record a principal, but it cannot stop a hostile host. The transport spec gives a process boundary. The reviewer should confirm this is acceptable until then.
- **The IEC 62443-4-2 readings are secondary.** The CR titles and enhancements come from vendor and project pages, not the standard's text. Certification work must re-check them against the standard.
- **People's passwords live in the engine.** Many sites will want their Windows domain or OPC UA certificates instead. This spec makes the password store the floor that works on every machine offline; the identity-provider spec adds the rest. Decide: is a password-only first release acceptable for the pilot sites?
- **Supervisor's extra right.** This spec reads CR 2.1 RE(3) "supervisor override" as the right to roll a model back without an engineer. The reviewer should confirm or strike it; the base policies change by one line.
- **The blocklist size.** 100,000 entries add about 800 KB to the binary. A smaller list (10,000) is NIST-conformant too; decide which.
- **Argon2id on the weakest supported CPU.** Not measured here (this machine is an Apple M-series). The Windows pass should time one verification on the N100 box; if it exceeds one second, the spec's parameters stand and the site raises nothing, since one login is not on the alarm path.
- **`stacker` in Cedar.** Cedar uses `stacker` to grow the stack on deep policies; on a platform `stacker` does not support it assumes the stack suffices. The base and site policies are small; a unit test caps site policy text at 64 KB so no policy can recurse deeply.

## Status log

- 2026-11-04: Draft written from reading our code and from research into Cedar (crates.io, cedar-spec, the Cedar documentation), Biscuit, Casbin, Regorus, Kanidm, RustCrypto `argon2`, tokio peer credentials, `GetNamedPipeClientProcessId`, OPC UA Part 3 roles, IEC 62443-4-2 FR 1 and FR 2 (secondary), NIST SP 800-63B-4 and the OWASP password storage sheet. Decided by the author on the user's instruction of the same day to adapt an open source project rather than write the rules engine: Cedar for rules, the OPC UA well-known roles for the vocabulary, the engine's own DSSE envelopes for program login, RustCrypto Argon2id for passwords.
- 2026-11-04: Implementation decisions, taken within the approved design: (1) the tag of ACC-21 sits inside each store file (`{v, name, tag, content}`) rather than in a sibling `.tag` file, so one rename replaces content and tag together and a crash between two renames cannot leave a store that refuses to open; (2) the explanation is read through `PendingExplanation::wait(&session)`, which is where the pipeline hands the text out, since no `Pipeline::explain` exists; (3) the `ExportSecurityLog` forbid of ACC-17 exempts the audit program as the permission table requires, and the other three security actions stay SecurityAdmin-only; (4) Cedar does not take a policy's id from its `@id` annotation when a set is parsed, so the engine renames base policies to their annotation and site policies to `site-<annotation or index>`, and refuses site templates; (5) `cargo deny` found `ar_archive_writer` (a build-only dependency of `stacker`, which Cedar uses) under `Apache-2.0 WITH LLVM-exception`, which the allowlist now names for that reason; (6) a `Permit` is required by `SecurityLog::export`, the one guarded operation whose owner cannot hold the access control; (7) the shared fixtures of the test suites live in a test-only crate `anet-test-support`, since every suite that calls a guarded operation needs a logged-in principal of each role and purpose; (8) a login that names no usable person still verifies against a decoy hash, so the time a refusal takes does not say whether the name exists (CR 1.10); (9) Argon2id works in memory mapped from the operating system for the hash and zeroised and unmapped after it, not in the allocator's heap, because macOS keeps a freed block of that size in its large cache, which masked the memory growth specs/0013 SEN-15 measures at the next model load (a growth of 0 instead of 5 MB in `anet-decide`'s floor test), and because no password-derived block should outlive the hash.
- 2026-11-04: Approved by Ibrahim Rayamah with the recommended answers: in-process enforcement is accepted until the transport spec gives a process boundary; a password-only first release is accepted for the pilot sites, with the identity-provider spec to follow; Supervisor keeps `RollBackModel`; the blocklist is the 100,000-entry list; the IEC 62443-4-2 readings are re-checked against the standard's text before certification work relies on them.
- 2026-11-04: Implemented. Every check that can run here has run and passed, as the evidence rows record, on macOS arm64 and, for the crates that need no model runtime, on Linux arm64 in Docker. Still owed, listed in TODO.md: the Windows pass (the DACL cases of ACC-20 and ACC-21, the console path of the tool, one Argon2id timing on the N100-class CPU), and the Linux run of the guarded model loads in `anet-decide`, `anet-pipeline`, `anet-sensors` and `anet-explain`, which needs the Ubuntu arm64 OpenVINO archive and the Vulkan-free copy of the engine that earlier sessions set up and that are no longer on this machine. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-08: The owed Linux run of the guarded model loads ran, Linux arm64 in Docker (`rust:1-bookworm` with cmake and libclang added, the Ubuntu 22.04 arm64 OpenVINO 2026.4.1 archive mounted at `/opt/openvino`, a CPU-only engine copy keeping `mtmd`, `--network none`, `--offline --locked`), 2026-11-08, inside the workspace run recorded in specs/0024 and specs/0026: with sessions on every guarded call, `anet-decide` 44, `anet-explain` 55 and 5 doc tests, `anet-pipeline` 10 and the explainer's 5, `anet-sensors` 8 and 7, all passing. Only the Windows pass remains owed.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `anet-trust` 56 of 56 and `tests/windows_store.rs` 19 of 19, and the service suites log in persons and programs over the named pipe (specs/0015). Still owed: `anet-access init` and `person add` from a real console (the echo-off path) and one Argon2id verification timed on an N100-class CPU.
