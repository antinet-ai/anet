# 0067 Open threat findings

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The four open code findings under "Threat model findings" in `TODO.md` (specs/0019): unit messages of the worker protocol, the import route's caller-chosen path, unchecked vendor public key files, and fuzz targets for the remaining external readers |
| Affects | `anet-serve` (worker protocol, `POST /v1/models/import`), `anet-cli` (`anet import`, `--vendor-keys`), `anet-client` (model import), `anet-trust` (protected-file check, fuzz entry points), `anet-decide` (fuzz entry point), the fuzz crates, `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-18 |

## Problem and outcome

A site's security team reviewing Antinet before a release finds four open items in its own threat model. Any account that can sign in as an engineer can make the service read a file anywhere the engine's account can read and sign it with the site key. Any account that can write a vendor's public key file can add a signer the site trusts. The worker protocol accepts messages with fields it does not know. And several readers that take outside bytes have never been fuzzed. Each is a release gate (TODO.md, MVP "Release gates").

Outcome: each finding is closed by a check that runs here and is recorded in this spec's evidence, and the threat model lists the item as closed.

## Intent

Close the four code findings with the smallest change that removes the cause, reusing the controls the service already has for the same problem elsewhere.

## Context

- Read from source: `ServiceMessage::Stop`, `ServiceMessage::Shutdown` and `WorkerMessage::Unloaded` (`anet-serve/src/worker/protocol.rs`) are unit variants of internally tagged enums with `deny_unknown_fields`. serde does not apply `deny_unknown_fields` to a unit variant, so `{"type":"unloaded","x":1}` parses (finding of specs/0031). The vision protocol uses empty struct variants and refuses the same message. An empty struct variant serialises to the same `{"type":"..."}` text, so the wire format does not change.
- Read from source: `POST /v1/models/import` (`anet-serve/src/api/mod.rs`, `import_model`) takes `path` and `projector_path` from the request body, hard-links or copies those files into a private staging folder, signs the folder with the site key and imports it. Its only callers are `anet import` (`anet-cli`) and `anet-serve/tests/model.rs`; no SDK calls it.
- Read from source: `POST /v1/typed/import` (specs/0047, TSV-3) and `POST /v1/vision/bundles` (specs/0032) already take their files over the connection: a header giving the length of a JSON description, the description naming each file and its size, then the files' bytes, read by `api/body.rs` (`BodyReader`) with a bounded wait for each piece, into a private staging folder.
- Read from source: `anet serve` reads each `--vendor-keys` file with `std::fs::read` (`anet-cli/src/main.rs`), with no owner or mode check. The site key file is checked by `anet_trust::store::ensure_private_path`, which demands a file only the engine's account can read. A public key file is not secret, so that check is too strict for it; what matters is who can write it. `anet_trust::store::ensure_ancestors_protected` already checks that each directory above a path belongs to root or the engine's account and is not writable by others unless sticky.
- Read from source: fuzz targets exist for envelopes and manifests (`anet-trust/fuzz`), GGUF headers (`anet-gguf/fuzz`), the ONNX guard (`anet-onnx/fuzz`), the IR and ONNX readers (`anet-decide/fuzz`), images and WAV (`anet-media/fuzz`), and the worker and vision protocols and the JSON-schema grammar (`anet-serve/fuzz`). None reads `runtime.json` (`anet-decide/src/runtime.rs`), the access store's files (`anet-trust/src/access`), the security log (`anet-trust/src/security_log.rs`) or the service's request bodies. Their parsers are private to their crates.
- Read from source: cargo-fuzz builds with `--cfg fuzzing`, so an entry point compiled only under `cfg(fuzzing)` is absent from every normal and release build.

## Scope

In:

1. The worker protocol's three unit messages become empty struct variants.
2. `POST /v1/models/import` takes the model file and the optional projector over the connection, in the framing of the typed import, and refuses any path. `anet import` and `anet-client` send the files.
3. `anet serve` refuses a vendor public key file that an account other than root or the engine's account could change.
4. Fuzz targets for `runtime.json`, the access store files, the security log reader and the service's request bodies.

Out:

- Reporting the ONNX external-data read to OpenVINO. Opening an upstream issue is a public post; it is drafted for the owner, who decides whether and where it is posted (Risks).
- A Windows check of who may write a vendor key file. It is written and built here; it runs on the Windows PC (TODO.md "Not yet verified").
- Import routes for vendor-signed language bundles; vendor bundles keep arriving through the store's library call as today.
- An ASan build of OpenVINO.

## Requirements

### Worker protocol

- **TMF-1.** IF a worker-protocol message of type `stop`, `shutdown` or `unloaded` carries any field besides `type`, THEN the reader SHALL refuse it.
- **TMF-2.** The service and the worker SHALL write `stop`, `shutdown` and `unloaded` as the same bytes as before this spec.

### Model import

- **TMF-3.** WHEN an authorised principal imports a language or embedding model, the service SHALL read the model file, and the projector when one is sent, only from the request body, and SHALL NOT open any path named by the caller.
- **TMF-4.** IF an import request carries a `path` or `projector_path` field, or any field the import does not define, THEN the service SHALL refuse it before reading any file bytes.
- **TMF-5.** IF the import description names a file other than the model and the projector, names one twice, gives a size of zero, or gives sizes whose sum is above the site's `model_max_import_bytes` setting, THEN the service SHALL refuse the import before writing to the staging folder.
- **TMF-6.** IF the body ends before, or continues after, the sizes the description gives, or no part arrives within the import's wait, THEN the service SHALL refuse the import, remove the staging folder and import nothing.
- **TMF-7.** The import SHALL keep the existing authorisation, the site-key signing, the role rule (explanation by default, embedding on request) and the `bundle_imported` security event.
- **TMF-8.** WHILE one model import is in progress, the service SHALL refuse a second with a busy error rather than stage two at once.
- **TMF-9.** `anet import <file> --name <name> --version <n> [--role <role>] [--projector <file>]` SHALL keep its arguments and send the files over the connection, and `anet-client` SHALL offer the same import.

### Vendor public keys

- **TMF-10.** IF a `--vendor-keys` file is not a regular file, is a symbolic link, belongs to an account other than root or the engine's account, or can be written by its group or by others, THEN `anet serve` SHALL refuse to start with an error naming the file and the reason.
- **TMF-11.** IF a directory above a `--vendor-keys` file fails the check of `ensure_ancestors_protected`, THEN `anet serve` SHALL refuse to start with an error naming the directory.
- **TMF-12.** WHERE the platform is Windows, `anet serve` SHALL refuse a vendor key file that grants write access to any account other than SYSTEM, the Administrators group and the engine's account.

### Fuzzing

- **TMF-13.** Fuzz targets SHALL exist for: the `runtime.json` reader of `anet-decide`; the access store's principal, session and site-policy readers; the security log's record reader; and the request bodies of every service route that takes JSON, read through the same parse and bound functions the routes call, plus the model and typed import descriptions.
- **TMF-14.** The entry points the targets call SHALL be compiled only under `cfg(fuzzing)`, so no normal or release build exposes them.
- **TMF-15.** Each new target SHALL run for at least 30 minutes on the development machine with no crash, hang or leak, and the run's figures (executions, corpus size, time) SHALL be recorded in this spec.

## Verification

| Requirement | Check | Evidence |
|---|---|---|
| TMF-1 | Unit test in `worker/protocol.rs`: each of the three messages with an extra field fails to parse | Not run |
| TMF-2 | Unit test: each of the three serialises to `{"type":"…"}` exactly; the existing worker suite passes | Not run |
| TMF-3, TMF-7 | `anet-serve/tests/model.rs` rewritten: an engineer imports a model over the connection, chats with it, the `bundle_imported` event names the site signer; the product program is refused with 403 | Not run |
| TMF-4 | Test: a body with `path` is refused with 400 and the named file is never opened (a file the engine's account cannot read is named, and the error is the field refusal, not a read error) | Not run |
| TMF-5, TMF-6 | Tests: unknown file name, duplicate, zero size, over the limit, short body, long body; the staging folder is empty after each | Not run |
| TMF-8 | Test: a second import while the first is held open is refused as busy | Not run |
| TMF-9 | `anet import` run against a test service; `anet-client` test | Not run |
| TMF-10, TMF-11 | Unit tests in `anet-trust` on a temporary folder: group-writable, world-writable, symlink, directory, writable parent; and an `anet serve` start refused for one of them | Not run |
| TMF-12 | Windows build with cargo-xwin; run on the Windows PC (TODO.md "Not yet verified") | Not run |
| TMF-13, TMF-14 | `cargo fuzz build` for each crate; `cargo build --release -p anet-cli` shows no fuzz entry point (symbol check) | Not run |
| TMF-15 | `cargo +nightly fuzz run <target> -- -max_total_time=1800` per target | Not run |

## Design

**Worker protocol.** `Stop`, `Shutdown` and `Unloaded` become `Stop {}`, `Shutdown {}` and `Unloaded {}`. serde applies `deny_unknown_fields` to struct variants, so the extra field is refused, and both forms serialise to the bare tag. Considered: a custom deserialiser. Rejected: the vision protocol already shows the struct-variant form works and is readable.

**Model import.** The route takes the framing of `POST /v1/typed/import`: a header `x-anet-model-header-bytes` (beside the typed route's `x-anet-typed-header-bytes`) with the length of a JSON description `{ "name", "version", "role", "files": [{ "name": "model.gguf" | "mmproj.gguf", "size" }] }`, then each file's bytes in the order named. The description is parsed with `deny_unknown_fields`, so a `path` is refused before any byte of a file is read. The bytes are written into the private staging folder the route already uses, under the names the bundle already uses (`<name>.gguf` and `mmproj.gguf`), and the rest of the route (signing, store import, events) is unchanged. A new serve setting `model_max_import_bytes` bounds the total, defaulting to 64 GiB, because a GGUF can be tens of gigabytes and the typed limit is sized for small encoders; the store's own disk checks still apply. A route-wide mutex gives TMF-8, as the vision import does. The framing reader and description checks move from `api/typed.rs` into `api/body.rs` so both routes share one implementation instead of two.

Considered: limiting `path` to a directory the site names. Rejected: it keeps a path in the API, needs a new setting and a directory check, and a symlink or hard link inside that directory still reaches elsewhere. Taking the bytes over the connection removes the cause and matches the other two import routes. Trade-off: the file is copied once over the socket instead of hard-linked, which costs disk bandwidth on large models; the hard link saved a copy only when the source and the store shared a file system.

**Vendor public keys.** A new `anet_trust::store::ensure_protected_read_only(path)` opens the file without following links, checks it is a regular file owned by root or the engine's account with no group or other write bit, and calls `ensure_ancestors_protected`. On Windows it reads the file's security descriptor with the existing `windows_security` helpers and refuses any write-granting entry for another account. `anet serve` calls it before reading each file and reads the bytes from the same open handle, so the file checked is the file read.

**Fuzzing.** Each crate gets a `#[cfg(fuzzing)] #[doc(hidden)] pub mod fuzzing` with one function per reader that takes `&[u8]` and calls the private parser exactly as production does. The service's request bodies go through the same `parse_body` and bound functions as the routes, with default settings. New targets go into the existing fuzz crates (`anet-decide/fuzz`, `anet-trust/fuzz`, `anet-serve/fuzz`), with seeds taken from the test fixtures.

Reversible: the import framing is versioned by its header name; the 64 GiB default is a setting.

## Risks and open questions

1. **Breaking change to `POST /v1/models/import`.** A script that posts a path stops working. Only `anet import` and one test call it today, and no release has shipped, so no site is affected.
2. **OpenVINO report.** A draft issue for upstream is written for the owner. Whether and where to post it is the owner's call; until then the guard of specs/0024 is the control.
3. **Windows ACL check** is unverified here (TMF-12).

## Status log

- 2026-11-18: Draft.
- 2026-11-18: Approved by Ibrahim Rayamah ("Approve 0067").
