# 0119 The network listener reloads its certificate

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | anet's side of the compute platform's replica certificate renewal (cnet spec 0002) |
| Affects | `engine/crates/anet-serve` (`listener.rs`, `service.rs`, `config.rs`, a new `certificate_reload.rs`), `engine/crates/anet-cli/src/main.rs` (hands the service the file paths), `engine/crates/anet-trust/src/security_log.rs` (two events), `engine/crates/anet-serve/fuzz` (a target for the certificate files, and the targets' own entry point), `engine/crates/anet-serve/src/worker/runtime.rs` (a lint finding fixed), `security/threat-model.md` |
| Approved by | Ibrahim Rayamah, 2026-11-29, with the recommended answer ("answer the open questions and do it yourself") |

## Problem and outcome

A site serves a model over anet's network listener with a certificate that is replaced before it ends. That happens when the compute platform renews a replica's certificate every few weeks, or when a site's own certificate authority rotates server certificates. Today anet reads its certificate only at start. A replaced certificate is ignored until someone restarts anet, which unloads the models and drops every session and request. If nobody does, the old certificate ends and every client is refused.

Outcome: a new certificate and key put in place by rename are in use for new connections within a minute, with no restart, no unloaded model and no dropped connection. A bad replacement never takes the listener down: anet keeps the certificate it has and records why.

## Intent

While the network listener runs, anet checks its certificate and key files every 60 seconds. When they have changed and form a valid identity, it serves new connections with them.

## Context

- The listener builds one `ServerConfig` from the files at start (`tls_acceptor`, specs/0035 NET-2, specs/0118 PCC-1). Read from source.
- rustls 0.23.46 lets a `ServerConfig` take its identity from a `ResolvesServerCert` on every handshake (`server_conn.rs` line 124, `builder.rs` line 102). `CertifiedKey::from_der` builds that identity from a chain and a key (`crypto/signer.rs` line 159). Read from the local crate source.
- The key file passes `ensure_private_path` at start, through the CLI (NET-1). Read from source.
- The platform replaces the files by rename, the key and the certificate together (cnet 0002 CRN-3).

## Scope

In:
- Reloading the server certificate chain and key.
- Checking them the way they were checked at start.
- Recording each reload and each refusal.

Out:
- Reloading the client authority (specs/0118). A changed authority changes which program a certificate is, so it stays a restart and a SecurityAdmin's binding.
- Reloading on a signal.
- The local socket, which has no certificate.

## Requirements

| ID | Requirement |
|---|---|
| CRL-1 | WHILE the network listener runs, the service SHALL check every 60 seconds whether the certificate chain file or the key file has changed (size, modification time or file identity). |
| CRL-2 | WHEN they have changed, the files are private as at start, and they form a valid TLS 1.3 server identity, the service SHALL serve every new handshake with the new identity, SHALL leave established connections and their sessions untouched, and SHALL record `network_certificate_reloaded` with the new leaf's SHA-256. |
| CRL-3 | IF the changed files fail the private check, do not parse, or do not match each other, THEN the service SHALL keep serving the identity it has, SHALL record `network_certificate_refused` with the reason (no file content), and SHALL check again at the next interval. |
| CRL-4 | IF the files are caught between the two renames, so that the certificate does not match the key, THEN CRL-3 SHALL apply, and the next check SHALL load the matching pair. |
| CRL-6 | The reader of the certificate and key files SHALL have a fuzz target with seeds, and a test in the ordinary suite that reads the pair cut short and damaged at every byte without a panic. |
| CRL-5 | `security/threat-model.md` SHALL state that whoever can replace the certificate and key files can change the listener's identity within a minute, and that the files must be private as at start. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CRL-1, CRL-2 | Service test: start with certificate A. Hold a connection open. Rename certificate B and its key into place. Within 61 seconds, with the interval shortened for the test, a new connection sees B, the held connection still answers, and `network_certificate_reloaded` carries B's digest. | 2026-11-29, macOS: `a_replaced_certificate_serves_new_connections_and_keeps_open_ones` (anet-serve `tests/service.rs`, 100 ms interval): unchanged files record nothing over four checks; after the rename a new connection is shown B, the held connection's session still answers 200, and one `network_certificate_reloaded` carries B's leaf SHA-256. `the_client_authority_needs_the_listener_and_a_private_file` (anet-cli) shows `anet serve` hands over both paths with a 60-second interval. Passed. |
| CRL-3 | Service test: a world-readable key, a broken PEM, and a certificate with another key are each refused and recorded with a reason, and new connections still see A. | 2026-11-29, macOS: `a_bad_replacement_is_refused_and_the_listener_keeps_its_certificate`: a key with mode 0644 ("readable by it alone"), a certificate file that is not PEM ("no certificate") and certificate B with key A ("do not form a server identity") each give one `network_certificate_refused`; over four more checks the unchanged bad files are checked again and not recorded again; new connections are shown A throughout; no reason carries file content. Passed. |
| CRL-4 | The same test: certificate B with key A is refused, then key B arrives and is loaded at the next check. | 2026-11-29, macOS: the same test: after the refusal key B is renamed into place, a new connection is shown B and `network_certificate_reloaded` carries B's digest. Passed. |
| CRL-5 | Review of `security/threat-model.md`. | 2026-11-29: entry point 11 says the files are an entry point for as long as the listener runs, and a new threat row covers a replaced certificate or key: the private-key check at every reload, the refusal and reload events, the client authority that is never reloaded, and what stays with whoever can write as the engine's account. |
| CRL-6 | The fuzz target runs from its seeds; the damaged-input test passes. | 2026-11-29, macOS: `damaged_certificate_files_are_refused_without_a_panic` (anet-serve unit test) reads the fixture pair cut at every length and with every byte flipped, and refuses a key that does not match. Passed. 2026-11-30, macOS arm64 (M4), after the fuzz targets got their own entry point (Risks 5): `CXX=/opt/homebrew/opt/llvm/bin/clang++ CC=/opt/homebrew/opt/llvm/bin/clang cargo +nightly fuzz run certificate_files corpus/certificate_files seeds/certificate_files -- -max_total_time=600 -timeout=10 -rss_limit_mb=2048`, run beside the crate's four other targets: 1,042,714 runs in 601 s, coverage 921, corpus 624, peak memory 462 MB, no crash, hang or out-of-memory. The other four, same flags and time, also end without a finding: `request_bodies` 734,000 runs, `worker_protocol` 1,034,425, `vision_protocol` 1,037,010, `json_schema_grammar` 303,303. Leaks are not checked: LeakSanitizer does not run on macOS. |
| All | `cargo test --workspace` with every test setting; clippy on anet-serve and anet-trust; the end-to-end renewal in cnet 0002. | 2026-11-29, macOS: `cargo test --workspace --no-fail-fast` with every setting except `ANET_TEST_F16_GGUF`: 914 passed, 2 failed. `quantizes_an_f16_model_that_then_evaluates` needs an F16 file that is not on this machine (owed, as under specs/0118). `inputs_embedded_together_take_less_time_than_alone` compares two timings and failed by 2 ms while a Docker build ran beside it; run alone it passed three times of three. After the last code change, `cargo test -p anet-serve --lib --test service`: 89 and 35 passed. `cargo clippy -p anet-serve -p anet-trust -p anet-cli -p anet-access --all-targets -- -D warnings` clean on macOS and, with cargo-xwin, for `x86_64-pc-windows-msvc`. No dependency changed. End to end on the Linux arm64 test host (cnet 0002): anet built from this tree read the certificate files where the platform writes them; over three renewals it recorded `network_certificate_reloaded` 9, 29 and 28 seconds after each rename with the new leaf's digest, which matched the file's SHA-256 fingerprint, and no refusal; 136 of 136 chat requests through the platform's gateway returned 200, including after the first certificate's end time. |

## Design

**Poll, don't watch.** A 60-second check of size, modification time and file identity works the same on Linux, macOS and Windows. It needs no inotify or kqueue dependency and catches renames. A minute is far inside any renewal window, and the check reads the files only when something changed.

**Swap the identity, not the listener.** A resolver that hands rustls the current `CertifiedKey` changes only what new handshakes present. Sessions in anet are bound to connections (SRV-7, PCC-4), so keeping established connections keeps everything that is running.

**Check as at start.** The same private-file rule and the same parsing apply, so a reload cannot accept what a start would refuse.

**Alternatives not chosen:**
- **SIGHUP:** this needs something to send the signal. The platform only swaps files, and signals do not exist for the Windows service.
- **Restart on change:** unloads models and drops sessions, the thing this spec exists to avoid.

**Nothing recorded for nothing changed.** The first check compares the files with the identity in use, because the pair read at start may have been replaced before the watcher first looked. Files that hold the same chain are matched silently, so a `touch` or the first check records no event. A bad pair is checked again at every interval and recorded once, until the files or the reason change.

**Reversible choices:**
- The 60-second interval.
- The change test (size, modification time, identity).

## Risks and open questions

1. **Decided 2026-11-29:** the interval is not a site setting. `anet serve` always checks every 60 seconds and has no flag for it. The service takes the interval with the file paths in `NetworkConfig`, so its tests can shorten it; an embedder that hands over certificate bytes and no paths gets no reload.
2. A replaced certificate for another name is accepted, as at start; whether clients accept it is their own check.
3. **Found while implementing, fixed here:** `cargo clippy -p anet-serve --all-targets -- -D warnings` failed on the committed tree with `too_many_arguments` on `WorkerEngine::with_worker` (eight parameters since the board gateway). specs/0118's evidence called that clippy run clean; it was not. The constructor now takes the `EngineParts` the service already builds.
4. **Owed:** the Windows run of the reload (`TODO.md`): the change test there uses the file's creation time, which no test here exercises.
5. **Found 2026-11-29, fixed 2026-11-30: the anet-serve fuzz targets had the wrong entry point.** The language-model library's multimodal archive carries a debug tool's `main`. A fuzz target has no `main` in its own object, so the linker takes the first one an archive offers, and which archive comes first is not ours to choose: here it was the debug tool's, not the fuzzer's. The build then failed on the tool's argument parser, whose download code needs an HTTP client library the build never links. Linking that library would have made the build pass and the binary run the debug tool, never the fuzzer. Each target now defines `main` in its own object (`fuzz_targets/fuzzer_entry.rs`) and hands control to the fuzzer's driver, as the fuzzer's own `main` does. Checked: all five targets build and report fuzzer runs; `nm` on a fuzz binary and on `target/debug/anet` shows no HTTP client, download or argument-parser symbol. The fuzz build needs an LLVM clang (`CXX`, `CC`), because the tree library instruments its C++ in a fuzzing build (specs/0081) and Apple's clang brings a sanitizer runtime the Rust one does not match. The fuzz crate's lock file had not been updated since before specs/0081 and is brought up to date.

## Status log

| Date | Status | Note |
|---|---|---|
| 2026-11-29 | Draft | Written with cnet spec 0002 so a renewed replica certificate takes effect without a restart. |
| 2026-11-29 | Approved | Approved with the recommended answer: a fixed 60-second interval. |
| 2026-11-29 | Implemented | Reload, events, tests, threat model and the end-to-end renewal with cnet 0002 done. CRL-6 was added during the work: the files are now read while the service runs, so their reader gets a fuzz target; its run is owed until the fuzz crate links. |
| 2026-11-30 | Implemented | The fuzz crate links again (Risks 5) and the owed run of CRL-6 is recorded: ten minutes, no finding. No requirement changed. |
