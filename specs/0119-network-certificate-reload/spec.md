# 0119 The network listener reloads its certificate

| Field | Value |
|---|---|
| Status | Approved |
| Implements | anet's side of the compute platform's replica certificate renewal (cnet spec 0002) |
| Affects | `engine/crates/anet-serve` (`listener.rs`, `service.rs`, `config.rs`, a new `certificate_reload.rs`), `engine/crates/anet-cli/src/main.rs` (hands the service the file paths), `engine/crates/anet-trust/src/security_log.rs` (two events), `security/threat-model.md` |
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
| CRL-5 | `security/threat-model.md` SHALL state that whoever can replace the certificate and key files can change the listener's identity within a minute, and that the files must be private as at start. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CRL-1, CRL-2 | Service test: start with certificate A. Hold a connection open. Rename certificate B and its key into place. Within 61 seconds, with the interval shortened for the test, a new connection sees B, the held connection still answers, and `network_certificate_reloaded` carries B's digest. | Owed |
| CRL-3 | Service test: a world-readable key, a broken PEM, and a certificate with another key are each refused and recorded with a reason, and new connections still see A. | Owed |
| CRL-4 | The same test: certificate B with key A is refused, then key B arrives and is loaded at the next check. | Owed |
| CRL-5 | Review of `security/threat-model.md`. | Owed |
| All | `cargo test --workspace` with every test setting; clippy on anet-serve and anet-trust; the end-to-end renewal in cnet 0002. | Owed |

## Design

**Poll, don't watch.** A 60-second check of size, modification time and file identity works the same on Linux, macOS and Windows. It needs no inotify or kqueue dependency and catches renames. A minute is far inside any renewal window, and the check reads the files only when something changed.

**Swap the identity, not the listener.** A resolver that hands rustls the current `CertifiedKey` changes only what new handshakes present. Sessions in anet are bound to connections (SRV-7, PCC-4), so keeping established connections keeps everything that is running.

**Check as at start.** The same private-file rule and the same parsing apply, so a reload cannot accept what a start would refuse.

**Alternatives not chosen:**
- **SIGHUP:** this needs something to send the signal. The platform only swaps files, and signals do not exist for the Windows service.
- **Restart on change:** unloads models and drops sessions, the thing this spec exists to avoid.

**Reversible choices:**
- The 60-second interval.
- The change test (size, modification time, identity).

## Risks and open questions

1. **Decided 2026-11-29:** the interval is not a site setting. `anet serve` always checks every 60 seconds and has no flag for it. The service takes the interval with the file paths in `NetworkConfig`, so its tests can shorten it; an embedder that hands over certificate bytes and no paths gets no reload.
2. A replaced certificate for another name is accepted, as at start; whether clients accept it is their own check.

## Status log

| Date | Status | Note |
|---|---|---|
| 2026-11-29 | Draft | Written with cnet spec 0002 so a renewed replica certificate takes effect without a restart. |
| 2026-11-29 | Approved | Approved with the recommended answer: a fixed 60-second interval. |
