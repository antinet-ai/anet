# 0118 Program identity by client certificate on the network listener

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The model gateway of the compute platform (cnet spec 0001) reaching anet as a program over the network listener |
| Affects | `engine/crates/anet-serve` (`listener.rs`, the serve options, the request authentication path), `engine/crates/anet-trust/src/access` (`bindings.rs`, `mod.rs`, the security events), `engine/crates/anet` (the `serve` flags, the binding commands), `specs/0035-network-listener/spec.md` (NET-3 withdrawn), `security/threat-model.md` |
| Approved by | Ibrahim Rayamah, 2026-11-29, with the recommended answers ("Approve both") |

## Problem and outcome

A site runs anet on a server and reaches it through the compute platform, which signs users in once and sends their requests on to the models it deployed. Today the platform cannot get in. anet's network listener accepts only persons who log in with a password, so the platform has to either keep a person's password and log in as that person every hour, or let users log in to anet a second time themselves. On 2026-11-29 the platform's model gateway reached a deployed anet and was refused with `401 unbound_peer` on every request.

Outcome: a program that the site's SecurityAdmin has named can call anet over the network with no password and no token. It proves who it is with a certificate on each TLS connection. anet logs it as that program, with that program's roles. Persons log in exactly as before.

## Intent

Let a SecurityAdmin bind a client certificate authority to a program principal. A TLS connection whose client certificate verifies against that authority then acts as that program for as long as the connection lasts.

## Context

- The network listener speaks TLS 1.3 and asks for no client certificate (`listener.rs` `tls_acceptor`, `.with_no_client_auth()`; read from source).
- NET-3 (specs/0035) says a network peer carries only its remote address and that no binding may name one. A request on the listener without a person's token is refused (`set_binding` returns `NetworkBinding`; read from source).
- Programs today identify themselves in two ways, both local only:
  - by the operating-system account on the local socket (SRV-4, SRV-5);
  - by a signed challenge in process (ACC-10, ACC-11, `program_login.rs`).
  
  Neither works for a caller on another machine (read from source).
- Session limits are at most 60 idle minutes, at most 24 hours lifetime and at most 10 sessions per person (`sessions.rs` `Settings`; read from source).
- rustls 0.23.46 and rustls-webpki 0.103.17 are already in `engine/Cargo.lock`. rustls verifies client chains with `WebPkiClientVerifier`, and `allow_unauthenticated()` keeps clients without a certificate allowed. `peer_certificates()` gives the verified chain after the handshake. The local crate source has all three (`rustls-0.23.46/src/webpki/client_verifier.rs` lines 125 and 291, `common_state.rs` line 139); read from source. It checks that the leaf certificate allows client authentication (extended key usage clientAuth).
- Measured 2026-11-29 on the Docker test host: requests through the platform's model gateway were refused with `401` and type `unbound_peer`, and the model was never called.

## Scope

In:
- A client certificate authority file given to `serve`.
- A binding from that authority to a program principal.
- Program sessions that last as long as one connection.
- Security events, the threat model, and the withdrawal of NET-3.

Out:
- Revocation lists and OCSP. Air-gapped sites have no responder; the platform issues short-lived certificates instead (cnet 0001).
- More than one client authority per listener.
- Mapping individual certificate subjects to different programs.
- Recording which platform user stood behind a request; only the platform's request ID is recorded (PCC-10).

## Requirements

| ID | Requirement |
|---|---|
| PCC-1 | WHERE `serve` is given `--tls-client-authority <pem>` together with `--listen`, the listener SHALL ask every TLS client for a certificate, SHALL accept clients that send none, and SHALL accept a client certificate only when its chain verifies to that one authority and allows client authentication. |
| PCC-2 | IF the authority file holds anything but exactly one certificate, or is readable by others, or is given without `--listen`, THEN `serve` SHALL refuse to start and name the reason. |
| PCC-3 | The access store SHALL accept a binding from `client-authority <sha256 of the authority certificate DER>` to a program principal, set and removed only by a SecurityAdmin, and SHALL refuse it for a person principal. |
| PCC-4 | WHEN a TLS connection presents a verified client certificate and a binding names its authority, the service SHALL open one program session for that principal, bound to that connection. The session SHALL end when the connection closes, and SHALL be subject to the program idle and lifetime limits. |
| PCC-5 | IF a connection presents a verified client certificate whose authority no binding names, THEN every request on it SHALL be refused with `401 unbound_certificate`, and `login_refused` SHALL be recorded once per connection. |
| PCC-6 | IF a request on a certificate-bound connection carries an `Authorization` header, THEN the service SHALL refuse it with `400 ambiguous_identity` and act as neither identity. |
| PCC-7 | A connection without a client certificate SHALL behave exactly as NET-3 described: only a person's token authenticates it. |
| PCC-8 | The service SHALL record `network_listener_started` with the SHA-256 of the client authority when one is set. It SHALL record `login_permitted` and `session_ended` for each certificate session, giving the program, the authority digest and the pseudonymised remote address. |
| PCC-9 | `security/threat-model.md` SHALL list the client authority as a trust anchor: what a leaked authority key allows, and how the site removes the binding. |
| PCC-10 | WHEN a request on a certificate-bound connection carries `X-Request-Id`, the service SHALL record it, at most 128 visible ASCII characters, beside that request's decision and log entries, and SHALL never use it for access; IF it is longer or holds other characters, THEN the request SHALL be refused with `400`. |
| NET-3 | Withdrawn by this spec: a network peer can now be bound, through its client authority only, never by its address. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PCC-1 | Listener tests: a client with a cert from the bound authority connects. A client with no cert connects. A cert from another authority fails the handshake. A cert without clientAuth fails the handshake. | 2026-11-29, macOS: `a_bound_client_certificate_is_its_program` (anet-serve tests/service.rs): the bound program certificate is served, a client without one connects and is refused as before, a certificate from another authority and one without clientAuth are refused before any answer. Passed. |
| PCC-2 | `serve` option tests: two certificates, a world-readable file, and no `--listen` are each refused with a named reason. | 2026-11-29, macOS: `the_client_authority_needs_the_listener_and_a_private_file` (anet-cli) refuses it without `--listen` and when readable by others; `a_client_authority_file_holds_one_certificate` (anet-trust) refuses two certificates, an extra key section and an empty file, each with a named reason. Passed. |
| PCC-3 | Access tests: an admin sets and removes a binding; an operator is refused; a person principal is refused. | 2026-11-29, macOS: `client_authority_bindings_are_for_programs_set_by_security_admins`: an operator is refused, a person principal is refused (`NotAProgram`), a SecurityAdmin sets, lists and removes the binding; `a_client_authority_binding_round_trips` and the fuzz seed `bindings-client-authority.json` read back. Passed. |
| PCC-4 | Service test: one connection sends three requests under one session. Closing the connection ends the session. Going past the program idle limit closes the connection. | 2026-11-29, macOS: three requests on one connection open one session, and closing the connection records `session_ended` for it (`a_bound_client_certificate_is_its_program`); `a_certificate_programs_session_keeps_the_program_limits` (anet-trust tests/access.rs) ends the session at the program lifetime and the next request opens a new one. The check first written as "closes the connection" was corrected: like every program session, an ended session is followed by a fresh login on the same connection, recorded. Passed. |
| PCC-5 | Service test: an unbound authority gets 401 `unbound_certificate`, and `login_refused` is recorded once. | 2026-11-29, macOS: `an_unbound_client_authority_is_refused_once_per_connection`: two requests get 401 `unbound_certificate`, one `login_refused` with reason `unbound certificate`. Passed. |
| PCC-6 | Service test: a bound connection that also sends a person token gets 400, and the record shows no action. | 2026-11-29, macOS: `a_bound_connection_may_not_carry_a_token`: `Authorization` and `x-api-key` each get 400 `ambiguous_identity`, `request_refused` recorded twice, no program login. Passed. |
| PCC-7 | The existing NET tests pass unchanged. | 2026-11-29, macOS: `the_network_listener_serves_persons_over_tls_1_3_only`, `the_network_listener_bounds_its_connections`, `a_mismatched_key_stops_the_start`, `no_binding_names_a_network_peer` pass unchanged. |
| PCC-8 | The event fields are checked in the PCC-4 and PCC-5 tests. | 2026-11-29, macOS: `network_listener_started` carries `client_authority`; the program login (the event is `login_succeeded`, which this spec first called `login_permitted`) carries `authority` and the pseudonymised `address`, checked in the PCC-1/PCC-4 tests; `session_ended` joins it by session ID. Passed. |
| PCC-9 | Review of `security/threat-model.md`. | 2026-11-29: `security/threat-model.md` lists the client authority as a way in (item 11) and two threat rows (forged or misissued certificate, request ID misuse) with the removal command. |
| PCC-10 | Service test: the ID appears in the record of a bound request; it is ignored on a person's connection; a 129-character or control-character ID gets 400. | 2026-11-29, macOS: `a_bound_programs_request_id_is_recorded`: `program_request` with the ID, method and path; 129 characters and a space get 400; a person's ID is not recorded. Decision records: `a_callers_request_id_is_recorded_with_the_decision` (anet-pipeline, the task route) and `a_caller_request_id_is_kept_only_when_given` (anet-records: absent from old records, which still read). The typed route passes the ID through but no test sends one. Passed. |
| All | `cargo test --workspace` with every test setting in place, and `cargo clippy -p anet-serve -p anet-trust --all-targets -- -D warnings`. The end-to-end check is the cnet 0001 gateway calling anet on the test host. | 2026-11-29, macOS: `cargo test --workspace --no-fail-fast` with every setting except `ANET_TEST_F16_GGUF`: 907 passed, 3 failed — `quantizes_an_f16_model_that_then_evaluates` (its F16 file is not on this machine; owed, and anet-convert depends on no anet crate, so this change cannot reach it) and two typed tests run against a runner built without `runtime-from-bundle`, which pass (3/3) once it is built as the recipe says. Listener tests bind a local port, so they run outside the sandbox. `cargo clippy -p anet-trust -p anet-serve -p anet-cli -p anet-access -p anet-records -p anet-pipeline --all-targets -- -D warnings` was recorded here as clean, which was wrong for anet-serve: it failed with `too_many_arguments` on `WorkerEngine::with_worker`, a finding from before this spec that specs/0119 fixed on 2026-11-29, after which the run is clean; `cargo deny check` advisories, bans, licences and sources ok; `rustls-pki-types` (already in the tree under rustls) now also enters anet-trust for PEM reading only, while rustls itself still enters only under anet-serve (NET-6). Fuzz: `access_store` now also reads client authority files (seeds `client-authority.pem`, `bindings-client-authority.json`); `cargo +nightly fuzz run access_store -- -max_total_time=600`: 11,572,679 runs, no crash. End to end on the Linux arm64 test host through cnet 0001: anet built from this tree serves with the replica certificate and `--tls-client-authority`; the model gateway's chat returned 200 as program `cnet-gateway` with no anet login, and cnet's request IDs appear in `program_request`. |

## Design

**Identity by connection, not by token.** The certificate is checked in the TLS handshake. The session belongs to the connection, so nothing that can be replayed goes over the wire and the program keeps no state to refresh.

**Bind the authority, not the subject.** anet already hashes files, and rustls already verifies the chain. Binding by the SHA-256 of the authority certificate adds no X.509 parser to anet. The platform keeps a separate authority that issues only its gateway's client certificates (cnet 0001), so "any client certificate from this authority" means exactly that gateway. The cost: one authority maps to one program. Mapping several subjects needs a SAN reader. That decision can be reversed later by adding a binding kind; the format version in `bindings.rs` allows it.

**No mixed identity.** A token on a certificate connection is refused (PCC-6), not resolved in favour of one side. The platform must decide which identity it is sending, and a misconfigured route fails loudly instead of quietly acting as the gateway.

**Alternatives not chosen:**
- **The platform logs in as a person.** It would keep a password at rest, log in again at least every 24 hours, and use up the per-person session limit. A program would also look like a person in the decision log.
- **The signed challenge (ACC-10) over HTTP.** It reuses the program's existing key pair, but it hands out a bearer session token that has to be refreshed and could be stolen. The platform needs TLS to anet anyway (the listener is TLS only), so the certificate on that same connection costs less.
- **Trusting the remote address.** NET-3 rejected this for good reason: addresses are spoofable and shared through NAT.

**Post-quantum note:** the key exchange uses rustls' default hybrid with ML-KEM on aws-lc-rs, which protects confidentiality. The certificates sign with classical ECDSA. That is acceptable because forging an identity needs the key at the moment of the handshake; it cannot be done later from recorded traffic.

## Risks and open questions

1. **To confirm in implementation:** carrying the peer chain from the accepted stream into the request handler. Today `connect_info` carries only the remote address.
2. **Answered 2026-11-29:** anet records the platform's `X-Request-Id` from bound programs, as a recorded field only (PCC-10).
3. A leaked gateway authority key lets anyone with network reach act as that program on every anet that binds it. The mitigations are the platform's (cnet 0001: key at rest, short-lived certificates), plus the site removing the binding.

## Status log

| Date | Status | Note |
|---|---|---|
| 2026-11-29 | Draft | Written after the platform's model gateway was refused by anet on the test host. |
| 2026-11-29 | Approved | Ibrahim Rayamah, "Approve both": request ID recorded (PCC-10). |
| 2026-11-29 | Implemented | All checks run except the anet-convert F16 test, owed for its missing file. PCC-4's check wording and PCC-8's event name corrected; the requirements are unchanged. |
