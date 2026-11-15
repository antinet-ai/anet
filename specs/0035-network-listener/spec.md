# 0035 Network listener over TLS

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The base of the specs/0031 Scope item "the console, live view and GB28181 through `anet-serve` over TLS": a network listener for the service, off by default, TLS 1.3 only, for persons who log in. The console (specs/0042), live view (specs/0043) and GB28181 with the discovery responder (specs/0044) follow on it. AGENTS.md section 2 (authenticate every caller, encrypt traffic between components, open only the ports needed and only when the site switches them on, log security events) |
| Affects | `anet-serve` (`listener.rs`: a TLS listener; `service.rs` and `config.rs`: serving on both listeners; `sessions.rs`: no program session over the network); `anet-trust` (`access/bindings.rs`: a network peer account that no binding names; `security_log.rs`: an event kind); `anet-cli` (`serve --listen`, `--tls-certificate`, `--tls-key`); `engine/Cargo.toml` and `deny.toml` (rustls through `tokio-rustls` only, wrapped by `anet-serve`); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

`anet-serve` listens only on a local socket, so nothing on another machine can reach it: no browser console, no live view, no supervisor's laptop. A vendor's own front end on the same machine works; a control-room workstation does not. Every later network feature needs one way in that authenticates, encrypts and is off until the site asks for it.

The outcome: a site that names an address, a certificate and its key gets the same API on that address over TLS 1.3, for persons who log in with their password; nothing on the network can act as a bound program, and the port does not exist unless the site configured it.

## Intent

Add one optional TLS listener to the service, carrying the same routes and the same session rules, with network peers limited to person sessions.

## Context

Each fact says whether it was read from our code, cited or decided. All were checked on 2026-11-15.

- Read from our code: the service serves its router on one `PeerListener` (a Unix socket or a named pipe) whose connections carry the peer's operating-system account; a request without a token runs as the program bound to that account (`sessions.rs`), and a person's token is valid only on the connection that logged in.
- Read from our code: `deny.toml` bans `rustls` and `tokio-rustls` with the note that encrypted transport should enter as one wrapper on rustls; `aws-lc-rs` is already the engine's cryptography.
- Read from our code: `anet_trust::store::ensure_private_path` checks a secret file's owner and mode, as the site key file uses.
- Cited: tokio-rustls 0.26 enables `aws_lc_rs`, `logging` and `tls12` by default and depends on rustls 0.23 without its defaults ([docs.rs features](https://docs.rs/crate/tokio-rustls/latest/features), [lib.rs](https://lib.rs/crates/tokio-rustls/features)); with defaults off and `aws_lc_rs` on, only TLS 1.3 is built.

## Scope

In: the listener, its certificate and key, the session rule for network peers, the connection bound, the dependency change, the records. Out: the console's files, live view, GB28181 and discovery (specs/0042 to specs/0044); client certificates; certificate issuance, which the site's own authority does.

## Requirements

| ID | Requirement |
|---|---|
| NET-1 | `anet serve` SHALL listen on the network only when given `--listen <ip:port>` together with `--tls-certificate <pem chain>` and `--tls-key <pem key>`; any one without the others SHALL be refused, and the key file SHALL pass the same owner and mode check as the site key file. |
| NET-2 | The listener SHALL speak TLS 1.3 only, with the given chain and key, and SHALL refuse to start when they do not load or do not match. |
| NET-3 | A network connection SHALL carry a network peer account holding its remote address, which no binding may name; a request on it without a person's token SHALL be refused, so only persons who log in over that connection act there, under the same roles and session rules as on the local socket. |
| NET-4 | The listener SHALL hold at most `max_network_connections` connections at once (a setting, 64 by default) and SHALL drop a connection whose TLS handshake has not finished within 10 seconds. |
| NET-5 | The service SHALL record `network_listener_started` with the address and the SHA-256 of the leaf certificate when the listener opens, and SHALL record each refused handshake as `peer_refused` with the remote address. |
| NET-6 | `rustls` SHALL enter the build only through `tokio-rustls`, and `tokio-rustls` only through `anet-serve`; no HTTP client SHALL enter; `cargo deny check` and the service's dependency test SHALL pass. |
| NET-7 | `security/threat-model.md` SHALL list the listener as a way in and state its controls. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| NET-1 | CLI tests: each partial set of options refused; a key file readable by others refused. | Not yet run. |
| NET-2 | Service test: a TLS 1.2 client is refused, a TLS 1.3 client connects; a mismatched key fails the start. | Not yet run. |
| NET-3 | Service test over TLS: a request without a token is 401, a person logs in and acts, the token is refused on another TLS connection; a binding naming a network account is refused. | Not yet run. |
| NET-4 | Service test: the connection over the bound is closed; a client that never finishes its handshake is dropped. | Not yet run. |
| NET-5 | The two events read back. | Not yet run. |
| NET-6 | `cargo deny check`; `cargo tree` shows the two crates under `anet-serve` only. | Not yet run. |
| NET-7 | The threat model's diff. | Not yet run. |

## Design

**One router, two listeners.** The same router serves both; a network peer differs only in its account, which carries no operating-system identity, so the program path of `sessions.rs` finds no binding and refuses it. Persons log in over TLS exactly as over the socket.

**Why TLS 1.3 only.** Every browser and client of the last years speaks it, and leaving TLS 1.2 out removes its cipher negotiation from what a site has to configure.

**Why the site brings the certificate.** Factories that run a network console already run an authority for their equipment; generating a self-signed certificate would teach operators to click through warnings.

**Alternatives considered.** *A reverse proxy in front of the socket.* It would need its own authentication and could not see the peer, and it is one more component to harden. *Client certificates for programs.* Left for when a vendor's program must run on another machine; the socket covers vendors' programs today.

## Risks and open questions

1. **Password guessing over the network.** The access layer's login refusals and records apply as on the socket; the connection bound limits parallel attempts.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next"). The old 0035 item is split so each part lands complete: this listener, the console (specs/0042), live view (specs/0043), GB28181 and the discovery responder (specs/0044).
