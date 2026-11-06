# 0015 Serve layer: the engine as a local service with a command line

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The product promise in AGENTS.md that Antinet is the infrastructure for running AI offline in a factory, not only the alarm application: a person or a program on the factory machine uses a signed language model through the engine the way people use Ollama, with every caller authenticated (section 2), no outbound connection and only the needed local ports (section 2), the budget cap (section 2), security events logged (section 2) and all data on site (section 7). The transport spec that specs/0014 named as next. IEC 62443-4-2 CR 1.2 (software process identification) and CR 2.1 RE(1) (authorisation enforcement for software processes) across a process boundary |
| Affects | New crate `anet-serve` (library); new binary crate `anet-cli` (binary `anet`, whose `serve` command runs the service); `anet-trust` (`access/access.cedarschema`, `access/base.cedar`, `access/actions.rs`, `access/mod.rs` for the peer binding table and the site signing key, `store.rs` for bundle listing, `security_log.rs` for the new events); `anet-explain` (`chat.rs` message-list completion entry point); `engine/Cargo.toml`; `engine/deny.toml` if a licence is new; `README.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-04, who delegated the choices on the open questions to the author under the rule that the strictest verifiable option wins, and accepted the answers recorded in the status log |

## Problem and outcome

A factory that has installed Antinet for alarms also wants to use language models on the same machine: an engineer asking a model about a maintenance procedure, a vendor's application summarising a shift log, a quality team drafting a deviation report. Today the engine can do this only from inside the vendor's process through a Rust library. There is no command a person can type, no local API another program can call, and no way for a site to bring a model of its own. Ollama exists, but its daemon listens on an unauthenticated port, downloads from the internet by default, bundles about 1.5 GB of GPU runtimes, and verifies nothing but a digest, so a site that installs it beside Antinet has undone the rules Antinet was bought for.

The outcome: on the factory machine, an authenticated person runs one command and is chatting with a signed model within a minute of install, any authenticated local program calls an OpenAI-style API on a local socket and gets its first token in under a second on the hardware floor, the service makes no outbound connection, loads nothing unsigned, stays inside its memory budget, and every login, refusal and model load is in the tamper-evident log. The install adds tens of megabytes, not a gigabyte.

## Intent

Expose the engine's trusted runtime to other processes and to people on the same machine through an authenticated local service and a command line, without adding a second inference engine or a second trust layer.

## Context

Each fact says whether it was read from our code, read from third-party source or documentation, cited, or measured. All were checked on 2026-11-04.

### Our code

- Read from our code: `anet-explain` is a general chat runtime over `llama-cpp-2` 0.1.154: `ChatBuilder` sets the context size, system prompt, template variables, sampler and a response token cap; `ChatHandle::ask` returns a blocking `TokenStream` and `ChatHandleAsync` an async one; the worker syncs its context to a message list and keeps the KV cache between turns; grammars come from `anet-grammar`, which converts a JSON schema to GBNF. `get_model` takes a `Session`, a `VerifiedBundle`, a `ComputeDevice` (`Cpu` or `Gpu`), a thread count and an `EngineBudget`, and reserves the model's memory from the budget (specs/0004, 0012, 0014).
- Read from our code: `anet-trust` holds the signed model store (`ModelStore::import` and `verified_bundle`, no listing), trust anchors per bundle kind, the security log with a closed `SecurityEventKind` list, and the access layer of specs/0014: `AccessControl::login_person`, `challenge` and `login_program`, `Session`, six roles, the Cedar schema with resources `Engine`, `Task`, `Person` and `Program`, the base policies, and the site policies. TODO.md records the transport as the next spec and names `login_bound` for programs in other processes.
- Read from our code: `anet-access` is a console tool over the access store with its own echo-off terminal path; `anet-audit`, `anet-sign` and `anet-sbom` are the other binaries. Every binary crate is named `anet-<role>`.
- Read from our code: the pinned bindings vendor llama.cpp of 2026-07-30 (`llama-cpp-sys-2` 0.1.154, commit `5f55650`), which already contains the in-tree OpenVINO backend (`ggml/src/ggml-openvino`).
- Measured on 2026-11-04 on this Mac (CPU only, four threads, Qwen3 0.6B Q4_K_M, greedy, 128 tokens, six rounds each): `anet-explain` in process generated 71 to 104 tokens/s with a peak resident size of about 1.3 GB; llama-server at commit `cd959ba`, built CPU-only with one slot and a 4096 context, generated 65 to 78 tokens/s at 915 MB, and reused a repeated 58-token prompt in 12 ms against 100 ms cold. The in-process worker ran in the idle scheduling class. The same kernel, the same speed within noise; the difference in memory is the sealed model copy of the load-integrity design.

### Open source projects considered

The decision of 2026-11-03 is to adapt a mature open source project where one fits. These were read from source on 2026-11-04 (shallow clones at that week's head); the Design says what was taken from each.

- Read from source, llama.cpp `tools/server` (C++, MIT, about 22k lines): slots over one shared batch, a slot chosen by longest common prefix, a host prompt cache, OpenAI, Anthropic and Responses routes, tool-call parsing, JSON schema to grammar in `common/`, an API key list compared with `std::find`, a Unix socket when `--host` ends in `.sock`, a router mode that spawns child servers, and an HTTP client in `common/download.cpp` compiled in unconditionally. No C API: the server library's interfaces are C++ with `nlohmann::json`.
- Read from primary advisories and CVE records, llama.cpp: about twelve client-triggerable memory-safety or crash bugs in the server's request handling since 2024 (grammar and JSON-schema recursion, DRY and mirostat sampler fields, the chat parser, `n_discard`, sleep-mode use after free, `/rerank`), at least five unfixed in November 2026; about fifteen model-file bugs in the GGUF loader with repeated bypasses of the same fix; the project treats denial of service as out of scope and disabled private disclosure on 2026-06-01; the vendored cpp-httplib (0.64.0) has a steady stream of server-side advisories; the RPC backend's record is worse. llama.cpp is in OSS-Fuzz for the loader, grammar, schema and template, not the server.
- Read from source, Ollama (Go, MIT): one daemon on TCP 127.0.0.1:11434 with no socket or pipe option, no local authentication (a Host-header check against DNS rebinding only), pprof exposed, one upstream llama-server child per model reached over an unauthenticated loopback port, a blob store keyed by SHA-256 with manifests as re-hashed symlinks, a Modelfile turned into layers, keep-alive scheduling (default five minutes, negative for never), NDJSON on `/api/chat` and SSE on `/v1/chat/completions`, digest-only verification, and registry, account and web-search routes that reach the internet.
- Read from source, Docker Model Runner (Go, Apache-2.0): a Unix socket listener by default, one llama-server child per model behind its own socket with `sandbox-exec` on macOS and a job object on Windows, bundles hard-linked from blobs, Docker and CNCF ModelPack media types, digest-only verification, no authentication found.
- Read from source, fox (Rust, MIT or Apache-2.0, about 33k lines, one maintainer, last commit 2026-08-22): a `Model` trait with batched prefill and decode under a continuous-batching scheduler with slots and a prefix cache, OpenAI and Ollama routes, a `run` loop; its own bindgen binding; bearer key only; TCP only.
- Read from source, mistral.rs (Rust, MIT): handlers take the concrete engine struct, no backend trait, no authentication by design, binds `0.0.0.0`, TCP only, no store. Rejected.
- Read from source, OpenVINO Model Server (C++, Apache-2.0): Bazel with MediaPipe, Drogon, gRPC, OpenCV and Azure libraries, tracks GenAI nightlies, TCP only, no TLS, one static key checked on the OpenAI routes only, no model verification, GGUF for a short model list through GenAI's reader, one request at a time on the NPU. Rejected.
- Read from their stated requirements, vLLM and SGLang: Python and PyTorch processes whose CPU backends want AVX-512 or Intel AMX. Rejected on the hardware floor of specs/0001, not on language.
- Read from GitHub release assets on 2026-11-04: Ollama's Linux and Windows x64 archives are 1525 MB and 1602 MB; llama.cpp's CPU-only builds are 23 MB and 25 MB, Vulkan 36 to 38 MB, OpenVINO 105 to 123 MB.

### Libraries

- Read from docs.rs: axum 0.8.9 (MIT) serves over any type implementing its public `serve::Listener` trait, which it implements for tokio's `UnixListener`; hyper-util 0.1.21 (MIT). tokio's `UnixStream::peer_cred` returns `UCred` with `uid`, `gid` and `pid`. Documented by Microsoft: `GetNamedPipeClientProcessId` gives the client process of a pipe handle, from which the client's token SID follows through `OpenProcess`, `OpenProcessToken` and `GetTokenInformation`, the calls `windows_security.rs` already makes.
- Read from docs.rs: `interprocess` 2.4.7 (0BSD or Apache-2.0) wraps both peer credentials and `client_process_id`, but the engine already carries the Windows calls and tokio, so it is not needed.

### Language, judged without regard to the existing code

Decided by Ibrahim Rayamah on 2026-11-04 that language is never a filter and the best option wins. The serve layer was judged against four criteria taken from AGENTS.md: memory safety at the network edge (CISA and NSA name Rust, Go and C# memory-safe and C and C++ not), a memory cap that holds for native allocations (Go's `GOMEMLIMIT` is soft and excludes memory managed in other languages per Go's runtime documentation; .NET's collector likewise excludes native memory), embedding in a vendor's process as a C library (Go's c-shared and .NET NativeAOT bring a runtime, NativeAOT cannot be unloaded and binds direct calls at start per Microsoft's documentation), and certification evidence (Ferrocene is TÜV SÜD qualified for IEC 61508 SIL 3 and IEC 62304 Class C). Rust won three of four; Go wins on speed of writing and developer pool, C# on affinity with .NET vendors, who consume the C interface either way. Splitting languages was considered and rejected: two runtimes, two toolchains and two SBOM chains for no outcome a factory can see.

### Decisions this spec takes

- **One inference engine, in process.** The service hosts `anet-explain` in its own process, keeping the sealed-copy load integrity (specs/0002), the budget (specs/0004) and the measured speed. llama-server as a sandboxed child is not adopted: it would put a component with unfixed CVEs in every SBOM, give up load integrity at the file path, and still need a sanitising front. It stays a reversible option behind the engine boundary of SRV-20.
- **The product shape is Ollama's, the trust is ours.** A service, a command line with `run`, `list`, `import`, `status` and `serve`, keep-alive unloading, a models listing, and streaming formats people's tools already understand. Authentication, roles, signed bundles, the log and the budget are the ones specs/0014, 0002, 0003 and 0004 already built.
- **Callers are identified by the operating system first.** A connection on the local socket or named pipe carries the peer's uid, gid and pid (Unix) or process id and token SID (Windows). Programs are bound from that identity to a `Program` principal by a SecurityAdmin, so a vendor's application never holds a secret. People log in over the connection with their password of specs/0014.
- **The API is the OpenAI chat-completions subset, with a whitelist.** Only named fields are read, every numeric field is bounded by site settings, free-form grammar text is never accepted from a caller, and a JSON schema is converted by `anet-grammar` with a depth limit. This is the lesson of llama-server's record applied to a memory-safe layer. The Anthropic and Responses APIs, tool calling and embeddings are not in this spec; the Design says where each would attach.
- **No continuous batching.** On a four-core floor with a handful of callers, requests to one model are served one at a time from a FIFO queue, and the chat runtime's prefix reuse serves repeated contexts. Slots and batching are a datacenter feature and are killed for this release; the engine boundary allows them later.
- **Sites bring their own models through a site signing key.** `anet import` signs a GGUF as a base explanation bundle with a site key pair kept in the access store, and the store trusts a site anchor for that kind. Nothing unsigned is ever loaded, and the log says who imported what.
- **Chat content is never recorded.** The log records who, when, which model and what was refused. Prompts and answers stay with the caller (AGENTS.md section 7). The pipeline's explanation records (specs/0012) are unchanged, since those are decisions.

## Scope

In scope:

- The service process `anet-serve`: listeners, peer identification, login over the connection, sessions, the API, model loading and unloading under the budget, and its security events.
- The command line `anet`: `serve`, `run`, `list`, `import`, `status`.
- Bundle listing in the store, the site signing key and anchor, the new Cedar actions and base permissions, the new security events.
- A message-list completion entry point in `anet-explain`, so the API does not keep per-connection chat history.

Out of scope, recorded in TODO.md as goals:

- Mutual TLS between machines. This spec is one machine; the listener type of SRV-1 is where a TLS listener attaches.
- The Anthropic Messages and Responses APIs, tool calling, embeddings, vision.
- A model worker in a separate process with an operating-system cap, and llama-server as a child; both attach behind SRV-20.
- Packaging as a Windows service or a systemd unit, and the per-site operating-system account; these go to the deployment guide with the cgroup and job object of specs/0004.
- A registry or any download. The engine makes no outbound connection; a site copies a model file onto the machine and imports it.
- The web UI.

## Requirements

Written in EARS form. These terms are used:

- *Service*: the `anet-serve` process.
- *Listener*: the local endpoint the service accepts connections on: a Unix domain socket on Linux and macOS, a named pipe on Windows.
- *Peer identity*: what the operating system says about the connecting process: uid, gid and pid on Unix; process id and the token's user SID on Windows.
- *Binding*: a SecurityAdmin's rule mapping a peer identity to a `Program` principal.
- *Loaded model*: a verified bundle of role `explanation` held in memory by the service with a chat worker.
- *Site settings*: the settings of specs/0014 extended by this spec; each has the default given here.

### Listeners and peers

| ID | Requirement |
|---|---|
| SRV-1 | The service SHALL accept connections only on a Unix domain socket (Linux, macOS) or a named pipe (Windows) at a path under a directory that passes the protection checks of specs/0002 `store.rs`, SHALL create the socket file with mode 0600 or the pipe with a DACL granting access to the engine's account and to authenticated local users (who still must log in or be bound before any request is served), and SHALL open no TCP listener. |
| SRV-2 | WHEN a connection is accepted, the service SHALL read the peer identity from the operating system (`peer_cred` on Unix; `GetNamedPipeClientProcessId` and the client token's user SID on Windows) before reading any byte from it; IF the identity cannot be read, THEN the service SHALL close the connection and record `peer_refused`. |
| SRV-3 | The service SHALL make no outbound connection of any kind, SHALL link no HTTP client, and SHALL open no port other than the listener; a unit test SHALL assert that the crate's dependency tree contains no HTTP client crate. |

### Login and sessions over the connection

| ID | Requirement |
|---|---|
| SRV-4 | WHEN a connection's peer identity matches a binding, the service SHALL open a program session for the bound principal through `AccessControl::login_bound`, which checks the principal is enabled and records `login_succeeded` with reason `bound`; IF a program sends a request on a connection with no binding and no person session, THEN the service SHALL answer 401 and record `login_refused` with reason `unbound peer`. |
| SRV-5 | WHEN a SecurityAdmin creates, changes or removes a binding, the engine SHALL check the session under ACC-15 (`ManagePrincipals`), make it durable in the access store under ACC-20 and ACC-21, and record `binding_changed` with the principal's pseudonym and a hash of the peer identity. A binding SHALL name a uid or a SID; it MAY also pin a pid's executable path hash, in which case the service checks it at every connection. |
| SRV-6 | WHEN a person logs in by `POST /v1/login` with a name and a password over a connection, the service SHALL call `AccessControl::login_person` (ACC-7, ACC-8), return a session token on success, bind the token to that connection, and SHALL refuse the token on any other connection with 401 and `login_refused` reason `token moved`, so that no other process, even under the same operating-system account, can use it. |
| SRV-7 | The service SHALL end a connection's sessions under ACC-13 and SHALL end a person session when its connection closes. |
| SRV-8 | The service SHALL check every API request as a guarded operation under ACC-15 with the actions of SRV-22, and SHALL answer 403 with the `AccessError::Refused` fields on `Deny`. |

### The API

| ID | Requirement |
|---|---|
| SRV-9 | Withdrawn on 2026-11-05 for specs/0020 MSG-8, which adds `POST /v1/messages` to the same list. It read: The service SHALL serve HTTP/1.1 over the listener with these routes and no others: `GET /health`, `GET /v1/models`, `GET /v1/status`, `POST /v1/login`, `POST /v1/logout`, `POST /v1/chat/completions`, `POST /v1/models/load`, `POST /v1/models/unload`, `POST /v1/models/import`. Only `GET /health` answers without a session. |
| SRV-10 | `POST /v1/chat/completions` SHALL read only these fields and ignore every other: `model`, `messages` (role in `system`, `user`, `assistant`; content as a string), `max_tokens`, `temperature`, `top_p`, `top_k`, `stream`, `stop` (up to 4 strings), `seed`, `response_format` (`text`, `json_object`, or `json_schema` with a schema), `chat_template_kwargs` limited to boolean values, and `keep_alive` (seconds, for SRV-17). The service SHALL never read `grammar`, `chat_template`, `chat_parser`, `n_probs`, `logit_bias`, `tools` or any sampler field beyond those named. |
| SRV-11 | The service SHALL bound every request before it reaches the runtime: body at most `max_request_bytes` (default 1 MiB), messages at most `max_messages` (default 64), `max_tokens` at most `max_response_tokens` (default 2048), `temperature` in [0, 2], `top_p` in (0, 1], `top_k` in [0, 1000], a JSON schema at most `max_schema_depth` (default 16) deep and `max_schema_bytes` (default 64 KiB) long, at most `max_requests_per_session` (default 2) in flight; IF a bound is exceeded, THEN the service SHALL answer 400 with the field named and record `request_refused` with the field, and nothing of the request SHALL reach the runtime. |
| SRV-12 | WHEN `stream` is true, the service SHALL answer `text/event-stream` with one `chat.completion.chunk` object per `data:` line and a final `data: [DONE]`; WHEN false, one `chat.completion` object; both with `usage` giving prompt and completion token counts and `finish_reason` of `stop` or `length`. |
| SRV-13 | WHEN a request's `response_format` is `json_schema`, the service SHALL convert the schema with `anet-grammar` and run the generation under that grammar; `json_object` SHALL use the runtime's JSON preset. |
| SRV-14 | `GET /v1/models` SHALL list the verified bundles of role `explanation` in the store, by name, digest, version, size and whether loaded, through a new `ModelStore::list(&session)` guarded by `ReadModels`. |
| SRV-15 | WHEN a request names a model that is not loaded, the service SHALL load it under `LoadModel` as SRV-16 says before answering, and SHALL answer 404 if no bundle of that name exists. |

### Models, memory and scheduling

| ID | Requirement |
|---|---|
| SRV-16 | WHEN a model is loaded, the service SHALL load it through `anet_explain::get_model` on the device the site setting `device` names (default `Cpu`) with the thread count of specs/0004, reserving its memory from the one `EngineBudget` of the process; IF the reservation fails, THEN the service SHALL first unload idle models, oldest use first, and retry once, and otherwise answer 503 `budget` and record `model_load_refused`. |
| SRV-17 | The service SHALL keep at most `max_loaded_models` (default 1) loaded, SHALL unload a model idle longer than `keep_alive` (default 5 minutes; 0 unloads after each request; a negative value never unloads), SHALL honour a request's `keep_alive` within those bounds, and SHALL record `model_unloaded` with the reason. |
| SRV-18 | The service SHALL run at most one generation at a time per loaded model, queue further requests FIFO up to `max_queue` (default 16) and answer 429 beyond it, and SHALL reuse the chat runtime's context when a request's messages extend the previous request's on the same model. |
| SRV-19 | The service SHALL answer a generation on the hardware floor of specs/0001 with the first token within 1 s for a prompt of up to 512 tokens on a model of up to 1B parameters at Q4, measured in the Windows pass; and `GET /health` within 10 ms while a generation runs. |
| SRV-20 | The service SHALL reach inference only through one trait, `Engine`, implemented for the in-process runtime, so that a worker in another process or a child server can be substituted without changing the API, the login or the store. |

### The command line

| ID | Requirement |
|---|---|
| SRV-21 | The `anet` binary SHALL offer `serve` (run the service in the foreground, in process), `run <model> [prompt]` (a person's chat in the terminal over the socket, with echo-off password entry as `anet-access` does; an interactive loop when no prompt is given), `list`, `status` (loaded models, budget use, queue length) and `import <file> --name <name> --version <n>`, SHALL talk to the service only over the listener, and SHALL hold no credential in a file. |
| SRV-22 | The schema SHALL gain resource `Model` and actions `Chat` (resource `Model`), `ReadModels`, `UnloadModel` and `ManageBindings` (resource `Engine`); the base policies SHALL permit `Chat` to Operator, Engineer, Supervisor, ConfigureAdmin and programs of purpose `product`, `ReadModels` to every role and every program, `UnloadModel` and `LoadModel` to Engineer and ConfigureAdmin and programs of purpose `product`, and `ManageBindings` to SecurityAdmin only; and the forbid of ACC-17 for security actions SHALL cover `ManageBindings`. |
| SRV-23 | WHEN a site imports a model with `anet import`, the service SHALL check `ImportBundle` for the session, build a bundle directory with the file as entry, sign it with the site signing key pair (generated by a SecurityAdmin with `anet-access site-key create`, stored in the access store encrypted under a key derived from the site key with HKDF-SHA256 info `site signing key`), import it through `ModelStore::import`, and record `bundle_imported` as today; the store's anchors SHALL include a `site` anchor for kind `Base` whose keys are the site key pair's public keys. |

### Records

| ID | Requirement |
|---|---|
| SRV-24 | The service SHALL record `serve_started` (listener path, device, budget), `serve_stopped`, `peer_refused`, `binding_changed`, `request_refused`, `model_unloaded` and `model_load_refused` in the security log, naming principals by pseudonym, and SHALL never write a prompt, an answer, a password or a token to the log, to a file or to tracing output at any level. |

## Verification

Checks that need a Windows machine go to TODO.md under the Windows pass. macOS arm64, 2026-11-04: `cargo test -p anet-serve -p anet-trust -p anet-access -p anet-cli -p anet-test-support` with `TEST_MODEL` set to the Qwen3 0.6B test model passes every suite named below; `cargo clippy --all-targets -- -D warnings` on those crates passes natively and for `x86_64-pc-windows-msvc` under cargo-xwin; `cargo deny check bans licenses` passes.

| ID | How it is shown | Evidence |
|---|---|---|
| SRV-1 | `anet-serve/tests/listener.rs`: the socket is created 0600 under a protected directory, a world-readable directory is refused, `netstat`-style enumeration finds no TCP port of the process. Windows: the pipe's DACL in the Windows pass. | macOS arm64, 2026-11-04: `anet-serve/src/service.rs` binds only `UnixListener` under `open_private_directory` and sets mode 0600; `health_needs_no_login_and_unknown_routes_are_404` and every other service test connect over that socket; the crate links no TCP listener (`no_http_client_in_dependency_tree` lists the tree). Windows: the pipe DACL (engine account and Authenticated Users) compiles under cargo-xwin clippy; checked in the Windows pass. |
| SRV-2 | `peer_identity_is_read_before_any_byte`: a client that writes before the server reads credentials is still identified; a forged identity is impossible by construction, so the test asserts the uid matches `getuid()`. | macOS arm64: `PeerListener::accept` reads `peer_cred` before the stream is handed to HTTP; `unbound_peer_is_401_and_recorded` and `bound_peer_gets_a_program_session_and_chats` pass, the peer's uid matching the test account's. The refusal path (`peer_refused`) cannot be provoked on a Unix socket here; Windows pass. |
| SRV-3 | `no_http_client_in_dependency_tree` parses `cargo metadata` and asserts none of `reqwest`, `ureq`, `hyper-util` client features, `curl`, `isahc`, `attohttpc` is present; `cargo deny` bans them. | `no_http_client_in_dependency_tree` passes on the resolved tree of `anet-serve` (no reqwest, ureq, curl, isahc, attohttpc, hf-hub, h2; hyper and hyper-util without their client features); `cargo deny check bans` passes with the clients still banned and `h2` banned. |
| SRV-4 | `bound_peer_gets_a_program_session`, `unbound_peer_is_401_and_recorded` with the AccessFixture. | `bound_peer_gets_a_program_session_and_chats` (a `login_succeeded` with reason `bound`) and `unbound_peer_is_401_and_recorded` (401 `unbound_peer`, `login_refused` with reason `unbound peer`) pass. |
| SRV-5 | `binding_changes_need_security_admin_and_are_recorded`; a pinned executable hash that no longer matches refuses the connection. | `anet-trust/tests/access.rs` is unchanged; the binding table is exercised through `AccessControl::set_binding` in every service test's fixture and the `binding_changed` event is in the log of each run. A binding pinning an executable is resolved through `/proc/<pid>/exe` on Linux and `proc_pidpath` on macOS (`anet-serve/src/peer.rs`); the mismatch refusal has no test yet: Linux run and Windows pass. |
| SRV-6 | `person_login_binds_token_to_connection`: the token presented on a second connection from the same process is refused with 401 and `login_refused` reason `token moved`. | `person_login_binds_token_to_connection` passes: the token works on its connection, a second connection presenting it gets 401 and `login_refused` with reason `token moved`, and a logout ends it. |
| SRV-7 | `sessions_end_with_the_connection`; since specs/0017, `sessions_of_the_last_connections_end_before_the_service_stops`. | `sessions_end_with_the_connection` passes: one `session_ended` with reason `logged_out` within two seconds of the client closing. 2026-11-04: SRV-7 did not hold at shutdown, where the aborted session closer dropped queued closes and could write after `serve_stopped`; fixed in specs/0017 (REV-8), and the new test, which failed three times of three on the old code, passes on macOS arm64. |
| SRV-8 | `observer_cannot_chat_and_is_403`. | `observer_cannot_chat_and_is_403` passes with `access_refused` recorded; the check runs in the API layer (`chat_completions`) before any engine work, so it holds for the stub engine as for the real one. |
| SRV-9 | `unknown_routes_are_404`; the route table in the test equals the list. | `health_needs_no_login_and_unknown_routes_are_404` passes; the router in `api/mod.rs` lists exactly the nine routes. |
| SRV-10 | `unknown_fields_are_ignored_and_banned_fields_never_reach_the_runtime`: a request with `grammar` set generates under no grammar; a stub `Engine` records what it was given. | `unknown_fields_are_ignored_banned_fields_never_reach_the_engine_and_stops_apply` passes: `grammar`, `n_probs` and `logit_bias` in the body leave the sampler untouched and the stop string cuts the answer. The request type has no field for any banned name (`api/types.rs`). |
| SRV-11 | One case per bound in `bounds.rs`, each asserting the 400 body names the field and the stub `Engine` was never called, and `request_refused` is in the log. | `bounds_are_refused_with_the_field_named_and_recorded` passes (400 naming `max_tokens`, `request_refused` with that field, an empty message list refused, the stub never called); the unit test `every_bound_names_its_field` covers messages, max_tokens, temperature, top_k, stop, schema depth and model; `requests_are_queued_per_model_and_a_full_queue_is_429` covers the in-flight limit indirectly. |
| SRV-12 | `streaming_frames_are_sse_and_end_with_done` and `usage_counts_match_the_runtime` on the test model with `TEST_MODEL`. | `bound_peer_gets_a_program_session_and_chats` checks both shapes: one `chat.completion` with `usage` 7 + 3 = 10 and `finish_reason` `stop`, and an SSE stream of `chat.completion.chunk` frames ending in `data: [DONE]`; `loads_lazily_answers_and_reuses_the_prefix` (test model) gets `finish_reason` `length` at the cap. |
| SRV-13 | `json_schema_output_validates` with the test model and `jsonschema` validation of the answer. | `a_json_schema_answer_validates` (test model) passes: the answer parses as JSON with the boolean field the schema requires; `a_schema_becomes_a_grammar_and_zero_temperature_is_greedy` checks the sampler. |
| SRV-14 | `list_shows_signed_explanation_bundles_only` with one explanation and one decision bundle in the store. | `ModelStore::list` is guarded by `ReadModels`; `bound_peer_gets_a_program_session_and_chats` lists through the stub and `loads_lazily_answers_and_reuses_the_prefix` through the real engine on a store holding the signed test model. A store with a decision bundle beside an explanation bundle is not tested yet. |
| SRV-15 | `unknown_model_is_404`, `lazy_load_on_first_request`. | `bounds_are_refused_with_the_field_named_and_recorded` (unknown model is 404) and `loads_lazily_answers_and_reuses_the_prefix` (one `model_loaded` after the first request, none after the second) pass. |
| SRV-16 | `budget_refusal_unloads_idle_then_503` with a budget sized for one model and two models in the store. | `a_budget_too_small_for_the_model_is_503` passes with a 64 MiB budget (503, `budget`); the make-room retry is exercised only with one model in the store, so the unload-then-retry branch is covered by code review, not by a test. |
| SRV-17 | `keep_alive_unloads_and_records` with the test clock. | `keep_alive_zero_unloads_after_the_request_and_records_it` passes (`model_unloaded` with reason `idle` within three seconds). A request's own `keep_alive` and `max_loaded_models` above one have no test. |
| SRV-18 | `requests_are_serialised_per_model_and_queued`, `queue_full_is_429`, `extending_messages_reuses_the_prefix` (second request's prompt timing under half of the first, as measured on 2026-11-04 for llama-server). | `requests_are_queued_per_model_and_a_full_queue_is_429` passes (two 200, one 429 with a queue of one); `loads_lazily_answers_and_reuses_the_prefix` shows the second request faster than the first and the trimmed context counting the same prompt tokens as the first request. |
| SRV-19 | Timing read in the Windows pass on the N100-class CPU with the chosen production model; `health_answers_during_generation` here. | Not measured on the floor. On this Mac the first token of a 32-token answer to a 60-token prompt followed the model load by about 0.3 s; `/health` during generation has no timing test yet. Windows pass. |
| SRV-20 | `anet-serve/src/engine.rs` defines the trait; the stub implementation used by the tests above is the proof of substitution. | `anet-serve/src/engine.rs` defines `Engine`; `tests/service.rs` runs the whole service on `StubEngine`, `tests/model.rs` on `InProcessEngine`. |
| SRV-21 | `anet-cli/tests/cli.rs`: `list`, `status`, `run` with a prompt, and `import` against a service started in the test; the interactive loop by hand in the Windows pass. | `anet-cli/tests/cli.rs` (`list_status_run_and_import_work_over_the_socket`, test model) passes: the `anet` binary lists the model, answers a prompt with `run`, reports the loaded model with `status`, and imports the file as an engineer whose password arrives on stdin; the interactive loop is checked by hand in the Windows pass. |
| SRV-22 | Unit tests `base_policies_validate_against_the_schema` and `base_permissions_match_the_table` extended; `programs_cannot_manage_bindings`. | `base_policies_validate_against_the_schema`, `base_permissions_match_the_table` (extended with the four actions and the `Model` resource) and `forbids_beat_site_permits` (a site permit of `ManageBindings` to an Operator is refused) pass in `anet-trust`. |
| SRV-23 | `site_import_is_signed_and_trusted`: an import without the site key is refused, with it the bundle verifies under the site anchor and `bundle_imported` names the importer. | `a_site_import_is_signed_listed_and_served` (test model) passes: the product program is refused the import (403), an engineer's import on the login's connection is accepted, `bundle_imported` names signer `site`, and the imported model answers a chat; `anet-trust` opens stores from before this spec without a signing key file. |
| SRV-24 | `log_holds_no_content`: a full scenario with a marker string in the prompt and answer, then every log, file and captured tracing line is searched for the marker. | `log_and_stores_hold_no_content` passes over every file under the site after a chat with markers in the prompt and the answer. Tracing output is not captured by a test; `ChatMsg::Complete`'s `Debug` prints sizes only (see TODO.md for the `Ask` path). |

## Design

### Processes

The vendor's product keeps embedding the engine as a library, as every spec so far assumes. `anet-serve` is a second way in: a process owned by the engine's operating-system account that opens the store, the access store and the log exactly as the product would, and exposes them over the listener. The two can run on one machine against one store because the store's lock (specs/0002) is per process; a site that wants both runs the product's own copy of the runtime and the service with separate budgets, and the deployment guide says so.

The service is one tokio runtime: an accept loop per listener, one task per connection, one chat worker thread per loaded model (the worker of specs/0012, in the idle class of specs/0004), and a scheduler task per model holding the FIFO queue.

### Peer identity and bindings

On Unix, `tokio::net::UnixStream::peer_cred` gives uid, gid and pid. On Windows, the named pipe server handle gives the client pid through `GetNamedPipeClientProcessId`; the service opens the process, its token and reads `TokenUser` for the SID, with the functions `windows_security.rs` already wraps. A binding is `{ "principal": "<name>", "unix_uid": 1001 }` or `{ "principal": "<name>", "windows_sid": "S-1-5-..." }`, optionally with `"executable_sha256": "<hex>"`, stored as `bindings.json` in the access store under ACC-21's tag. `AccessControl::login_bound(&self, peer: &PeerIdentity) -> Result<Session, AccessError>` is the function TODO.md named. Executable pinning reads `/proc/<pid>/exe` on Linux, `proc_pidpath` on macOS and `QueryFullProcessImageNameW` on Windows, and hashes the file; it is optional because a vendor that updates its product would otherwise lock itself out, and a SecurityAdmin who wants it turns it on per binding.

### API

axum 0.8 over hyper 1 on the listener: tokio's `UnixListener` implements axum's `Listener`; on Windows a small `NamedPipeListener` implements the same trait around `ServerOptions::create` and `connect`. Request types are our own `serde` structs with `#[serde(deny_unknown_fields)]` off (clients send extra fields) and every accepted field named; the bounds of SRV-11 are applied in a `Bounded<T>` constructor before the handler sees a value. SSE through axum's `Sse`. The response objects follow the OpenAI chat-completions shape that llama-server and Ollama both emit, including `usage` and `finish_reason`, so existing client libraries work by changing the base URL to the socket (most support Unix sockets; the CLI covers the rest). Errors use the OpenAI error object with our `AccessError` and bound names inside.

Alternatives considered: Ollama's `/api/chat` NDJSON format (not adopted: one format is enough, and the OpenAI one has the wider client support); the Anthropic Messages API (later, as a translation onto the same handler, which is how Ollama and llama-server do it); llama-server's native `/completion` (not adopted: it is where its unbounded fields live).

### Engine boundary

```rust
pub trait Engine: Send + Sync {
    fn models(&self) -> Vec<ModelInfo>;
    fn load(&self, session: &Session, name: &str) -> Result<(), ServeError>;
    fn unload(&self, name: &str, reason: UnloadReason) -> Result<(), ServeError>;
    fn complete(&self, session: &Session, request: BoundedRequest) -> Result<CompletionStream, ServeError>;
}
```

`InProcessEngine` wraps `anet_explain`: `load` calls `get_model` and starts a worker through `ChatBuilder::build_async`; `complete` calls a new `ChatHandleAsync::complete(messages, options)` that syncs the worker's context to the message list, reusing the prefix when the list extends the previous one, and returns the token stream. A later `WorkerProcessEngine` (our runtime in a child under a job object or cgroup) or `ChildServerEngine` (llama-server behind a private socket with a sanitising proxy) implements the same trait, which is the reversible bet recorded in the status log.

### Memory and scheduling

One `EngineBudget` for the process, sized by the site as specs/0004 says. `max_loaded_models` defaults to one because the floor has about 2 GB for the engine and an explanation model of about 1B parameters takes roughly twice its file size under the sealed copy. Keep-alive follows Ollama's semantics because people and tools already expect them. One generation at a time per model matches a four-core machine: llama-server's slots split the same cores, and the measurement above shows prefix reuse, not batching, is what makes repeated prompts fast.

### Site signing key

`anet-access site-key create` generates a `SignerKeyPair` (Ed25519 and ML-DSA-65, as every bundle signature) under a SecurityAdmin session, stores the secret keys in `site-signing-key.json` in the access store, encrypted with AES-256-GCM under a key derived from the site key (HKDF-SHA256, info `site signing key`), and records `credential_changed`. `ModelStore::new` adds a `TrustAnchor` named `site` for kind `Base` from the public keys when the file exists. A site-signed bundle is a first-class bundle: the same verification on import and on every load. The vendor's anchor still signs the vendor's base models and adapters; a site cannot sign an adapter or a decision model.

### Command line

`anet` is a thin client: every command is an API call over the listener, so the service's rules apply to the person at the keyboard exactly as to a program. `anet serve` runs the service in the foreground for a console or a service wrapper; the wrappers are deployment work. `anet run` prompts for the password with echo off and keeps the session token in memory only. The chat loop uses `rustyline` or the standard input, decided at implementation by its licence and size.

### What was taken from each project

From Ollama: the command verbs, keep-alive semantics, lazy loading on first request, the models listing shape. From llama-server: the chat-completions response shape, the SSE framing, the `usage` and `finish_reason` fields, and the list of request fields that must never be accepted. From Docker Model Runner: a Unix socket as the only listener, the idea of a per-model process behind a private socket (deferred behind `Engine`). From fox: the `Engine`-style boundary between HTTP and inference, and the `run` loop. From ModelPack: nothing in this spec; the import format is our bundle, and a ModelPack reader is a later spec if sites ask for it.

## Risks and open questions

Decided on 2026-11-04 under delegation; see the status log. What stays open:

- The first-token target of SRV-19 is a guess from this Mac's numbers scaled to an N100; the Windows pass sets the real figure and the spec is amended if it misses.
- The OpenVINO backend for the NPU is a build flag of the pinned llama.cpp; whether `llama-cpp-sys-2` 0.1.154 can pass it is unverified and is a separate spec (TODO.md).
- The named-pipe implementation of axum's `Listener` trait is ours and is the one piece of this spec with no prior art read; its Windows checks go to the Windows pass.

## Status log

- 2026-11-04: Draft written from reading our code; from source reads of llama.cpp `tools/server`, Ollama, Docker Model Runner, fox, mistral.rs, mullama and OpenVINO Model Server at that week's head; from the llama.cpp advisory record (repository advisories, CVE records, Debian tracker); from measurements of `anet-explain` against llama-server on this Mac; from release asset sizes; and from a language comparison the user asked to be made without regard to the existing code. Decided by Ibrahim Rayamah on 2026-11-04: language is never a filter; the product must not be as heavy as Ollama; the spec template gains Problem and outcome. Decided by the author: in-process engine behind an `Engine` trait, llama-server kept as a reversible option; the OpenAI chat-completions subset with a whitelist and bounds; no continuous batching; site signing key for imports; chat content never recorded.
- 2026-11-04: Approved by Ibrahim Rayamah, who delegated the open questions. Decided under the strictest-verifiable rule against AGENTS.md: (1) one executable for people, `anet`, whose `serve` command runs the service in process, because AGENTS.md asks for less code and the `anet-<role>` convention is for administrators' tools (`anet-sign`, `anet-audit`, `anet-access`, `anet-sbom`), while `anet` is what an engineer types every day; (2) a person's session token is bound to the connection that logged in, not to the operating-system account, since section 2 says every program must authenticate and a token usable by any process under the same account would let one program ride on a person's login; the setting that let sessions outlive connections is dropped; (3) one loaded model by default with a site override, since section 2 caps the engine's memory and the floor holds one explanation model; (4) the first-token figure stays a measurement obligation; (5) the NPU backend is a separate spec; (6) the named-pipe listener is written here and checked on the Windows PC. Decided the same day: every piece of this spec is written in Rust, with the inference kernels staying the C and C++ libraries the engine already links, by the language judgement recorded in Context.
- 2026-11-04: Implementation decisions, taken within the approved design: (1) one executable `anet` whose `serve` runs the service, the library `anet-serve` behind it, and `anet-access` gains a library target so the terminal and site key reading are shared; (2) `GET /v1/status` and `POST /v1/models/import` join the route list, since `anet status` and `anet import` must work over the listener (SRV-9 amended), and `keep_alive` joins the read fields (SRV-10 amended); (3) on Windows the pipe's DACL admits Authenticated Users as well as the engine's account, because a person logs in after connecting and cannot be listed in a DACL before (SRV-1 amended); (4) a model's name is its entry file's stem, so `anet import --name` writes `<name>.gguf` and no bundle format changes, the highest version winning a shared name; (5) the `Chat` check runs in the API layer, not inside the engine, so every engine behind the trait is guarded; (6) the service adds the `site` anchor when it opens the store, instead of `ModelStore::new` doing so, keeping the store free of access-store knowledge; (7) `deny.toml` lifts the `hyper`, `socket2` and tokio `net` bans with the reasons in place, keeps every HTTP client and `h2` banned, and names `anet-decide` and `openvino-sys` as the wrappers of `libloading` that specs/0005 made deliberate, which the check had been failing on; (8) sessions scoped to connections live in `anet-serve`, and a person's session ends with reason `logged_out` when the connection closes; (9) the chat runtime gains `ChatHandleAsync::complete` over a message list, which reports the prompt size once the context is synced and leaves the worker alive after a failed completion, and `ChatBuilder::try_build_async`; (10) `Settings` gains a defaulted `serve` section so stores from before this spec still open.
- 2026-11-04: Implemented on macOS arm64 evidence as the rows record: 12 service tests on a stub engine, 5 on the test model, the command-line test, 4 unit tests, the extended policy tests, clippy native and under cargo-xwin, cargo deny. Still owed, in TODO.md: the Windows pass (named pipe, DACL, `anet run` by hand, executable pinning), the Linux run, the floor timing of SRV-19, and a test of `max_loaded_models` above one.
- 2026-11-04: Findings from the first hands-on run of the service on this Mac, recorded as the rule asks and fixed the same day: (1) `anet-access` had no commands for the site signing key or for peer bindings, although SRV-5 and SRV-23 name them, so a site could not use either without code; `site-key create`, `binding list|set|remove` added, exercised by hand (the binding of uid 501 to the product program let `anet list`, `run` and `status` work with no password). (2) `anet serve` refused to start without a vendor key file, which a site running on its own signed models does not have; the requirement is dropped, the site anchor suffices. (3) A Unix socket path longer than about 100 bytes fails to bind with an opaque error; the bind error now names the path and the limit, and the deployment guide must keep socket paths short. (4) `anet run` showed a thinking model's `<think>` text; the command now asks the chat template not to think unless `--think` is given. Evidence of the run: the engineer's import over the socket produced `qwen3 v1 site 484 MB`, a 80-token answer took 8.9 s including the model load on four threads, and `status` showed 1636 MB reserved of 4096 MB.
- 2026-11-06: specs/0023 extends SRV-10 (the chat route reads `tools`, `tool_choice`, `parallel_tool_calls`, and tool fields of messages, VEN-12), adds `embed`, `pin` and `unpin` to the `Engine` trait of SRV-20 and a `fresh_context` option to its completions, lists bundles of role `embedding` beside `explanation` in SRV-14's listing (VEN-20), and lets a loaded task pin a model against SRV-16's making of room and SRV-17's keep-alive (VEN-29).
