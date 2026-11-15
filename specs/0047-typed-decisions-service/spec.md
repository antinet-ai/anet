# 0047 Typed decisions on the service

| Field | Value |
|---|---|
| Status | Approved |
| Implements | MVP items 2 and 3 in TODO.md: `anet-typed`'s decision models served by `anet serve` with its login, roles, limits and decision records, from signed bundles, each model in a runner process behind a private channel. AGENTS.md section 2 (authenticate every caller, roles, verify every model, local ports only, caps), section 3 (log every decision with model version and confidence; the operator decides) |
| Affects | New engine crate `anet-worker-channel` (the private channel and packet framing, moved out of `anet-serve`); `anet-serve` (`worker/transport.rs` and `worker/protocol.rs` framing moved to the new crate; new `typed/` module: catalogue, runner supervisor, routes; `api/mod.rs` routes; `errors.rs`); `anet-trust` (`typed.rs`: the typed bundle check; the site anchor's roles; the two typed settings); `anet-records` (`Answer` as a label); `anet-pipeline`, `anet-sensors`, `anet-serve` vision decisions (their answers as labels); `anet-cli` (`serve --typed-runner`, `typed import`, `typed load`, `typed unload`, `typed list`); `typed/crates/anet-typed-runner` (`runner --channel`, loading from verified buffers); `typed/crates/anet-typed-api` (HTTP client behind a feature); `typed/crates/anet-typed-decision` (answers from raw scores, shared by the daemon and the service); `engine/deny.toml`; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("Yes, start it", after "Just do it. Just do what I tell you to do.") |

## Problem and outcome

Specs/0046 brought `anet-typed` in, but as imported it is a separate daemon that pulls unsigned models over the network, listens with no login, keeps no records and runs each model behind an unauthenticated port on localhost. A vendor cannot ship that, and a site cannot audit it. The engine already has everything the decisions need around them: signed bundles, sessions and roles, budgets, worker processes on private channels, and encrypted decision records.

The outcome: a site imports a typed decision model as a signed bundle (`anet typed import <dir> --name largha:v1 --version 1`), an engineer loads it, and a product calls `POST /v1/systemone` on `anet serve` with its session token in `Authorization: Bearer`, exactly as the existing SDKs for this request format do. The service checks the session, validates the questions with the imported validator, sends the request to the model's runner over a private channel, calibrates the scores, records every answer as a decision, and answers in the same wire format. Measured by: a real model imported, loaded and decided through the stock `anet serve` on this machine, with its decisions read back from the records and the runner reachable from no other process.

## Intent

Put the imported runtime behind the service's existing controls, reusing its worker channel, its sessions and its records, and keep the runtime itself unchanged except where it must speak that channel.

## Context

Each fact says where it comes from. All were checked on 2026-11-16.

- Read from our code: the imported daemon resolves a model, validates and limits the questions, starts one runner process per model, sends `{state, questions}` and receives raw option scores (`{questions:[{logits, act_logits}], input_tokens, state_tokens, state_truncated}`), then calibrates them into answers (`typed/crates/anet-typed-server/src/service.rs`). The runner prints its port and serves HTTP on `127.0.0.1` with no authentication (`anet-typed-runner/src/server.rs`).
- Read from our code: the question schema, validation, calibration and answer shapes are in `anet-typed-decision` (serde, indexmap, thiserror only) and `anet-typed-api`, whose only network dependency is the HTTP client module.
- Read from our code: the runner's ONNX engines load a graph, its weight files, `tokenizer.json`, `decision.json` and `calibration.json` from a model directory; GGUF families need llama.cpp's libraries and MLX families an Apple GPU build.
- Read from source: the ONNX Runtime binding the runner uses loads a graph from memory (`commit_from_memory`) and a graph's external weight files from memory buffers (`with_external_initializer_file_in_memory`).
- Read from our code: `anet-serve`'s worker (specs/0028) talks to its child over a Unix socket pair or anonymous pipes with length-prefixed packets and hands verified files over as descriptors (Linux, sealed copies), duplicated handles (Windows) or verified paths (macOS); the vision worker (specs/0031) uses the same channel. Both modules are private to `anet-serve`.
- Read from our code: the service authenticates `Authorization: Bearer` and `x-api-key`; access decisions name an action and a resource, and `Decide` and `ActOnDecision` are already defined on tasks; the site anchor signs exactly the roles `explanation` and `embedding` (specs/0032, VMT-1); vision decisions are recorded straight through `DecisionRecords::record_decision`.
- Read from our code: `anet_records::Answer` is `{is_real, urgency, assignee}`; a typed answer is a label (a choice, a score level, yes or no) with a probability, so the answer becomes a label with attributes, as the work set aside from specs/0045 already did.

## Scope

In: the typed bundle; import by the site; the runner's channel mode; the service's catalogue, load, unload and decide; the wire-compatible routes and a native route that returns decision ids; records and operator actions; the shared channel crate; the label answer; the CLI; the threat model.

Out, each in TODO.md: GGUF and MLX families (MVP item 4 brings llama.cpp from a signed package); router models; models baked with questions (a request must bring its questions); ONNX Runtime from a signed runtime package instead of the runner's build (MVP item 4); vendor-signed typed bundles through a route (a vendor's bundle stored by `anet-sign` and imported from a directory works, a route for it does not exist yet); explanations of typed answers; the Windows run, which goes to TODO.md under "Not yet verified".

## Requirements

| ID | Requirement |
|---|---|
| TSV-1 | A typed bundle SHALL have role `typed-decision`, kind base, entry `typed-model.json` and the files that entry lists. The entry SHALL hold, with unknown fields refused: `format_version` 1; `name` (1 to 128 bytes of lowercase letters, digits, `.`, `_`, `-`, with at most one `:`); `engine` `onnx`; `graph` (a listed `.onnx` file); `weights` (listed files the graph reads as external data, possibly none); `tokenizer`, `decision` and, optionally, `calibration` (listed files); `description`. `anet-trust` SHALL check it on import and on every verification, and IF any field is missing, unknown or names an unlisted file, THEN the bundle SHALL be refused naming the field. |
| TSV-2 | The site anchor SHALL sign exactly the roles `explanation`, `embedding` and `typed-decision`. Replaces the site anchor's role list of specs/0032 VMT-1. |
| TSV-3 | `anet typed import <dir> --name <name> --version <v>` SHALL send the directory's `.onnx`, weight, `tokenizer.json`, `decision.json` and `calibration.json` files over the connection to `POST /v1/typed/import` under `ImportBundle` on `Engine`; the service SHALL stage them in a private directory, write `typed-model.json`, sign the bundle with the site key, import it and answer its digest. IF the body exceeds the new site setting `typed_max_import_bytes` (default 4 GiB, at most 16 GiB), or a file name is not one of those kinds, THEN 400 naming it; the service SHALL NOT read any path the caller names. |
| TSV-4 | `GET /v1/typed/models` SHALL list, under `ReadModels`, each typed model name with the highest version of its bundles, its digest, its description and whether it is loaded. |
| TSV-5 | WHEN `POST /v1/typed/models/{name}/load` is called under `LoadModel` on `Engine`, the service SHALL reserve the model's memory in the engine budget (the sum of its graph and weight sizes times 1.5 plus 256 MiB, or the new site setting `typed_model_allowance_bytes` when it is larger; default 0), verify the bundle, start the runner executable given by `anet serve --typed-runner <path>` with the private channel as its only input, hand it the verified files, and wait for it to report the model loaded; IF any step fails, THEN the reservation SHALL be released and the error answered. `POST .../unload` under `UnloadModel` SHALL stop the runner and release the reservation. Loads and unloads SHALL be recorded in the security log with the model digest. |
| TSV-6 | The runner SHALL be started with no arguments other than `runner --channel`, an environment of its library path and threads only, and standard input as one end of a socket pair (Unix) or anonymous pipes (Windows); it SHALL open no listener and no outbound connection, and load the graph and its weights from the handed files through memory buffers. |
| TSV-7 | `POST /v1/systemone` and `POST /v1/decisions` SHALL take `{model, state, questions}` with the imported validator's limits and answer exactly `{model, answers, usage}` in the imported wire shapes, under `Decide` on the resource task `typed:<name>`; they SHALL add the header `x-anet-decisions` listing `<question id>=<decision id>` for every answer. `POST /v1/typed/decide` SHALL take the same body and answer the same fields plus `decisions` (question id to decision id) and `state_truncated`. |
| TSV-8 | IF the model is not loaded, THEN 409 `model_not_loaded`; IF the service runs without records, THEN 503 `no_records` before the runner is called; IF the request would drop part of `state` on `/v1/systemone` or `/v1/decisions`, THEN 422 `STATE_TRUNCATED` as the imported API answers; IF the runner fails or exits, THEN 503 naming the model, and the next request SHALL start the runner again from a fresh verification. Every refusal SHALL use the imported error body (`error`, `code`, `detail`). |
| TSV-9 | Each answer SHALL be recorded as a decision before the response: task `typed:<name>`, reference `<request id>/<question id>`, input digest the SHA-256 of the canonical JSON of `{state, question}`, the model bundle's digest and version, the runner executable's digest as the runtime digest, answer label the chosen option (`choice`), the most probable level (`score`) or `true`/`false` (`noul`, `true` when the probability is at least 0.5), the confidence of the wire shape (for `noul`, the larger of p and 1 − p), no threshold, and not sent to a person. |
| TSV-10 | `POST /v1/typed/decisions/{id}/actions` with `confirm`, `dismiss` or `reassign` SHALL record the operator's action under `ActOnDecision` on `typed:<name>`, as specs/0023 does for tasks. |
| TSV-11 | One decision SHALL run at a time per model, queued up to the site's `max_queue` and refused 429 beyond it, inside the session's in-flight limit. |
| TSV-12 | `anet_records::Answer` SHALL be `{label, attributes, assignee}`, checked on every write (a label of 1 to 128 bytes, at most 16 attributes of short text); the sensor task SHALL answer `real` or `not-real` with attribute `urgency`, the vision decisions the category as the label, and the explainer SHALL name the label and attributes. |
| TSV-13 | The channel and packet framing SHALL live in `anet-worker-channel`, used by `anet-serve`'s worker and by the runner; the language-model worker's tests SHALL pass unchanged. |
| TSV-14 | `anet-typed-api`'s HTTP client SHALL sit behind a `client` feature, on in the typed workspace, off for the engine; the engine SHALL build with `deny.toml` unchanged in its bans. |
| TSV-15 | `security/threat-model.md` SHALL list the typed routes, the import route and the runner channel as ways in, and the runner as a trust boundary. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TSV-1 | `anet-trust` unit tests: a valid entry; each missing, unknown and unlisted field refused. | Not yet run. |
| TSV-2 | The site anchor test reads the three roles. | Not yet run. |
| TSV-3 | Service test: an import over the connection, a refused file kind, an oversized body; the stored bundle verifies. | Not yet run. |
| TSV-4 to TSV-11 | Service tests with a stub runner (a test binary speaking the channel) for every route and refusal; one run on a real model end to end through the CLI and `anet serve`. | Not yet run. |
| TSV-6 | `lsof` on the running runner shows no TCP or UDP socket; the runner's channel test. | Not yet run. |
| TSV-12 | The records, pipeline, sensor, explainer and vision tests on the label answer. | Not yet run. |
| TSV-13 | `cargo test -p anet-serve` worker tests and `cargo test --workspace`, since a crate is added. | Not yet run. |
| TSV-14 | `cargo tree -p anet-serve` shows no HTTP client crate; `cargo deny check` result. | Not yet run. |
| TSV-15 | The threat model's diff. | Not yet run. |

## Design

**The runner is the worker.** The imported runner already holds one model per process, which is the property specs/0028 wanted. It gains a `--channel` mode that reads packets from its standard input instead of serving HTTP, so the HTTP mode stays for the development build and the service never opens a port. The framing comes from `anet-worker-channel`, moved out of `anet-serve` without change, so both sides of the channel are one implementation.

**Verified buffers.** The service hands the runner the bundle's files as it hands the language-model worker its model: sealed descriptors on Linux, duplicated handles on Windows, the verified path on macOS. The runner maps them and gives ONNX Runtime the graph and its weight files as memory buffers, so a graph with external data loads from the verified copies and never by a path a file name resolves.

**The service does what the daemon did.** Validation, limits, calibration and the wire shapes are the imported crates' own code, linked into the service; the function that turns raw scores into answers moves into `anet-typed-decision` so the daemon and the service share it.

**Records as labels.** Every answer becomes a decision record with a label and its confidence, so a typed decision is logged like any other and an operator can confirm, dismiss or reassign it. The wire response has no field for the record ids, so they go in a header on the compatible routes and in the body of the native route.

**Alternatives considered.** *Run the imported daemon as the worker.* Rejected: it brings its own listener, store and pulls. *Link ONNX Runtime into `anet-worker`.* Rejected for now: its build downloads ONNX Runtime, which the engine's build may not; MVP item 4 brings the runtime as a signed package. *A new access action for typed decisions.* Rejected: `Decide` and `ActOnDecision` on a task resource already mean this.

**Trade-offs.** A model must be loaded before its first decision, so the first request after a start needs an engineer's load. One decision runs at a time per model, which keeps the thread budget and the answer order simple.

## Risks and open questions

1. The runner is still built with ONNX Runtime downloaded at build time, so the release stays without typed decisions until MVP item 4.
2. The memory factor of TSV-5 is a first bound; the runner's measured peak on the real model is recorded and the factor corrected if it is exceeded.

## Status log

- 2026-11-16: Drafted and approved by Ibrahim Rayamah by delegation ("Yes, start it", after "Just do it. Just do what I tell you to do."). Combines MVP items 2 and 3 of TODO.md, since a model served by the service must already be a signed bundle.
