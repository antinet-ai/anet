# Antinet

Antinet is a self-improving decision layer that runs entirely on a factory's own computers.

## Layout

- `engine/`: the anet engine, a Rust workspace
  - Libraries
    - `crates/anet-host`: what the host machine gives the engine: the memory and thread budget, the idle scheduling class for inference workers and the CPU floor check
    - `crates/anet-trust`: signed model and runtime bundles, verified on import and on every load, kept in a private store; the tamper-evident security log; caller authentication, roles and access rules (Cedar)
    - `crates/anet-decide`: the decision runtime: OpenVINO IR decision models loaded from the store and run on the CPU through a signed OpenVINO runtime bundle
    - `crates/anet-explain`: local GGUF text generation for operator explanations, with streaming chat
    - `crates/anet-grammar` and `crates/anet-grammar-macro`: GBNF grammar construction and JSON-schema conversion, with a compile-time grammar macro
    - `crates/anet-alarms`: alarm records in the ISA-18.2 vocabulary, filled from OPC UA Alarms and Conditions snapshots, with alarm load per operator
    - `crates/anet-sensors`: the sensor-pattern task: one sensor's window judged against its own noise by the exported TSPulse scorer on the decision runtime
    - `crates/anet-pipeline`: the decision loop: a task builds a model's input, the model answers, unsure cases go to a person with an explanation from the explanation model, and everything is recorded
    - `crates/anet-records`: decision, operator action and explanation records, encrypted at rest, chained, pseudonymised and shredded on schedule
    - `crates/anet-test-support`: fixtures the test suites share, such as an access store with a session per role and purpose
    - `crates/anet-serve`: the engine as a local service: an authenticated Unix socket or named pipe, an OpenAI-style chat API over the signed store, model loading under the budget, and site-signed imports
  - Tools
    - `crates/anet-sign`: signs model and runtime bundles, run on the release build machine
    - `crates/anet-sbom`: writes and verifies the signed CycloneDX bill of materials of a release
    - `crates/anet-audit`: the auditor's tool for the security log: create, export and verify
    - `crates/anet-access`: administers the access store: the first SecurityAdmin, principals, roles, passwords, program keys and site policies
    - `crates/anet-cli`: the `anet` command: `serve` runs the service, `run` chats with a model, `list`, `status` and `import` talk to it over the socket
  - `patches/llama-cpp-2`: a copy of the `llama-cpp-2` crate with `load_from_file_ptr`, kept until the upstream change is released
- `tools/anet-sensor-export`: Python export of the TSPulse scorer to OpenVINO IR, checked against the vendor's model, with a provenance file
- `specs/`: one specification per change, written and approved before its code (see `specs/README.md`)
- `TODO.md`: open work, checks not yet run and decisions still needed

## Build

```bash
cd engine
cargo build
```

## Commit messages

Every commit starts with one of four tags, followed by two or three words:

- `add:` new code
- `enhance:` better existing code
- `fix:` a corrected bug
- `remove:` deleted code

Example: `remove: model downloads`
