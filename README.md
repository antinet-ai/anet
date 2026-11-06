# Antinet

Antinet is a self-improving decision layer that runs entirely on a factory's own computers.

## Layout

| Path | What it is |
|---|---|
| `engine/` | The anet engine, a Rust workspace; its crates are in `engine/crates/` |
| `anet-host` | Memory and thread budget, idle scheduling, CPU floor check |
| `anet-trust` | Signed model store, security log, access control |
| `anet-decide` | Decision models on OpenVINO |
| `anet-explain` | Local GGUF chat for explanations |
| `anet-gguf` | GGUF header reader, fuzzed, behind the memory estimate (specs/0022) |
| `anet-grammar`, `anet-grammar-macro` | GBNF grammars and JSON-schema conversion |
| `anet-alarms` | ISA-18.2 alarm records from OPC UA snapshots |
| `anet-sensors` | Sensor-pattern task on TSPulse |
| `anet-pipeline` | The decision loop, from task to recorded advice |
| `anet-records` | Encrypted, pseudonymised decision records |
| `anet-serve` | Local service with OpenAI and Anthropic chat APIs |
| `anet-sign`, `anet-sbom`, `anet-audit`, `anet-access` | Tools for signing, the SBOM, the security log and access |
| `anet-cli` | The `anet` command |
| `anet-test-support` | Shared test fixtures |
| `anet-coverage` | Runs GGUF files through the chat runtime and records whether its guarantees hold (specs/0021); not released |
| `engine/patches/llama-cpp-2` | Patched `llama-cpp-2`, until upstream releases the fix |
| `tools/anet-sensor-export` | Exports the TSPulse scorer to OpenVINO IR |
| `specs/` | One approved spec per change (`specs/README.md`) |
| `security/`, `SECURITY.md` | Threat model and security bug process |
| `TODO.md` | Open work, owed checks and decisions |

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
