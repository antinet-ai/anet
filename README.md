# Antinet

Antinet is infrastructure for industrial and data-sensitive companies to own their intelligence: the models, the data and the compute stay on machines the company controls. Software vendors embed its engine, anet, in their products. It runs open language models and small decision models on ordinary industrial PCs, verifies the signature of every model before loading it, gives every user and program a role, keeps a tamper-evident security log and encrypted, pseudonymised records of every decision, and ships with a bill of materials for every release. A fully offline site is the strictest deployment mode, not the only one.

## Layout

| Path | What it is |
|---|---|
| `engine/` | The anet engine, a Rust workspace; its crates are in `engine/crates/` |
| `anet-host` | Memory and thread budget, idle scheduling, CPU floor check, exact process identity and exit watch |
| `anet-trust` | Signed model store, security log, access control |
| `anet-decide` | Decision models on OpenVINO: IR and ONNX, on the CPU, GPU or NPU a task names |
| `anet-onnx` | Guard that refuses ONNX files with external data before the reader sees them (specs/0024) |
| `anet-explain` | Local GGUF chat runtime: text, images and audio, grammars, JSON-schema answers and tool calls |
| `anet-media` | Image and WAV decoding for the chat runtime, in Rust (specs/0026) |
| `anet-gguf` | GGUF header reader, fuzzed, behind the memory estimate (specs/0022) |
| `anet-grammar`, `anet-grammar-macro` | GBNF grammars and JSON-schema conversion |
| `anet-alarms` | ISA-18.2 alarm records from OPC UA snapshots |
| `anet-sensors` | Sensor-pattern task on TSPulse |
| `anet-pipeline` | The decision loop, from task to recorded advice and its explanation |
| `anet-records` | Encrypted, pseudonymised decision records |
| `anet-serve` | Local service: OpenAI and Anthropic chat APIs, tools, embeddings, tasks, decisions and records; its `anet-worker` binary holds the language models in a separate process when a site asks for it (specs/0028) |
| `anet-sign`, `anet-sbom`, `anet-audit`, `anet-access` | Tools for signing, the SBOM, the security log and access |
| `anet-cli` | The `anet` command: site setup, the service, its install as a capped operating-system service and its signed updates (specs/0053, specs/0054) |
| `anet-test-support` | Shared test fixtures |
| `anet-coverage` | Runs model files through the runtimes and records whether their guarantees hold (specs/0021, 0024); not released |
| `anet-convert` | Quantizes, tokenizes and evaluates GGUF files on the engine's own llama.cpp for the conversion tools (specs/0027); not released |
| `engine/scripts/release.sh` | Builds and signs an engine release on the build machine (specs/0054) |
| `sdk/python` | `anet`, the Python SDK: the OpenAI SDK and LangChain over the service's socket or pipe, the decision loop and typed decisions (specs/0055) |
| `sdk/node` | `anet`, the Node SDK: the `openai` client and LangChain.js over the service's socket or pipe, the decision loop and typed decisions (specs/0056) |
| `sdk/dotnet` | `Anet`, the .NET SDK: Microsoft.Extensions.AI's chat and embedding interfaces and the OpenAI client over the service's pipe or socket, the decision loop and typed decisions (specs/0057) |
| `engine/crates/anet-client` | The Rust SDK: chat, streaming, embeddings, the decision loop and typed decisions over the service's socket or pipe; the `anet` command uses it (specs/0059) |
| `engine/crates/anet-client-c`, `sdk/cpp` | The C interface of the Rust SDK (`libanet_client`, `anet_client.h`) and its C++17 wrapper `anet_client.hpp` (specs/0059) |
| `engine/patches/llama-cpp-2` | Patched `llama-cpp-2`, until upstream releases the fix |
| `tools/anet-convert-gguf` | Build-machine tool: Hugging Face checkpoint to GGUF at the engine's llama.cpp commit, with tokenizer and logit parity checks, provenance and signing |
| `tools/anet-convert-decide` | Build-machine tool: Hugging Face classifiers and encoders to IR or ONNX at f32, with parity checks against PyTorch, provenance and signing |
| `tools/anet-sensor-export` | Exports the TSPulse scorer to OpenVINO IR |
| `vision/` | `anet-vision`, the video and vision tier in C++ (camera intake, detection, tracking, the console), imported by specs/0030; since specs/0031 it runs only as a capped worker of `anet serve --vision`, reached through `/v1/vision/api/{route}`, `/v1/vision/media/{path}` and `/v1/vision/events` with `anet-access` roles; since specs/0032 it loads only vendor-signed vision bundles imported with `anet vision import` and made active with `anet vision models activate`, and it stays a development build until specs/0033 hardens it. `vision/scripts/fetch-third-party` fetches its pinned third-party code into `vendor/vision/` |
| `typed/` | `anet-typed`, a Rust runtime for decision models that answer typed questions (yes or no, a choice among options named in the request, a score) with calibrated probabilities, imported by specs/0046 as its own Cargo workspace; a development build that refuses to listen or reach the network without `ANET_TYPED_DEVELOPMENT=1` and is not part of releases until the MVP specs in TODO.md put it behind `anet serve`. `typed/scripts/check-names typed` checks the names |
| `specs/` | One approved spec per change (`specs/README.md`) |
| `security/`, `SECURITY.md` | Threat model and security bug process |
| `TODO.md` | Open work, owed checks and decisions |

## Build

```bash
cd engine
cargo build
```

## Install at a site

From an unpacked signed release, on Linux with systemd:

```bash
sudo ./anet service install
```

It creates the account `anet`, sets up the site in `/var/lib/anet` (asking for the first administrator's name and password, and printing the two keys for the auditor), and starts the capped, sandboxed service. A program reaches it once its account is in the group `anet` and bound with `anet-access`. `sudo anet update <release folder>` installs a newer release and returns to the old one if it does not start; `sudo anet update rollback` goes back one release. The release also carries the C library and its headers (`libanet_client.so`, `anet_client.h`, `anet_client.hpp`); a C or C++ product builds against `/opt/anet/current`, which follows updates and rollbacks:

```bash
g++ -std=c++17 -I/opt/anet/current app.cpp -L/opt/anet/current -lanet_client -Wl,-rpath,/opt/anet/current
```

From Python:

```python
import anet
client = anet.connect()
reply = client.openai().chat.completions.create(model="qwen3", messages=[{"role": "user", "content": "Hello"}])
```

From Node:

```ts
import { connect } from "anet";
const client = connect();
const reply = await client.openai().chat.completions.create({ model: "qwen3", messages: [{ role: "user", content: "Hello" }] });
```

From .NET:

```csharp
await using var client = Anet.AnetClient.Connect();
var reply = await client.ChatClient("qwen3").GetResponseAsync("Hello");
```

From Rust:

```rust
let mut client = anet_client::Client::connect(&anet_client::ConnectOptions::default()).await?;
let reply = client.chat(&anet_client::ChatRequest::new("qwen3", vec![anet_client::Message::user("Hello")])).await?;
```

From C++:

```cpp
auto client = anet::Client::connect();
std::string reply = client.chat(R"({"model":"qwen3","messages":[{"role":"user","content":"Hello"}]})");
```

## Commit messages

Every commit starts with one of four tags, followed by two or three words:

- `add:` new code
- `enhance:` better existing code
- `fix:` a corrected bug
- `remove:` deleted code

Example: `remove: model downloads`
