# The anet engine

anet is a Rust workspace in [`engine/`](../engine/); its crates are in `engine/crates/`.

## Host and trust

| Crate | What it does |
|---|---|
| `anet-host` | Memory and thread budget, idle scheduling, CPU floor check, exact process identity and exit watch |
| `anet-trust` | Signed model store, security log, access control |
| `anet-records` | Encrypted, pseudonymised decision records |

## Model runtimes

| Crate | What it does |
|---|---|
| `anet-explain` | Local GGUF chat runtime: text, images and audio, grammars, JSON-schema answers and tool calls |
| `anet-engine` | Scheduling of requests onto a model's steps, the prefix cache and drafted tokens |
| `anet-media` | Image and WAV decoding for the chat runtime, in Rust (specs/0026) |
| `anet-gguf` | GGUF header reader, fuzzed, behind the memory estimate (specs/0022) |
| `anet-decide` | Decision models: IR and ONNX on OpenVINO, on the CPU, GPU or NPU a task names, and tree ensembles on the engine's tree library, on the CPU (specs/0081) |
| `anet-onnx` | Guard that refuses ONNX files with external data before the reader sees them (specs/0024) |
| `anet-trees` | Tree-ensemble models on the CPU: builds the engine's tree library (`engine/trees`), reads a `.trees` file from memory through a bounded reader, checks it and predicts (specs/0081) |

`engine/patches/llama-cpp-2` is a patched `llama-cpp-2`, kept until upstream releases the fix.

`engine/patches/llama-cpp-sys-2` is the source of the language-model runtime the engine builds, release 0.1.154 of `llama-cpp-sys-2` with the expert multiply of specs/0130; `git log -- engine/patches/llama-cpp-sys-2` shows every change since the unchanged copy.

## Decision loop and workloads

| Crate | What it does |
|---|---|
| `anet-pipeline` | The decision loop, from task to recorded advice and its explanation |
| `anet-alarms` | ISA-18.2 alarm records from OPC UA snapshots |
| `anet-sensors` | Sensor-pattern task on TSPulse |

## Service, command and client

| Crate | What it does |
|---|---|
| `anet-serve` | Local service: OpenAI and Anthropic chat APIs, tools, embeddings, tasks, decisions and records; its `anet-worker` binary holds the language models in a separate process when a site asks for it (specs/0028) |
| `anet-cli` | The `anet` command: site setup, the service, its install as a capped operating-system service and its signed updates (specs/0053, specs/0054) |
| `anet-worker-channel` | The private channel between the service and its workers: the language-model worker and the typed-decision runner (specs/0028, specs/0047) |
| `anet-client`, `anet-client-c` | The Rust SDK and its C interface; see [sdks.md](sdks.md) |

A model stays loaded for two hours after its last request (`serve.keep_alive_seconds`, 7200 on a new site; specs/0138), so a pause in work does not cost a reload. A request for another model still unloads an idle one when the loaded limit is reached. A ConfigureAdmin changes the value with `PUT /v1/settings`; a request may set its own `keep_alive`. When a chat model unloads, the conversations it had stored wait in memory for up to a day (`serve.prefix_park_seconds`, 86400; 0 keeps none; specs/0143), so its next load with the same settings continues them without reading them again; another model's load frees them first.

`anet setup` chooses where a new site's language models run (`serve.device`; specs/0140): a CUDA build that finds a discrete NVIDIA card with a new enough driver starts the site on the GPU, and every other build starts it on the CPU. Setup says which it chose and why, and a ConfigureAdmin changes it with `PUT /v1/settings`. With a thinking budget (`reasoning_effort` or `thinking_budget_tokens`), an answer has at most one thinking block: once the block is closed, or the answer started without one, the model cannot open another.

## Thinking budget

A request can cap how many tokens a reasoning model spends thinking before it answers (specs/0136). When the budget is spent, the engine writes the model's own close marker and the answer continues; a request without a budget is answered as before.

| API | Field | Budget |
|---|---|---|
| Anthropic Messages | `thinking: {"type": "enabled", "budget_tokens": N}` | N tokens |
| Anthropic Messages | `thinking: {"type": "disabled"}` | 0 |
| OpenAI Chat Completions | `thinking_budget_tokens: N` | N tokens |
| OpenAI Chat Completions | `reasoning_effort` | `none` and `minimal` 0, `low` 64, `medium` 256, `high`, `xhigh` and `max` no limit |

A budget is at most the request's `max_tokens`; any other value is refused with 400 naming the field. A worker without the engine's own token choice, such as an NPU card, refuses a budget by name.

## Reasoning apart from the answer

A model's reasoning comes back apart from its answer (specs/0139), for models that think in `<think>` blocks and for models that write channel messages, whose `analysis` channel is reasoning and whose `final` channel is the answer. No marker reaches either part.

| API | Reasoning | Answer |
|---|---|---|
| OpenAI Chat Completions | `message.reasoning_content`, streamed as `delta.reasoning_content` | `message.content`, streamed as `delta.content` |
| Anthropic Messages | a `thinking` block before the text, streamed as `thinking_delta`, without a `signature` | the `text` block |

An earlier answer's reasoning sent back in a request's history (`reasoning_content`, or a `thinking` block) reaches the model's chat template, and an earlier answer whose content still holds the markup is split the same way; markup the engine cannot read is refused with 400. `usage.completion_tokens_details.reasoning_tokens` counts every reasoning token, its markers included. For a model whose chat template reads `reasoning_effort`, the request's `reasoning_effort` sets it: `low` for `none`, `minimal` and `low`, `medium`, and `high` for `high`, `xhigh` and `max`.

## Operator tools

| Crate | What it does |
|---|---|
| `anet-sign` | Signs model bundles on the release build machine |
| `anet-sbom` | Writes and verifies the signed CycloneDX bill of materials of a release (specs/0006) |
| `anet-audit` | Creates, exports and verifies the security log |
| `anet-access` | Administers the access store: the first SecurityAdmin, principals, roles, passwords, program keys and site policies (specs/0014) |

## Not released

| Crate | What it does |
|---|---|
| `anet-test-support` | Shared test fixtures |
| `anet-coverage` | Runs model files through the runtimes and records whether their guarantees hold (specs/0021, 0024) |
| `anet-convert` | Quantizes, tokenizes and evaluates GGUF files on the engine's own llama.cpp for the [conversion tools](conversion-tools.md) (specs/0027) |

Every answer that carries text a model wrote, on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/audio/translations` and a decision's explanation, has the header `anet-content-origin: ai-generated` (EU AI Act Article 50(2); specs/0141). A vendor or site that shows such text to people tells them it was written by a model where that is not obvious, and discloses it where it publishes the text to inform the public.
