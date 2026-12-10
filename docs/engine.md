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

## Which runtimes serve today

An import spec that reaches Implemented means the runtime's source is in the tree, renamed and built as that spec says; it does not mean that `anet` starts the runtime, or that the runtime has answered on the hardware it is for.

The table lists every model runtime in `engine/`, and the two that `anet` starts from other folders (`typed/` and `accelerators/`). "Wired" means `anet serve` starts the runtime and answers through it. "Shown" means a model answered through it on that hardware, with the run recorded in the spec named. Each owed check is named by its item in [`TODO.md`](../TODO.md). Checked against the specs, `TODO.md` and the code on 2026-12-10.

| Runtime | Hardware | Imported | Wired into anet | Shown on hardware | Next step |
|---|---|---|---|---|---|
| Language models through llama.cpp (`engine/patches/llama-cpp-sys-2`) | x86-64 and arm64 CPUs | Yes (specs/0063) | Yes: in the service or in `anet-worker` (specs/0028, 0063) | Yes: the x86-64 floor machine (specs/0134, 0136), macOS arm64, Linux arm64 (specs/0142) | The floor checks in "Floor box checks owed by specs marked Implemented on 2026-12-10" |
| The same, CUDA and Vulkan builds | NVIDIA workstation GPU | Yes (specs/0085) | Yes: the `cuda` build, `serve.device` `gpu` (specs/0085, 0106, 0140) | Yes: a GTX 1650 on Windows (specs/0085) and under WSL2 Linux (specs/0140) | A signed CUDA release built and installed: "Wave-1 hardware checks owed (2026-11-25)" |
| The same, CUDA build | NVIDIA data-center GPU | Yes (specs/0085) | Yes, the same build | No | A run on a data-center GPU: "NVIDIA GPUs and data-center GPUs" |
| The same, CUDA builds for JetPack 6 and 7.2 | Jetson Orin and Thor | Yes (specs/0102) | Yes: the arm64 CUDA builds (specs/0102, 0106) | No: never run on a Jetson | The arm64 CUDA 13 rebuild and runs on Orin and Thor: "Wave-1 hardware checks owed (2026-11-25)" |
| Thor language-model runtime on TensorRT (`engine/edge-llm`) | Jetson Thor | Source only: specs/0109 is Implemented, but the full build and its unit tests have not run (TEL-4, TEL-5) | No: there is no worker, and nothing in `anet` starts it | No | The full build and unit tests on a Thor ("Wave-1 hardware checks owed (2026-11-25)"), then a spec for its worker with signed plans ("Jetson Orin Nano, Orin NX, AGX Orin and Thor") |
| Multi-user rack runtime (`engine/rack-llm`) | NVIDIA workstation and data-center GPUs | Source only: specs/0110 stays Approved, with the wheel build and the Linux tests owed | No: there is no worker, and nothing in `anet` starts it | No | "Rack language-model runtime (specs/0110), owed 2026-11-25", then a spec for its worker and a GPU run |
| Intel language-model runtime (`engine/lm`) | Intel CPU, iGPU and Arc | Yes (specs/0083) | Yes: `anet serve --lm-worker` runs `anet-lm-worker` (specs/0100) | CPU only, on Linux arm64 in Docker (specs/0100 ILM-5, ILM-6); no x86-64 answer and no Intel GPU | "Intel iGPU, Arc and Core Ultra NPU" and "Intel and AMD language workers (specs/0107, specs/0108)" |
| The same, with NPU blobs, tools, schemas and counts | Intel Core Ultra NPU | Yes (specs/0083) | Code written: specs/0108 stays Approved, with its Linux service tests, the real worker and the workspace run owed | No | "Intel and AMD language workers (specs/0107, specs/0108)" |
| AMD NPU language-model runtime (`engine/npu-lm`) | AMD Ryzen AI NPU (XDNA 2) | Yes (specs/0084) | Code written: `anet serve --npu-lm-worker` runs `anet-npu-lm-worker`, but specs/0107 stays Approved, with the library and worker builds and the Linux service tests owed | No: the kernels have not been built from source | "Intel and AMD language workers (specs/0107, specs/0108)" |
| Tree library (`engine/trees`) | x86-64 and arm64 CPUs | Yes (specs/0081, 0089) | Yes: in the service through `anet-decide` (specs/0081) | macOS arm64 (specs/0081); no x86-64 record | A tree record on x86-64: "Runtime status findings (found 2026-12-10)" |
| Decision models on OpenVINO (`anet-decide`, a shipped runtime bundle) | CPU, Intel GPU and Intel NPU | Shipped as a signed runtime bundle, not imported source (specs/0005, 0007) | Yes: in the service, on the device a task names (specs/0025, 0081) | CPU: macOS arm64 and the x86-64 floor machine's suite; no Intel GPU or NPU; the binary-net record on x86-64 is owed (specs/0081 TRE-12) | "Intel iGPU, Arc and Core Ultra NPU" and "Every family on the CPU first (specs/0081)" |
| Typed-decision runner on ONNX Runtime (`typed/`) | CPU and NVIDIA GPU | Shipped as a signed runtime bundle (specs/0047, 0048, 0111) | Yes: `anet serve` starts `anet-typed`, on the GPU when the site's device setting asks (specs/0047, 0111) | CPU: Windows x86-64 and Linux arm64 (specs/0048); no NVIDIA GPU | "Wave-1 hardware checks owed (2026-11-25)" and "Typed models on an x86-64 floor machine (specs/0048, TRF-7)" |
| NPU card runtime (`accelerators/npu-card`, worker crate `anet-npu-card`) | Hailo-8, Hailo-8L and Hailo-10H | Yes (specs/0082, 0093) | Yes: `anet serve --npu-card-worker` runs decision models (specs/0088) and chat, tools, vision and speech (specs/0092 to 0099) | No: never run on a card | "Plug-in accelerators: Hailo-8/8L and Hailo-10H" and "Wave-1 hardware checks owed (2026-11-25)" |

Signed releases ship `anet`, `anet-worker` and `anet-typed` (`engine/scripts/release.sh`). The worker executables `anet-lm-worker`, `anet-npu-lm-worker` and `anet-npu-card` are built by their own scripts and are in no release yet. `vendor/` holds fetched third-party sources and reference copies; git ignores it, and it is not part of the engine. The vision tier and the microcontroller tier have their own pages, [vision.md](vision.md), [micro-esp32s3.md](micro-esp32s3.md) and [micro-stm32f401.md](micro-stm32f401.md).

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
