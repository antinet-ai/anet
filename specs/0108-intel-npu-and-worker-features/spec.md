# 0108 Intel language worker: tools, response formats, counts, media refusal and the NPU

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The items specs/0100 left owed (TODO.md, "Hardware coverage (specs/0080)", item "Intel iGPU, Arc and Core Ultra NPU"): tools, response formats, media and token counts on the Intel language worker, and the Core Ultra NPU through blobs compiled ahead of time; specs/0080 HWC-2 and HWC-5 for the Intel Core Ultra NPU row (LLM-S, LLM-M) |
| Affects | `engine/crates/anet-worker-protocol` (version 8), `engine/crates/anet-lm-worker` (tools, a schema, counts, the NPU load), `engine/crates/anet-npu-card` (refuses the new messages), `engine/crates/anet-explain` (a request's JSON schema for plain runtimes), `engine/crates/anet-serve` (the Intel worker's tools, schemas and counts; `serve.device` `npu`), `engine/crates/anet-trust` (`ServeDevice::Npu`), `tools/anet-convert-lm` (`--npu-platform`), `security/threat-model.md`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-25 ("continue, finish everything left for wave one") |

## Problem and outcome

A plant with a Core Ultra industrial PC can serve a converted language model on its CPU or Arc iGPU through the Intel worker (specs/0100), but an application that calls tools, asks for JSON, or counts a prompt's tokens is refused there, and the NPU in the same package sits idle because the site cannot even name it.

Outcome:
- The chat routes take tools and response formats for a model on the Intel worker and check its answers as they check a GGUF model's.
- The count route answers for it.
- An image sent to it is refused naming the worker and the missing vision part.
- `serve.device` takes `npu`; a model whose bundle carries an NPU blob compiled on the build machine for the site's NPU driver answers there, and a blob made for another driver is refused naming both versions.

## Intent

Give the Intel worker what the engine's own chat routes accept, and run its models on the Core Ultra NPU from blobs compiled on the build machine.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-25:** finish every wave-1 item; checks that need hardware or room not at hand go to TODO.md.
- **Read from source (`anet-serve`, `anet-explain`), 2026-11-25:**
  - The API turns a request's tools into a JSON schema of the engine's tool answer (`{"response": …}` or `{"tool_calls": […]}`, `api/tools.rs`) and a response format into a JSON schema (`api/bounds.rs`); both reach the model as the grammar step of its sampler, and the API checks the answer against the request's tools.
  - A grammar written in the engine's grammar language (`SamplerConfig::grammar`, Lark) has no JSON schema.
  - The card's chat model refuses the grammar step (the card reads tool calls in the model's own format, specs/0095) and refuses counts.
- **Read from source (`engine/lm`, tag 2026.4.1.0), 2026-11-25:**
  - `GenerationConfig::structured_output_config` takes a JSON schema, compiled by the runtime's grammar library (`xgrammar_backend.cpp`, `Grammar::FromJSONSchema`).
  - `Tokenizer::apply_chat_template(history, add_generation_prompt, template, tools, extra_context)` renders tools through the model's own template.
  - A vision-language pipeline is built from its models in memory plus a folder holding `config.json` (`VLMPipeline(models_map, tokenizer, config_dir_path, …)`), from the exporter's `openvino_vision_embeddings_model` and siblings; the converter of specs/0100 exports text generation only.
  - On the NPU the pipeline compiles the model through the NPU plugin's language-model path (`NPU_USE_NPUW`, `NPUW_LLM`, the batch and sequence axes of the key-value cache, `NPUW_LLM_MAX_PROMPT_LEN`, `NPUW_LLM_MIN_RESPONSE_LEN`, `utils.cpp` `update_npu_config`), or imports a compiled blob from the path in `BLOB_PATH` (`import_npu_model`, by `std::ifstream`); the string-and-tensor pipeline constructor takes `BLOB_PATH` for `NPU`.
- **Read from the OpenVINO 2026.4.1 archives, 2026-11-25:** the Linux x86-64 archive carries the NPU plugin and its compiler library (`libopenvino_intel_npu_compiler.so`); the compiler names the platforms `NPU3720`, `NPU4000`, `NPU5010`, `NPU5020` and `NPU6010`; the NPU properties include `NPU_COMPILER_TYPE` (`PLUGIN`, `DRIVER`, `PREFER_PLUGIN`), `NPU_PLATFORM`, and the read-only `NPU_DRIVER_VERSION` and `NPU_COMPILER_VERSION`.
- **Cited (docs.openvino.ai, 2026 NPU device and GenAI-on-NPU pages), 2026-11-25:** offline compilation needs `NPU_PLATFORM` set; with `NPU_COMPILER_TYPE` `PLUGIN` the blob may fail to run on drivers the compiler does not match; `EXPORT_BLOB` with `BLOB_PATH` writes a blob, `CACHE_MODE` `OPTIMIZE_SIZE` (the default) writes it without weights, and importing a weightless blob needs `WEIGHTS_PATH` or the model; the prompt is static up to `MAX_PROMPT_LEN` (default 1024) and the answer at least `MIN_RESPONSE_LEN` (default 128).
- **Measured, 2026-11-25:** the smallest vision-language checkpoint the runtime supports without remote code is Qwen2-VL-2B (4.4 GB of weights, about as much again as IR); this Mac has 12 GB free.

## Scope

In scope:
- Worker protocol version 8: a JSON schema on a generation, a count message, the site's context size on a load.
- Tools and response formats (JSON object, JSON schema) on the Intel worker, constrained by the runtime's grammar library.
- Token counts on the Intel worker.
- The refusal of images on a model without a vision part, naming the worker and the part.
- `serve.device` `npu`, the converter's NPU blob with its provenance, the worker's NPU load from the sealed copies, and the driver check.

Out of scope:
- Vision-language models on the Intel worker: the converter would need to export them and no supported checkpoint fits this Mac's disk with its IR (Context); every image is refused naming the missing vision part until that spec.
- Grammars in the engine's grammar language on the Intel worker (refused naming the worker: the runtime's grammar library reads another language).
- Tools, schemas and counts on the card and on the AMD NPU worker (unchanged: refused naming them).
- Runs on a Core Ultra NPU (none here).

## Requirements

| ID | Requirement |
|---|---|
| INP-1 | `anet-worker-protocol` SHALL be version 8: a generation SHALL carry an optional JSON schema its answer must match, a load of a model's files SHALL carry the site's context size, and a count message SHALL ask for the prompt's tokens without generating, answered by the prompt's count. The card worker SHALL refuse a count and a schema naming itself. |
| INP-2 | WHEN a chat request with tools reaches a model on the Intel worker, the service SHALL send the tool messages, the tool definitions and the tool answer schema, and the worker SHALL render the tools through the model's chat template and constrain the answer to the schema, so the API checks the answer against the request's tools as it does a GGUF model's. |
| INP-3 | WHEN a request with a JSON object or JSON schema response format reaches a model on the Intel worker, the worker SHALL constrain the answer to that schema. IF the request's grammar has no JSON schema, or the runtime's grammar library cannot compile the schema, THEN the request SHALL be refused naming the Intel worker. |
| INP-4 | WHEN a count reaches a model on the Intel worker, the worker SHALL answer the token count of the prompt its chat template renders, tools included, without generating. |
| INP-5 | IF a request with images or audio reaches a model on the Intel worker whose bundle has no vision part, THEN it SHALL be refused naming the Intel worker and the missing vision part, before the worker is asked. |
| INP-6 | The site's `serve.device` SHALL take `npu`, read and written in lower case. WHILE it is `npu`, a model the engine runs itself (GGUF) SHALL be refused naming the setting, and a model on the Intel worker SHALL load on the device `NPU`. |
| INP-7 | `tools/anet-convert-lm … --npu-platform <platform> --npu-driver-version <version>` SHALL compile the converted model for the NPU on the build machine with the NPU plugin's own compiler (`NPU_COMPILER_TYPE` `PLUGIN`, `NPU_PLATFORM`), as the runtime's NPU language-model path compiles it (its properties, the key-value cache axes read from the model, `--npu-max-prompt` default 1024, `--npu-min-response` default 128), export the blob without weights as `npu_model.blob`, and write `npu_model.json` with the platform, the driver version it is made for, the OpenVINO version, the compiler version, the prompt and answer lengths and the blob's SHA-256. IF the platform is not one the compiler names, THEN it SHALL stop naming the ones it does. |
| INP-8 | WHERE the device is `NPU`, the worker SHALL require `npu_model.blob` and `npu_model.json` among the bundle's files, SHALL read the site's NPU driver version from the runtime, and IF it differs from the one `npu_model.json` records, THEN SHALL refuse the load naming both versions. It SHALL import the blob from its sealed copy, with the model and its weights from the sealed copies, and SHALL open no file by path but the sealed copies' `/proc/self/fd` names. |
| INP-9 | `security/threat-model.md` SHALL record the NPU blob as code compiled on the build machine, signed in the bundle, and checked against the site's driver, and the new messages; the workspace tests SHALL run with every test setting. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| INP-1 | Protocol round trips; the card worker's unit tests. | 2026-11-25: `anet-worker-protocol` round trips passed (version 8, the schema, the count and the context); clippy `-D warnings` clean for it and `anet-npu-card` on Linux arm64. The card worker's unit tests of the two refusals: owed (TODO.md). |
| INP-2 | Service tests with the stub worker (the schema and tools sent, the answer checked); the real worker on Linux arm64 answering a tool call from the converted Qwen3-0.6B. | Owed (TODO.md): the stub tests of `tests/intel_chat.rs` run only on Linux and Docker returned a 500; the `chat_request.rs` unit tests stopped when free disk fell below 6 GB; the real worker is not rebuilt. |
| INP-3 | Stub tests: a schema sent, a Lark grammar refused; the real worker answering JSON that matches a schema. | 2026-11-25, macOS arm64: `anet-explain` 106 of 106 unit tests passed with the test models set (the `sampler_config` tests of a grammar's JSON schema among them), and its `vision` (2) and `log_hygiene` (1) tests. The stub tests and the real worker: owed (TODO.md). |
| INP-4 | Stub test; the real worker's count equal to the prompt count of an answer to the same request. | Owed (TODO.md). |
| INP-5 | Stub test of the refusal. | Owed (TODO.md): `tests/intel_chat.rs` on Linux. |
| INP-6 | `anet-trust` settings tests; a GGUF load refused on `npu`; the routing's unit tests. | 2026-11-25: the `anet-trust` `ServeDevice` settings test passed; on macOS arm64 `a_gguf_model_on_the_npu_setting_is_refused_naming_it` (`anet-serve` `tests/model.rs`) passed outside the sandbox, which refuses binding the socket; the `lm_worker` routing tests 3 of 3. |
| INP-7 | Converter tests (platform refused, provenance written); a blob compiled offline for `NPU4000` on Linux x86-64. | 2026-11-25, macOS arm64: `uv run --locked pytest` 23 of 23 passed (an unknown platform refused naming the five, before converting; platform and driver given together; the compile properties; the cache axes read from a model with a ReadValue as the runtime reads them; the provenance written). The offline blob compile: owed (TODO.md). |
| INP-8 | Unit tests of the file selection and the driver check; an NPU answer is owed on a Core Ultra machine. | 2026-11-25, macOS arm64: the `anet-lm-worker` tests of the NPU file selection (both files required), the provenance and the driver check (both versions named) passed. The NPU answer: owed (TODO.md). |
| INP-9 | Review; `cargo test --workspace`. | 2026-11-25, review: `security/threat-model.md` section "Language models on the Intel worker" records the blob, its provenance and driver check, and the new messages. `cargo test --workspace`: owed (TODO.md). |

## Design

**The engine's schema, the runtime's grammar library.** The API already reduces tools and response formats to one JSON schema and checks the answer against the request; the Intel runtime constrains decoding to a JSON schema. Sending the schema keeps one checker (the API's) and one answer format for every backend. The schema is compiled by a different library than the engine's, so a schema one accepts and the other refuses is refused naming the worker, never ignored. The answer is constrained from its first token, so a model's thinking block cannot precede it.

**Counts in the worker.** Only the worker holds the model's template and tokenizer, so it answers the count; nothing is generated.

**Images refused until a converter exports vision-language models.** The pipeline for them needs a folder for its configuration and the converter needs a second export route; both wait for a spec with a supported checkpoint on a machine with room (Context).

**The NPU blob.** The NPU needs static shapes and a compiled blob per driver. Compiling on the build machine keeps vendor compilers off sites (AGENTS.md). The blob is weightless: the bundle already carries the IR's weights, so the blob adds only the compiled schedule; the import reads the weights from the sealed copy. The runtime imports a language-model blob only from a path (`BLOB_PATH`, `WEIGHTS_PATH`), so the worker names the sealed copies by `/proc/self/fd/<n>`, the same guarantee as specs/0107 NAB-4. The driver check is exact: the plugin compiler's blobs are not promised to run on other drivers (Context), so a site whose driver changes needs a blob compiled for it.

**Alternatives considered:**
- *Import the blob from memory (`Core::import_model(Tensor)`) and build the pipeline from the infer request.* Rejected: that constructor leaves the sampler without the tokenizer, so schemas and stop strings would fail on the NPU only.
- *Compile on the site's NPU at load.* Rejected: a vendor compiler on the site.
- *Parse tool calls in each model's own format, as the card does.* Rejected: the Intel runtime ships no parser for the engine's tool answer, and constraining to the schema needs none.

**Reversible:** the schema and count are optional parts of the protocol; the NPU route is taken only with `serve.device` `npu`.

## Risks and open questions

- **No NPU here:** the blob is compiled offline; whether it runs on a given driver is owed to a Core Ultra machine.
- **Two grammar libraries:** a schema both accept may still be enforced with different whitespace; the API's checker is the judge.

## Status log

- 2026-11-25: Drafted and approved by Ibrahim Rayamah's instruction of that day.
- 2026-11-25: Code written; evidence filled from the checks run. Stays Approved: the stub-worker tests, the `anet-serve` unit tests, the real worker and the workspace run can run here once Docker and the disk allow, and are owed in TODO.md with the NPU checks.
