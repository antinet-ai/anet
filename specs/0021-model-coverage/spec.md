# 0021 Model coverage, proven by tests

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | TODO.md first priority 1 of 2026-11-05: "supported" means "tested" for the language-model families the chat runtime claims to run; AGENTS.md section 3 (document what each model is for, what it cannot do and its accuracy at each factory) at the platform level, where what is documented is whether a model runs correctly on the runtime at all; section 1 (keep evidence) |
| Affects | New tool crate `anet-coverage` (not released); `anet-explain` (`llm.rs`: read-only accessors on `Model` for metadata, token ids and control tokens); `engine/Cargo.toml`; `specs/0021-model-coverage/results/` where every run's record lives |
| Approved by | Ibrahim Rayamah, 2026-11-06, by the instruction to continue the first priorities, with the choices delegated under the strictest-verifiable rule; the model files to download are listed in the status log and wait for his approval, since they need the internet and disk the machine does not have spare |

## Problem and outcome

A vendor asks which models Antinet runs. The honest answer today is "Qwen3 0.6B, the one the tests use", although the chat runtime is built on llama.cpp and a model's own chat template, so most GGUF models should run. "Should" is not something a vendor can put in an installation plan, and a model whose template renders a control token where the runtime does not expect one, or whose tokenizer adds a second BOS, or whose grammar-constrained answers come out empty, fails in front of an operator, not in a test.

The outcome: a tool that takes any set of GGUF files, puts each through the same path a site's model takes (signed bundle, verified load under a budget, the model's own template, the control-token refusal, one BOS, a greedy answer, a JSON-schema answer, memory and speed), and writes a record per model that says pass or fail per check with the numbers. The records of every family the hardware floor can hold are committed with this spec, so the supported list is a list of records.

## Intent

Every claim that a model family runs on the runtime is backed by a committed record of that model passing the same checks, produced by one tool a vendor can run on its own models.

## Context

Read from our code on 2026-11-06 unless marked otherwise.

- `anet-explain` loads any GGUF through `get_model` (specs/0012), picks the template from the model's metadata (`select_template`, `template.rs`), tokenizes with `AddBos::Always` and drops a doubled leading BOS (specs/0018, CTL-6), refuses a conversation whose content changes the control tokens (CTL-1), gives generated control tokens empty text (CTL-7), and takes a response cap and a sampler with an optional GBNF grammar. `anet-grammar` converts a JSON schema to GBNF and validates JSON against a schema with `jsonschema` 0.41.0.
- `Model` exposes `max_ctx`, `digest`, `version` and the budget; the `LlamaModel` behind it is crate-private, so a tool cannot read the architecture, the parameter count, the BOS token or the control tokens without new accessors. `llama-cpp-2` 0.1.154 offers `meta_val_str`, `n_params`, `size`, `n_vocab`, `token_bos`, `token_attr` and `token_to_piece`.
- `anet_host::private_memory_bytes` reads the process's private memory on Linux, macOS and Windows; the budget's `reserved_bytes` says what the engine reserved for the model and the context.
- specs/0017 REV-7: a spec that adds a crate records a `cargo test --workspace` run with every test setting in place before it is marked Implemented; REV-9: a crate not shipped says `[package.metadata.anet] release = false`.
- Measured on 2026-11-06: the machine has about 12 GB of disk free of 460 GB, and the two local GGUF files are the Qwen3 0.6B Q4_K_M chat model (462 MB) and a bge-small embedding model (35 MB).
- Decided 2026-11-02 (memory): the hardware floor is a 4-core x86-64 CPU with AVX2 and 8 GB, of which the engine gets about 2 GB; decided 2026-11-05: Antinet is model-agnostic and no single model is a design target.

### Decisions this spec takes

- **One tool, one path.** `anet-coverage` is a binary that signs, imports and loads each file through the production code, never through test shortcuts, so a vendor runs it on its own build machine against its own models and gets the same record. It is not released (REV-9): it links the test fixtures for the access store.
- **Checks are the runtime's own guarantees.** Each check is a requirement an earlier spec already made; the tool asks whether it holds for this model. New model-specific behaviour is never special-cased in the runtime: a failing model is recorded as failing, and a fix, if any, is a spec of its own.
- **The floor is a check, not a gate.** A model that needs more than the 2 GiB engine budget is still tested with a wider budget, and the record says what it needs, so a vendor with 16 GB machines can use it.
- **Records are committed.** `specs/0021-model-coverage/results/<file stem>.json` per model and `results.md` as the table, regenerated by the tool from the JSON files, so the markdown never drifts from the data.
- **The model files are not committed** (`models/` stays ignored); the record carries each file's SHA-256 and metadata, so a result can be reproduced from the same file.

## Scope

In scope: the tool, the accessors, the checks below, the records for the local files now and for the approved families once downloaded. Out of scope: judging answer quality (a different spec, per application), vision and audio models, embedding models beyond recording that they are not chat models, and any runtime change a failing model would need.

## Requirements

| ID | Requirement |
|---|---|
| COV-1 | The tool SHALL take one or more GGUF files or directories and, for each file, sign it as a base explanation bundle with a key generated for the run, import it into a throwaway store, verify it and load it through `anet_explain::get_model`, the same calls a site's model goes through. |
| COV-2 | For each model the record SHALL carry the file name, size and SHA-256, the architecture, name, file type and quantisation from the metadata, the parameter count, the training context, the vocabulary size and whether the metadata holds a chat template. |
| COV-3 | The tool SHALL check that the model's own chat template renders a conversation of a system message, a user message, an assistant message and a second user message, and SHALL record the rendered prompt's token count and the number of leading BOS tokens, which SHALL be at most one. |
| COV-4 | The tool SHALL read up to eight control tokens from the model's vocabulary, put each one's text into a user message, and record whether the runtime refused the conversation under specs/0018 CTL-1 for every one of them. |
| COV-5 | The tool SHALL ask one fixed question with greedy decoding under a response cap and record whether an answer came back, its token count, the finish reason, the time to the first token and the generation speed in tokens per second, at the floor's thread count of four. |
| COV-6 | The tool SHALL ask one fixed question under a JSON-schema grammar and record whether the answer parses as JSON and validates against the schema. |
| COV-7 | The tool SHALL first load each model under the floor budget of 2 GiB and record whether the load and the context fitted; IF the budget refused, THEN it SHALL load again under a budget of 16 GiB and record the bytes the refused reservation asked for. For the load that ran, it SHALL record the engine's reserved bytes and the private memory growth of the process over the load and a warm-up answer. |
| COV-8 | The tool SHALL write one JSON record per model into the results directory and regenerate `results.md` from every JSON record there, with one row per model and a pass or fail per check, and SHALL exit non-zero when any model failed a check. |
| COV-9 | A file the runtime cannot load as a chat model SHALL be recorded as such with the load error's kind, not skipped. |
| COV-10 | The tool SHALL write no prompt or answer text into any record or log (specs/0016); records carry counts, times and pass or fail. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| COV-1 | The record of the local Qwen3 0.6B file shows a bundle digest and a load through the store; `anet-coverage` depends on `anet-trust` and `anet-explain` only through their public API. | macOS arm64, 2026-11-06: `results/Qwen_Qwen3-0.6B-Q4_K_M.json` records the load through a throwaway store (the tool's output names the bundle digest directory); `anet-coverage` uses `anet_trust::sign`, `ModelStore`, `get_model` and `ChatBuilder` only. |
| COV-2 | The JSON record of the Qwen3 file holds every field. | The Qwen3 record holds file, size, SHA-256, architecture `qwen3`, name, file type, quantisation `Q4_K_M` from the file name, 0.75 B parameters, tensor bytes, training context, vocabulary size and `has_chat_template` true. |
| COV-3 | Every chat model record shows the template rendered (34 to 57 prompt tokens) and `leading_bos` of 0 or 1: Mistral 7B and the Llama-architecture models add one BOS, the Qwen, Gemma, Granite and Phi templates none. Mistral 7B Instruct v0.3's GGUF template raises on a system message; the tool records `system_role_supported` false and checks it without one. | Qwen3: `template renders` pass with 57 prompt tokens, `one BOS at most` pass with 0 leading BOS (Qwen's template adds none). |
| COV-4 | The Qwen3 record shows every sampled control token refused. | Qwen3: `control tokens refused` pass, 8 of 8 refused. |
| COV-5 | The Qwen3 record shows an answer with its timings. | Qwen3: `answers a question` pass, 13 tokens, first token after 160 to 190 ms on four threads, 73.6 to 73.9 tokens/s over two runs. |
| COV-6 | The Qwen3 record shows a valid JSON answer. | Qwen3: `schema answer validates` pass, valid JSON for the schema. |
| COV-7 | The Qwen3 record shows the floor budget held, the reserved bytes and the growth. | Qwen3: fits the 2 GiB floor; 1460 MB reserved, 688 MB private memory growth over load and warm-up, within the reservation. |
| COV-8 | `results.md` regenerated from the records; a run over a file that fails exits non-zero. | Both records and `results.md` are in `results/`; the exit code was 1 while an embedding file counted as a failure and 0 once such a file is recorded as not a chat model (COV-9); a chat model failing a check still exits 1 by the `passed` rule. |
| COV-9 | The record of the bge-small embedding file says it is not a chat model, with the error kind. | `results/bge-small-en-v1.5-q8_0.json`: architecture `bert`, loads, `chat model` fail with the detail that the metadata holds no chat template; the table shows it as not a chat model. |
| COV-10 | The records and the tool's output are searched for the question's marker word. | The two records and the tool's full output were searched for the question words (`pressure`, `water`, `pump`): none found. |
| REV-7 | A `cargo test --workspace` run with `TEST_MODEL`, `ANET_TEST_OPENVINO_DIR` and `ANET_TEST_SENSOR_MODEL_DIR` set, recorded in the status log. | macOS arm64, 2026-11-06: `cargo test --workspace` with `TEST_MODEL`, `ANET_TEST_OPENVINO_DIR` (vendor/openvino-runtime/2026.4.1-macos-arm64) and `ANET_TEST_SENSOR_MODEL_DIR` (models/sensor-pattern) set: 47 suites, 404 tests passed, 0 failed, 2 ignored; `cargo clippy --workspace --all-targets -- -D warnings` clean. |

## Design

`anet-coverage` lives in `engine/crates/anet-coverage`. For each file it makes a private workspace next to the file (so the hard link works), signs the file as `<stem>.gguf` under a generated key, creates a security log, an access store with the test fixture's principals, and a store trusting that key, imports the bundle and loads it with `get_model` for the product program's session. The checks run on a `ChatHandleAsync` built with a context of 2048 tokens, greedy sampling, the response cap of the check, and `enable_thinking` false, so thinking models answer instead of reasoning into the cap.

Each check is a function returning a `Check { name, passed, detail }` plus the numbers it measured; a panic or an error inside a check is recorded as that check failing with the error's kind, so one bad model never stops the run. The control-token check reads the vocabulary through the new `Model::control_tokens` accessor, skipping BOS and EOS, and sends each token's text alone as the user message; the runtime answers `RequestError::Refused(Refusal::ControlTokenInContent)` from `Completion::started` when CTL-1 holds. The BOS check counts leading BOS ids in the token list `tokenize` returns, compared with the new `Model::bos_token_id`. The memory numbers come from `anet_host::private_memory_bytes` before the load and after the warm-up, and from the budget's `reserved_bytes` once the worker holds its context.

The accessors added to `Model` are read-only and name what they return: `metadata(key)`, `architecture()`, `parameter_count()`, `tensor_bytes()`, `vocabulary_size()`, `bos_token_id()`, `has_chat_template()`, `control_tokens(limit)`.

The record is `serde_json` with stable field names, and `results.md` is a table with one row per record: file, architecture, parameters, quantisation, floor fit, BOS, control tokens, answer, schema, tokens per second, memory growth. The model files to test, at the sizes the floor can hold, are listed in the status log; each is downloaded by hand into `models/coverage/`, which stays ignored by git, and the record names the file's SHA-256.

Alternatives considered: running the checks through the service's API (rejected for this spec: the service adds login and bounds that are tested elsewhere, and a vendor's build machine has no service); a test in `anet-explain` parameterised by a list (rejected: a test cannot write committed records or run on a vendor's machine); reading llama.cpp's own test harness (rejected: it tests the kernel, not our template, refusal and budget path).

## Risks and open questions

- The machine has about 12 GB of disk free. The listed downloads come to roughly 8 GB, so either disk is freed first or the list is cut; the user decides.
- The timing numbers from this Mac are not the floor's; the Windows pass repeats the run on the PC and the N100-class box, and the records then carry both.
- A model whose template needs variables beyond `enable_thinking`, or tools, renders without them; that is recorded as it is, not worked around.

## Status log

- 2026-11-06: Drafted and approved under the standing instruction to continue the first priorities, with the choices delegated. The families and files proposed for the run, each a Q4_K_M instruct GGUF from a known quantiser on Hugging Face, chosen to fit the hardware floor where a size allows it: Llama 3.2 1B Instruct (about 0.8 GB), Qwen2.5 1.5B Instruct (about 1.0 GB), Qwen3 1.7B (about 1.1 GB), Gemma 3 1B it (about 0.8 GB), Phi-4-mini-instruct 3.8B (about 2.5 GB, over the floor budget, tested for the record), DeepSeek-R1-Distill-Qwen 1.5B (about 1.1 GB), Granite 3.3 2B instruct (about 1.5 GB), SmolLM2 1.7B Instruct (about 1.0 GB), Mistral 7B Instruct v0.3 (about 4.4 GB, over the floor, optional). Downloading them needs the user's approval and about 12 GB of disk; until then the run covers the two local files.
- 2026-11-06: Implemented for the local files. `anet-coverage` built, lint-clean natively, run twice on `models/test`: Qwen3 0.6B passes every check (records committed), the bge-small embedding file is recorded as not a chat model. The family run waits for the download approval and disk; once run, its records join `results/` and this log says so. Implementation decisions: the exit code ignores files that are not chat models, since they are findings about the file, not failures of the runtime; quantisation is read from the file name first because `general.size_label` is a parameter size, not a quantisation; the records carry the machine and thread count so numbers from the PC can sit beside these.
- 2026-11-06: The family run. Approved by Ibrahim Rayamah the same day, with the files deleted after each batch to free disk. Nine files downloaded from Hugging Face (the `hf` command-line tool of the local Python environment crashes inside its own argument parser, so a small urllib script fetched them; sizes matched the repository listing to the byte): Llama 3.2 1B Instruct, Qwen2.5 1.5B Instruct, Qwen3 1.7B (bartowski's Q4_K_M, since Qwen's own repository offers Q8_0 only), Gemma 3 1B it, DeepSeek-R1-Distill-Qwen 1.5B, Granite 3.3 2B instruct, SmolLM2 1.7B Instruct, Phi-4-mini-instruct 3.8B and Mistral 7B Instruct v0.3, all Q4_K_M. Every one passes every check; the records are in `results/`. Findings, recorded as the rule asks: (1) The engine's memory reservation of specs/0004 and specs/0012 (about twice the file for a CPU load, plus the context) is 2.2 to 3.2 times the file across the ten models, while the measured private memory growth over load and warm-up is 0.9 to 1.5 times the file. Corrected the same day, on reading what the measure counts: `private_memory_bytes` is `phys_footprint` on macOS, `RssAnon` on Linux and `PrivateUsage` on Windows, none of which counts the model's mapped file pages (nor, on Linux, the sealed copy's shared pages), so the growth measured is the repacked copy plus the context, and the weights themselves sit outside it. The honest comparison is therefore about 1.9 to 2.5 times the file needed against 2.2 to 3.2 reserved: the reservation is over by roughly a fifth to a third, not by half, and the floor verdicts are mostly right as long as the CPU repack doubles the weights. To do in the next spec: an exact estimator in place of the factor (weights from the GGUF header, the repacked tensors for the CPU at hand, the KV cache formula, and llama.cpp's own compute reservation), a resident-memory measure beside the private one in the tool, and a decision on the repack trade-off on the floor, from the sources the research gathers. (2) Mistral 7B Instruct v0.3's GGUF chat template raises on a system message. The runtime reports it as a failed request, which is correct, but a vendor's product that always sends a system prompt would get no answer from such a model. To decide in the next spec: fold the system prompt into the first user message when the template rejects the role, as llama.cpp's own chat code does for some families, or document the model as user-and-assistant only. (3) A tool defect fixed during the run: when the model fitted the floor budget but its context did not, the tool recorded a failure instead of retrying under the wide budget; three models (Llama 3.2, SmolLM2, Gemma 3) were rerun after the fix. (4) Timings on this Mac on four threads: 74 tokens/s for 0.6B, 31 to 42 for 1 to 2B, 19.5 for Granite 2.5B, 12 for Phi 3.8B, 8.5 for Mistral 7B; first tokens from 160 ms to 1.0 s. The floor's numbers come from the Windows pass.
