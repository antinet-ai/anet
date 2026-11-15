# 0045 Decision models described by their bundle

| Field | Value |
|---|---|
| Status | Superseded by specs/0046 |
| Implements | MVP item 1 in TODO.md: any signed classifier runs on the stock `anet serve` without Rust code. AGENTS.md section 3 (log every decision, explain it, document what each model is for and what it cannot do) and section 1 (fuzz anything read from outside). |
| Affects | New crate `anet-task-description` (the task description, the case parser, the tokenizer and the output reading); `anet-records` (`Answer`); `anet-pipeline` (the explainer's case text); `anet-serve` (`decisions.rs`: described tasks beside registered ones; the decision answer); `anet-sensors` and `anet-serve/src/vision/decisions.rs` (their answers in the new shape); `tools/anet-convert-decide` (writes `task.json`); `engine/Cargo.toml`, `engine/deny.toml`; fuzz targets; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-15 ("approved, begin implementation"), with the open questions answered as drafted |

## Problem and outcome

A vendor or a site has a classifier: a defect classifier for images, a ticket router for text, a quality check on a sensor window. Today the stock `anet serve` cannot run it. The command registers only the sensor-pattern task, and a new task is a Rust type that someone compiles into a new build of the engine. So the only way to run a model of your own is to fork the engine. Ollama's promise is the opposite: bring a model file, run it. And the decision records hold an answer shaped for one workload (real or not, an urgency, an assignee), which a classifier with ten labels cannot fill.

The outcome: a vendor converts a Hugging Face classifier with `anet-convert-decide`, which writes a `task.json` beside the model saying what the model is for, what it takes and what its outputs mean, and signs both. The site stores the bundle, sets a threshold, and calls `POST /v1/tasks/<role>/decisions` with a text or with tensors. The stock service answers with a label, a confidence and the score of every label, sends an unsure case to a person with an explanation, and records the label. No Rust code is written and no engine is rebuilt. Measured by: the two public classifiers below go from checkpoint to recorded decisions through the stock binary.

## Intent

Let a signed bundle describe its own task, so the service runs any classifier it can read, and make the recorded answer a label any task can fill.

## Context

Each fact says where it comes from. All were checked on 2026-11-15.

- Read from our code: a task is a `JsonTask` with a constant `NAME`, registered at build time in a `TaskRegistry` (`anet-serve/src/decisions.rs`); `anet serve` registers only `anet_sensors::PatternTask` (`anet-cli/src/main.rs`). A task's model is the highest-version bundle whose role equals the task's name (VEN-3).
- Read from our code: the pipeline's `Task` builds `NamedTensor`s from a case, reads a `Verdict` (answer and confidence) from the outputs, summarises the case for the explainer, and declares the static shapes the model compiles to (FMT-12). The decision runtime takes `F32`, `I32` and `I64` tensors only (`anet-decide/src/tensor.rs`).
- Read from our code: `anet_records::Answer` is `{is_real, urgency, assignee}`. Three producers fill it: the sensor task, the vision decisions (label in `urgency`, `is_real` always true) and test tasks. The explainer prints it as "real or not real; urgency; assignee". `DecisionInput.confidence` and `threshold` are already optional.
- Read from our code: `VerifiedBundle::read_file(name)` reads any file listed in a signed manifest, checked against its signed size and digest. A bundle can carry files beside its entry (specs/0041).
- Read from our code: `tools/anet-convert-decide` already converts text, image and audio classifiers at f32 with static shapes, checks parity against PyTorch, writes `shapes.json`, and signs. It reads the checkpoint's tokenizer and `id2label` to do so.
- Read from our code: the checkpoints of DistilBERT SST-2 and ViT-tiny from the specs/0027 record set are on this machine under `models/convert`, so this spec needs no new downloads.
- Cited (KServe Open Inference Protocol, the request format KServe, Triton and OpenVINO Model Server share): a tensor is `{"name", "shape", "datatype", "parameters", "data"}` with `data` flat in row-major order, and the datatypes are `BOOL`, `UINT8` to `UINT64`, `INT8` to `INT64`, `FP16`, `FP32`, `FP64` and `BYTES`.
- Cited (crates.io, 2026-11-15): `tokenizers` 0.23.2 is the latest stable release, Apache-2.0. Its default features pull `onig`, a C regex library, and `esaxx-rs` with C++. Read from its source: with `default-features = false` and the `fancy-regex` feature, it uses the pure-Rust `fancy-regex`, which is already in our lock at 0.17. Its 1.0 line is at release candidate 4.
- Decided: nothing in the field holds decision records yet. No release has been built (signed releases are MVP item 6), so the record format can change without a migration.

## Scope

In: the task description file; described tasks discovered from the store, loaded, decided and acted on through the existing routes; text cases through the bundle's own tokenizer; tensor cases in the Open Inference Protocol shape; classifier outputs read as softmax, probabilities or a sigmoid; the general answer in records, the API and the explainer; the converter writing `task.json`; fuzz targets; the threat model.

Out, each named in TODO.md: image decoding and resizing in the engine (an image classifier takes tensors until a later spec); audio feature extraction; multi-label classifiers; regression and unbounded scores; encoders in the decision loop; an import route for decision bundles (MVP item 2, so tests here store bundles through the library); a raw inference route outside the decision loop (see Risks); an operator action that corrects the label (the training spec).

## Requirements

| ID | Requirement |
|---|---|
| DST-1 | A base decision bundle MAY list a file `task.json`. The service SHALL read it only through `VerifiedBundle::read_file`, and SHALL parse it with unknown fields refused into: `format_version` (1); `description` (1 to 4096 bytes: what the model is for and what it cannot do); `input`, either `{"kind": "tensors", "tensors": [{"name", "datatype", "shape"}]}` or `{"kind": "text", "tokenizer", "max_tokens", "truncate", "tensors": {"input_ids", "attention_mask", "token_type_ids"?}}`; and `output`: `{"tensor", "reading": "softmax" \| "probabilities" \| "sigmoid", "labels"}`. IF any field is missing, unknown, empty or out of range, THEN the task SHALL be refused naming the field. |
| DST-2 | The description SHALL be valid only if: tensor names are unique and non-empty; datatypes are `FP32`, `INT32` or `INT64`; every shape is static with each dimension from 1 to 65536 and at most 2^24 elements in all; `max_tokens` is from 1 to 8192 and `tokenizer` names a file listed in the same manifest; `labels` are unique, non-empty, at most 128 bytes each, at most 1024 of them, and exactly 2 for `sigmoid`, in the order negative then positive. |
| DST-3 | `GET /v1/tasks` SHALL list, beside the registered tasks, one described task for every role whose highest-version base bundle lists `task.json`, named by that role, with `"source": "registered" \| "described"`, its description and labels. IF a described role equals a registered task's name, THEN the listing SHALL carry the conflict and loading it SHALL be refused 409 naming both. |
| DST-4 | WHEN a described task is loaded, the service SHALL load it as VEN-3 does, with the shapes of `task.json` as the static shapes of FMT-12. IF the compiled model's input names, element kinds or shapes differ from the description, or its output lacks the named tensor, or that tensor's element count is not the number of labels (one for `sigmoid`), THEN the load SHALL be refused 422 naming the difference before any decision runs. |
| DST-5 | WHEN a described task with `tensors` input is decided, the case SHALL be `{"reference", "summary", "inputs"}`, with `inputs` a list of Open Inference Protocol tensors. The service SHALL refuse it 400 naming the field, before the model runs, IF a declared input is missing or repeated, an undeclared one is present, a datatype or shape differs from the description, `data` does not hold exactly the shape's element count, a value is not finite or not representable in the datatype, `parameters` is present and not empty, `reference` is empty or `summary` is empty or longer than 2048 bytes. |
| DST-6 | WHEN a described task with `text` input is decided, the case SHALL be `{"reference", "text"}`. The service SHALL tokenize the text with the bundle's tokenizer with its special tokens added, pad to `max_tokens` with the tokenizer's pad token, and fill the declared tensors (`token_type_ids` as zeros). IF the text is empty, or it needs more than `max_tokens` tokens and `truncate` is false, THEN 400 naming the count and the limit. IF `truncate` is true, THEN it SHALL be cut to `max_tokens` and the answer SHALL say `"truncated": true`. |
| DST-7 | The described task SHALL read the output as: `softmax`, the softmax of the values; `probabilities`, the values, each within 0 to 1 and summing to 1 within 10^-3; `sigmoid`, the logistic of the single value as the positive label's probability. The label SHALL be the most probable one, the lowest index on a tie, and the confidence its probability. IF a value is not finite or fails its reading's check, THEN the decision SHALL fail naming the output, and nothing SHALL be recorded as a decision. |
| DST-8 | `anet_records::Answer` SHALL become `{label, attributes, assignee}`: a non-empty label, a sorted map of short text attributes left out when empty, and the assignee. The sensor task SHALL answer `real` or `not-real` with attribute `urgency`; the vision decisions SHALL answer the category as the label. The explainer's case text SHALL name the label and each attribute. VEN-10 SHALL still hold. |
| DST-9 | The decision answer of VEN-4 SHALL carry `"answer": {"label", "attributes", "assignee"}`, and for a described task also `"scores"` (every label with its probability) and, for text, `"truncated"`. |
| DST-10 | The explainer SHALL be given, as the case summary of a described task, the description's first sentence and then the text (for `text`) or the caller's `summary` (for `tensors`), within the explainer's existing input bounds. |
| DST-11 | The tokenizer SHALL be `tokenizers` 0.23.2 with `default-features = false` and the `fancy-regex` feature, so it builds no C or C++, and its own thread pool SHALL be switched off so tokenizing stays on the request's thread within the budget of specs/0004. |
| DST-12 | Fuzz targets SHALL cover the `task.json` parser, the tensor case parser and tokenizer loading through the engine's call, each run for at least ten minutes with no crash, hang or leak. |
| DST-13 | `anet-convert-decide` SHALL write `task.json` for every classifier it converts: the labels from `id2label` in index order, the reading `softmax` for logits, the static shapes it already declares, and for text models the checkpoint's `tokenizer.json` at the declared length; the description SHALL come from a required `--description` option. The parity check SHALL run through the description: the converter's fixed inputs through the description's tokenizer and output reading SHALL give the same label as PyTorch on every input. |
| DST-14 | `security/threat-model.md` SHALL list `task.json`, the tokenizer file and the two case forms as inputs from outside, with their controls. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| DST-1, DST-2 | Unit tests: a valid description of each input kind parses; each missing, unknown, empty and out-of-range field is refused by name. | Not yet run. |
| DST-3 | Service test with a store holding the sensor bundle, a described bundle and a described bundle under `sensor-pattern`: the listing of each, the conflict refused 409. | Not yet run. |
| DST-4 | Service test: DistilBERT SST-2 loads as described; a description with a wrong shape, a wrong input name and three labels for two outputs are each refused 422. | Not yet run. |
| DST-5 | Unit tests per refusal; a service test that a refused case reaches no model (the model's run count is unchanged). | Not yet run. |
| DST-6 | Service test on DistilBERT: the ids match the Python tokenizer on the specs/0027 fixed sentences; an over-long text is refused, or cut and marked when `truncate` is true. | Not yet run. |
| DST-7 | Unit tests: each reading on known values; a tie; a NaN and probabilities summing to 1.1 refused. | Not yet run. |
| DST-8, DST-9 | The sensor and vision tests updated to the new answer; a records read-back of a described decision showing the label. | Not yet run. |
| DST-10 | Unit test of the summary for each input kind. | Not yet run. |
| DST-11 | `cargo tree` shows no `onig`, `esaxx-rs` with `cpp`, or `cc` brought in by `tokenizers`; a test that tokenizing starts no thread. | Not yet run. |
| DST-12 | The three fuzz runs and their figures. | Not yet run. |
| DST-13 | `uv run --locked pytest` in the tool; DistilBERT SST-2 and ViT-tiny converted, with labels and parity recorded. | Not yet run. |
| End to end | The stock `anet serve`: both converted bundles stored, settings set, DistilBERT decided by text and ViT-tiny by tensors over HTTP, an unsure case explained, and the records read back. Then `cargo test --workspace`, since a dependency is added. | Not yet run. |
| DST-14 | The threat model's diff. | Not yet run. |

## Design

**The description travels in the signature.** `task.json` is a file of the signed bundle, so the site cannot change what a model's outputs mean without the vendor's key, and the record's model digest also pins the meaning of its labels. The converter writes it from the same checkpoint it checks parity against, so labels cannot drift from the weights.

**A new crate, not the service.** `anet-task-description` holds the parser, the case forms, the tokenizer and the output reading, and implements the pipeline's `Task` for a described task. `anet-coverage` and the converter's tests can use it without the service, and the service only learns to discover and register described tasks beside `JsonTask` ones.

**Two case forms.** Text goes through the bundle's own tokenizer, because a client tokenizing with a different version is the silent drift specs/0027 was written to catch. Tensors use the Open Inference Protocol shape, so existing KServe and Triton clients can build them and any model the runtime can compile is reachable. Images arrive as tensors for now: decoding and resizing in the engine is a large parser surface that deserves its own spec.

**One label, many attributes.** A label covers a classifier, the sensor task (real or not) and the vision categories. Attributes keep the extras a registered task needs, such as urgency, without putting one workload's words in the shared record.

**Alternatives considered.** *A registered Rust task per model.* Rejected: that is today's problem. *Describe the task in site settings.* Rejected: the site could then change what a model's outputs mean without the vendor's signature. *ONNX Runtime or a tokenizer in C++.* Rejected: OpenVINO already runs the model, and the pure-Rust tokenizer adds no C. *`tokenizers` 1.0.* Not yet stable; the move is a version bump later.

**Trade-offs.** Only single-label classifiers fit in this spec. A threshold is still the site's own setting, so the first decision needs one settings change. The record format changes once, before any site holds records.

**Reversible.** The description's `format_version` lets a later spec add image preprocessing, multi-label and scores without breaking bundles signed now.

## Risks and open questions

Answered by the reviewer on 2026-11-15, each as drafted:

1. **Threshold source.** Decided: the site must set the threshold, as for every task today. The alternative is a vendor's recommended threshold in `task.json`, used until the site sets one, which makes the first run easier but lets a vendor's value decide cases no one at the site chose.
2. **A raw inference route.** Decided out: every answer goes through the decision loop, so it is logged and a person can overrule it. A route like the protocol's `/v2/models/{name}/infer` would return raw outputs without a record. Decide whether the MVP needs one.
3. **Image preprocessing.** Decided as a later spec. If the MVP must take a JPEG directly, it moves into this one.

Unverified: whether `fancy-regex` handles every pre-tokenizer pattern the record set's tokenizers use; DST-6's id comparison shows it.

## Status log

- 2026-11-15: Drafted as MVP item 1, after the user set the MVP on 2026-11-15. Awaiting review.
- 2026-11-15: Approved by Ibrahim Rayamah ("approved, begin implementation"); the three open questions stand as drafted: the site sets the threshold, no raw inference route, image preprocessing in a later spec.
- 2026-11-15: Superseded by specs/0046 at Ibrahim Rayamah's decision ("Replace 0045 with it"): decision models that answer typed questions with options named in each request cover more than classifiers with fixed labels. The work done under this spec (the label answer, label scores, the described-task crate) is kept in a local Git stash and was not committed.
