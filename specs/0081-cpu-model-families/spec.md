# 0081 CPU model families: trees, recurrent nets, binary nets and larger language models

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | specs/0080 HWC-2, HWC-3 and HWC-11 for the two CPU rows of the coverage matrix; TODO.md "Hardware coverage (specs/0080)", item "Every family on the CPU first" |
| Affects | New `engine/trees/` (an imported tree-ensemble library, renamed as Antinet's); new crate `engine/crates/anet-trees`; `anet-decide` (a third entry format and a second backend); `anet-coverage` (tree records); new `engine/crates/anet-trees/fuzz`; new `tools/anet-convert-trees`; `engine/Cargo.toml`; `security/threat-model.md`; `TODO.md`; `specs/0080` and AGENTS.md (the "Antinet today" cells of the CPU rows) |
| Approved by | Ibrahim Rayamah, 2026-11-21, by delegation ("start work, start cloning … and do the todos too") |

## Problem and outcome

The CPU is the one target every site has, and specs/0080 marks it ✓ for every model family. Antinet has never run several of them there:
- **Tree ensembles.** Gradient-boosted trees and random forests (XGBoost, LightGBM) are the most common decision models on tabular plant data: quality prediction, energy, maintenance scores. Antinet has no way to load one. OpenVINO 2026.4.1 refuses the ONNX tree operators ("No conversion rule found for TreeEnsembleRegressor", measured 2026-11-21).
- **Recurrent nets** (LSTM, GRU) and **binary nets** have never been loaded and answered by Antinet, so HWC-3 forbids claiming them.
- **Language models of 7–14B and above** have run only once (Mistral 7B, specs/0021).

Outcome:
- A site imports a signed tree-ensemble bundle, made on the build machine from an XGBoost or LightGBM model, and it answers through the same decision path, records and security log as every other decision model.
- An LSTM, a GRU, a binary-weight net and a 14B language model are each loaded and answered on the CPU, with committed records.
- The CPU rows of specs/0080 say what has actually run.

## Intent

Trees run on the CPU through a cloned specialist tree library under `engine/trees/`. The other missing families are proven on the runtimes Antinet already has.

## Context

- **Decided by Ibrahim Rayamah, 2026-11-21:** clone the specialist for each class (HWC-11). The tree library was picked for trees on the CPU by the research of that day (TODO.md, specs/0080 status log).
- **Read from source, The tree library 4.8.1** (the upstream repository's tag 4.8.1, commit 79c2fe214fd0619e39ee6b915a64c49389e625c5, Apache-2.0, 833 stars, maintained by the RAPIDS team at NVIDIA; cuML and Triton use it):
  - About 12,000 lines of C++17 in `src/` and `include/`.
  - The runtime part is:
    - the model (`tree.h`, `detail/tree.h`, `contiguous_array`);
    - the binary serializer (`serializer.cc`, `detail/serializer*.h`);
    - the predictor GTIL (`gtil/predict.cc`, `gtil/postprocessor.cc`).
  - The importers (XGBoost JSON/UBJSON, LightGBM, scikit-learn) and the model builder are build-machine work.
  - External headers: the predictor uses `mdspan`, and the GTIL configuration parser uses RapidJSON. Nothing else in the runtime part needs a third-party library.
  - Loading from memory: the library's deserialize-from-bytes call, through `DeserializeFromStream` on an in-memory stream.
  - **No validation.** The deserializer checks the header and version but not that child indices are in range, that the trees are acyclic, or that split feature indices fit `num_feature`. A crafted file can make the predictor read out of bounds or loop forever.
  - It has no fuzz harness and no published advisories.
- **Read from source, Antinet:**
  - `anet-decide` holds one OpenVINO runtime per process. `DecisionModel::load` takes a `VerifiedBundle` and picks the format by the entry's file name (`EntryFormat`: `.xml` IR, `.onnx` ONNX).
  - Each model runs on its own worker thread in the idle scheduling class, within a memory reservation.
  - Every load or refusal is a `ModelLoaded` or `ModelLoadRefused` security event with format, device, precision and runtime.
- **Measured 2026-11-21 on this Mac** (arm64, OpenVINO 2026.4.1):
  - ONNX opset-22 `LSTM`, `GRU` and `RNN` models load and answer on the CPU. The largest differences from the ONNX reference are 8.3e-5, 2.1e-4 and 5.3e-4.
  - A binary-weight convolution (two-level `FakeQuantize`, ±1 weights) compiles to `BinaryConvolution` and fails at inference on arm64 with "cpu_convert can't convert from f32 to u1". The binary kernel exists only for x86 (SSE4.1, AVX2, AVX-512).
  - About 20 GB of disk is free.
- **The engine build allows no network** (specs/0048 TRF-3). The tree library must therefore build from the repository alone.

## Scope

In scope:
- The import of the tree library under `engine/trees/`.
- The `anet-trees` crate.
- The trees entry format and backend in `anet-decide`.
- The fuzz target.
- The build-machine conversion tool for XGBoost and LightGBM.
- Coverage records for trees, LSTM, GRU, a binary-weight net and a 14B language model.

Out of scope:
- Trees on GPUs, NPUs and microcontrollers (their own specs, HWC-2).
- scikit-learn models, because their only file form is a pickle, which the conversion tools refuse (specs/0027); see open questions.
- Language models of 30B and more on this machine. A 30B-A3B Q4_K_M file is about 18.6 GB, which this machine's free disk cannot hold beside the build. This record is owed (TODO.md).
- Binary nets' speed-up on arm64. The kernel does not exist there.

## Requirements

| ID | Requirement |
|---|---|
| TRE-1 | The tree library 4.8.1 (commit 79c2fe21) SHALL be imported whole under `engine/trees/`, renamed as Antinet's tree library, with no upstream project name left in any file or path, as checked by `vision/scripts/check-names --names engine/trees/names.json engine/trees`. |
| TRE-2 | The crate `anet-trees` SHALL compile only the runtime part of `engine/trees/` (model, binary serializer, predictor and the validation of TRE-4) with no network access and no header outside the repository. The predictor's `mdspan` views SHALL be replaced by plain index arithmetic, and the configuration parser that needs RapidJSON SHALL be left out of the build. |
| TRE-3 | A decision bundle whose entry ends in `.trees` SHALL be a tree-ensemble model in the library's binary checkpoint format. `EntryFormat` SHALL report it as `trees`. |
| TRE-4 | WHEN a trees bundle is loaded, `anet-trees` SHALL read it from the verified bytes in memory, never from a path. It SHALL then validate the whole model before any prediction, and IF any of the following holds, THEN it SHALL refuse the model with an error that names the tree, the node and the failed check: <br>• a child index outside the tree; <br>• a node reachable twice, or a depth above 512; <br>• a split feature index not below `num_feature`; <br>• a leaf vector whose size does not match the model's targets and classes; <br>• `num_feature`, `num_target` or a class count of zero or above 1,048,576; <br>• bytes left over after the model; <br>• a header version other than the imported library's. |
| TRE-5 | A loaded trees model SHALL take one input tensor `features` of shape `[rows, num_feature]`, in the model's threshold type (f32 or f64), with NaN meaning a missing value. It SHALL answer one output tensor `scores` of shape `[rows, num_target, max_num_class]` in the same type, computed by the library's default prediction (post-processing applied). |
| TRE-6 | A trees model SHALL run on the CPU only. IF a task names `gpu` or `npu` for a trees bundle, THEN the load SHALL be refused, naming the device and saying that tree models run on the CPU in this release. Trees on GPUs and NPUs belong to those targets' own specs. |
| TRE-7 | A trees model SHALL run on its own worker thread in the idle scheduling class, use at most the task's thread count, and stay within its memory allowance, measured the same way as the other decision models. The load SHALL record `ModelLoaded` with format `trees`, device `cpu`, precision `f32` or `f64`, and the runtime field set to the library's version. A refusal SHALL record `ModelLoadRefused`. Trees bundles SHALL NOT need the OpenVINO runtime bundle to be imported. |
| TRE-8 | A fuzz target SHALL feed arbitrary bytes through the deserializer and the validation of TRE-4, and, for models that pass, one prediction on a fixed input. It SHALL run with no crash, hang or sanitizer report for the time recorded in the evidence. |
| TRE-9 | `tools/anet-convert-trees` SHALL convert an XGBoost model (JSON or UBJSON) or a LightGBM model (text) into a `.trees` file with the library's Python package at the same version. It SHALL compare the source framework's predictions with the converted model's on the given sample rows, refuse a difference above 1e-5 relative or 1e-6 absolute, and write a provenance file (source digest, framework and version, converter version, parity figures). It SHALL refuse pickle files. |
| TRE-10 | `anet-coverage decide` SHALL accept trees bundles and write a record for each, as it does for IR and ONNX. Records SHALL be committed for one XGBoost classifier, one LightGBM regressor and one LightGBM random forest. |
| TRE-11 | Records SHALL be committed, through `anet-coverage decide` on the existing runtime, for one LSTM and one GRU model in ONNX, each answering within 1e-3 of the ONNX reference. |
| TRE-12 | A record SHALL be committed for a binary-weight model on x86-64. On arm64 the same model SHALL be refused at load, with an error saying that binary convolution has no kernel on this CPU, instead of failing at its first inference. |
| TRE-13 | A coverage record SHALL be committed for a 14B language model (Q4_K_M) on the CPU through `anet-coverage`. |
| TRE-14 | `specs/0080`'s matrix and AGENTS.md SHALL be updated, in the same change, to list in "Antinet today" of each CPU row only the families with a committed record. `security/threat-model.md` SHALL list the trees bundle as a new model format read from outside. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TRE-1 | `vision/scripts/check-names --names engine/trees/names.json engine/trees` passes. The import's file list matches the tag apart from renames. | Run 2026-11-21: `vision/scripts/check-names --names engine/trees/names.json engine/trees` reports 0 files; the same digests find 163 files in the upstream checkout, so the check bites. The import (commit 87b7f2e) keeps the upstream tree apart from its CI files, renamed by a table kept outside the repository. |
| TRE-2 | `cargo build -p anet-trees` with the network blocked. `grep` finds no `mdspan` or `rapidjson` in the compiled files. | Run 2026-11-21: `cargo build -p anet-trees` builds eleven runtime sources with the `cc` crate and a version header generated from `cmake/version.h.in`; no compiled file includes `mdspan` or RapidJSON (the predictor's views were replaced; the configuration parser and the importers are not compiled). |
| TRE-3 | Unit test: entry names map to formats. | Run 2026-11-21: `anet-decide` test `tests::trees::a_trees_entry_is_its_own_format` passes. |
| TRE-4 | One unit test per refusal, on a valid model changed by the test, plus a valid model that loads. | Run 2026-11-21: `cargo test -p anet-trees`, 13 tests pass, among them a refusal for every prefix of a model file (every 97th length), a byte after the last tree, another version, a flag holding 2, a tree count and an array length beyond the file, num_feature 0, a split on feature 1000, a child link outside the tree and back to the root, a target outside the model, and an unknown post-processor. |
| TRE-5 | Unit test: predictions on a converted model equal the library's Python predictions written by the conversion tool. | Run 2026-11-21: the three fixtures predict what the library's Python package predicted on eight rows with missing values (f32 within 1e-6, f64 within 1e-12), in `anet-trees` and through `DecisionModel::infer` (`tests::trees::a_tree_model_loads_without_a_runtime_and_answers_the_reference`). |
| TRE-6 | Unit test: `gpu` and `npu` are refused with the message. | Run 2026-11-21: `tests::trees::a_tree_model_on_another_device_is_refused` passes for `gpu` and `npu`. |
| TRE-7 | Unit tests: the security event's fields; a load with no OpenVINO runtime imported; the allowance refusal. | Run 2026-11-21: `tests::trees` (7 tests) pass with no OpenVINO archive set: a load through `DecisionModel::load_trees` with no runtime, a `model_loaded` record with format `trees`, device `cpu`, precision `f32`, `runtime_name` `anet-trees 4.8.1` and the runtime digest, a `model_load_refused` record for a damaged file, the allowance floor, and an IR bundle refused for want of a runtime. `anet-serve` loads a tree task without loading the OpenVINO runtime. The whole `anet-decide` suite with the OpenVINO archive: 53 of 53 pass. |
| TRE-8 | `cargo fuzz run trees_load` for the recorded time, plus its corpus replay as a regression test. | Run 2026-11-21 on this Mac: `cargo +nightly fuzz run trees_load` with the library's C++ built for libFuzzer coverage and AddressSanitizer (`CXX` set to Homebrew's clang; `build.rs` adds the flags when cargo-fuzz builds), seeded with the three fixtures, `-max_total_time=1200 -rss_limit_mb=2048 -timeout=10`: 8,541,584 inputs, no crash, hang, leak report or sanitizer report, 1,248 coverage edges, corpus of 406. The fixed regression inputs are the refusal tests of TRE-4, which run in every `cargo test`. |
| TRE-9 | `uv run --locked pytest` in the tool: each source format converts and passes parity; a model changed after conversion fails parity; a pickle is refused. | Run 2026-11-21: `uv run --locked pytest` in `tools/anet-convert-trees`, 6 pass: XGBoost JSON and UBJSON and a LightGBM three-class model convert with parity, a changed conversion fails parity, a pickle is refused by name and by content, and an output not ending in `.trees` is refused. |
| TRE-10 | The three records. | Run 2026-11-21 on this Mac (`results/`): `xgboost-classifier` (f32), `lightgbm-regressor` (f64) and `lightgbm-random-forest` (f64) load in 29 to 57 ms, answer deterministically and in under 0.1 ms per row, through `load_trees` with no runtime. |
| TRE-11 | The two records. | Run 2026-11-21 on this Mac (`results/`): `lstm-classifier` and `gru-classifier` (opset 21, 32 steps of 8 features into 3 classes) load and answer deterministically through the engine; OpenVINO 2026.4.1 differs from the ONNX reference evaluator by 1.2e-7 and 1.5e-8 (`*.parity.json`, written by `tools/anet-convert-decide/make_family_models.py`). |
| TRE-12 | The arm64 refusal test on this Mac. The x86-64 record is owed to an x86 machine (Docker Desktop or the codespace). | Run 2026-11-21 on this Mac (arm64): `tests::families::a_binary_convolution_loads_on_x86_and_is_refused_by_name_on_arm64` passes: the load is refused with `BinaryConvolutionUnsupported` at its warm-up, before any caller's inference. The x86-64 record is owed to an x86 machine (TODO.md). |
| TRE-13 | The record. | Run 2026-11-21 on this Mac (Apple M4, 16 GB, four threads; `results/language/`): Qwen3-14B Q4_K_M (14.8B parameters, SHA-256 915913e2…, from `bartowski/Qwen_Qwen3-14B-GGUF`) passes all 13 checks with repacking off (`--no-repack`): reservation 10.45 GB, which covers llama.cpp's own total, schema answer valid, control tokens refused. With repacking on, the reservation is 18.1 GB and the 16 GiB budget refuses it, as it should on this machine. Speed is 0.04 tokens per second with a 30 s first token, because the weights page on a 16 GB machine: LLM-M on the CPU stays ◐ (RAM) in the matrix. The file was deleted after the run. |
| TRE-14 | `diff` of the two matrix copies; review of the threat model. | Done 2026-11-21: the ARM64 CPU row of specs/0080 and AGENTS.md lists trees, CNN, RNN, encoders and language models up to 14B, with binary nets refused; the two matrix copies compared with `diff -B`, no difference. `security/threat-model.md` lists `.trees` files among the bundle files and adds a parsing-attack row for them. |

## Design

**Where it lives.** Trees run on computers, so they belong to `engine/`, the computer sub-engine (HWC-11). The imported library sits in `engine/trees/` as C++, beside the Rust crates, the way `vision/` holds its C++. The crate `anet-trees` compiles the runtime files with the `cc` crate and exposes a small safe Rust API over a few C functions of our own: load from bytes, validate, describe, predict, free. The library's own C API is not exposed to the rest of the engine.

**Why a backend inside `anet-decide` and not a new service route.** Every consumer of decision models (`anet-serve`'s task routes, `anet-pipeline`, `anet-sensors`, `anet-coverage`) already goes through `DecisionModel` and its named tensors. Making trees one more backend keeps those consumers unchanged. `DecisionModel` gains an internal backend choice (OpenVINO or trees). The OpenVINO runtime handle becomes needed only for the OpenVINO backend, which is what TRE-7 requires.

**Validation before trust.** The bundle is signed, so a hostile model needs a stolen key. Still, AGENTS.md section 1 asks that every reader of outside files be fuzzed, and a signed but wrong model must fail with a named error, not crash the worker. Upstream has no validator, so the import adds one (TRE-4), run once at load.

**Alternatives considered:**
- *ONNX tree operators on ONNX Runtime.* Rejected: ONNX Runtime is a general runtime, not the tree specialist (HWC-11), and its source was pulled from GitHub on 2026-11-17.
- *XGBoost's and LightGBM's own libraries.* Rejected: each reads only its own format and brings its training code. The tree library reads both and only predicts.
- *Compiling trees to C source (TL2cgen, m2cgen).* Rejected: TL2cgen is archived, m2cgen is stale, and compiled code cannot be loaded as a signed data file.
- *Hummingbird (trees to tensors) on OpenVINO.* Kept for NPUs and GPUs later. On the CPU it is slower than direct traversal and adds a conversion step.

**Trade-offs:**
- The predictor is the tree library's reference predictor, not a compiled one. Its speed is unmeasured and will be recorded with the coverage records.
- Fixes to the tree library are taken by hand each release, as for `micro/`.

## Risks and open questions

- **scikit-learn models:** they exist only as pickles. A safe route would be the `skops` format or a training script run on the build machine. This is left for a later spec.
- **x86 binary-net record:** it needs Docker Desktop running on this Mac (x86 emulation) or an x86 machine.
- **30B CPU record:** it needs about 19 GB of free disk.

## Status log

- 2026-11-21: Implemented. Workspace run with every test setting (specs/README): 776 of 777 tests pass. The one failure, `anet-serve` `the_decision_loop_runs_over_the_socket`, predates this spec (commit 2f836b3 made the sensor task refuse a sensor with no floor, and the test was not updated) and is recorded in TODO.md. In the first run the timing test `a_long_prompt_arriving_mid_answer_is_read_in_chunks_between_the_answers_tokens` also failed while the fuzz run held the CPU, and passed alone; the two typed tests failed only because the runner had been built without `runtime-from-bundle`, and passed once it was rebuilt that way. Owed to an x86 machine and recorded in TODO.md: the binary convolution record (TRE-12). Decisions made while implementing: tree models load through `DecisionModel::load_trees`, which takes no runtime, and the service picks it from the bundle's entry name; the runtime digest of a tree model is the SHA-256 of `anet-trees <version>`, so the decision records keep their shape; f64 joins the decision tensor types for f64 tree models.
- 2026-11-21: Drafted and approved by delegation ("start work, start cloning … and do the todos too").
