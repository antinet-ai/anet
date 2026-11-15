# 0041 Vision models of several files

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The specs/0032 follow-up "models of more than one file", moved here from specs/0034 (TODO.md, Vision tier): a vision bundle may hold several signed files, handed over as sealed copies, and every file a model reads beside its weights is found only in its own handed set. AGENTS.md section 2 (verify every model file before loading it, refuse anything unsigned) |
| Affects | `anet-trust` (`vision.rs`: the bundle shape and the config check); `anet-sign` (`vision`: every plain file of the model directory); `anet-serve` (`vision/supervisor.rs`: the handover); `vision/src` (`util/HandedModels`, `network/channel/ServiceChannel.cc`, `service/model/impl`, `nn/core/graph.cc`, `infer/RkllmVlmBackend.cc`, `service/ai/impl/LlmInferServiceImpl.cc`, the Dino detectors and encoder); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

Since specs/0032 a vision bundle holds one model file, so every model that needs a second file is refused: the vision-language models (a language model, a vision encoder and a tokenizer), the open-vocabulary detector (a vocabulary), OCR (a character table) and detectors split into several networks. Those are the models that let a site describe a scene in words or read a label, and the reviews of specs/0034 need the vision-language ones.

The outcome: a vendor signs a model directory of several files into one bundle; the service verifies it and hands every file over as a sealed copy; the worker finds each file a model asks for by name among the files handed with that model, and nowhere else, so no file outside the signed set can be read as part of a model.

## Intent

Widen the bundle from one model file to a small named set, and route every "file beside the model" lookup through that set.

## Context

Each fact says whether it was read from source, read from our code or decided. All were checked on 2026-11-15.

- Read from our code: `check_vision_shape` admits `config.json`, `change-report.md`, `provenance.json` and exactly one file with the chip's extension; `check_vision_config` requires one network with no `file_name`; `anet-sign vision` takes a directory of `config.json` and one model file.
- Read from source: the handover takes `config.json` then one model file per model and refuses a third; `CheckHandedModel` and `CheckConfig` mirror the Rust checks; handed files are read as `/proc/self/fd/<n>`, so "the directory of the model" is `/proc/self/fd`.
- Read from source: the lookups beside a model are: the per-network weights of a multi-network graph (`Graph::LoadWeight`, by `models[i].file_name` or the sorted extension files of the directory); the RKLLM vision-language backend (`model.rkllm` and `vision.rknn`); its tokenizer (`tokenizer.json`) and the visual model's identity (`native-assets.json`) in `LlmInferServiceImpl`; the Dino vocabulary (`vocab.txt`) in `DinoDetector`, `PDinoDetector` and the Sophon encoder; and the OCR character table named by `models[0].params.character_table_file`, which the four-argument `GetModelCfg` resolved before specs/0032 and now refuses.
- Read from source: the Laya runner reads a directory of heads and a three-part container; it is not a file set and stays out (TODO.md, the work order puts Laya last).

## Scope

In: the bundle shape, the config check, signing, the handover, the worker's checks and every lookup listed in Context. Out: the Laya runner; nested directories in a bundle.

## Requirements

| ID | Requirement |
|---|---|
| VMF-1 | A vision bundle SHALL hold `config.json`, `change-report.md`, optionally `provenance.json`, and 1 to 16 data files whose names are 1 to 128 letters, digits, `.`, `-` or `_` and not one of the three; at least one data file SHALL carry the chip's model extension, and the primary model file SHALL be that file when it is the only one, else the one named `model` with the extension; any other bundle SHALL be refused. |
| VMF-2 | `config.json` SHALL list at least one network; each network's `file_name` SHALL be empty, meaning the primary model file, or name a data file of the bundle, and each network's `params.character_table_file`, when present, SHALL name a data file. |
| VMF-3 | `anet-sign vision` SHALL sign every file of the model directory under VMF-1 and refuse a directory holding anything else. |
| VMF-4 | The service SHALL hand over `config.json`, the primary model file and then each other data file in manifest order, each as one sealed descriptor with its name; the worker SHALL take at most 16 files per model with distinct plain names and refuse the models otherwise, as it refuses any other handover fault. |
| VMF-5 | Every lookup of a file beside a model, those of Context, SHALL resolve only through the files handed with that model, by name, and SHALL fail naming the missing file; the four-argument `GetModelCfg` SHALL resolve the character table this way. |
| VMF-6 | `security/threat-model.md` SHALL state that a model's every file is signed and handed over sealed. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VMF-1 | `anet-trust` unit tests for each accepted and refused shape. | Not yet run. |
| VMF-2 | `anet-trust` unit tests: a named network file and table present and missing. | Not yet run. |
| VMF-3 | `anet-sign` signs a directory of three data files and refuses one with a subdirectory. | Not yet run. |
| VMF-4 | Catch2: a model of four files is taken and its files read back; a 17th file, a repeated name and a path name are refused. Linux: a bundle of three data files reaches the stub with every file sealed. | Not yet run. |
| VMF-5 | Catch2: each lookup finds its handed sibling and fails, naming it, when it is absent; the OCR table resolves through the four-argument call. | Not yet run. |
| VMF-6 | The threat model's diff. | Not yet run. |

## Design

**One set per model.** The worker already keeps each model's descriptors together; the set gains the other data files, and a lookup takes the path of a handed file and a name and answers the path of the file with that name in the same set. A model can therefore read only files signed into its own bundle.

**Why a primary file.** The handover, the active-bytes bound and the backends' single-file path all take one model file; naming it by a rule the signer can follow keeps those unchanged.

**Alternatives considered.** *Hand a directory.* Rejected: a directory cannot be sealed, and the worker would read whatever is in it. *Let the config name any path.* Rejected: names are looked up in the set, never on disk.

## Risks and open questions

1. **Large vision-language models.** A language model of a few hundred megabytes counts toward `vision_max_active_bytes` (512 MiB by default); a site that needs more raises it.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next"), split out of the old 0034 item so each part lands complete.
