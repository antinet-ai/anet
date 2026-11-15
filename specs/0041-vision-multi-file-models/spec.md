# 0041 Vision models of several files

| Field | Value |
|---|---|
| Status | Implemented |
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
| VMF-1 | `anet-trust` unit tests for each accepted and refused shape. | Run 2026-11-15: `anet-trust` `the_shape_is_one_model_its_config_and_a_change_report` accepts a bundle of `model.rknn`, `vision.rknn` and `tokenizer.json` with `model.rknn` as primary and counts all handed bytes, and refuses two `.rknn` files without `model.rknn`, a path, a hidden name, 17 data files and a bundle whose only model is of another chip. |
| VMF-2 | `anet-trust` unit tests: a named network file and table present and missing. | Run 2026-11-15: `the_config_must_agree_with_the_role_and_name_only_its_files` accepts two named networks and a named character table, and refuses a network file or table outside the bundle (a `../etc/passwd` table included). |
| VMF-3 | `anet-sign` signs a directory of three data files and refuses one with a subdirectory. | Run 2026-11-15: `anet-sign` `a_vision_model_directory_of_several_files_becomes_one_bundle` signs `model.rknn`, `vision.rknn` and `tokenizer.json`; the refusal test refuses a subdirectory, a name with a space, a wrong code and a network naming a missing file, leaving no output. |
| VMF-4 | Catch2: a model of four files is taken and its files read back; a 17th file, a repeated name and a path name are refused. Linux: a bundle of three data files reaches the stub with every file sealed. | Run 2026-11-15: Catch2 `A worker refuses models this build cannot use` (a file handed twice, a path name) and `A worker ends on a handover that breaks the protocol` (the 17th data file); in Linux `a_model_of_several_files_is_handed_over_whole` imports and activates a bundle of four files, and the stub receives `config.json`, the primary `vision.rknn` and the other two, each sealed and equal to the signed bytes. |
| VMF-5 | Catch2: each lookup finds its handed sibling and fails, naming it, when it is absent; the OCR table resolves through the four-argument call. | Run 2026-11-15: Catch2 `A model's other files are found by name only among the files handed with it`: each model finds its own sibling, never another model's or a path outside the set, and the four-argument `GetModelCfg` answers the handed character table. The RKLLM, tokenizer, native-asset, Dino and multi-network lookups call the same function; they were built for RV1126B, but none ran a real model of several files, since none is at hand. |
| VMF-6 | The threat model's diff. | Done 2026-11-15: the model row of the threat model names specs/0041, and the gap row no longer lists multi-file models. |

## Design

**One set per model.** The worker already keeps each model's descriptors together; the set gains the other data files, and a lookup takes the path of a handed file and a name and answers the path of the file with that name in the same set. A model can therefore read only files signed into its own bundle.

**Why a primary file.** The handover, the active-bytes bound and the backends' single-file path all take one model file; naming it by a rule the signer can follow keeps those unchanged.

**Alternatives considered.** *Hand a directory.* Rejected: a directory cannot be sealed, and the worker would read whatever is in it. *Let the config name any path.* Rejected: names are looked up in the set, never on disk.

## Risks and open questions

1. **Large vision-language models.** A language model of a few hundred megabytes counts toward `vision_max_active_bytes` (512 MiB by default); a site that needs more raises it.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next"), split out of the old 0034 item so each part lands complete.
- 2026-11-15: Implemented. Checks run: macOS `cargo test -p anet-trust`, `-p anet-sign` and clippy with `-D warnings` on `anet-trust`, `anet-sign` and `anet-serve`; Linux arm64 clippy on the same and all 19 tests of `tests/vision.rs` but the never-ready test, with the rebuilt RV1126B worker; Catch2 full suite 1,526 cases with the same 8 known failures. Not run: a real vision-language, OCR or Dino model of several files, none being at hand; recorded in TODO.md with the on-device checks.
