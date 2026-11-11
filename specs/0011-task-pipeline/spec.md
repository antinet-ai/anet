# 0011 Task pipeline

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The product description's decision loop: a model decides in under a second with a calibrated confidence, an unsure case goes to a person with an explanation, and every decision and action is recorded; AGENTS.md section 3 (the operator always decides, Antinet only advises, every decision logged and explained) and section 6 (Antinet never triggers machine actions) |
| Affects | New crate `anet-pipeline`; `anet-alarms` (`record.rs`, a reference helper); `engine/Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

One general pipeline joins an application's task (how to build a model's input from a case and how to read the model's answer), a decision model on the runtime, the site's confidence threshold, an explainer for the cases that go to a person, and the decision records, so that any application runs the same loop on the same infrastructure, and the first application, alarms, is one task on it rather than the shape of the engine.

## Context

Each fact says whether it was read from source or decided. All were checked on 2026-11-03.

- Read from our code: `anet-decide` loads a model under any application role (specs/0010) and answers named tensors with `DecisionModel::infer`; `anet-records` writes a decision with an input reference (task, reference, hash), the model and runtime digests, the answer, the confidence, the threshold, whether the case went to a person and an explanation digest (specs/0009); `anet-alarms` keeps alarm records with a transition history (specs/0008). Nothing joins them.
- Read from AGENTS.md: section 3 says the operator always decides, Antinet only advises, and overriding takes one tap; section 6 says Antinet never triggers machine actions by itself; section 5 says confidence is shown the same way on every screen.
- Decided: calibrated thresholds will come from the training side (MAPIE at training time, stored with each model; TODO.md); until then the site gives the threshold, and the pipeline treats it as the boundary between advice the product may show as the system's answer and advice that must go to a person first.
- Decided: the explainer is a trait; the explanation runtime of specs/0001 to 0004 implements it in a later spec once the explanation model and its prompt are chosen. Tests use a stand-in explainer and a stand-in task on the test model of specs/0005.

## Scope

In scope: the task trait, the pipeline, routing, recording, the action path, and a reference helper for alarm transitions in `anet-alarms`.

Out of scope, recorded in TODO.md as goals: the explainer on the explanation runtime, calibrated thresholds from training, the real alarm and sensor tasks (model exports), and operator screens.

## Requirements

Written in EARS form. These terms are used:

- **A task** names the role of the model it needs, builds a `TaskInput` (a reference string, the named tensors, and the SHA-256 of the tensor bytes in port order) from a case, and reads a `Verdict` (an answer and a confidence in 0 to 1) from the model's outputs.
- **The threshold** is a number in 0 to 1 the site sets.
- **A decision** is what `decide` returns: the decision id, the verdict, and the route: `Advice` when the confidence is at or above the threshold, `ToPerson` with the explanation text when below.

| ID | Requirement |
|---|---|
| PIP-1 | WHEN a pipeline is built, it SHALL refuse a model whose role differs from the task's name, a threshold outside 0 to 1, and nothing else SHALL be checked later about the pairing. |
| PIP-2 | WHEN `decide` runs, the pipeline SHALL build the input through the task, run the model once, read the verdict through the task, and IF the task returns a confidence outside 0 to 1 or the model's outputs do not fit the task, THEN it SHALL refuse without recording. |
| PIP-3 | Withdrawn 2026-11-03, replaced by specs/0012 EXP-1 and EXP-3: the explanation's digest moved to a record of its own. Was: every completed decision SHALL be recorded with the task's name, reference and input hash, the model and runtime digests, the answer, the confidence, the threshold, the route, and the explanation's SHA-256 where one was given, before `decide` returns. |
| PIP-4 | Withdrawn 2026-11-03, replaced by specs/0012 EXP-1 and EXP-3: the explanation is written after `decide` returns and its failure is reported through the handle. Was: WHEN the confidence is below the threshold, the pipeline SHALL ask the explainer for an explanation and SHALL return the route `ToPerson` with it; IF the explainer fails, THEN the decision SHALL still be recorded as sent to a person without an explanation digest, and `decide` SHALL return an error that carries the decision id and the cause. |
| PIP-5 | WHEN `act` is called with a decision id, an operator and an action, the pipeline SHALL record the action and nothing else; the pipeline SHALL expose no call that acts on equipment or a source system. |
| PIP-6 | The pipeline SHALL be usable from several threads at once and SHALL serialise decisions through the model's own worker, so two decisions never interleave in the records in a different order than they ran. |
| PIP-7 | `anet-alarms` SHALL give a stable reference string for an alarm transition (source, condition name, branch and transition index) that a task can use, and SHALL refuse an index past the history. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| PIP-1 | Tests build a pipeline with a model of another role and with thresholds of 1.5, -0.1 and NaN, and with 0 and 1. | macOS arm64, 2026-11-03: `pairing_and_threshold_are_checked_when_the_pipeline_is_built` passes (`RoleMismatch` names both roles). |
| PIP-2 | Tests use a stand-in task on the test model that returns a confidence of 2 and one that asks for an output the model lacks, and check that nothing was recorded. | macOS: `bad_tasks_are_refused_before_recording` passes; the records' sequence number is unchanged after both refusals. |
| PIP-3 | A test decides and reads the record back field by field, including the input hash recomputed from the tensors. | macOS: `decisions_are_routed_and_recorded` reads back task, reference, input hash (recomputed with `input_digest`), model digest and version, runtime digest, answer, confidence, threshold, route and explanation digest. |
| PIP-4 | Tests set a threshold above and below the verdict's confidence and check the route and the explanation digest; a failing stand-in explainer gives the error with the id and a record sent to a person without a digest. | macOS: the same test routes 0.9 as advice, 0.3 to a person with the stand-in's text and its digest, and 0.8 at the threshold as advice; `a_failing_explainer_keeps_the_record_and_reports_the_id` passes. |
| PIP-5 | A test records an action and reads it back; reading the public API shows no other effect. | macOS: `actions_are_recorded_against_the_decision` passes with the operator read back as the pseudonym. The crate's public API is `Pipeline::new`, `decide`, `act`, `threshold`, `task` and `input_digest`; nothing touches a source system. |
| PIP-6 | A test runs decisions from eight threads and checks every decision is recorded once; the order follows from the pipeline-level lock around run and record. | macOS: `decisions_from_several_threads_are_all_recorded` passes. |
| PIP-7 | Tests read the reference for an existing and a missing transition index, with and without a branch. | macOS: `transition_references_name_the_alarm_and_the_index` in `anet-alarms` passes. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; tests on macOS and on Linux in Docker with the OpenVINO archive. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; the 6 pipeline tests and the `anet-alarms` test pass on macOS arm64 and on Linux arm64 in Docker. Nothing has run on Windows. |

## Design

- **Crate `anet-pipeline`**, depending on `anet-decide`, `anet-records`, `anet-trust`, `serde`, `serde_json`, `thiserror`. `Task` is a trait with an associated `Case` type; `Explainer` is a trait with `explain(&CaseSummary, &Verdict) -> Result<String, ExplainError>`. `Pipeline::new(task, model, explainer, records, threshold)` checks PIP-1. `decide(&self, case)` does PIP-2 to PIP-4; `act(&self, action)` does PIP-5. The input hash is the SHA-256 over each tensor's name, element kind, shape and native-endian bytes in port order.
- **Stand-in task for tests.** `ScoredSum` on the specs/0005 test model (`scores = (left + right) * weights`): the answer is "real" when the first score is positive, the confidence is the last score divided by 200, clamped; so inputs choose the confidence and a test can sit on either side of the threshold.
- **Alarm reference.** `AlarmRecord::transition_reference(index)` returns `<source>/<condition name>[@<branch>]#<index>` or `None` past the history.

Alternatives considered: a pipeline that loads its own model (rejected: the budget and the runtime belong to the product's start-up, and a model may serve several pipelines); recording only cases sent to a person (rejected by section 3: every decision is logged); a default explainer that returns nothing (rejected: a missing explanation must be an error the product sees).

## Risks and open questions

- The confidence is whatever the task computes until calibration arrives; a task must document how it derives it, and the threshold the site sets means nothing more than "below this, a person looks first".
- Latency under one second is the model's and the budget's doing (specs/0004, 0005); the pipeline adds a record write per decision, which the security log makes durable before returning.

## Status log

- 2026-11-03: Draft written from the three crates it joins and AGENTS.md; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: the role check at construction, every decision recorded before return, a failing explanation reported as an error with the record kept, and no call that acts on equipment.
- 2026-11-03: Implemented as `anet-pipeline`, with `DecisionModel::version` and `runtime_digest` added to `anet-decide` and `AlarmRecord::transition_reference` to `anet-alarms`. Evidence recorded above; the spec stays Approved until the Windows run; the goals are in TODO.md.
- 2026-11-03: PIP-3 and PIP-4 withdrawn by specs/0012, which moves the explanation off the run lock and into a record of its own; the other requirements stand.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: the Windows run of `anet-pipeline` and `anet-alarms`. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `anet-pipeline` `tests/pipeline.rs` 10 of 10 with `ANET_TEST_OPENVINO_DIR`, after the DEC-8 path fix of specs/0005.
