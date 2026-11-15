# 0034 Vision decisions

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The first part of the "recorded results" item of specs/0031 Scope: every alarm the vision worker raises becomes a decision record in `anet-records` with the models that produced it and the operator's action; reviews by a second model become advice and never remove an alarm. AGENTS.md section 3 (log every decision with input, model version, confidence, answer and the operator's action; the operator always decides), section 4 (never hide or delete an alarm automatically) |
| Affects | `anet-records` (`records.rs`: optional confidence and threshold, further models); `anet-pipeline` (sets them); `anet-serve` (`vision/supervisor.rs` and `vision/events.rs`: recording each alarm; `api/vision.rs`: `POST /v1/vision/decisions/{id}/actions`; `service.rs`: records required with `--vision`); `vision/src` (`util/dto/ClientMsgEvent`: the `decision` field; `flow/alarm/TaskAlarmEventBuilder.cc`, `TaskAlarmLlmReview.cc`, `TaskAlarmVisual.cc`: reviews as advice); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

A camera alarm today is a row in the worker's own database and an event on a stream. Nothing records which signed model raised it, how sure it was, or what the operator did about it, so a site cannot answer an auditor's "why did the system flag this, and who decided?" And a second model can silently delete an alarm before anyone sees it: a vision-language reviewer that answers "no", the visual reviewer that filters targets, or the Laya reviewer in its `review` mode. For an alarm workload that is the one thing the standards forbid.

The outcome: every alarm the worker pushes is recorded as a decision with the input's digest, the bundles (digest and version) of the models in its workflow, its confidence and the worker's executable digest; operators confirm, dismiss or reassign it by its decision id, recorded under their pseudonym; and a second model's verdict is kept in the alarm as advice, bound into the record by the input digest, while the alarm itself always reaches the operator.

## Intent

Make the alarm stream a decision stream: the worker names the models, the service records, the operator acts, and reviewers advise.

## Context

Each fact says whether it was read from source, read from our code or decided. All were checked on 2026-11-15.

- Read from source: `TaskAlarm::DispatchAlarmEvent` (`flow/alarm/TaskAlarmEventBuilder.cc`) is the only place an alarm reaches `IEventNotifier::WebSocketEventPush`, which the channel turns into an `event` frame; face and count alarms do not reach the channel.
- Read from source: an alarm's `algorithmCode` names the business algorithm, whose workflow (`ActionAlg::workFlow`) lists the atomic model codes it uses, possibly several; each code resolves through `HandedModels::Find` to the handed bundle's digest and version.
- Read from source: the event carries each target's confidence but no applied threshold; thresholds are applied per label inside the detectors and by task parameters, and none reaches the event.
- Read from source: three reviews can remove an alarm before it is recorded: `LlmReviewAlarm` (a "no" sets `filterLlmReview` and returns), `ReviewVisualAlarmEvent` (drops targets or the whole alarm), and the Laya review in `review` mode (publication `filtered`). Reviews already reach the event as `property.vlmResults` and `property.visualJudgments`.
- Read from source: the worker has no route to confirm or dismiss an alarm.
- Read from our code: `anet-records` holds decision, action and explanation records with sealed bodies, pseudonymised operators and day-key shredding; `DecisionInput` requires a confidence and a threshold; task actions are authorised as `ActOnDecision` on a `Task` resource, which Operator and Supervisor hold.

## Scope

In: the decision field on alarm events; recording each alarm; the action route; reviews as advice; the record schema change; the threat model.

Out, each recorded in TODO.md: snapshots and clips stored encrypted through `anet-records` on the retention schedule, a privacy mosaic per camera, and camera reconnects with a growing delay (specs/0040); bundles of several model files, which the vision-language and OCR models need (specs/0041); the threshold each target passed, which the detectors do not carry out; picture tasks, which answer their caller synchronously and raise no alarm; GPIO outputs on confirmation, which are host changes (specs/0039).

## Requirements

| ID | Requirement |
|---|---|
| VDE-1 | Every alarm event the worker pushes SHALL carry `decision` with `models`, each model of the algorithm's workflow in workflow order as `{code, digest, version}` from its handed bundle, and `confidence`, the largest target confidence or null when the alarm has no target. |
| VDE-2 | A review by a second model SHALL NOT remove an alarm or any of its targets: a vision-language yes/no review SHALL be kept as a `vlmResults` entry with decision `review_confirmed` or `review_rejected`, a visual review SHALL keep its judgment with `alarm_filter_applied` false and its verdict as `advice_retain`, and the Laya review SHALL run as in `observe` mode whatever its setting. |
| VDE-3 | The service SHALL record each alarm event as a decision: input task `vision:<algorithmCode>`, reference `<videoChannelId>/<messageId>`, digest the SHA-256 of the event bytes as received; the first model as the decision's model and the others as further models; the worker's executable digest as the runtime; answer real, urgency the alarm's category, no assignee; the confidence; no threshold; sent to a person. IF a model's digest is not in the active set or its version differs, or `decision` is malformed, THEN the worker SHALL be ended as a protocol violation. |
| VDE-4 | The event published to streams SHALL carry `decision` as `{id, models}`; IF the record cannot be written, THEN the event SHALL still be published, with `decision` as `{error}`, and the failure logged. |
| VDE-5 | `DecisionInput.confidence` and `threshold` SHALL be optional and `DecisionInput` SHALL list further models; records written before this spec SHALL read back unchanged. |
| VDE-6 | `anet serve --vision` SHALL refuse to start without a records directory. |
| VDE-7 | `POST /v1/vision/decisions/{id}/actions` SHALL take `confirm`, `dismiss` or `reassign` with an assignee, and a comment within the site's bound, authorised as `ActOnDecision` on task `vision`, and record it with the operator's pseudonym. |
| VDE-8 | `security/threat-model.md` SHALL state that reviewers advise and that every alarm is recorded. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VDE-1 | Catch2: an alarm event's JSON holds the workflow's handed models and the largest confidence. | Run 2026-11-15 in the native arm64 container: Catch2 `An alarm names its workflow's handed models and its confidence`: a workflow of codes 7982161, (none), 9275710, 7982161 gives the two handed models once each, in order, with digest and version, and the largest target confidence 0.95. |
| VDE-2 | Catch2: a negative vision-language review, a visual review that would drop targets, and the Laya `review` mode each leave the alarm and its targets, with the verdict kept. | Run 2026-11-15: Catch2 `Generic Laya alarm review preserves every target...` now also checks `advice_retain` beside `alarm_filter_applied` false, and the alarm, visual-flow and VLM suites (56 cases) pass. The vision-language review now returns its verdict as a `vlmResults` entry instead of a filter; the Laya `review` mode runs after publication as `observe` does. No test drives a rejecting vision-language review end to end, since it needs a model; the code path that dropped the alarm is removed. |
| VDE-3 | Linux: a stub alarm event is recorded and read back through `GET /v1/records` with its fields; an unknown model digest ends the worker. | Run 2026-11-15 in Linux, `alarms_are_recorded_as_decisions_and_acted_on`: an alarm naming the active bundle is read back through `GET /v1/records` with task `vision:15`, reference `cam-1/m-1`, the bundle's digest and version 4, confidence 0.9, no threshold, sent to a person and urgency `helmet`; an alarm naming a digest the worker was not handed ends it with `was not handed` recorded. |
| VDE-4 | Linux: the streamed event carries the decision id. | Run 2026-11-15 in Linux: the event read from `GET /v1/vision/events` carries `decision.id` and the model list. |
| VDE-5 | Unit tests: the pipeline's records read back; a record without confidence or threshold round-trips. | Run 2026-11-15: `anet-records` `optional_scores_and_further_models_round_trip` and the 10 existing records tests pass; the pipeline writes its confidence and threshold as before (its record assertion now compares `Some(0.8)`); clippy clean on `anet-pipeline`. |
| VDE-6 | Linux: a vision service without records does not open. | Run 2026-11-15 in Linux, `a_vision_service_needs_records`: the service refuses to open, naming the records directory. |
| VDE-7 | Linux: an Operator confirms, an Observer is refused, the action reads back with a pseudonym. | Run 2026-11-15 in Linux: an Observer's confirm is 403, an Operator's dismiss with a comment is 204 and reads back as an action with a 64-character pseudonym in place of the name. |
| VDE-8 | The threat model's diff. | Done 2026-11-15: the threat model's review row now states the control. |

## Design

**Where the models come from.** The worker knows which bundles it was handed and which atomic codes the alarm's workflow uses, so it names them; the service checks each against the active set it handed over, so a worker cannot name a model it was not given.

**Why one record per alarm with several models.** An alarm is one decision made by a workflow; recording it once with every model keeps the decision count equal to the alarm count and lets an auditor see each model's version.

**Why the input digest covers the whole event.** The event holds the targets, the media paths and the reviewers' verdicts; hashing the bytes the service received binds all of them to the record without a second schema for reviews.

**Why no threshold.** Thresholds are applied per label in several places (Context) and none survives to the alarm; recording one would be invented. Every vision alarm goes to an operator, so the threshold that decides "send to a person" is not used. Carrying each target's threshold out of the detectors is left to specs/0040.

**Alternatives considered.**
- *A separate vision record type.* Rejected: the operator action, shredding and reading paths already exist for decisions.
- *Keep reviewers that drop alarms, record the drop.* Rejected: the standards forbid hiding an alarm automatically; the operator decides.

**Trade-offs.** Sites that relied on a reviewer to cut false alarms now see them, marked as rejected by the reviewer; that is the operator's call to make.

## Risks and open questions

1. **More alarms reach operators.** Decided: accepted, as above; the reviewer's verdict sits on each alarm so a console can sort by it (specs/0035).
2. **A compromised worker records false decisions.** It can name only handed models and the records are the worker's account of events, as before; the threat model says so.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next"). The old "recorded results" item is split: this spec, specs/0040 (evidence storage, mosaic, reconnects) and specs/0041 (models of several files), so each lands complete.
- 2026-11-15: Implemented. Checks run: macOS `cargo test -p anet-records` and `-p anet-serve --lib`, clippy with `-D warnings` on `anet-records`, `anet-pipeline` and `anet-serve` on macOS and Linux; Linux arm64 all 18 tests of `tests/vision.rs` but the two-minute never-ready test, with the rebuilt RV1126B worker; Catch2 full suite before the fix of one duplicated merge, then the alarm suites (56 cases) after it. The pipeline's own integration tests, which need OpenVINO, were not run here.
