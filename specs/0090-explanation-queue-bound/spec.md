# 0090 A bound on the explanation queue

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | TODO.md "The explanation queue has no bound (found 2026-11-19)"; AGENTS.md section 2 (cap the engine's memory) |
| Affects | `engine/crates/anet-pipeline` (the queue, a new error), its tests, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23, by delegation ("finish your duties, there are many stuff to do") |

## Problem and outcome

A pipeline queues the explanation of every decision sent to a person and writes them one at a time (specs/0012 EXP-2). The queue has no bound. A task fed fifteen camera frames a second with a threshold above zero queues explanations faster than a 4B model writes them, and the engine's memory grows until the machine slows the vendor's software, which AGENTS.md section 2 forbids. The home example runs its camera task at threshold 0 to avoid it.

Outcome:
- A pipeline holds at most a fixed number of explanations waiting.
- A decision that arrives while the queue is full is still decided, recorded and sent to the person, and its explanation is refused at once: the refusal is written as that decision's explanation record and returned by its handle, so no decision is left without a record of what happened to its explanation.

## Intent

Bound the explanation queue, and record a refused explanation the same way as a failed one.

## Context

- **Read from source, 2026-11-23:** `Pipeline::new` makes an unbounded `mpsc::channel`; `queue_explanation` sends each job while the run lock is held, so the queue order is the record order. The worker writes each job, appends an `ExplanationRecord` whose outcome is `Written` or `Failed { error }`, and answers the handle.
- **specs/0012 EXP-3:** an explanation that fails is recorded with its error, and the handle yields an error naming the decision.

## Scope

In scope: the bound, the refusal and its record, the default limit.

Out of scope: coalescing several decisions into one explanation, priorities between decisions, a per-task limit in the site settings.

## Requirements

| ID | Requirement |
|---|---|
| EQB-1 | A pipeline SHALL hold at most its explanation limit of explanations waiting to be written, besides the one being written. The default limit SHALL be 32, and a pipeline built with a limit of zero SHALL be refused. |
| EQB-2 | IF a decision is sent to a person while the queue holds its limit, THEN the pipeline SHALL still return the decision, and SHALL append that decision's explanation record with the outcome `Failed` and an error naming the full queue and its limit, before `decide` returns. |
| EQB-3 | The handle of a refused explanation SHALL yield `PipelineError::ExplanationQueueFull`, naming the decision and the limit. IF its record cannot be appended, THEN the handle SHALL yield that records error instead. |
| EQB-4 | Explanations accepted into the queue SHALL keep the order and the guarantees of specs/0012 EXP-2 and EXP-3. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| EQB-1 | Test: a limit of zero is refused; the default is 32. | 2026-11-23, macOS arm64: `a_zero_explanation_limit_is_refused` passed (`ExplanationLimitZero`, `DEFAULT_EXPLANATION_LIMIT` 32). The queue is a `sync_channel` of the limit, filled with `try_send`. |
| EQB-2 | Test: with a limit of 2 and the explainer held, six unsure decisions are all recorded, at least three explanations are refused at once and recorded as failed with the queue named. | 2026-11-23: `explanations_beyond_the_limit_are_refused_and_recorded` passed: all six decisions recorded as sent to a person; every refused one already had its `Failed` explanation record, naming "2 explanations were already waiting", when `decide` returned. |
| EQB-3 | The same test reads the refused handles' errors. | 2026-11-23: each refused handle yielded `ExplanationQueueFull` with its decision and the limit 2. The records-error path reuses the worker's mapping; no test of its own. |
| EQB-4 | The same test opens the explainer and every accepted explanation is written, in decision order; the specs/0012 tests still pass. | 2026-11-23: the accepted explanations were written in decision order; `cargo test -p anet-pipeline` passed 12 of 12 pipeline tests and 5 of 5 explainer tests with `ANET_TEST_OPENVINO_DIR` and `TEST_MODEL`; `cargo clippy -p anet-pipeline --all-targets -D warnings` clean. |

## Design

**Refuse the explanation, not the decision.** The decision is the system's advice and the person still sees it; refusing it would leave the operator with less. The explanation is what costs a model call, so it is what gives way.

**Record the refusal now.** The refusal is written by `decide` itself, in the run lock, instead of by the worker, which is busy: the record exists before `decide` returns, and the handle answers at once instead of waiting behind a full queue.

**A fixed default.** 32 explanations at a few seconds each is a couple of minutes of backlog on the floor machine, more than a person reads. A per-task setting is a later, reversible addition.

## Risks and open questions

- A site whose explainer is slow will see refused explanations under load. That is the bound working; the records show how many.

## Status log

- 2026-11-23: Drafted and approved under Ibrahim Rayamah's instruction of that day.
- 2026-11-23: Implemented; every check run.
