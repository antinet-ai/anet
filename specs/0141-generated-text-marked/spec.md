# 0141 Text a model wrote is marked as generated

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's instruction of 2026-12-09, which hands every open decision to Claude ("all decsions are on you including critical ones"); the decision "AI Act Article 50" in `TODO.md` |
| Affects | `engine/crates/anet-serve` (`api/generated_mark.rs`, new; `api/mod.rs`: the mark on the routes that return model-written text; `tests/service.rs`), `docs/engine.md`, `specs/0012`, `specs/0015` (status logs) |
| Approved by | Ibrahim Rayamah, 2026-12-09, by the instruction quoted above |
| Model change | No |

## Problem and outcome

A vendor or site that puts Antinet in front of people in the EU must be able to show that text a model wrote is marked as generated, and that people know when they deal with a model. Today an answer is generated text only by convention: nothing in it says so in a form a program can check, so a vendor building on Antinet has nothing to point an auditor at.

Outcome: every answer of the service that carries model-written text carries a machine-readable mark, the documentation says what the mark is and what the vendor or site still owes its own users, and the decision is recorded where the explanation and serve specs are.

## Intent

Treat Article 50 as applying to Antinet, mark generated text on every route that returns it, and state the division of duties.

## Context

- **Cited** (Regulation (EU) 2024/1689, Article 50): paragraph 1 requires providers to design AI systems that interact directly with people so the people are told they are dealing with an AI system, unless that is obvious; paragraph 2 requires providers of systems that generate synthetic text, audio, images or video to mark the outputs in a machine-readable format and make them detectable as generated, except where the system performs an assistive function for standard editing or does not substantially alter the input; paragraph 4 puts a disclosure duty on deployers that publish generated text to inform the public on matters of public interest.
- **Cited** (reports of the Digital Omnibus, Regulation (EU) 2026/1744, in force 27 July 2026): Article 50 was not postponed and applies from 2 August 2026; marking of outputs of systems placed on the market before that date had a grace period to 2 December 2026. The high-risk duties moved to 2 December 2027.
- **Read from source** (`anet-serve/src/api/mod.rs` at `6c72af47`): model-written text leaves the service on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/audio/translations` and the decision explanation at `/v1/tasks/{task}/decisions/{id}/explanation`. Transcriptions return what was said, not new text, and the decision routes return labels and scores.

## Scope

In: the machine-readable mark on those five routes, whole and streamed, refusals included; the documentation of what the mark means and what a deployer still owes.

Out: watermarks inside the text itself, which no accepted method gives for text yet and which would change the words a decision record holds; the visible label on screens a vendor or site builds, which is theirs; the operator console, whose chat is plainly a chat with a model.

## Requirements

| ID | Requirement |
|---|---|
| AIM-1 | Every response of `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/audio/translations` and `/v1/tasks/{task}/decisions/{id}/explanation` SHALL carry the header `anet-content-origin: ai-generated`, streamed or whole. |
| AIM-2 | No other route SHALL carry the header. |
| AIM-3 | The engine documentation SHALL state what the header marks, and that the vendor or site that shows generated text to people tells them it was written by a model where that is not obvious and discloses it where Article 50(4) applies. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| AIM-1 | Service test: a whole and a streamed chat answer carry the header. Code read of the five routes. | Passed 2026-12-09 on macOS arm64: `model_written_answers_are_marked_as_generated` (`anet-serve/tests/service.rs`); the layer is on exactly the five routes in `api/mod.rs`. |
| AIM-2 | The same test: `/v1/models` has no header. | Passed 2026-12-09 on macOS arm64, same test. |
| AIM-3 | `docs/engine.md` read. | Written 2026-12-09. |

## Design

A response layer on each of the five routes inserts the header after the handler has answered, so a streamed answer carries it in its head and a refusal carries it too, which keeps a caller's check to one header. The value is fixed: the model's name is already in every answer's body.

Alternatives: a field in the JSON body would change the wire shapes the OpenAI and Anthropic SDKs read; a mark inside the text would change the words and be lost in any copy; marking every route would make the mark mean nothing.

Decision on the open question (2026-12-09, under the delegation): Antinet treats itself as a provider of a system that generates text, so it marks; it does not treat explanation and chat as exempt, because the exemption covers assistive editing and output that does not substantially alter the input, and an explanation is new text. Reversible: the header can be dropped or extended without changing any answer body.

## Risks and open questions

- The Commission's guidelines and code of practice on marking may name a format; the header is then changed to it, which touches one module.
- A legal opinion was not taken; the decision rests on the regulation's text and the reports cited above.

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-09 | Draft | Claude for Ibrahim Rayamah | Written to close the Article 50 decision. |
| 2026-12-09 | Approved | Ibrahim Rayamah | By the instruction of 2026-12-09 quoted in the header. |
| 2026-12-09 | Implemented | Claude for Ibrahim Rayamah | Every requirement's check ran and passed on macOS arm64. |
