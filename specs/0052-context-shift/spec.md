# 0052 A context shift that drops only what it must

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The context-shift finding of specs/0050 in TODO.md, and a clear refusal for a conversation that cannot fit the model's context. AGENTS.md "Critical Constraints" (explicit errors, no silent failure) |
| Affects | `anet-explain` (`chat.rs`: `context_shift`; `errors.rs`: the `ConversationTooLong` refusal); `anet-serve` (`errors.rs`: its code; `worker/protocol.rs`: the refusal on the wire, protocol version 3; tests); `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16 ("Fix context shift") |

## Problem and outcome

A vendor's assistant that keeps a long conversation going eventually sends more than the model's context holds. The worker then drops earlier turns, which is the context shift. Today it drops far more than it must:
- To decide when to stop, it measures the conversation it has not shortened yet, so the measure never falls.
- It therefore drops every turn it is allowed to, keeping only the first exchange and the last two questions.

The model loses context the site paid for. A conversation that cannot fit at all fails as an internal error ("No deletable messages", or a failed decode) instead of telling the application what to do.

Outcome:
- An over-long conversation keeps every turn that fits.
- One that cannot fit is refused with 400, naming its length and the context's, which the application can act on, for example by trimming or summarising.

## Intent

The shift drops the oldest droppable turns only until the conversation fits. A conversation that still does not fit is refused, never half-read.

## Context

- Read from our code, 2026-11-16 (`anet-explain/src/chat.rs`):
  - `sync_context_with_render` calls `context_shift` when the render is longer than the context, then renders again and reads it. Generation calls it too when the context fills while answering.
  - `context_shift` keeps the system message, the first user message and what follows it up to the second user message, and the last two user messages with everything after them. Between those it drops whole turns, oldest first, doubling how many it drops each step (2, 4, 8 messages). It stops when the render is at most half the context, or when nothing droppable is left.
  - Its loop measures `render_as_chunks()`, which renders `self.extra.messages`, not the shortened copy it is changing, so the stop test never sees the shortening.
  - With fewer than three user messages it fails with `ShiftError::Message` ("No deletable messages", "Less than two user messages"). That surfaces as a failed request, not a refusal.
  - Nothing checks the result: a conversation still longer than the context goes on to be read and fails in the decode.
  - A refusal anywhere in an error's chain of sources reaches the service as `ServeError::Refused`, which answers 400 with its code (`Refusal::found_in`). The worker channel carries refusals as `WireRefusal`.
  - The site's context size is at least 512 tokens (`MIN_CONTEXT_TOKENS`).
- The count routes of specs/0050 count the full request (RSP-12) and are not changed.

## Scope

In:
- Measuring the shortened conversation.
- The refusal when it cannot fit, on every path that shifts.
- The refusal on the worker channel.

Out:
- Which turns are kept: the first exchange and the last two questions stay protected, as designed.
- Summarising dropped turns.
- How an answer ends when the context fills during generation and the shift cannot free room. It ends as a failed generation does today, recorded in TODO.md as a follow-up.

## Requirements

| ID | Requirement |
|---|---|
| SFT-1 | WHEN the shift drops turns, it SHALL measure the conversation as shortened so far, and SHALL stop as soon as that measure is at most half the context, keeping every turn it has not yet dropped. |
| SFT-2 | IF the conversation is still longer than the context once the shift has dropped all it may, or has nothing it may drop, THEN the worker SHALL refuse the request with `ConversationTooLong`, naming the conversation's length in tokens and the context's, before any of it is read. Its history SHALL be left as before the request. |
| SFT-3 | The service SHALL answer that refusal with 400 and the code `conversation_too_long` on every chat route, and in the worker process as in process. |
| SFT-4 | The worker channel SHALL carry the refusal at protocol version 3. A worker of another version is refused at the handshake. |
| SFT-5 | TODO.md SHALL mark the finding fixed. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SFT-1 | Real-model test with the site context at 512 tokens: a conversation over 512 whose first droppable turn holds most of its length is answered. The run's input tokens equal the count of the same conversation without that one turn, so every later turn was kept. | Run 2026-11-16, test model, site context 512: `tests/model.rs` `the_context_shift_drops_only_what_it_must`. The 627-token conversation is answered, and the run read 100 tokens, exactly the count of the same conversation without its one long turn. With the old measure put back for a check, the same test fails, so it guards the defect. |
| SFT-2, SFT-3 | Real-model tests at 512: a single question of more than 512 tokens, and two turns longer than 512, are refused 400 with `conversation_too_long` and both numbers in the message. The model then answers a short request, so the refusal left it serving. Run in process and with `ANET_TEST_ENGINE=worker`. | Run 2026-11-16, in process and with `ANET_TEST_ENGINE=worker`: `a_conversation_too_long_for_the_context_is_refused`. A single question of about 970 tokens, and two turns longer than 512, are refused 400 with `conversation_too_long` and a message naming the context of 512, on the Responses route. The chat-completions route refuses the same way. A short request is then answered 200. |
| SFT-4 | The protocol test's refused versions include 2. The worker suite runs the refusal over the channel. | Run 2026-11-16: `tests/worker.rs` refuses versions 1, 2 and 4 at the handshake. The refusal crossed the worker channel in the worker-mode run. |
| SFT-5 | TODO's diff. | Run 2026-11-16: TODO.md marks the finding fixed and adds the follow-up named under Scope. |

## Design

- **Measuring the shortened list:** `context_shift` measures the copy it shortens, through a render function that takes a message list (`render_messages`). `render_as_chunks` becomes that function applied to the worker's own messages.
- **The refusal:** after the loop, the shortened render is measured once more. If it is longer than the context, the shift returns `ShiftError::Refused(Refusal::ConversationTooLong { tokens, context })`, carried as a source so `Refusal::found_in` finds it. The cases that end the shift early (no first user message, nothing droppable, fewer than two user messages) are the same refusal, carrying the unshortened length.
- **The rest of the path:** `complete` already restores the previous messages and media on a refusal before the answer starts, and reports it through `started`. The service maps it like the other refusals, and the worker channel gets a `WireRefusal` variant with both numbers.
- **Alternatives:**
  - *Truncating a single long message.* Not chosen. It silently changes what the user asked, which the project's rules forbid.
  - *Refusing every over-long conversation without shifting.* Not chosen. The shift is the established behaviour of specs/0015, and it keeps long conversations going.
- **Reversible:** the protected turns and the half-context target stay as they were.

## Risks and open questions

- The doubling can still overshoot: when two dropped turns are not enough, it drops four more, then eight. The target of half the context stays, so the next turns have room.

## Status log

- 2026-11-16: Drafted and approved by Ibrahim Rayamah ("Fix context shift"), after the finding was traced to the measure, the early-failure cases and the missing final check.
- 2026-11-16: Implemented on macOS arm64 as the evidence rows record.
  - Checks: `cargo test --workspace --no-fail-fast` with every test setting, 597 passed and 1 failed. The failure was `loads_lazily_answers_and_reuses_the_prefix`, on its wall-time check while 17 model tests loaded at once; it passed alone twice and is recorded in TODO.md. The worker-mode run of the model, media and worker suites, 29 passed. Clippy with `-D warnings` on `anet-explain` and `anet-serve`, and `cargo fmt --check`.
  - Implementation decisions: the early-failure cases of the old shift (`ShiftError::Message`) became the same refusal. An index that cannot be missing, the user message after the turns to drop, is an explicit `ShiftError::Turns` rather than a substitute value. The refusal's token count is a `u64`, so no count is clamped.
