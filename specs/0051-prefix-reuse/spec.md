# 0051 Prefix reuse that holds for repeated and growing conversations

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The prefix-reuse finding of specs/0050 in TODO.md: the chat worker reads again a prompt it already holds. specs/0015 promised a loaded model that "reuses the prefix" of a conversation, and AGENTS.md section 2 caps the engine's CPU use, so prefill the engine does not need is waste on the floor machine. |
| Affects | `anet-explain` (`tokenizer.rs`: `find_chunks_prefix_difference`; `chat.rs`: what the worker records of its context after an answer); `anet-serve` (`tests/model.rs`); `specs/0050` (status log); `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16 ("Fix reuse first") |

## Problem and outcome

An application that keeps a conversation going sends the whole conversation each turn, as the chat APIs require. Antinet's worker keeps the previous turn in its context, but it reads the whole prompt again whenever the new prompt either repeats the previous one or extends it. Those are the two common cases: a retried request, and a conversation that grew by a turn.

Measured on 2026-11-15 on the test model: a repeated 33-token prompt over a 41-token context kept 0 tokens. On the 4-core floor machine, every extra turn of a long conversation costs a full prefill, which grows with the conversation.

Outcome:
- A repeated request reads one token anew.
- A request that adds a turn reads only what follows the part the worker already holds.
- The Responses usage reports the reused tokens as `cached_tokens`.

## Intent

The worker keeps every token of its context that the new prompt starts with, and nothing it does not hold.

## Context

- Read from our code, 2026-11-16:
  - `find_chunks_prefix_difference` (`anet-explain/src/tokenizer.rs`) finds the first chunk whose id differs, then compares tokens inside it. Text chunks are named by a hash of their tokens. When one chunk's tokens are a prefix of the other's, it finds no differing token and returns the chunk's start, which is 0 for a text-only conversation, since `tokenize_conversation` renders it as one text chunk. Its unit tests cover chunk-level prefixes and a token difference inside a chunk, but not a token-level prefix.
  - Generation decodes every sampled token into the context, the end-of-turn token included (`sample_and_decode_next_token`, `n_past += 1`), and keeps them in `tokens_written_until_now`.
  - After an answer, `complete` and `ask` replace the worker's record of its context (`extra.context.chunks`) with a fresh render of the conversation, answer included. That render can differ from what the context holds:
    - the answer's text may tokenize differently from the tokens sampled;
    - the template may add tokens after the answer (`<|im_end|>\n`) or before it, such as an empty thinking block;
    - a capped answer was never ended.

    The comparison reads that record as the context's contents. So fixing the comparison alone would keep context positions whose tokens differ from the new prompt's.
  - `TokenizerChunks::append` joins adjacent text chunks, so the record stays one text chunk per run of text.
  - The truncate-only path of `sync_context_with_render` already handles a new prompt that ends inside the context: it trims, then reads the last token again to refresh the logits.
- Read from llama.cpp's server (`ggml-org/llama.cpp`, `tools/server`), the reference for the same problem: it keeps the tokens actually in each slot's cache and compares the new prompt with them (`get_common_prefix`). It never compares with a re-rendered conversation.

## Scope

In:
- The token-level prefix in the comparison.
- Recording what the context holds after an answer.
- Tests on the test model.

Out:
- The context-shift finding of specs/0050, which stays in TODO.md.
- Reuse across several cached conversations; the worker keeps one context per model.

## Requirements

| ID | Requirement |
|---|---|
| PFX-1 | WHEN the first differing chunks of the old and new renders are both text and one's tokens are a prefix of the other's, `find_chunks_prefix_difference` SHALL return the chunk's start plus the shorter token count. |
| PFX-2 | WHEN an answer ends, the worker's record of its context SHALL be the prompt it read followed by every token it decoded while answering, so the record's token count equals the context position. |
| PFX-3 | WHEN a request repeats the previous request exactly, the worker SHALL keep all but the last token of its prompt and read only that token, and the Responses usage SHALL report `cached_tokens` as the input tokens less one. |
| PFX-4 | WHEN a request extends the previous conversation with the answer it received and a new turn, the worker SHALL keep the leading tokens that the new render shares with the context, at least as many as the previous request's prompt shares with the new render, and SHALL read only the rest. |
| PFX-5 | IF the new render differs from the context inside the answer's tokens, THEN the worker SHALL read again from the first differing token, never keeping a position whose token the new render does not have. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| PFX-1 | Unit tests: a new chunk that extends the old, and a new chunk that is a prefix of the old. Every existing comparison test passes unchanged. | Run 2026-11-16: `anet-explain` tokenizer tests, 16 passed. The new `a_chunk_that_extends_the_old_one_shares_the_old_tokens` and `a_chunk_that_is_a_prefix_of_the_old_one_is_shared_whole` pass, and every existing comparison test passes unchanged. |
| PFX-2 | A real-model test reads the worker's statistics after an answer: `context_used` equals the record's token count. | Run 2026-11-16: no route exposes the worker's record, so this is shown through its consequence. `tests/model.rs` `the_prefix_is_reused_for_repeated_and_grown_conversations` keeps exactly the input tokens less one on a repeated request, which holds only when the record's length equals the context position. The existing statistics test in `anet-explain` (`context_used` equals prompt plus decoded tokens) passes in the workspace run. |
| PFX-3, PFX-4 | Real-model tests on the Responses route: a repeated request reports `cached_tokens` equal to its input tokens less one. A conversation extended by its answer and a new question reports at least the shared part as cached. (Changed 2026-11-17: the answer is no longer compared with a fresh load; see PFX-5 and the status log.) | Run 2026-11-16, test model, in process and with `ANET_TEST_ENGINE=worker`, both measured the same:<br>- `tests/model.rs` `the_prefix_is_reused_for_repeated_and_grown_conversations`: the repeated request kept 33 of 34 tokens (0 before), with the same answer.<br>- The conversation grown by its answer and a new question kept 30 of 56 (0 before), at least three quarters of the first prompt's 34 tokens. It stops where this model's template renders the earlier answer without the empty thinking block its prompt carried. |
| PFX-5 | A unit test where the old and new chunks differ inside the tail returns the first differing position. That what is kept is exact is shown by specs/0063 PCH-5: the logits after a kept prefix equal, bit for bit, those of the same last step reached by a straight read. (Changed 2026-11-17 from "the equality of PFX-3 and PFX-4 with a fresh model's answer at temperature 0", which no model meets: see the status log.) | Run 2026-11-16: the test answers the grown request on the reused context, waits for `keep_alive` 0 to unload the model, and answers it again on a fresh load (0 cached). The two answers are equal at temperature 0. `a_difference_inside_the_old_answer_stops_the_shared_part_there` returns the first differing position. |

## Design

- **The comparison:** in the text-and-text case, a difference inside the shorter list returns its position as before. With none, the shorter list's length is the common prefix.
- **The record:** `generate_response_until_done` appends `tokens_written_until_now` to `extra.context.chunks` when it ends. The record at that point is the prompt that `sync_context_with_render` stored. `complete` and `ask` stop replacing it with a render. A generation that fails part-way leaves the record at the prompt. The next sync then trims everything after the prompt, because the context position is above the record's length.
- **Alternatives:**
  - *Fixing only the comparison.* Not chosen. It would trust a render the context may not hold (PFX-5).
  - *Comparing token ids against the context through llama.cpp.* Not chosen. llama.cpp keeps no token list; the worker's record is the only list.
- **Reversible:** the change is local to the worker. Its cost is one possible extra read of the answer's tokens when the template renders an answer differently from how it was sampled.

## Risks and open questions

- A model whose chat template renders a previous answer differently from the answer it generated keeps less than the whole answer. That is correct, and still far more than today.

## Status log

- 2026-11-16: Drafted and approved by Ibrahim Rayamah ("Fix reuse first"), after the finding was traced to the comparison and to the worker's record of its context.
- 2026-11-16: Implemented on macOS arm64 as the evidence rows record.
  - Checks: `cargo test --workspace --no-fail-fast` with every test setting, 596 passed, 0 failed, 4 ignored. The worker-process run of the model and media suites, 17 passed. Clippy with `-D warnings` on `anet-explain` and `anet-serve`, and `cargo fmt --check`.
  - The prefix test of specs/0015 (`loads_lazily_answers_and_reuses_the_prefix`) failed once on its timing while four model tests ran at once, and passed when run alone, as before this change.
  - PFX-2 is shown through PFX-3, since the record is private to the worker. llama.cpp's server, read for this spec, keeps each slot's decoded tokens and reuses their common prefix with the new prompt (`get_common_prefix`), the design followed here.
- 2026-11-17: Windows run (Intel Core i5-11400H, AVX2, the default Vulkan build answering on the CPU; the PC's clock read 2026-11-11): `the_prefix_is_reused_for_repeated_and_grown_conversations` fails in process and through the worker, every time in four runs. The repeated request keeps 33 of 34 tokens with the same answer, and the grown conversation keeps 30 of 55, but its answer on the reused context is "Valve" and on a fresh load "Valve.". Not traced yet. One explanation, unverified: the reused context reads the 25 new tokens as one batch and the fresh one reads all 55, and llama.cpp's CPU kernels need not give the same logits for different batch sizes on x86, so greedy decoding can part at a near tie; the macOS arm64 runs gave equal answers. The speed records of specs/0063 support it: the same greedy request gives different tokens alone and in a shared batch with repack on, on macOS and on this CPU. Owed in TODO.md: run the grown prompt fresh with the batch split where the reused context splits it, to tell a numerical difference from a reuse defect (PFX-5).
- 2026-11-17: Verification of PFX-3 to PFX-5 corrected, on the owner's instruction to do the open TODO items. The check "the grown request answers the same on the reused context as on a fresh load" is withdrawn: specs/0063 measured that a prompt read in other step shapes gives logits that differ in the last bits, so greedy answers part at near ties (3 to 6 of 6 prompts on the test model, on macOS and on x86), which is what the Windows run showed ("Valve" against "Valve."). It is a numerical difference, not a reuse defect. `the_prefix_is_reused_for_repeated_and_grown_conversations` now checks the counts of PFX-3 and PFX-4 only; exactness is shown by PCH-5's logits test.
