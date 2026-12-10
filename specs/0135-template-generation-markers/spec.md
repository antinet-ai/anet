# 0135 Chat templates that mark the assistant's turn for training

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's request of 2026-12-05 to run LFM2.5-8B-A1B on anet on the x86-64 floor machine as the fast tier of a two-machine router; the standing rule that every failure found is recorded and fixed in the next spec |
| Affects | `engine/crates/anet-explain` (`template.rs` and a new `template_markers.rs`: how a model's chat template is prepared before it is compiled; their tests) |
| Approved by | Ibrahim Rayamah, 2026-12-05 ("Approve spec 0135 and implement the fix") |

## Problem and outcome

A site that imports a current language model whose chat template marks the assistant's turn with `{% generation %}` … `{% endgeneration %}` cannot use it: the engine refuses to start the model with `Failed getting chat template from model: … unknown statement generation`. LFM2.5-8B-A1B, the model chosen for the floor machine's fast tier, is one of these (measured below). The model's weights load and are repacked for the CPU, and then the chat step fails, so the site gets nothing.

Outcome: such a model loads and answers through the engine, and its template writes exactly the prompt the model was trained on, turn after turn.

## Intent

Treat the training-only markers `generation` and `endgeneration` as a block that writes its contents unchanged, keeping the whitespace trimming the markers ask for, and change nothing for every other template.

## Context

- Measured 2026-12-05 on the floor machine (Ryzen 5 4500U, commit `75d622af`): `anet-coverage speed ~/models/lfm25/LFM2.5-8B-A1B-Q4_0.gguf --threads 5` loaded and repacked every weight tensor (`q4_0_8x8`), then failed with `Could not set up the run at step engine: ChatTemplate`.
- Measured: the model file (official LiquidAI `LFM2.5-8B-A1B-Q4_0.gguf`, SHA-256 `48ed1465…e715`, checked) holds a 4,621-byte chat template whose assistant branch is wrapped in `{%- generation -%}` … `{%- endgeneration -%}`.
- Measured with the engine's template library at its locked version (minijinja 2.19.0) in a scratch program: `{%- generation -%}x{%- endgeneration -%}` fails to compile with `SyntaxError: unknown statement generation`.
- Measured: with the two markers removed, the same library with the `pycompat` methods the engine already registers renders the whole template correctly for a system message, two user turns and an assistant turn: earlier thinking (`<think>…</think>`) is dropped from the history as the template intends, and the generation prompt `<|im_start|>assistant\n` ends the text.
- Read from source: `ChatTemplate::new` in `template.rs` compiles the model's template through one shared `Environment` (`MINIJINJA_ENV`) and probe-renders it at load; any compile error is returned as `SelectTemplateError::CreateChatTemplate`, so the model never starts.
- Cited: the markers come from the Hugging Face `transformers` chat-template extension that records which tokens the assistant wrote, for training masks (`return_assistant_tokens_mask`). They carry no meaning when a prompt is rendered for inference; the block's contents are written as if the markers were absent.

## Scope

In:
- Accepting `generation` and `endgeneration` statements, in every whitespace-control form (`{%`, `{%-`, `{%+`, and the matching closers), in a model's chat template.
- A regression test with a template that uses the markers, and the floor-machine run of LFM2.5-8B-A1B.

Out:
- Training masks themselves (no consumer in the engine needs them; the training loop is not built).
- Any other unknown statement: it stays a load error, as today.

## Requirements

| ID | Requirement |
|---|---|
| GEN-1 | WHEN a model's chat template contains a `{% generation %}` … `{% endgeneration %}` block in any whitespace-control form, the engine SHALL load the template and render the block's contents as if the markers were absent, keeping the whitespace trimming each marker asks for. |
| GEN-2 | The engine SHALL compile a template that contains neither marker from the model's template text byte for byte as before. |
| GEN-3 | IF a template has a `generation` marker without its matching `endgeneration`, or the reverse, THEN the engine SHALL refuse the template with the template-compile error it returns today. |
| GEN-4 | The engine SHALL recognise a marker only as a whole statement tag (`{%` optional `-`/`+`, whitespace, `generation` or `endgeneration`, whitespace, optional `-`/`+`, `%}`), and SHALL leave the same words elsewhere in the template (inside strings, output expressions or other statements) unchanged. |
| GEN-5 | WHEN LFM2.5-8B-A1B is loaded on the x86-64 floor machine, the engine SHALL complete the `anet-coverage speed` run and SHALL answer a two-turn chat through `anet run` after `anet import`. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| GEN-1 | Unit tests in `template.rs`: a template with `{%- generation -%}` … `{%- endgeneration -%}` and one with `{% generation %}` … `{% endgeneration %}` render the same bytes as the same template written without the markers, for a system message, two user turns and an assistant turn. | Passed 2026-12-05 on the Mac (commit `5333837f`): `assistant_turn_markers_render_as_if_absent` renders the model's own 4,621-byte template (fixture `tests/fixtures/chat_templates/assistant_turn_markers.jinja`) in both marker forms and without them to the same expected bytes; `every_whitespace_control_form_keeps_its_own_markers` in `template_markers.rs`. |
| GEN-2 | Unit test: the prepared text of a template with no marker equals the model's text; the existing template tests pass unchanged (`cargo test -p anet-explain --lib template`). | Passed 2026-12-05: `cargo test -p anet-explain --lib template` 15 passed, 0 failed, the four existing template tests unchanged among them; `cargo clippy -p anet-explain --all-targets -- -D warnings` clean. |
| GEN-3 | Unit test: a template with only `{% generation %}` fails `ChatTemplate::new` with a compile error. | Passed 2026-12-05: `an_unpaired_marker_is_refused_at_load` (either marker alone gives `SyntaxError`). |
| GEN-4 | Unit test: `{{ "{% generation %}" }}` and `{% set generation = 1 %}{{ generation }}` render unchanged. | Passed 2026-12-05: `marker_words_outside_a_marker_tag_render_unchanged`; `the_words_elsewhere_stay_as_written` adds comments, raw sections, strings inside statements and nested brackets. |
| GEN-5 | Floor machine: `anet-coverage speed` record for LFM2.5-8B-A1B Q4_0 at 5 threads; `anet import` then a two-turn `anet run`. | Partly passed 2026-12-05 on the floor machine (commit `5333837f`, 5 threads): `anet-coverage` signed, imported, verified and loaded the model and every check passed, the template among them (54 prompt tokens), 18.1 tokens/s, first token 569 ms, 5,297 MiB reserved (`results/x86-floor/`). The `speed` run passed the template step and was stopped at the owner's request before its timings. Owed: `anet import` and a two-turn `anet run` on a site the owner sets up there (`anet setup` takes the owner's own password). Listed in `TODO.md` under "Not yet verified"; the box was off the network on 2026-12-10. |

## Design

`ChatTemplate::new` prepares the model's template text before it is compiled: a small scanner walks the text, and each statement tag whose whole body is `generation` or `endgeneration` is replaced by `if true` or `endif` inside the same delimiters, so `{%- generation -%}` becomes `{%- if true -%}`. The replacement keeps each tag's own `-` or `+` markers, so the trimming the template asked for is unchanged, and a missing partner becomes the unmatched `if`/`endif` the library already refuses (GEN-3). The scanner skips `{# … #}` comments and `{% raw %}` … `{% endraw %}` sections, and only looks inside `{% … %}`, so the words elsewhere stay as written (GEN-4). A template with no marker is passed through unchanged (GEN-2).

Alternatives not chosen:
- Removing the markers outright: drops their `-` trimming, which changes the whitespace the template writes around the assistant turn and so the tokens the model sees.
- A text replace of the exact string `{%- generation -%}`: misses the other whitespace-control forms other models use, and could touch the words inside a string.
- Changing or forking the template library to add a custom statement: the library has no extension point for new statements, and a fork adds a dependency to maintain for a two-word block.

Reversible: the preparation is one function called at load; removing it returns the old behaviour.

## Risks and open questions

- A template could carry the markers inside a construct the scanner does not model (a statement split across a `{% raw %}` block in an unusual way). The unit tests cover strings, expressions, comments and raw sections; anything else fails to compile as today rather than rendering wrongly.
- LFM2.5-8B-A1B always reasons before answering; how the engine streams and caps that thinking is unchanged by this spec.

## Status log

| Date | Status | Note |
|---|---|---|
| 2026-12-05 | Draft | Written after the floor machine failed to start LFM2.5-8B-A1B at the chat-template step. |
| 2026-12-05 | Approved | Approved by Ibrahim Rayamah ("Approve spec 0135 and implement the fix"). The scanner lives in its own module, `template_markers.rs`, to keep `template.rs` short. |
| 2026-12-05 | Approved | GEN-1 to GEN-4 passed; GEN-5 loaded and answered on the floor machine; `anet import` and the two-turn `anet run` wait for a site the owner sets up there. |
| 2026-12-10 | Implemented | GEN-1 to GEN-4 passed on the Mac; GEN-5's `speed` timings and the two-turn `anet run` after `anet import` on the floor machine are owed in `TODO.md` under "Not yet verified" (owner's instruction of 2026-12-10 to finish the specs that need no floor box). |
