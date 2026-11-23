# 0091 Template settings per model in the site settings

| Field | Value |
|---|---|
| Status | Approved |
| Implements | TODO.md ".NET callers cannot switch a model's thinking off (found 2026-11-16 in specs/0057)" |
| Affects | `engine/crates/anet-trust` (`ServeSettings.template_defaults` and its checks), `engine/crates/anet-serve` (`api/bounds.rs`, where a request's template settings are bounded), their tests, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-23, by delegation ("finish your duties, there are many stuff to do") |

## Problem and outcome

A model's chat template takes settings such as `enable_thinking`, which the service reads only from the request field `chat_template_kwargs`. The OpenAI .NET library adds such a field only through an experimental API (`SCME0001`), so a vendor on Microsoft.Extensions.AI cannot switch a model's thinking off, and pays for the thinking tokens of every call on the site's CPU.

Outcome:
- A site's ConfigureAdmin sets template settings per model once, in the site settings.
- Every chat request to that model gets them, on every route, and a request that sends a setting itself overrides that one setting.

## Intent

Let the site set a model's template settings once, so no client has to send them.

## Context

- **Read from source, 2026-11-23:**
  - `bound_request` in `anet-serve/src/api/bounds.rs` bounds `chat_template_kwargs` (at most 16 variables, names of 1 to 64 bytes, boolean values) into `CompletionOptions.template_variables`. The chat route, the Messages route (`api/messages.rs`) and the Responses route (`api/responses/translate.rs`) all build a `ChatCompletionRequest` and go through `bound_request`.
  - `ServeSettings` in `anet-trust/src/access/sessions.rs` holds the service's settings, refuses unknown fields, defaults fields added later, and is checked by `ServeSettings::validate` before it is stored.
- **Read from the test model's chat template:** with `enable_thinking` false, the Qwen3 template appends an empty thinking block to the generation prompt, so the prompt grows by a few tokens.

## Scope

In scope: the settings field, its checks, the merge with the request's settings.

Out of scope: template settings other than booleans (the request field takes booleans only today), defaults per program or per person.

## Requirements

| ID | Requirement |
|---|---|
| TPD-1 | `ServeSettings` SHALL hold `template_defaults`, a map from a model name to its template settings (name to boolean), empty by default, so settings written before it still open. |
| TPD-2 | `ServeSettings::validate` SHALL refuse more than 64 models, a model name of 0 or more than 128 bytes, more than 16 settings for one model, and a setting name of 0 or more than 64 bytes, as it refuses other settings. |
| TPD-3 | WHEN a chat request names a model with template defaults, the service SHALL render its prompt with those settings, overridden one by one by the settings the request sends. A request to another model SHALL get none of them. |
| TPD-4 | The merged settings SHALL stay within the request bound of 16 settings; IF the merge would exceed it, THEN the request SHALL be refused naming `chat_template_kwargs`. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| TPD-1 | `anet-trust` test: settings without the field open with an empty map; the field round-trips. | |
| TPD-2 | `anet-trust` test: each bound refused. | |
| TPD-3 | `anet-serve` unit tests of the merge; a model test on the test model: a request without the field, with the default `enable_thinking: false`, reads the same prompt tokens as one that sends `false`, and fewer than one that sends `true`. | |
| TPD-4 | `anet-serve` unit test. | |

## Design

**Per model, in the site settings.** The settings belong to the model's use on the site, not to a client, and the site settings are already where a ConfigureAdmin bounds what the service does, recorded on every change.

**The request wins per setting.** A client that knows a setting keeps control of it; a client that sends nothing gets the site's choice.

## Risks and open questions

None.

## Status log

- 2026-11-23: Drafted and approved under Ibrahim Rayamah's instruction of that day.
