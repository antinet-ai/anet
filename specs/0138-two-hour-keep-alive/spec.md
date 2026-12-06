# 0138 A model stays loaded for two hours by default

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | Ibrahim Rayamah's decision of 2026-12-06, after a 33-second wait in the console chat on the home floor box: "that should be the baseline rule, it can even be 2 hours" |
| Affects | `engine/crates/anet-trust/src/access/sessions.rs` (`ServeSettings::default`), its tests, `docs/engine.md` |
| Approved by | Ibrahim Rayamah, 2026-12-06: "Yes to both" (approve spec 0138) |
| Model change | No |

## Problem and outcome

A person who asks a model a question after five quiet minutes waits for the model to load again and to read the whole conversation from the start: on the home floor box (Ryzen 5 4500U, 8 GB) the wait was 33 seconds where an answer otherwise starts in under a second. At a site, people work in bursts with pauses longer than five minutes, so the first question after every pause is the slow one.

Outcome: on a new site, a model stays loaded for two hours after its last request, so a pause in work does not cost a reload; a site can still set any other value.

## Intent

Raise the default of `serve.keep_alive_seconds` from 300 to 7200.

## Context

- **Measured** (home floor box, 2026-12-06, anet log): the model was unloaded for idleness six times in one evening, each about 6.5 minutes after its last request (the 300-second keep-alive plus the time the answer took). A reload took 9.3 seconds from verification to loaded.
- **Measured** (same box, 2026-12-06, through cnet): a 1,401-token conversation read from the start took 17.7 s; the same conversation with one more turn, its prefix kept by the loaded model, took 0.6 s with 1,400 tokens cached. A 2,798-token conversation from the start took 36 s.
- **Read from source** (`engine.rs` at `12e9ea82`): a request for another model while `max_loaded_models` are loaded unloads an idle one first (`unload_one_idle`), so a longer keep-alive never refuses a load; a model's cached prefixes go with it when it unloads.
- **Read from source** (`sessions.rs`): `keep_alive_seconds` is a site setting written at setup; a negative value never unloads and 0 unloads at once. A request may set its own `keep_alive`.
- **Decided by** the owner: two hours.

## Scope

In scope: the default for new sites.

Out of scope: sites already set up, whose stored settings keep their value (a ConfigureAdmin changes them with `PUT /v1/settings`); per-request `keep_alive`; keeping cached prefixes across an unload.

## Requirements

| ID | Requirement |
|---|---|
| KAD-1 | The default site settings SHALL set `serve.keep_alive_seconds` to 7200. |
| KAD-2 | WHEN a request needs another model while the loaded limit is reached, the engine SHALL still unload an idle model to load it, however long that model's keep-alive. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| KAD-1 | Unit test in `anet-trust`: `ServeSettings::default().keep_alive_seconds == 7200`; `anet setup` on a fresh home writes 7200. | Passed 2026-12-06 on macOS: `a_model_stays_loaded_two_hours_by_default`, and all `anet-trust` tests (182 passed) with clippy clean. A new site's access store is created with `Settings::default()` (`access/mod.rs`, read from source), so setup writes 7200. The home floor box, set up before this change, was set to 7200 with `PUT /v1/settings` (`settings_changed` in its security log, 01:59:10 UTC). |
| KAD-2 | The existing `anet-serve` engine test that loads a second model past the limit passes unchanged with the new default. | Passed 2026-12-06 on macOS: `room_is_made_from_the_longest_idle_model_and_never_from_one_in_use` and the other `engine::` tests (3 passed). |

## Design

One constant changes in `ServeSettings::default`; `docs/engine.md` states the default where it lists the serve settings.

Alternatives considered:
- **Never unload by default**: a site that runs several models on a small machine would keep the one it used last in memory for good, holding RAM the rest of the machine may need; two hours covers a working pause and still frees memory overnight.
- **Keeping cached prefixes on disk across an unload**: removes the re-read but not the reload, and costs disk writes per conversation; a separate change if pauses longer than two hours matter.

## Risks and open questions

- A model idle for up to two hours keeps its memory: on the 8 GB floor box, about 5 GB. The engine's memory cap still applies, and another model's load still evicts it (KAD-2).

## Status log

| Date | Status | By | Note |
|---|---|---|---|
| 2026-12-06 | Draft | Claude for Ibrahim Rayamah | Written after the owner's 33-second wait and decision. |
| 2026-12-06 | Approved | Ibrahim Rayamah | "Yes to both". |
| 2026-12-06 | Implemented | Claude for Ibrahim Rayamah | Default changed and checked; the floor box set to the same value. |
