# 0008 Alarm records

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | AGENTS.md section 4: the standard alarm vocabulary in the data model (active or cleared, acknowledged or unacknowledged, shelved, suppressed, priority), never hiding or deleting an alarm automatically, reading alarms in the OPC UA Alarms and Conditions form, and tracking alarm load per operator with the flood figure visible |
| Affects | New crate `anet-alarms`; `engine/Cargo.toml` |
| Approved by | Ibrahim Rayamah, 2026-11-03, who delegated the draft's review and asked for the strictest option that can be verified here |

## Intent

Every alarm the engine sees is held in one record whose states and transitions are those of ISA-18.2 and IEC 62682, filled from the OPC UA Part 9 condition fields vendors expose, so that decision models, operator screens and training labels all speak the same vocabulary, no code path can make an alarm disappear, and the alarm load of each operator is measured the way the standard measures it.

## Context

Each fact says whether it was measured, read from source, or cited. All were checked on 2026-11-03.

### ISA-18.2 and IEC 62682

- Cited, a published summary of ISA-18.2 (Process Online, "Improving alarm management with ISA-18.2: Part 2") and two vendor implementations of its state diagram (ICONICS Hyper Alarm Server, PyAutomation): the alarm states are Normal, Unacknowledged, Acknowledged, Return to Normal Unacknowledged, Latched Unacknowledged and Latched Acknowledged (for alarms that stay in alarm until reset), and the three suppression states Shelved (operator initiated, temporary), Suppressed by Design (plant-state logic) and Out of Service (maintenance). Transitions: Normal to Unacknowledged when the condition becomes active; Unacknowledged to Acknowledged when the operator acknowledges; Unacknowledged to Return to Normal Unacknowledged when the condition clears; Acknowledged to Normal when it clears; Return to Normal Unacknowledged to Normal when acknowledged and back to Unacknowledged when the condition returns; shelving, suppression and out-of-service enter from the non-suppressed states and leave to the state the process condition dictates. The standard's text itself is not public; where the summaries disagree (one diagram shelves only from Unacknowledged, the text allows it from Normal and Return to Normal Unacknowledged too), this spec follows the text.
- Cited, the same summary, Table 2 of the standard: an operator should see one alarm per 10 minutes on average ("very likely to be acceptable") and two at most ("maximum manageable"); a 10-minute period with more than 10 alarms is an alarm flood, and the target is fewer than 1 percent of such periods; the priority distribution target is 80 percent low, 15 percent medium and 5 percent high, with under 1 percent "highest" where a fourth priority exists. AGENTS.md says "10 or more" where the standard's figure is "more than 10"; this spec follows the standard and reports both the count and the threshold so a site can read either.

### OPC UA Part 9

- Read from the OPC Foundation reference, Part 9 version 1.05, clause 5.8.2 (`AlarmConditionType`): `ActiveState` (mandatory), `SuppressedState`, `OutOfServiceState`, `ShelvingState` (a `ShelvedStateMachineType` with `OneShotShelve`, `TimedShelve` and `Unshelve`), `LatchedState` (optional, with a `Reset` method that has no effect while active), and `SuppressedOrShelved` (mandatory, true whenever any of the three suppression states is true; clients typically do not display such alarms, but state transitions still occur). `SuppressedState` is set by the server for system reasons such as machinery being shut down; `OutOfServiceState` by maintenance when an instrument is removed for servicing; after a restart a state that cannot be determined is false.
- Read from clause 5.7.2 (`AcknowledgeableConditionType`): `AckedState` (mandatory; false means the condition requires acknowledgement for the reported state), `ConfirmedState` (optional), and the `Acknowledge` and `Confirm` methods.
- Read from clause 5.5.2 (`ConditionType`): `Retain` (mandatory; true marks a condition or branch as still of interest to a client, false once it is not; set false when disabled), `EnabledState` (mandatory), `Quality`, `LastSeverity`, `Comment`, `ConditionName`, `BranchId` (null for the current state, set when a previous state is kept as a branch), `ClientUserId`.
- Read from clause 4.6: `Severity` comes from the base event model with the range 1 to 1000 and is "often called alarm priority"; for alarms the clause recommends severities above 400 and leaves the subdivision of 400 to 1000 to the application. There is no normative mapping to priority names, so the mapping is the site's.
- Read from clause 5.8.17: `OneShotShelving` clears when the alarm goes inactive, `TimedShelving` holds for a fixed duration whatever transitions occur, `Unshelve` may be called from any shelved state, and a shelving state that cannot be determined after a restart is Unshelved.

### Our code

- Read from our code and AGENTS.md: nothing holds alarms yet; decision models (specs/0005) take named tensors, so the alarm record is what their input will be built from. Operator identifiers must be stored pseudonymised (section 7); this spec takes an opaque operator identifier and leaves pseudonymisation to the storage spec.

## Scope

In scope:

- The alarm record and its state machine with every ISA-18.2 state and transition, refusing transitions the standard does not define.
- Filling a record from an OPC UA Part 9 condition snapshot, and the site's mapping from severity to priority.
- Alarm load per operator over 10-minute periods with the standard's figures.

Out of scope, recorded in TODO.md as goals:

- Reading conditions from an OPC UA server (the transport), which waits for the data-source decision.
- Pseudonymising and storing operator identifiers and alarm history on disk (the storage spec).
- Shelving, suppression and out-of-service as actions the engine performs on the source system; the engine only mirrors them.

## Requirements

Written in EARS form. These terms are used:

- **A record** is an `AlarmRecord` with the alarm's identity, its ISA-18.2 state, its priority, the time of its last transition and its history of transitions.
- **The suppressed states** are Shelved, Suppressed by Design and Out of Service.
- **An annunciation** is a transition into Unacknowledged from Normal or from Return to Normal Unacknowledged, or an unshelve, unsuppress or return to service that lands in Unacknowledged.
- **A period** is a 10-minute window of wall-clock time aligned to the hour.

| ID | Requirement |
|---|---|
| ALM-1 | A record SHALL be in exactly one of Normal, Unacknowledged, Acknowledged, Return to Normal Unacknowledged, Latched Unacknowledged, Latched Acknowledged, Shelved, Suppressed by Design or Out of Service, and SHALL expose the ISA-18.2 vocabulary of that state: active or cleared, acknowledged or unacknowledged, suppressed or not, and the suppression kind. |
| ALM-2 | WHEN an event is applied (condition active, condition cleared, acknowledge, shelve with a kind and an actor, unshelve, suppress by design, unsuppress, remove from service, return to service, reset), the record SHALL move only along a transition ISA-18.2 defines, and IF the event has no transition from the current state, THEN it SHALL be refused naming the state and the event, leaving the record unchanged. |
| ALM-3 | WHEN a suppressed state ends, the record SHALL land in the state the process condition dictates: Unacknowledged if the condition is active, otherwise Normal, with a Return to Normal Unacknowledged branch when the alarm became active and cleared while suppressed and the site asks to keep such alarms. |
| ALM-4 | A record SHALL keep every transition with its event, time and actor, and the crate SHALL offer no way to remove a record or a transition; a record leaves a set only by the set's owner dropping it after it has been persisted elsewhere. |
| ALM-5 | WHEN a Part 9 condition snapshot is given (enabled, active, acknowledged, confirmed, suppressed, out of service, shelving state, latched, retain, severity, event time, condition name, source, message), the crate SHALL produce the ISA-18.2 state by the mapping in the design, and IF the snapshot is disabled, has a severity outside 1 to 1000, or combines flags no state covers, THEN it SHALL be refused naming the reason. |
| ALM-6 | WHEN the site gives its priority bands (the lowest severity of Low, Medium, High and optionally Highest, in rising order), a severity SHALL map to exactly one priority, and IF the bands are not rising or a severity falls below the lowest band, THEN the mapping SHALL be refused. |
| ALM-7 | WHEN an annunciation is recorded for an operator at a time, the alarm load SHALL report for that operator: the count in the current period, the peak period count, the average per period, the number and percentage of periods with more than 10 alarms (floods), and whether the current period is a flood, over a history the owner sizes. |
| ALM-8 | Times SHALL be given by the caller, never read from the clock inside the crate, and an event earlier than the record's last transition SHALL be refused. |

## Verification

| ID | How it is shown | Evidence so far |
|---|---|---|
| ALM-1 | Unit tests construct every state and read its vocabulary. | macOS arm64 and Linux arm64 in Docker, 2026-11-03: `every_state_has_its_vocabulary` passes for all nine states. |
| ALM-2 | A table-driven test applies every event to every state and checks the result against the transition table of the design, including every refusal. | macOS and Linux: `every_event_follows_the_table_or_is_refused` passes: 11 state rows (latching and non-latching) by 12 events, 132 cases, every refusal leaving the record unchanged. |
| ALM-3 | Tests shelve, suppress and remove from service an active and a cleared alarm, let the condition change underneath, and check the landing state. | macOS and Linux: `suppression_lands_on_the_state_the_condition_dictates` passes for six landings, including the kept and the dropped cleared alarm. The first run showed a suppression marking an alarm unacknowledged by itself; the record now leaves the acknowledgement alone until suppression ends. |
| ALM-4 | Tests read the history after a sequence; a compile-fail doc test shows the history is read-only, and the public API (`lib.rs` exports, `AlarmRecord` methods) holds no removal. | macOS and Linux: `history_is_complete_and_time_moves_forward` passes; the doc test in `lib.rs` fails to compile as intended; the API was read. |
| ALM-5 | Tests build snapshots for every state and for each refusal. | macOS and Linux: `flags_map_to_every_state` (nine states plus an active latched alarm) and `disabled_out_of_range_and_inconsistent_snapshots_are_refused` pass. |
| ALM-6 | Tests map boundary severities with three and four bands and check the two refusals. | macOS and Linux: `severities_map_to_one_priority_each` and `bands_must_rise` pass. |
| ALM-7 | Tests feed annunciations across periods and check every figure, including a flood at 11 and none at 10. | macOS and Linux: `load_figures_follow_the_standard`, `history_keeps_only_the_newest_periods` and `periods_align_to_the_hour` pass. |
| ALM-8 | Tests apply an older event and check the refusal. | macOS and Linux: covered by `history_is_complete_and_time_moves_forward`. |
| All | `cargo fmt --all`; clippy with `-D warnings` on all targets for macOS, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; tests on macOS and on Linux in Docker. | 2026-11-03: `cargo fmt --all` clean; clippy clean with `-D warnings` on all targets for macOS arm64, `x86_64-linux-android` and `x86_64-pc-windows-msvc`; 11 unit tests and 1 doc test on macOS, 11 unit tests on Linux arm64 in Docker. |

## Design

- **Crate `anet-alarms`**, a library with `thiserror`, `serde` and `chrono` (`DateTime<Utc>`) only.
- **`AlarmState`** is an enum of the nine states. `AlarmRecord` holds `AlarmId` (source and condition name, plus the Part 9 branch id when present), the state, the priority, the process condition (`active` as last reported), the shelving kind and the time the shelving ends where timed, `latching` (whether the alarm latches), the last transition time and the `Vec<Transition>` history, each transition holding the event, the time and the `Actor` (operator identifier, system, or maintenance).
- **Transition table.** Normal: active → Unacknowledged; shelve, suppress, remove from service → the suppressed state. Unacknowledged: acknowledge → Acknowledged; cleared → Return to Normal Unacknowledged, or Latched Unacknowledged if latching; shelve, suppress, remove from service → suppressed. Acknowledged: cleared → Normal, or Latched Acknowledged if latching; shelve, suppress, remove from service → suppressed. Return to Normal Unacknowledged: acknowledge → Normal; active → Unacknowledged; shelve, suppress, remove from service → suppressed. Latched Unacknowledged: acknowledge → Latched Acknowledged; active → Unacknowledged; reset → refused while the condition is active, else Return to Normal Unacknowledged. Latched Acknowledged: reset → Normal; active → Unacknowledged. Shelved: unshelve, or the timed shelving ending, or (one-shot) the condition clearing → the landing state of ALM-3; active and cleared events update the process condition without leaving the state. Suppressed by Design: unsuppress → landing state; active and cleared update the condition. Out of Service: return to service → landing state; active and cleared update the condition. Everything else is refused.
- **Part 9 mapping** (ALM-5): disabled → refused; out of service → Out of Service; else suppressed → Suppressed by Design; else shelved → Shelved; else latched and not active → Latched Unacknowledged or Latched Acknowledged by `AckedState`; else active and not acknowledged → Unacknowledged; active and acknowledged → Acknowledged; not active, not acknowledged and retained → Return to Normal Unacknowledged; not active and acknowledged, or not retained → Normal.
- **Priority** is an enum Low, Medium, High, Highest; `PriorityBands` holds the lowest severity of each present band and refuses non-rising bands; `priority_for(severity)` refuses below the lowest band.
- **Alarm load.** `AlarmLoad` keeps, per operator, a bounded ring of period counts keyed by period start; `record_annunciation(operator, time)` increments the period that holds `time`; `report(operator, now)` returns `LoadReport { current_period, current_count, is_flood, peak_count, average_per_period, periods, flood_periods, flood_percentage, threshold: 10 }`. The ring size is the owner's choice (for example 144 for a day).

Alternatives considered:

- **Modelling only the OPC UA flags and deriving ISA states on read.** Rejected: the state machine is the standard's contract, and a record whose transitions are checked catches a source that reports impossible flag combinations.
- **A system clock inside the crate.** Rejected: times come from the source and the tests must be exact.
- **Removing shelved alarms from the set.** Rejected by AGENTS.md section 4; they stay with their state.

## Risks and open questions

- The ISA-18.2 text is not public; the transition table follows published summaries and the OPC UA Part 9 behaviour, and a reviewer with the standard should check it against Figure 4 and Table 10 before the vocabulary goes on screens.
- Severity to priority is the site's mapping; a site that maps nothing has no priorities, and the decision models will need a default agreed with the vendor.

## Status log

- 2026-11-03: Draft written from the OPC Foundation Part 9 reference (clauses 4.6, 5.5.2, 5.7.2, 5.8.2 and 5.8.17) and published ISA-18.2 summaries; reviewed and approved by delegation from Ibrahim Rayamah. Strictest verifiable choices: every undefined transition is a refusal, no removal API, the flood threshold as the standard states it, times only from the caller.
- 2026-11-03: Implemented as `anet-alarms` (record, opcua, priority, load). Evidence recorded above. The spec stays Approved rather than Implemented until a reader of the ISA-18.2 text confirms the transition table (TODO.md, "Alarm record goals"); nothing platform-specific is involved.
- 2026-11-03: Implemented. Every check that can run here has run and passed, as the evidence rows record. Still owed, listed in TODO.md under "Not yet verified" and run on the Windows PC when the specs are gone over again there: a reader with the ISA-18.2 text confirming the transition table against its Figure 4 and Table 10, which is a document check rather than a Windows one, and the Windows run of the crate's tests. Decided by Ibrahim Rayamah: a check that needs a machine not at hand does not hold a spec at Approved.
- 2026-11-11: Windows run, native (Windows 11 Pro 22631 on an Intel Core i5-11400H (6 physical cores, 12 logical processors, 32 GB), MSVC 2022 Build Tools 14.44 with Ninja, Rust 1.99.1, Vulkan SDK 1.4.363, the OpenVINO 2026.4.1 Windows archive (`22982.07f9c262b05`, SHA-256 checked), the test models and runtime under a protected `C:\am` and `TMP` there, branch `windows-native-pass`). `anet-alarms` 12 of 12.
