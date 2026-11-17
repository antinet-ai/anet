# 0019 Threat model and security bug process

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | AGENTS.md section 1 ("Keep a threat model that lists who could attack Antinet and how, and update it every release"; "Keep a written process for security bugs that covers how reports come in, how fast they are fixed and how customers are told"); section 2 (report an actively exploited vulnerability to the EU within 24 hours); IEC 62443-4-1 practices SR-2 (threat model) and DM-1 to DM-5 (security defect management), as AGENTS.md cites them |
| Affects | New `security/threat-model.md`; new `SECURITY.md`; `specs/README.md` (lifecycle step 5); `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-05, who asked for the threat model to be done and finished; the text and the fix times were chosen by delegation and not read by the approver, who can veto them |

## Problem and outcome

A certifier, a vendor's security team or a factory's auditor asks two questions before anything else: who could attack this and how is each attack stopped, and what happens when someone finds a hole. Eighteen specs answer parts of the first question in their own sections, and nothing answers the second. Since 11 September 2026 the Cyber Resilience Act requires a manufacturer to send an early warning about an actively exploited vulnerability within 24 hours, which no one can do without a process written down beforehand.

The outcome: one threat model that names the assets, the entry points, the trust boundaries and the adversaries, gives for each threat the control that stops it with the requirement ID that proves it, and lists every known gap with where it is tracked; one security bug process with an intake, a severity scale, fix times and the steps and clocks of the EU reporting duty; and a lifecycle rule that keeps the threat model current.

## Intent

Write down the attacks and the defences the specs already contain, the gaps they leave, and the process for security bugs, and make keeping them current part of every spec.

## Context

Each fact was read on 2026-11-05 unless marked otherwise.

- Read from the repository: no threat model, no `SECURITY.md` and no security bug process exists outside `vendor/`; AGENTS.md section 1 requires both documents.
- Read from specs/0001 to specs/0018: their requirements and Risks sections name the controls and the open gaps the threat model gathers; TODO.md tracks every gap that needs a machine, a document or a decision not at hand.
- Read from our code while gathering the model, not yet recorded anywhere: (1) `POST /v1/models/import` reads a file path the caller chooses with the engine account's rights and signs what it reads with the site key (`anet-serve/src/api/mod.rs`, `api/types.rs` `ImportRequest`); the caller must be allowed `ImportBundle`; (2) a `TrustAnchor` restricts the bundle kinds a key may sign but not the model roles (`anet-trust/src/keys.rs`), so the rule that a site key signs only explanation models rests on the service choosing the role; (3) the vendor public key files given to `anet serve --vendor-keys` are read without the private-path check the site key file gets (`anet-cli/src/main.rs`), so their integrity rests on the directory they sit in.
- Cited, an independent guide to Regulation (EU) 2024/2847 (`cyberresilienceact.eu/reporting.html`, read 2026-11-05) and law-firm notes found by search: Article 14 applies from 11 September 2026; for an actively exploited vulnerability the manufacturer sends an early warning within 24 hours of becoming aware, a vulnerability notification within 72 hours, and a final report no later than 14 days after a corrective or mitigating measure is available; for a severe incident, 24 hours, 72 hours and one month after the notification; reports go to the CSIRT designated as coordinator and to ENISA through the Single Reporting Platform.

## Scope

In scope: the two documents; the lifecycle rule; recording the three findings above in TODO.md for a later spec.

Out of scope: fixing the three findings, which the user asked to stay in TODO.md (2026-11-05); a CI pipeline, the release build machine and vulnerability matching against the SBOM, which stay in TODO.md; the security contact address and the legal entity that reports to the EU, which are the user's decisions and are recorded in TODO.md.

## Requirements

| ID | Requirement |
|---|---|
| TM-1 | `security/threat-model.md` SHALL list the assets, the entry points, the trust boundaries and the adversaries, and for each threat SHALL name the control that stops it with the requirement IDs that show it, or SHALL name it as a gap with the TODO.md entry or spec that tracks it. |
| TM-2 | `security/threat-model.md` SHALL state which controls have been shown on which platforms, so that no control verified only on macOS and Linux reads as verified on Windows. |
| TM-3 | `SECURITY.md` SHALL state how security reports come in, how a report is triaged and rated, how fast each rating is fixed, how customers are told, and the steps and deadlines of the Cyber Resilience Act's reporting of actively exploited vulnerabilities and severe incidents, and SHALL keep a record of each report. |
| TM-4 | A spec that adds or changes an asset, an entry point, a trust boundary or a security control SHALL update `security/threat-model.md` before it is marked Implemented, and each release SHALL record the threat model's commit. |
| TM-5 | Each threat that the gathering found unrecorded SHALL be recorded in TODO.md. |

## Verification

| ID | How it is shown | Evidence |
|---|---|---|
| TM-1 | Review of `security/threat-model.md` against the requirements of specs/0001 to specs/0020: every ID it cites exists, and every Risks item and security-relevant TODO.md entry appears as a control or a gap. | 2026-11-05: a script found all 67 requirement IDs the file cites defined in specs/0001 to specs/0020, and 15 of them were read against what the file says they do. The author reviewed the Risks sections and the security-relevant TODO.md entries against the Gaps table; a review by someone other than the author is owed before the first release (Risks). |
| TM-2 | The same review: every control row names its platforms. | 2026-11-05: every control row has a "Shown on" column, and the opening section states that nothing has run on Windows and that specs 0014 to 0020 ran on macOS only. |
| TM-3 | Review of `SECURITY.md` against AGENTS.md section 1 and the cited Article 14 deadlines. | 2026-11-05: `SECURITY.md` states the intake (through the vendor contract until a security contact is decided), triage and rating (CVSS 4.0), fix times per rating, advisories to vendors, the Article 14 steps and deadlines as cited, and the record kept per report. |
| TM-4 | `specs/README.md` step 5 states the rule. | `specs/README.md` step 5 states the rule; specs/0020 is the first spec it applies to, and `security/threat-model.md` lists its route. |
| TM-5 | TODO.md holds the three findings of Context. | TODO.md holds the three findings, and the missing fuzz targets, under "Threat model findings", and the contact and reporting decision under "Decisions needed". |

## Design

**Method.** The model uses STRIDE per entry point because it maps one to one onto the controls the specs already state (spoofing to authentication, tampering to signatures and the hash-chained log, repudiation to the security log, information disclosure to encryption and log hygiene, denial of service to the budgets and bounds, elevation of privilege to the roles and the guards). Each threat is a row: the adversary, the entry point, what they try, the control with its IDs, the platforms it was shown on, and what is left.

**Adversaries.** Named by what they can reach, not by who they are: someone on the plant network with no account; an authenticated person with a low role; a program under another operating-system account on the same machine; whoever can change a bundle between the vendor's build machine and the site; text that reaches a prompt (alarm descriptions, chat messages); a SecurityAdmin acting against the site; someone with the disk; the model itself. A hostile host process, code under the engine's own account, an administrator of the machine and the kernel are outside what the engine can stop, as specs/0002 and specs/0014 state, and the model says so.

**Where.** `security/` keeps security documents together and away from the specs, which record decisions; `SECURITY.md` sits at the repository root, where GitHub and most tooling look for a security policy.

**The process.** Severity follows CVSS 4.0 base scores, because customers' security teams already read them; fix times are the strictest the team can show it meets, chosen under the user's delegation and changeable by them. The reporting steps quote the Article 14 clocks and name the decision of who submits as an open item.

Alternatives considered: a threat model inside each spec only (the reviewer would have to assemble it from eighteen documents; not chosen); a tool-based model such as OWASP Threat Dragon or Microsoft's Threat Modeling Tool (a binary file format reviewers cannot diff; not chosen, reversible).

## Risks and open questions

- The model is written from the specs and the code by the same author who wrote most of them; a reviewer other than the author should read it before the first release.
- The security contact and the legal entity that reports to the EU are not decided; until they are, a report can come in only through the vendor contract. Update 2026-11-18: the contact is hi@antinet.co (`SECURITY.md`); the tracker and the reporting entity are still open.

## Status log

- 2026-11-05: Drafted after the user asked for the threat model to be done and finished (2026-11-05).
- 2026-11-05: Approved as the header states.
- 2026-11-05: Implemented: `security/threat-model.md`, `SECURITY.md`, the lifecycle rule and the TODO.md entries.
