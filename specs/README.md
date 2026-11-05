# Specifications

Antinet uses spec-driven development. Every change is first written down as a specification, then reviewed and approved, and only then implemented. The specification records what was intended and how it was shown to hold, which is the evidence IEC 62443-4-1 and the EU AI Act ask for.

## When a spec is needed

A spec is needed for any change to the engine's behaviour, its security properties, its build or its dependencies.

A fix that makes the code meet a requirement an approved spec already states needs no new spec. Record the fix as new evidence in that spec instead. Formatting, comments and typo fixes need no spec. Code written before this process has no spec yet, so a change to it gets a spec that covers the part being changed.

## Lifecycle

1. **Draft.** Write `specs/NNNN-short-name/spec.md` with the next free number. Numbers are never reused.
2. **Review.** Someone other than the author reads the spec on its own, without the code. Every open question is answered and the answer is written into the spec.
3. **Approved.** The reviewer's name and the date go into the header table and the status log. The approved spec is committed before any code that implements it.
4. **Implementation.** The code follows the spec. If the work shows that the spec is wrong or incomplete, stop, change the spec and get it approved again before going on.
5. **Implemented.** Every requirement's evidence row records a check that was actually run and its result, or names the check still owed and why it could not run here. A check that needs a machine or a document not at hand (today the Windows box, a native x86 build, a GPU or NPU, the release build machine, the ISA-18.2 text) does not hold the spec at Approved: it goes into TODO.md under "Not yet verified", runs when that machine or document is at hand, and its result is written back into the evidence row. A spec stays Approved only while a check that can run here has not run or has failed. Decided by Ibrahim Rayamah on 2026-11-03: every spec is gone over again on the Windows PC. A spec that adds or removes a crate, adds, removes or changes a dependency, or changes the workspace manifest also records a run of `cargo test --workspace` with every test setting in place, because such a change can break a crate the spec never touched (specs/0017). A spec that adds or changes an asset, an entry point, a trust boundary or a security control also updates `security/threat-model.md`, and each release records the commit of that file (specs/0019).
6. **Superseded.** When a later spec replaces it, the status names the new spec. Old specs are kept.

## What a spec contains

Use the sections of `0001-cpu-floor/spec.md`:

- A header table with the status, what the spec implements, which code it affects, and who approved it and when.
- **Problem and outcome**: the pain a factory or vendor has today, in their words, and the measurable outcome that shows it is solved. A spec that cannot name the problem is not written.
- **Intent**: the outcome wanted, in one or two sentences.
- **Context**: the facts the requirements rest on. Each one says whether it was measured, read from source or cited.
- **Scope**: what is in and what is out.
- **Requirements**: one testable statement each, with an ID made of a short prefix and a number (`CPU-1`), written in an EARS form.
- **Verification**: for each requirement, how it is shown to hold (a named test, a build check, a formal model) and the evidence so far.
- **Design**: how the requirements are met, with the alternatives considered and why each was not chosen, the trade-offs made on purpose, and which choices are reversible later.
- **Risks and open questions**: what is unverified and what the reviewer must decide.
- **Status log**: a dated entry for each change of status and each decision.

## EARS forms

| Form | Pattern | Used for |
|---|---|---|
| Ubiquitous | The *system* SHALL *response*. | Something always true |
| Event | WHEN *trigger*, the *system* SHALL *response*. | A response to an event |
| State | WHILE *state*, the *system* SHALL *response*. | Behaviour in a state |
| Unwanted | IF *condition*, THEN the *system* SHALL *response*. | Failures, attacks and bad input |
| Optional | WHERE *feature or platform*, the *system* SHALL *response*. | Only some builds or platforms |

A requirement ID never changes meaning once its spec is approved. A changed requirement gets a new ID, and the old one is marked withdrawn with the reason.

## Formal models

Where a protocol needs more than tests to show it is correct, its formal model sits next to the crate, such as `engine/crates/anet-trust/spec/LoadIntegrity.tla`. The spec's verification table links the model and gives the command that checks it.
