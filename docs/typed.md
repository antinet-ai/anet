# Typed decisions

[`typed/`](../typed/) holds `anet-typed`, a Rust runtime for decision models that answer typed questions (yes or no, a choice among options named in the request, a score) with calibrated probabilities. It was imported by specs/0046 as its own Cargo workspace.

- **Development build.** It refuses to listen or reach the network without `ANET_TYPED_DEVELOPMENT=1`.
- **Not released yet.** It is not part of releases until the MVP specs in `TODO.md` put it behind `anet serve`.
- **Names.** `typed/scripts/check-names typed` checks the names.

Models, layouts and the floor's default model are in [`typed/README.md`](../typed/README.md).
