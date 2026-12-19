# Typed decisions

[`typed/`](../typed/) holds `anet-typed`, a Rust runtime for decision models that answer typed questions (yes or no, a choice among options named in the request, or a score) with calibrated probabilities. It is its own Cargo workspace, and `anet serve` runs its models through the runner that signed releases ship, while the development daemon refuses to listen or reach the network without `ANET_TYPED_DEVELOPMENT=1`.

The models, their layouts and the default model for an 8 GB machine are described in [`typed/README.md`](../typed/README.md).
