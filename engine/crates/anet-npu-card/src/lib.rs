//! Models on NPU cards (specs/0088): the reader of a compiled model's configuration and, with the
//! `runtime` feature, the card worker itself, built against one line of the card runtime. The
//! worker speaks `anet-worker-protocol`.

#[cfg(any(
    test,
    all(feature = "runtime", target_os = "linux", card_language_models)
))]
mod answer;
pub mod compiled;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;

#[cfg(all(feature = "runtime", target_os = "linux"))]
mod bridge;
#[cfg(all(feature = "runtime", target_os = "linux", card_language_models))]
mod language;
#[cfg(all(feature = "runtime", target_os = "linux"))]
pub mod worker;
