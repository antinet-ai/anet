//! Decision models on NPU cards (specs/0088): what the anet service and its card worker say to
//! each other, the check of the tensors that cross between them, and, with the `runtime`
//! feature, the worker itself, built against one line of the card runtime.

#[cfg(any(
    test,
    all(feature = "runtime", target_os = "linux", card_language_models)
))]
mod answer;
pub mod compiled;
pub mod protocol;
pub mod streams;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;

#[cfg(all(feature = "runtime", target_os = "linux"))]
mod bridge;
#[cfg(all(feature = "runtime", target_os = "linux", card_language_models))]
mod language;
#[cfg(all(feature = "runtime", target_os = "linux"))]
pub mod worker;
