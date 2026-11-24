//! The Intel language-model worker (specs/0100): which of a bundle's files the runtime reads and,
//! with the `runtime` feature, the worker itself, built against the engine/lm runtime. It speaks
//! `anet-worker-protocol`.

pub mod files;

#[cfg(all(feature = "runtime", target_os = "linux"))]
mod bridge;
#[cfg(all(feature = "runtime", target_os = "linux"))]
pub mod worker;
