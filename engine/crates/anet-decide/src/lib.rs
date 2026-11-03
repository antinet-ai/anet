//! The System 1 decision runtime (specs/0005). Decision models in OpenVINO's
//! IR format load from the signed model store and run on the CPU through an
//! OpenVINO runtime that is itself a signed bundle, verified before any of
//! its code executes. One runtime is loaded per process; each model runs on
//! its own worker in the idle scheduling class within the engine budget.

pub mod errors;
mod images;
pub mod model;
mod openvino;
pub mod package;
pub mod runtime;
pub mod tensor;

pub use model::DecisionModel;
pub use package::{Platform, write_runtime_bundle};
pub use runtime::{DecisionRuntime, RuntimeDescriptor};
pub use tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};

#[cfg(test)]
mod tests;
