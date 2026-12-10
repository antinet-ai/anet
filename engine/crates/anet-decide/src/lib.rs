//! The System 1 decision runtime (specs/0005, specs/0024, specs/0081). Decision models in
//! OpenVINO's IR format or in ONNX load from the signed model store and run through an
//! OpenVINO runtime that is itself a signed bundle, verified before any of
//! its code executes; tree-ensemble models run on the engine's own tree library. One runtime is loaded per process; each model runs on
//! its own worker in the idle scheduling class within the engine budget.

pub mod elsewhere;
pub mod errors;
#[cfg(feature = "fuzz-harness")]
pub mod harness;
mod images;
pub mod model;
mod openvino;
pub mod package;
pub mod runtime;
mod runtime_attempt;
pub mod tensor;
mod trees;

pub use model::{DecisionModel, Device, EntryFormat, InputShape, OnnxHeader, cpu_thread_limit};
pub use package::{DeviceSet, Platform, write_runtime_bundle};
pub use runtime::{DecisionRuntime, RuntimeDescriptor};
pub use runtime_attempt::RuntimeAttempt;
pub use tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};
pub use trees::{FEATURES_INPUT, SCORES_OUTPUT, runtime_digest as trees_runtime_digest};

#[cfg(test)]
mod tests;
