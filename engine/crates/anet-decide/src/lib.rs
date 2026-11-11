//! The System 1 decision runtime (specs/0005, specs/0024). Decision models in
//! OpenVINO's IR format or in ONNX load from the signed model store and run on the CPU through an
//! OpenVINO runtime that is itself a signed bundle, verified before any of
//! its code executes. One runtime is loaded per process; each model runs on
//! its own worker in the idle scheduling class within the engine budget.

pub mod errors;
#[cfg(feature = "fuzz-harness")]
pub mod harness;
mod images;
pub mod model;
mod openvino;
pub mod package;
pub mod runtime;
pub mod tensor;

pub use model::{DecisionModel, Device, EntryFormat, InputShape, OnnxHeader, cpu_thread_limit};
pub use package::{DeviceSet, Platform, write_runtime_bundle};
pub use runtime::{DecisionRuntime, RuntimeDescriptor};
pub use tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};

#[cfg(test)]
mod tests;
