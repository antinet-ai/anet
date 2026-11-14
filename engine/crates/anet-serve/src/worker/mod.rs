//! Language models in a worker process (specs/0028): a second engine
//! behind the boundary of SRV-20 whose models live in a child the service
//! starts, hands verified files to, supervises and records.

pub(crate) mod cap;
pub mod child;
pub mod lifetime;
mod priority;
pub mod protocol;
mod runtime;
mod supervisor;
pub(crate) mod transport;

pub use runtime::{WorkerEngine, WorkerModel, WorkerRuntime};
pub use supervisor::WorkerConfig;
