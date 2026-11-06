//! The anet engine as a local service (specs/0015): an authenticated Unix
//! socket or named pipe, an OpenAI-style chat API over the signed model
//! store, model loading under the budget, and site-signed imports.

pub mod api;
pub mod config;
pub mod decisions;
pub mod engine;
pub mod errors;
pub mod listener;
pub mod peer;
pub mod scheduler;
pub mod service;
pub mod sessions;

pub use config::ServeConfig;
pub use decisions::{TaskRegistration, TaskRegistry};
pub use engine::{EmbeddingBatch, Engine, InProcessEngine, ModelInfo, UnloadReason};
pub use errors::ServeError;
pub use service::{EngineParts, Service};
