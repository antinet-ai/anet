//! The anet engine as a local service (specs/0015): an authenticated Unix
//! socket or named pipe, an OpenAI-style chat API over the signed model
//! store, model loading under the budget, and site-signed imports. The
//! language models run in this process or, where the site asks for it, in
//! a worker process (specs/0028).

mod answer_drafts;
pub mod api;
pub mod board;
mod cache_owners;
pub mod caller_check;
pub mod certificate_reload;
mod changeable_places;
pub mod config;
mod connected_programs;
mod connection_problems;
pub mod connections;
pub mod decisions;
pub mod editor;
pub mod engine;
pub mod errors;
mod first_request;
pub mod fit;
mod folder_descriptions;
pub mod listener;
pub mod lm_worker;
mod load_plan;
pub mod loopback;
#[cfg(any(target_os = "macos", test, fuzzing))]
pub mod macos_tcp_table;
pub mod measuring;
pub mod metrics;
pub mod npu_card;
pub mod peer;
#[cfg(windows)]
mod pipe_client;
pub mod process;
mod release_catalog;
mod room;
mod same_place;
pub mod sampling;
pub mod scheduler;
pub mod service;
pub mod sessions;
mod shared_sessions;
mod site_changes;
mod site_documents;
pub mod text_completion;
pub mod transcription;
pub mod typed;
pub mod worker;

pub use certificate_reload::{CERTIFICATE_CHECK_INTERVAL, CertificateFiles};
pub use config::{MeasuringProgram, NetworkConfig, RunningRelease, ServeConfig};
pub use connections::ConnectionsConfig;
pub use decisions::{TaskRegistration, TaskRegistry};
pub use engine::{
    EmbeddingBatch, Engine, InProcessEngine, ModelInfo, UnloadReason, new_site_device,
};
pub use errors::ServeError;
pub use lm_worker::LmWorkerConfig;
pub use npu_card::NpuCardConfig;
pub use process::build_mark;
pub use service::{EngineParts, Service};
pub use worker::{WorkerConfig, WorkerEngine};
