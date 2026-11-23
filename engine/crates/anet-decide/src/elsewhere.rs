//! Decision models whose inference runs in another process (specs/0088): a model compiled for an
//! NPU card runs in the card worker. `anet-serve` starts that process and hands it the verified
//! model; this crate keeps what every decision model keeps, the tensor contract, the budget, the
//! records and the worker thread that serves one request at a time.

use crate::errors::{InferError, WorkerSetupError};
use crate::model::{InferenceRequest, Ports};
use crate::tensor::{NamedTensor, TensorSpec};
use anet_trust::{Sha256Digest, VerifiedBundle};
use std::sync::mpsc;

/// A model held by another process, asked one inference at a time.
pub trait ModelElsewhere: Send {
    fn infer(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError>;
}

/// What the process reported once the model was on its device.
pub struct StartedElsewhere {
    pub model: Box<dyn ModelElsewhere>,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    /// The type the device computes in, for the log (NPC-9).
    pub precision: String,
    /// The hardware the model runs on, such as the card's architecture.
    pub target: String,
    /// The executable that holds the model and its SHA-256, recorded as the runtime.
    pub runtime_name: String,
    pub runtime_digest: Sha256Digest,
}

/// Why the process did not take the model.
#[derive(Debug, thiserror::Error)]
pub enum ElsewhereError {
    #[error("refused ({code}): {message}")]
    Refused { code: String, message: String },
    #[error("{0}")]
    Failed(String),
}

/// Starts the process for one model. The process keeps the verified bundle for as long as it
/// lives, so the sealed copy it reads stays what was hashed.
pub trait StartElsewhere {
    fn start(
        &self,
        bundle: VerifiedBundle,
        entry: &str,
        memory_bytes: u64,
    ) -> Result<StartedElsewhere, ElsewhereError>;
}

/// The runtime a model elsewhere is recorded with.
#[derive(Debug, Clone)]
pub(crate) struct ElsewhereRuntime {
    pub(crate) name: String,
    pub(crate) digest: Sha256Digest,
    pub(crate) target: String,
}

/// Serves requests on the model's worker thread until the model is dropped. Requests are checked
/// against the ports before they reach the thread, as for every decision model.
pub(crate) fn run_worker(
    mut model: Box<dyn ModelElsewhere>,
    ports: Ports,
    setup: &mpsc::Sender<Result<Ports, WorkerSetupError>>,
    requests: &mpsc::Receiver<InferenceRequest>,
) {
    if setup.send(Ok(ports)).is_err() {
        return;
    }
    while let Ok(request) = requests.recv() {
        let result = model.infer(&request.inputs);
        let _ = request.reply.send(result);
    }
}
