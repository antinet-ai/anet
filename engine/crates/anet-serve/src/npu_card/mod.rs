//! Decision models on NPU cards (specs/0088 NPC-8 to NPC-10): each model compiled for a card runs
//! in a card worker the service starts for it, with the environment cleared, no new privileges
//! and its memory and CPU capped in a control group of its own. The service greets the worker,
//! hands it the verified model as the sealed copy it hashed, and then asks one inference at a
//! time. A worker that fails or breaks the protocol leaves the model unusable until its task is
//! loaded again. Language models on the card answer through `chat` (specs/0094).

#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod chat;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod chat_request;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod process;
#[cfg(any(target_os = "linux", target_os = "android"))]
use process::{describe, end};
pub mod runtime;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod speech;

use crate::errors::ServeError;
use anet_decide::elsewhere::{ElsewhereError, ModelElsewhere, StartElsewhere, StartedElsewhere};
use anet_decide::errors::InferError;
use anet_decide::{ElementKind, NamedTensor, TensorSpec};
use anet_trust::{Sha256Digest, VerifiedBundle};
use anet_worker_protocol::StreamDescription;
use std::path::PathBuf;

/// Records a model's load in a worker, or its refusal, with the device and the worker's SHA-256
/// (specs/0094 CCR-2, specs/0097 CST-5, specs/0100 ILM-4).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn record_worker_load(
    log: &anet_trust::SecurityLog,
    bundle: Sha256Digest,
    role: &anet_trust::ModelRole,
    version: u64,
    device: &str,
    stated: Vec<(String, String)>,
    outcome: Result<Sha256Digest, &ServeError>,
) -> Result<(), ServeError> {
    use anet_trust::{SecurityEvent, SecurityEventKind};
    let kind = if outcome.is_ok() {
        SecurityEventKind::ModelLoaded
    } else {
        SecurityEventKind::ModelLoadRefused
    };
    let event = SecurityEvent::new(kind, env!("CARGO_PKG_NAME"))
        .field("bundle", bundle)
        .field("role", role.as_str())
        .field("version", version)
        .field("device", device);
    let event = stated
        .into_iter()
        .fold(event, |event, (name, value)| event.field(&name, value));
    let event = match outcome {
        Ok(runtime) => event.field("runtime", runtime),
        Err(error) => event.display_field("error", error),
    };
    log.record(event)?;
    Ok(())
}

/// How a worker process is started (specs/0088 NPC-8, specs/0100 ILM-4): the executable, the
/// cgroup directory it is capped under, the name of its group and of the worker in messages, the
/// CPU it may use, and the only environment it gets.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Launch<'a> {
    pub(crate) executable: &'a std::path::Path,
    pub(crate) cgroup_directory: &'a std::path::Path,
    pub(crate) group_name: &'static str,
    pub(crate) label: &'static str,
    pub(crate) cpu_cores: Option<f64>,
    pub(crate) environment: &'a [(&'a str, &'a str)],
}

/// The card runtime's setting for its log files, and the value that switches them off: the
/// runtime writes a log file in the working directory unless told not to; the worker's runtime
/// logs to standard error only, which the service passes on (seen 2026-11-23).
#[cfg(any(target_os = "linux", target_os = "android"))]
const CARD_ENVIRONMENT: [(&str, &str); 1] = [("ANET_ACCEL_RT_LOGGER_PATH", "NONE")];

/// The CPU a card worker may use: it moves frames and quantizes them; the card computes.
#[cfg(any(target_os = "linux", target_os = "android"))]
const CARD_WORKER_CPU_CORES: f64 = 1.0;

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) const CARD_WORKER_LABEL: &str = "the NPU card worker";

/// What `anet serve --npu-card-worker <file> --npu-card-cgroup <dir>` names.
#[derive(Debug, Clone)]
pub struct NpuCardConfig {
    pub executable: PathBuf,
    /// The cgroup directory the site delegated to the engine's account; each worker gets a group
    /// of its own under it.
    pub cgroup_directory: PathBuf,
}

/// The configured worker and the SHA-256 of its executable, taken when the service starts and
/// recorded as the runtime of every model on a card (NPC-9).
#[derive(Debug, Clone)]
pub struct CardWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    config: NpuCardConfig,
    pub(crate) digest: Sha256Digest,
}

impl CardWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn launch(&self) -> Launch<'_> {
        Launch {
            executable: &self.config.executable,
            cgroup_directory: &self.config.cgroup_directory,
            group_name: "anet-npu-card",
            label: CARD_WORKER_LABEL,
            cpu_cores: Some(CARD_WORKER_CPU_CORES),
            environment: &CARD_ENVIRONMENT,
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn new(config: NpuCardConfig) -> Result<Self, ServeError> {
        crate::worker::cap::check_configuration(Some(&config.cgroup_directory))?;
        let digest = crate::typed::runner::executable_digest(&config.executable)?;
        Ok(Self { config, digest })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub fn new(config: NpuCardConfig) -> Result<Self, ServeError> {
        Err(ServeError::WorkerConfig(format!(
            "the NPU card worker {} runs on Linux only",
            config.executable.display()
        )))
    }
}

impl StartElsewhere for CardWorkers {
    fn start(
        &self,
        bundle: VerifiedBundle,
        entry: &str,
        memory_bytes: u64,
    ) -> Result<StartedElsewhere, ElsewhereError> {
        let (mut worker, started) = self.start_worker(bundle, memory_bytes)?;
        let loaded = worker.load(entry)?;
        let precision = native_types(&loaded.inputs);
        let inputs = tensor_specs(&loaded.inputs)?;
        let outputs = tensor_specs(&loaded.outputs)?;
        worker.inputs = loaded.inputs;
        worker.outputs = loaded.outputs;
        Ok(StartedElsewhere {
            model: Box::new(worker),
            inputs,
            outputs,
            precision,
            target: loaded.card,
            runtime_name: format!("anet-npu-card ({})", started.runtime),
            runtime_digest: self.digest,
        })
    }
}

impl CardWorkers {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn start_worker(
        &self,
        bundle: VerifiedBundle,
        memory_bytes: u64,
    ) -> Result<(CardWorker, Started), ElsewhereError> {
        CardWorker::start(self.launch(), bundle, memory_bytes)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn start_worker(
        &self,
        _bundle: VerifiedBundle,
        _memory_bytes: u64,
    ) -> Result<(CardWorker, Started), ElsewhereError> {
        Err(failed("runs on Linux only"))
    }
}

/// What the worker said when it started.
pub(crate) struct Started {
    pub(crate) runtime: String,
}

/// What the worker said once the model was on the card.
struct Loaded {
    card: String,
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
}

/// A worker process speaking the worker protocol: the NPU card worker, or the Intel
/// language-model worker (specs/0100).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) struct CardWorker {
    /// How the worker is named in failures, such as "the NPU card worker".
    label: &'static str,
    child: std::process::Child,
    reader: crate::worker::transport::ChannelReader,
    writer: crate::worker::transport::ChannelWriter,
    next_request: u64,
    _cap: crate::worker::cap::AppliedCap,
    /// The sealed copy the worker maps stays as it was hashed for as long as the worker lives.
    bundle: VerifiedBundle,
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
    /// Why the worker became unusable, once it has (NPC-10).
    broken: Option<String>,
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub(crate) struct CardWorker {
    inputs: Vec<StreamDescription>,
    outputs: Vec<StreamDescription>,
}

fn failed(what: impl std::fmt::Display) -> ElsewhereError {
    ElsewhereError::Failed(format!("the NPU card worker {what}"))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
impl CardWorker {
    fn load(&mut self, _entry: &str) -> Result<Loaded, ElsewhereError> {
        Err(failed("runs on Linux only"))
    }
}

impl ModelElsewhere for CardWorker {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn infer(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        if let Some(reason) = &self.broken {
            return Err(InferError::FailedElsewhere(format!(
                "the NPU card worker failed earlier, so the task must be loaded again: {reason}"
            )));
        }
        let answer = self.infer_once(inputs);
        // A refusal is the request's fault and leaves the worker usable; anything else does not.
        if let Err(InferError::FailedElsewhere(reason)) = &answer {
            self.broken = Some(reason.clone());
            end(&mut self.child);
        }
        answer
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn infer(&mut self, _inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        Err(InferError::FailedElsewhere(
            "the NPU card worker runs on Linux only".to_string(),
        ))
    }
}

/// The streams as the decision model's ports: float32 tensors of the stream's shape, whose values
/// must be the elements the worker counted.
fn tensor_specs(streams: &[StreamDescription]) -> Result<Vec<TensorSpec>, ElsewhereError> {
    streams
        .iter()
        .map(|stream| {
            let shape: Vec<usize> = stream
                .shape
                .iter()
                .map(|size| usize::try_from(*size))
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    failed(format!(
                        "described stream {} beyond this process",
                        stream.name
                    ))
                })?;
            let elements: u64 = stream.shape.iter().product();
            if elements != stream.elements {
                return Err(failed(format!(
                    "described stream {} as {:?} with {} values",
                    stream.name, stream.shape, stream.elements
                )));
            }
            Ok(TensorSpec {
                name: stream.name.clone(),
                kind: ElementKind::F32,
                shape,
            })
        })
        .collect()
}

/// The types the card reads its inputs in, such as `UINT8`, for the log (NPC-9).
fn native_types(streams: &[StreamDescription]) -> String {
    let mut types: Vec<&str> = streams
        .iter()
        .map(|stream| stream.native.as_str())
        .collect();
    types.sort_unstable();
    types.dedup();
    types.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(name: &str, shape: Vec<u64>, elements: u64, native: &str) -> StreamDescription {
        StreamDescription {
            name: name.to_string(),
            shape,
            elements,
            native: native.to_string(),
        }
    }

    #[test]
    fn streams_become_float_ports_of_their_shape() {
        let specs = tensor_specs(&[stream("input_layer1", vec![224, 224, 3], 150_528, "UINT8")])
            .expect("described consistently");
        assert_eq!(specs[0].name, "input_layer1");
        assert_eq!(specs[0].kind, ElementKind::F32);
        assert_eq!(specs[0].shape, vec![224, 224, 3]);
    }

    #[test]
    fn a_stream_whose_count_does_not_match_its_shape_is_a_failure() {
        let error = tensor_specs(&[stream("fc1", vec![1, 1, 1000], 999, "UINT8")])
            .expect_err("inconsistent");
        assert!(error.to_string().contains("fc1"), "{error}");
    }

    #[test]
    fn native_types_are_listed_once_each() {
        let streams = [
            stream("a", vec![1], 1, "UINT8"),
            stream("b", vec![1], 1, "UINT16"),
            stream("c", vec![1], 1, "UINT8"),
        ];
        assert_eq!(native_types(&streams), "UINT16/UINT8");
    }
}
