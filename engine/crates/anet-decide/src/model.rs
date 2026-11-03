//! A decision model: an IR model read from its verified bundle into memory,
//! compiled for the CPU and run on its own worker in the idle class (DEC-6
//! to DEC-13).

use crate::errors::{InferError, LoadDecisionModelError, WorkerSetupError};
use crate::openvino::{CompiledModel, Core, InferRequest, Model, Tensor};
use crate::runtime::{DecisionRuntime, record_refusal};
use crate::tensor::{NamedTensor, TensorSpec};
use anet_host::{EngineBudget, MemoryReservation};
use anet_trust::{
    BundleKind, ModelRole, SecurityEvent, SecurityEventKind, Sha256Digest, VerifiedBundle,
};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread::JoinHandle;

const SECURITY_EVENT_SOURCE: &str = "anet-decide";

/// The port descriptions the worker reports once its model is compiled.
struct Ports {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

struct InferenceRequest {
    inputs: Vec<NamedTensor>,
    reply: mpsc::Sender<Result<Vec<NamedTensor>, InferError>>,
}

#[derive(Debug)]
pub struct DecisionModel {
    digest: Sha256Digest,
    role: ModelRole,
    version: u64,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    requests: Option<mpsc::Sender<InferenceRequest>>,
    worker: Option<JoinHandle<()>>,
    _runtime: Arc<DecisionRuntime>,
    _memory: MemoryReservation,
}

impl DecisionModel {
    /// Loads a verified decision bundle through the loaded runtime with at
    /// most `threads` inference threads.
    pub fn load(
        runtime: &Arc<DecisionRuntime>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        let digest = bundle.digest();
        let role = bundle.role();
        let security_log = Arc::clone(bundle.security_log());
        match Self::load_unrecorded(runtime, bundle, threads, budget) {
            Ok(model) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::ModelLoaded, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", role.as_str())
                        .field("runtime", runtime.bundle_digest())
                        .field("threads", u64::from(threads.get()));
                // The model is dropped on failure, which ends its worker and
                // returns its reservation (DEC-13).
                security_log.record(event)?;
                Ok(model)
            }
            Err(error) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::ModelLoadRefused, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", role.as_str())
                        .display_field("error", &error);
                Err(record_refusal(&security_log, event, error))
            }
        }
    }

    fn load_unrecorded(
        runtime: &Arc<DecisionRuntime>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        let role = bundle.role();
        let is_decision_role = !role.is_explanation() && !role.is_inference_runtime();
        if !is_decision_role || bundle.kind() != BundleKind::Base {
            return Err(LoadDecisionModelError::NotADecisionBundle {
                role: bundle.role(),
                kind: bundle.kind(),
            });
        }
        let entry_name = bundle.entry_name().to_string();
        let weights_name = entry_name
            .strip_suffix(".xml")
            .map(|stem| format!("{stem}.bin"))
            .ok_or_else(|| LoadDecisionModelError::EntryNotXml {
                entry: entry_name.clone(),
            })?;
        let file_size = |name: &str| {
            bundle
                .files()
                .iter()
                .find(|file| file.name == name)
                .map(|file| file.size)
        };
        let entry_size =
            file_size(&entry_name).ok_or_else(|| LoadDecisionModelError::WeightsNotListed {
                name: entry_name.clone(),
            })?;
        let weights_size =
            file_size(&weights_name).ok_or_else(|| LoadDecisionModelError::WeightsNotListed {
                name: weights_name.clone(),
            })?;
        budget.check_threads(threads)?;
        // The engine's copy of the weights plus the copy the CPU plugin keeps
        // after compiling (specs/0005 design).
        let model_bytes = entry_size.saturating_add(weights_size.saturating_mul(2));
        let memory = budget.reserve(model_bytes, "A decision model")?;
        let model_xml = bundle.read_file(&entry_name)?;
        let weights = bundle.read_file(&weights_name)?;

        let (setup_sender, setup_receiver) = mpsc::channel::<Result<Ports, WorkerSetupError>>();
        let (request_sender, request_receiver) = mpsc::channel::<InferenceRequest>();
        let worker_runtime = Arc::clone(runtime);
        let worker = std::thread::Builder::new()
            .name(format!("anet-decide {}", bundle.digest()))
            .spawn(move || {
                run_worker(
                    &worker_runtime,
                    threads,
                    &model_xml,
                    &weights,
                    &setup_sender,
                    &request_receiver,
                );
            })
            .map_err(|source| {
                LoadDecisionModelError::Worker(WorkerSetupError::IdleClass(source))
            })?;
        let ports = match setup_receiver.recv() {
            Ok(Ok(ports)) => ports,
            Ok(Err(error)) => {
                drop(request_sender);
                let _ = worker.join();
                return Err(error.into());
            }
            Err(_) => {
                let _ = worker.join();
                return Err(LoadDecisionModelError::WorkerGone);
            }
        };
        Ok(Self {
            digest: bundle.digest(),
            role: bundle.role(),
            version: bundle.version(),
            inputs: ports.inputs,
            outputs: ports.outputs,
            requests: Some(request_sender),
            worker: Some(worker),
            _runtime: Arc::clone(runtime),
            _memory: memory,
        })
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    pub fn role(&self) -> &ModelRole {
        &self.role
    }

    /// The manifest version of the bundle the model came from.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The digest of the runtime bundle the model runs on.
    pub fn runtime_digest(&self) -> Sha256Digest {
        self._runtime.bundle_digest()
    }

    pub fn inputs(&self) -> &[TensorSpec] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorSpec] {
        &self.outputs
    }

    /// Runs one inference. Every input port must be given exactly once with
    /// its element type and shape; the outputs come back in port order.
    pub fn infer(&self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        for input in inputs {
            let port = self
                .inputs
                .iter()
                .find(|port| port.name == input.name)
                .ok_or_else(|| InferError::UnknownInput {
                    name: input.name.clone(),
                })?;
            if inputs
                .iter()
                .filter(|other| other.name == input.name)
                .count()
                > 1
            {
                return Err(InferError::DuplicateInput {
                    name: input.name.clone(),
                });
            }
            port.check_input(input)?;
        }
        for port in &self.inputs {
            if !inputs.iter().any(|input| input.name == port.name) {
                return Err(InferError::MissingInput {
                    name: port.name.clone(),
                });
            }
        }
        let (reply_sender, reply_receiver) = mpsc::channel();
        let request = InferenceRequest {
            inputs: inputs.to_vec(),
            reply: reply_sender,
        };
        self.requests
            .as_ref()
            .ok_or(InferError::WorkerGone)?
            .send(request)
            .map_err(|_| InferError::WorkerGone)?;
        reply_receiver.recv().map_err(|_| InferError::WorkerGone)?
    }
}

impl Drop for DecisionModel {
    fn drop(&mut self) {
        drop(self.requests.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The worker owns everything OpenVINO, because none of it is `Sync`, and
/// enters the idle class before it creates the core so every thread the
/// runtime creates for this model inherits that class on Linux (DEC-11).
fn run_worker(
    runtime: &Arc<DecisionRuntime>,
    threads: NonZeroU32,
    model_xml: &[u8],
    weights: &[u8],
    setup: &mpsc::Sender<Result<Ports, WorkerSetupError>>,
    requests: &mpsc::Receiver<InferenceRequest>,
) {
    let mut compiled = match set_up(runtime, threads, model_xml, weights) {
        Ok(compiled) => compiled,
        Err(error) => {
            let _ = setup.send(Err(error));
            return;
        }
    };
    let ports = Ports {
        inputs: compiled.inputs.clone(),
        outputs: compiled.outputs.clone(),
    };
    if setup.send(Ok(ports)).is_err() {
        return;
    }
    while let Ok(request) = requests.recv() {
        let result = compiled.run(&request.inputs);
        let _ = request.reply.send(result);
    }
}

/// What the worker keeps between requests. The weights tensor and the model
/// stay alive because OpenVINO shares the weights with the model it read.
struct CompiledDecisionModel {
    _weights: Tensor,
    _model: Model,
    _compiled: CompiledModel,
    request: InferRequest,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
}

impl CompiledDecisionModel {
    fn run(&mut self, inputs: &[NamedTensor]) -> Result<Vec<NamedTensor>, InferError> {
        for port in &self.inputs {
            let input = inputs
                .iter()
                .find(|input| input.name == port.name)
                .ok_or_else(|| InferError::MissingInput {
                    name: port.name.clone(),
                })?;
            let mut tensor = self
                .request
                .tensor(&port.name)
                .map_err(InferError::Inference)?;
            port.write_into(&mut tensor, &input.value)?;
        }
        self.request.infer().map_err(InferError::Inference)?;
        self.outputs
            .iter()
            .map(|port| {
                let tensor = self
                    .request
                    .tensor(&port.name)
                    .map_err(InferError::Inference)?;
                port.read_from(&tensor)
            })
            .collect()
    }
}

const THREADS_KEY: &str = "INFERENCE_NUM_THREADS";
const PINNING_KEY: &str = "ENABLE_CPU_PINNING";

fn set_up(
    runtime: &Arc<DecisionRuntime>,
    threads: NonZeroU32,
    model_xml: &[u8],
    weights: &[u8],
) -> Result<CompiledDecisionModel, WorkerSetupError> {
    anet_host::enter_idle_class().map_err(WorkerSetupError::IdleClass)?;
    let core = Core::with_registry(runtime.registry_path()).map_err(WorkerSetupError::Core)?;
    let weights_tensor = Tensor::from_bytes(weights).map_err(WorkerSetupError::Weights)?;
    let model = core
        .read_model_from_memory(model_xml, &weights_tensor)
        .map_err(WorkerSetupError::ReadModel)?;
    let thread_count = threads.get().to_string();
    let compiled = core
        .compile_for_cpu(&model, &[(THREADS_KEY, &thread_count), (PINNING_KEY, "NO")])
        .map_err(WorkerSetupError::Compile)?;

    let applied_threads = read_back(&compiled, THREADS_KEY)?;
    if applied_threads != thread_count {
        return Err(WorkerSetupError::ThreadsNotApplied {
            expected: threads.get(),
            found: applied_threads,
        });
    }
    let pinning = read_back(&compiled, PINNING_KEY)?;
    if pinning != "NO" {
        return Err(WorkerSetupError::PinningNotOff { found: pinning });
    }
    runtime.check_images()?;

    let inputs = (0..compiled.input_count().map_err(WorkerSetupError::Ports)?)
        .map(|index| {
            TensorSpec::from_port(&compiled.input(index).map_err(WorkerSetupError::Ports)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = (0..compiled.output_count().map_err(WorkerSetupError::Ports)?)
        .map(|index| {
            TensorSpec::from_port(&compiled.output(index).map_err(WorkerSetupError::Ports)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let request = compiled
        .create_infer_request()
        .map_err(WorkerSetupError::Request)?;
    Ok(CompiledDecisionModel {
        _weights: weights_tensor,
        _model: model,
        _compiled: compiled,
        request,
        inputs,
        outputs,
    })
}

fn read_back(compiled: &CompiledModel, key: &'static str) -> Result<String, WorkerSetupError> {
    compiled
        .property(key)
        .map_err(|source| WorkerSetupError::PropertyReadBack { key, source })
}

impl
    From<(
        Box<LoadDecisionModelError>,
        anet_trust::errors::SecurityLogError,
    )> for LoadDecisionModelError
{
    fn from(
        (refusal, log): (
            Box<LoadDecisionModelError>,
            anet_trust::errors::SecurityLogError,
        ),
    ) -> Self {
        Self::SecurityLogAfterRefusal { refusal, log }
    }
}
