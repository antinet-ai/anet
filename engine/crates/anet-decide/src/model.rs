//! A decision model: an IR model read from its verified bundle into memory,
//! compiled for the CPU and run on its own worker in the idle class (DEC-6
//! to DEC-13).

use crate::errors::{InferError, LoadDecisionModelError, WorkerSetupError};
use crate::openvino::{CompiledModel, Core, InferRequest, Model, Tensor};
use crate::runtime::{DecisionRuntime, record_refusal};
use crate::tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};
use anet_host::{EngineBudget, MemoryReservation};
use anet_trust::{
    Action, BundleKind, ModelRole, Resource, SecurityEvent, SecurityEventKind, Session,
    Sha256Digest, VerifiedBundle,
};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread::JoinHandle;

const SECURITY_EVENT_SOURCE: &str = "anet-decide";

/// What the worker reports once its model is compiled and warmed up: the
/// port descriptions and the private memory the load took (SEN-15).
struct Ports {
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    memory_measured: u64,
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
    memory_measured: u64,
    memory_allowance: u64,
    requests: Option<mpsc::Sender<InferenceRequest>>,
    worker: Option<JoinHandle<()>>,
    _runtime: Arc<DecisionRuntime>,
    _memory: MemoryReservation,
}

impl DecisionModel {
    /// Loads a verified decision bundle through the loaded runtime with at
    /// most `threads` inference threads and `memory_bytes` of the budget,
    /// which the load must stay within (specs/0013 SEN-13 and SEN-15).
    /// The caller must be permitted `LoadModel` (specs/0014, ACC-23).
    pub fn load(
        session: &Session,
        runtime: &Arc<DecisionRuntime>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        memory_bytes: u64,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        bundle
            .access()
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let digest = bundle.digest();
        let role = bundle.role();
        let security_log = Arc::clone(bundle.security_log());
        match Self::load_unrecorded(runtime, bundle, threads, memory_bytes, budget) {
            Ok(model) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::ModelLoaded, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", role.as_str())
                        .field("runtime", runtime.bundle_digest())
                        .field("threads", u64::from(threads.get()))
                        .field("memory_measured", model.memory_measured)
                        .field("memory_allowance", model.memory_allowance);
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
        memory_bytes: u64,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        let role = bundle.role();
        let is_decision_role = !role.is_language_model() && !role.is_inference_runtime();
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
        // The least any load takes: the engine's copy of both files and the
        // copy of the weights the CPU plugin keeps after compiling. The
        // compiled graph takes more, which the worker measures (SEN-15).
        let floor = entry_size.saturating_add(weights_size.saturating_mul(2));
        if memory_bytes < floor {
            return Err(LoadDecisionModelError::AllowanceBelowFloor {
                allowance: memory_bytes,
                floor,
            });
        }
        let memory = budget.reserve(memory_bytes, "A decision model")?;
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
                    memory_bytes,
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
            memory_measured: ports.memory_measured,
            memory_allowance: memory_bytes,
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

    /// The private memory the process gained over compiling the model and
    /// its warm-up inference (SEN-15).
    pub fn memory_measured(&self) -> u64 {
        self.memory_measured
    }

    /// The bytes reserved from the budget for this model (SEN-13).
    pub fn memory_allowance(&self) -> u64 {
        self.memory_allowance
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
    memory_allowance: u64,
    model_xml: &[u8],
    weights: &[u8],
    setup: &mpsc::Sender<Result<Ports, WorkerSetupError>>,
    requests: &mpsc::Receiver<InferenceRequest>,
) {
    let (mut compiled, memory_measured) =
        match set_up(runtime, threads, memory_allowance, model_xml, weights) {
            Ok(set_up) => set_up,
            Err(error) => {
                let _ = setup.send(Err(error));
                return;
            }
        };
    let ports = Ports {
        inputs: compiled.inputs.clone(),
        outputs: compiled.outputs.clone(),
        memory_measured,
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
const PRECISION_KEY: &str = "INFERENCE_PRECISION_HINT";
/// Pinned so every decision model gives the same numbers on every CPU: the
/// plugin's default is f16 on Apple arm64 and bf16 on x86 CPUs with native
/// bf16, and f16 overflowed on a real model (specs/0013 SEN-4).
const PRECISION: &str = "f32";

/// Compiles the model and warms it up, measuring the private memory the
/// process gains from before the core exists to after the first inference,
/// and refuses a growth above the allowance (SEN-15).
fn set_up(
    runtime: &Arc<DecisionRuntime>,
    threads: NonZeroU32,
    memory_allowance: u64,
    model_xml: &[u8],
    weights: &[u8],
) -> Result<(CompiledDecisionModel, u64), WorkerSetupError> {
    anet_host::enter_idle_class().map_err(WorkerSetupError::IdleClass)?;
    let memory_before =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let core = Core::with_registry(runtime.registry_path()).map_err(WorkerSetupError::Core)?;
    let weights_tensor = Tensor::from_bytes(weights).map_err(WorkerSetupError::Weights)?;
    let model = core
        .read_model_from_memory(model_xml, &weights_tensor)
        .map_err(WorkerSetupError::ReadModel)?;
    let thread_count = threads.get().to_string();
    let compiled = core
        .compile_for_cpu(
            &model,
            &[
                (THREADS_KEY, &thread_count),
                (PINNING_KEY, "NO"),
                (PRECISION_KEY, PRECISION),
            ],
        )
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
    let precision = read_back(&compiled, PRECISION_KEY)?;
    if precision != PRECISION {
        return Err(WorkerSetupError::PrecisionNotF32 { found: precision });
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
    let mut compiled = CompiledDecisionModel {
        _weights: weights_tensor,
        _model: model,
        _compiled: compiled,
        request,
        inputs,
        outputs,
    };
    let warm_up_inputs: Vec<NamedTensor> = compiled.inputs.iter().map(zero_tensor).collect();
    compiled
        .run(&warm_up_inputs)
        .map_err(WorkerSetupError::WarmUp)?;
    let memory_after =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let memory_measured = memory_after.saturating_sub(memory_before);
    if memory_measured > memory_allowance {
        return Err(WorkerSetupError::MemoryAboveAllowance {
            measured: memory_measured,
            allowance: memory_allowance,
        });
    }
    Ok((compiled, memory_measured))
}

/// A zero-filled tensor for a port, for the warm-up inference.
fn zero_tensor(port: &TensorSpec) -> NamedTensor {
    let count = port.element_count();
    NamedTensor {
        name: port.name.clone(),
        shape: port.shape.clone(),
        value: match port.kind {
            ElementKind::F32 => TensorValue::F32(vec![0.0; count]),
            ElementKind::I32 => TensorValue::I32(vec![0; count]),
            ElementKind::I64 => TensorValue::I64(vec![0; count]),
        },
    }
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
