//! A decision model: an IR or ONNX model read from its verified bundle into
//! memory, compiled for the CPU and run on its own worker in the idle class
//! (DEC-6 to DEC-13, specs/0024 FMT-1 to FMT-8).

use crate::elsewhere::{ElsewhereError, ElsewhereRuntime, StartElsewhere};
use crate::errors::{InferError, LoadDecisionModelError, WorkerSetupError};
use crate::openvino::{CompiledModel, Core, InferRequest, Model, Tensor};
use crate::runtime::{DecisionRuntime, record_refusal};
use crate::tensor::{ElementKind, NamedTensor, TensorSpec, TensorValue};
use anet_host::{ComputePriority, EngineBudget, MemoryReservation};
use anet_trust::{
    Action, BundleKind, ModelRole, Resource, SecurityEvent, SecurityEventKind, Session,
    Sha256Digest, VerifiedBundle,
};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread::JoinHandle;

const SECURITY_EVENT_SOURCE: &str = "anet-decide";

/// The format of a decision bundle's entry, told by its name (FMT-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryFormat {
    /// OpenVINO IR: the `.xml` entry and its `.bin` weights.
    Ir,
    /// A single `.onnx` file with the weights inside (FMT-1).
    Onnx,
    /// A tree ensemble in the engine's tree library's file format (specs/0081 TRE-3).
    Trees,
    /// A model compiled for an NPU card, run by the card worker (specs/0088 NPC-6).
    Hef,
    /// A network for the microcontroller tier's runtime, run on a board (specs/0133 BDG-9).
    MicroRuntime,
    /// A tree ensemble in the microcontroller tier's file format, run on a board (BDG-9).
    MicroTrees,
}

impl EntryFormat {
    pub fn from_entry_name(entry: &str) -> Option<Self> {
        if entry.ends_with(".xml") {
            Some(Self::Ir)
        } else if entry.ends_with(".onnx") {
            Some(Self::Onnx)
        } else if entry.ends_with(".trees") {
            Some(Self::Trees)
        } else if entry.ends_with(".hef") {
            Some(Self::Hef)
        } else if entry.ends_with(".tflite") {
            Some(Self::MicroRuntime)
        } else if entry.ends_with(".micro-trees") {
            Some(Self::MicroTrees)
        } else {
            None
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ir => "ir",
            Self::Onnx => "onnx",
            Self::Trees => "trees",
            Self::Hef => "hef",
            Self::MicroRuntime => "micro-runtime",
            Self::MicroTrees => "micro-trees",
        }
    }

    /// Whether the entry runs on a board through its link firmware (specs/0133).
    pub fn runs_on_a_board(self) -> bool {
        matches!(self, Self::MicroRuntime | Self::MicroTrees)
    }

    /// Whether the entry runs in another process or device, which needs no OpenVINO runtime.
    pub fn runs_elsewhere(self) -> bool {
        self == Self::Hef || self.runs_on_a_board()
    }
}

/// The device a decision model compiles for (specs/0025, DEV-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
    Npu,
    /// A plug-in NPU card, reached through the card worker process (specs/0088).
    NpuCard,
    /// A microcontroller board on the machine's USB, reached through its link (specs/0133).
    Board,
}

impl Device {
    /// OpenVINO's name for the device; `None` for the NPU card, which OpenVINO does not drive.
    pub fn as_openvino(self) -> Option<&'static str> {
        match self {
            Self::Cpu => Some("CPU"),
            Self::Gpu => Some("GPU"),
            Self::Npu => Some("NPU"),
            Self::NpuCard | Self::Board => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::NpuCard => "npu-card",
            Self::Board => "board",
        }
    }

    /// Whether the core's device list holds this device (DEV-2). A machine
    /// with more than one device of a kind lists them numbered, `GPU.0` and
    /// `GPU.1`, and not the bare name, which the compile still accepts.
    pub(crate) fn is_among(self, available: &[String]) -> bool {
        let Some(name) = self.as_openvino() else {
            return false;
        };
        available.iter().any(|listed| {
            listed == name
                || listed
                    .strip_prefix(name)
                    .and_then(|rest| rest.strip_prefix('.'))
                    .is_some_and(|index| {
                        !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit())
                    })
        })
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A static shape a task declares for one named input, applied to the
/// model before it compiles (FMT-7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputShape {
    pub name: String,
    pub shape: Vec<usize>,
}

/// What the guard read from an ONNX entry, for the log and the records
/// (FMT-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnnxHeader {
    pub ir_version: Option<i64>,
    pub opset: Option<i64>,
}

/// The verified bytes a worker reads its model from.
enum ModelSource {
    Ir { xml: Vec<u8>, weights: Vec<u8> },
    Onnx { bytes: Vec<u8> },
}

/// What the worker reports once its model is compiled and warmed up: the
/// port descriptions, the private memory the load took (SEN-15) and the
/// precision the compiled model reported (DEV-3).
pub(crate) struct Ports {
    pub(crate) inputs: Vec<TensorSpec>,
    pub(crate) outputs: Vec<TensorSpec>,
    pub(crate) memory_measured: u64,
    pub(crate) precision: String,
}

pub(crate) struct InferenceRequest {
    pub(crate) inputs: Vec<NamedTensor>,
    pub(crate) reply: mpsc::Sender<Result<Vec<NamedTensor>, InferError>>,
}

/// The threads a CPU decision model may use under `budget`: the budget's
/// limit or the most of the physical cores, whichever is smaller (specs/0194,
/// OCS-5).
/// Callers that give a model all they may pass this rather than the
/// budget's limit, which counts logical processors.
pub fn cpu_thread_limit(budget: &EngineBudget) -> Result<NonZeroU32, LoadDecisionModelError> {
    Ok(budget.threads().min(anet_host::cpu_inference_thread_cap()?))
}

/// OpenVINO's CPU plugin runs one thread per physical core, so a request
/// above what they allow would be cut down after compiling (specs/0194,
/// OCS-6); it is refused before anything is read instead.
pub(crate) fn check_physical_cores(
    requested: NonZeroU32,
    physical: NonZeroU32,
) -> Result<(), LoadDecisionModelError> {
    let cap = anet_host::most_threads_of(physical);
    if requested > cap {
        return Err(LoadDecisionModelError::ThreadsAbovePhysicalCores {
            requested: requested.get(),
            cap: cap.get(),
            physical: physical.get(),
        });
    }
    Ok(())
}

#[derive(Debug)]
pub struct DecisionModel {
    digest: Sha256Digest,
    role: ModelRole,
    version: u64,
    format: EntryFormat,
    onnx_header: Option<OnnxHeader>,
    device: Device,
    precision: String,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    memory_measured: u64,
    memory_allowance: u64,
    requests: Option<mpsc::Sender<InferenceRequest>>,
    worker: Option<JoinHandle<()>>,
    /// The OpenVINO runtime an IR or ONNX model runs on; `None` for a tree model, which runs on
    /// the engine's own tree library (specs/0081 TRE-7), and for a model in another process.
    runtime: Option<Arc<DecisionRuntime>>,
    /// The process a compiled card model runs in (specs/0088).
    elsewhere: Option<ElsewhereRuntime>,
    _memory: MemoryReservation,
}

impl DecisionModel {
    /// Loads a verified decision bundle through the loaded runtime with at
    /// most `threads` inference threads and `memory_bytes` of the budget,
    /// which the load must stay within (specs/0013 SEN-13 and SEN-15), with
    /// the model's inputs fixed to `shapes` before it compiles (specs/0024
    /// FMT-7) on `device`, which must be available to the runtime
    /// (specs/0025, DEV-2). The caller must be permitted `LoadModel`
    /// (specs/0014, ACC-23).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        session: &Session,
        runtime: &Arc<DecisionRuntime>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        memory_bytes: u64,
        shapes: &[InputShape],
        device: Device,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        Self::load_recorded(
            session,
            Backend::InProcess(Some(runtime)),
            bundle,
            threads,
            memory_bytes,
            shapes,
            device,
            budget,
        )
    }

    /// Loads a verified tree-ensemble bundle (a `.trees` entry) with no OpenVINO runtime, which
    /// tree models never need (specs/0081 TRE-7). Any other entry is refused, naming the runtime
    /// it needs. The same checks, records and worker apply as for `load`.
    pub fn load_trees(
        session: &Session,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        memory_bytes: u64,
        shapes: &[InputShape],
        device: Device,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        Self::load_recorded(
            session,
            Backend::InProcess(None),
            bundle,
            threads,
            memory_bytes,
            shapes,
            device,
            budget,
        )
    }

    /// Loads a verified bundle whose entry is compiled for an NPU card (`.hef`) on the device
    /// `npu-card`, in the process `starter` starts (specs/0088 NPC-6 to NPC-9). Any other entry or
    /// device is refused, naming both. The same records and the same worker thread apply as for
    /// `load`, and the process's executable is recorded as the runtime.
    pub fn load_elsewhere(
        session: &Session,
        starter: &dyn StartElsewhere,
        bundle: VerifiedBundle,
        memory_bytes: u64,
        device: Device,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        Self::load_recorded(
            session,
            Backend::Elsewhere(starter),
            bundle,
            NonZeroU32::MIN,
            memory_bytes,
            &[],
            device,
            budget,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_recorded(
        session: &Session,
        backend: Backend<'_>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        memory_bytes: u64,
        shapes: &[InputShape],
        device: Device,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        bundle
            .access()
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let digest = bundle.digest();
        let role = bundle.role();
        let format = EntryFormat::from_entry_name(bundle.entry_name());
        let security_log = Arc::clone(bundle.security_log());
        let loaded = match backend {
            Backend::InProcess(runtime) => Self::load_unrecorded(
                runtime,
                bundle,
                threads,
                memory_bytes,
                shapes,
                device,
                budget,
            ),
            Backend::Elsewhere(starter) => {
                Self::load_elsewhere_unrecorded(starter, bundle, memory_bytes, device, budget)
            }
        };
        match loaded {
            Ok(model) => {
                let mut event =
                    SecurityEvent::new(SecurityEventKind::ModelLoaded, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", role.as_str())
                        .field("format", model.format.as_str())
                        .field("device", device.as_str())
                        .field("precision", model.precision.as_str())
                        .field("runtime", model.runtime_digest())
                        .field("threads", u64::from(threads.get()))
                        .field("memory_measured", model.memory_measured)
                        .field("memory_allowance", model.memory_allowance);
                match (&model.runtime, &model.elsewhere) {
                    (Some(_), _) => {}
                    (None, Some(elsewhere)) => {
                        event = event
                            .field("runtime_name", elsewhere.name.as_str())
                            .field("target", elsewhere.target.as_str())
                            .field("version", model.version);
                    }
                    (None, None) => {
                        event = event.field("runtime_name", crate::trees::runtime_name());
                    }
                }
                if let Some(header) = model.onnx_header {
                    event = with_onnx_header(event, header);
                }
                // The model is dropped on failure, which ends its worker and
                // returns its reservation (DEC-13).
                security_log.record(event)?;
                Ok(model)
            }
            Err(error) => {
                let mut event =
                    SecurityEvent::new(SecurityEventKind::ModelLoadRefused, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", role.as_str())
                        .field("device", device.as_str())
                        .display_field("error", &error);
                if let Some(format) = format {
                    event = event.field("format", format.as_str());
                }
                Err(record_refusal(&security_log, event, error))
            }
        }
    }

    fn load_unrecorded(
        runtime: Option<&Arc<DecisionRuntime>>,
        bundle: VerifiedBundle,
        threads: NonZeroU32,
        memory_bytes: u64,
        shapes: &[InputShape],
        device: Device,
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
        let format = EntryFormat::from_entry_name(&entry_name).ok_or_else(|| {
            LoadDecisionModelError::EntryFormatNotSupported {
                entry: entry_name.clone(),
            }
        })?;
        if format == EntryFormat::Hef {
            return Err(LoadDecisionModelError::CompiledModelNeedsTheCard { device });
        }
        if format.runs_on_a_board() {
            return Err(LoadDecisionModelError::MicroModelNeedsTheBoard { device });
        }
        if device == Device::NpuCard {
            return Err(LoadDecisionModelError::CardTakesCompiledModels {
                format: format.as_str(),
            });
        }
        if device == Device::Board {
            return Err(LoadDecisionModelError::BoardTakesMicroModels {
                format: format.as_str(),
            });
        }
        if format == EntryFormat::Trees {
            return Self::load_trees_unrecorded(
                bundle,
                &entry_name,
                threads,
                memory_bytes,
                shapes,
                device,
                budget,
            );
        }
        let runtime = runtime.ok_or(LoadDecisionModelError::RuntimeNeeded {
            format: format.as_str(),
        })?;
        let file_size = |name: &str| {
            bundle
                .files()
                .iter()
                .find(|file| file.name == name)
                .map(|file| file.size)
        };
        let entry_size =
            file_size(&entry_name).ok_or_else(|| LoadDecisionModelError::EntryNotListed {
                name: entry_name.clone(),
            })?;
        // The least any load takes. IR: the engine's copy of both files and
        // the copy of the weights the CPU plugin keeps after compiling
        // (SEN-13). ONNX: the engine's buffer, the model the frontend decodes
        // out of it and the plugin's copy (FMT-6). The compiled graph takes
        // more, which the worker measures (SEN-15).
        let (weights_name, floor) = match format {
            EntryFormat::Ir => {
                let weights_name = entry_name
                    .strip_suffix(".xml")
                    .map(|stem| format!("{stem}.bin"))
                    .ok_or_else(|| LoadDecisionModelError::EntryFormatNotSupported {
                        entry: entry_name.clone(),
                    })?;
                let weights_size = file_size(&weights_name).ok_or_else(|| {
                    LoadDecisionModelError::WeightsNotListed {
                        name: weights_name.clone(),
                    }
                })?;
                let floor = entry_size.saturating_add(weights_size.saturating_mul(2));
                (Some(weights_name), floor)
            }
            EntryFormat::Onnx => (None, entry_size.saturating_mul(3)),
            EntryFormat::Trees
            | EntryFormat::Hef
            | EntryFormat::MicroRuntime
            | EntryFormat::MicroTrees => {
                unreachable!("tree, compiled-card and board entries return above")
            }
        };
        budget.check_threads(threads)?;
        if device == Device::Cpu {
            check_physical_cores(threads, anet_host::physical_cores()?)?;
        }
        if memory_bytes < floor {
            return Err(LoadDecisionModelError::AllowanceBelowFloor {
                allowance: memory_bytes,
                floor,
            });
        }
        let memory = budget.reserve_making_room(memory_bytes, "A decision model")?;
        let entry_bytes = bundle.read_file(&entry_name)?;
        let (source, onnx_header) = match weights_name {
            Some(weights_name) => {
                let weights = bundle.read_file(&weights_name)?;
                (
                    ModelSource::Ir {
                        xml: entry_bytes,
                        weights,
                    },
                    None,
                )
            }
            None => {
                // The guard runs before any OpenVINO code sees the bytes, so
                // a file naming external data never reaches the reader, which
                // would resolve the name against the working directory
                // (FMT-3).
                let summary = anet_onnx::inspect(&entry_bytes)?;
                let header = OnnxHeader {
                    ir_version: summary.ir_version,
                    opset: summary.default_domain_opset(),
                };
                (ModelSource::Onnx { bytes: entry_bytes }, Some(header))
            }
        };
        let declared_shapes = shapes.to_vec();

        let (setup_sender, setup_receiver) = mpsc::channel::<Result<Ports, WorkerSetupError>>();
        let (request_sender, request_receiver) = mpsc::channel::<InferenceRequest>();
        let worker_runtime = Arc::clone(runtime);
        let priority = budget.compute_priority();
        let worker = std::thread::Builder::new()
            .name(format!("anet-decide {}", bundle.digest()))
            .spawn(move || {
                run_worker(
                    &worker_runtime,
                    priority,
                    threads,
                    memory_bytes,
                    source,
                    &declared_shapes,
                    device,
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
            format,
            onnx_header,
            device,
            precision: ports.precision,
            inputs: ports.inputs,
            outputs: ports.outputs,
            memory_measured: ports.memory_measured,
            memory_allowance: memory_bytes,
            requests: Some(request_sender),
            worker: Some(worker),
            runtime: Some(Arc::clone(runtime)),
            elsewhere: None,
            _memory: memory,
        })
    }

    /// TRE-6 and TRE-7: a tree model runs on the CPU, reads its entry from the verified bundle
    /// into memory, and is loaded, checked and warmed up on its own worker. The floor is the file
    /// twice, the engine's copy and the model the library builds from it.
    #[allow(clippy::too_many_arguments)]
    fn load_trees_unrecorded(
        bundle: VerifiedBundle,
        entry_name: &str,
        threads: NonZeroU32,
        memory_bytes: u64,
        shapes: &[InputShape],
        device: Device,
        budget: &Arc<EngineBudget>,
    ) -> Result<Self, LoadDecisionModelError> {
        if device != Device::Cpu {
            return Err(LoadDecisionModelError::TreesNeedTheCpu { device });
        }
        let entry_size = bundle
            .files()
            .iter()
            .find(|file| file.name == entry_name)
            .map(|file| file.size)
            .ok_or_else(|| LoadDecisionModelError::EntryNotListed {
                name: entry_name.to_string(),
            })?;
        budget.check_threads(threads)?;
        check_physical_cores(threads, anet_host::physical_cores()?)?;
        let floor = entry_size.saturating_mul(2);
        if memory_bytes < floor {
            return Err(LoadDecisionModelError::AllowanceBelowFloor {
                allowance: memory_bytes,
                floor,
            });
        }
        let memory = budget.reserve_making_room(memory_bytes, "A decision model")?;
        let bytes = bundle.read_file(entry_name)?;
        let declared_shapes = shapes.to_vec();
        let (setup_sender, setup_receiver) = mpsc::channel::<Result<Ports, WorkerSetupError>>();
        let (request_sender, request_receiver) = mpsc::channel::<InferenceRequest>();
        let priority = budget.compute_priority();
        let worker = std::thread::Builder::new()
            .name(format!("anet-decide {}", bundle.digest()))
            .spawn(move || {
                crate::trees::run_worker(
                    priority,
                    memory_bytes,
                    bytes,
                    &declared_shapes,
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
            format: EntryFormat::Trees,
            onnx_header: None,
            device,
            precision: ports.precision,
            inputs: ports.inputs,
            outputs: ports.outputs,
            memory_measured: ports.memory_measured,
            memory_allowance: memory_bytes,
            requests: Some(request_sender),
            worker: Some(worker),
            runtime: None,
            elsewhere: None,
            _memory: memory,
        })
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    pub fn role(&self) -> &ModelRole {
        &self.role
    }

    /// The format the entry was read as (FMT-8).
    pub fn format(&self) -> EntryFormat {
        self.format
    }

    /// What the guard read from an ONNX entry; `None` for IR.
    pub fn onnx_header(&self) -> Option<OnnxHeader> {
        self.onnx_header
    }

    /// The device the model compiled for (DEV-2).
    pub fn device(&self) -> Device {
        self.device
    }

    /// The inference precision the compiled model reported (DEV-3).
    pub fn precision(&self) -> &str {
        &self.precision
    }

    /// The manifest version of the bundle the model came from.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The digest of the runtime bundle the model runs on; for a tree model, the digest of the
    /// built-in tree library's name and version (specs/0081 TRE-7).
    pub fn runtime_digest(&self) -> Sha256Digest {
        match (&self.runtime, &self.elsewhere) {
            (Some(runtime), _) => runtime.bundle_digest(),
            (None, Some(elsewhere)) => elsewhere.digest,
            (None, None) => crate::trees::runtime_digest(),
        }
    }

    /// The hardware a model in another process runs on, such as the card's architecture
    /// (specs/0088 NPC-9); `None` for a model in this process.
    pub fn target(&self) -> Option<&str> {
        self.elsewhere
            .as_ref()
            .map(|elsewhere| elsewhere.target.as_str())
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

/// Where a decision model runs: in this process, on OpenVINO or the tree library, or in a
/// process `anet-serve` starts for it (specs/0088).
enum Backend<'starter> {
    InProcess(Option<&'starter Arc<DecisionRuntime>>),
    Elsewhere(&'starter dyn StartElsewhere),
}

impl DecisionModel {
    /// NPC-6: a `.hef` on `npu-card` only; BDG-9: a micro entry on `board` only. The floor is the
    /// file twice: the sealed copy and the copy the card runtime keeps, or the copy read to upload
    /// to a board.
    fn load_elsewhere_unrecorded(
        starter: &dyn StartElsewhere,
        bundle: VerifiedBundle,
        memory_bytes: u64,
        device: Device,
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
        let format = EntryFormat::from_entry_name(&entry_name).ok_or_else(|| {
            LoadDecisionModelError::EntryFormatNotSupported {
                entry: entry_name.clone(),
            }
        })?;
        match (format, device) {
            (EntryFormat::Hef, Device::NpuCard) => {}
            (EntryFormat::MicroRuntime | EntryFormat::MicroTrees, Device::Board) => {}
            (EntryFormat::Hef, _) => {
                return Err(LoadDecisionModelError::CompiledModelNeedsTheCard { device });
            }
            (EntryFormat::MicroRuntime | EntryFormat::MicroTrees, _) => {
                return Err(LoadDecisionModelError::MicroModelNeedsTheBoard { device });
            }
            (_, Device::Board) => {
                return Err(LoadDecisionModelError::BoardTakesMicroModels {
                    format: format.as_str(),
                });
            }
            _ => {
                return Err(LoadDecisionModelError::CardTakesCompiledModels {
                    format: format.as_str(),
                });
            }
        }
        let entry_size = bundle
            .files()
            .iter()
            .find(|file| file.name == entry_name)
            .map(|file| file.size)
            .ok_or_else(|| LoadDecisionModelError::EntryNotListed {
                name: entry_name.clone(),
            })?;
        let floor = entry_size.saturating_mul(2);
        if memory_bytes < floor {
            return Err(LoadDecisionModelError::AllowanceBelowFloor {
                allowance: memory_bytes,
                floor,
            });
        }
        let memory = budget.reserve_making_room(memory_bytes, "A decision model")?;
        let digest = bundle.digest();
        let role = bundle.role();
        let version = bundle.version();
        let started =
            starter
                .start(bundle, &entry_name, memory_bytes)
                .map_err(|error| match error {
                    ElsewhereError::Refused { code, message } => {
                        LoadDecisionModelError::RefusedElsewhere { code, message }
                    }
                    ElsewhereError::Failed(message) => {
                        LoadDecisionModelError::FailedElsewhere(message)
                    }
                })?;
        let ports = Ports {
            inputs: started.inputs,
            outputs: started.outputs,
            memory_measured: 0,
            precision: started.precision,
        };
        let elsewhere = ElsewhereRuntime {
            name: started.runtime_name,
            digest: started.runtime_digest,
            target: started.target,
        };
        let model = started.model;
        let (setup_sender, setup_receiver) = mpsc::channel::<Result<Ports, WorkerSetupError>>();
        let (request_sender, request_receiver) = mpsc::channel::<InferenceRequest>();
        let worker = std::thread::Builder::new()
            .name(format!("anet-decide {digest}"))
            .spawn(move || {
                crate::elsewhere::run_worker(model, ports, &setup_sender, &request_receiver);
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
            digest,
            role,
            version,
            format,
            onnx_header: None,
            device,
            precision: ports.precision,
            inputs: ports.inputs,
            outputs: ports.outputs,
            memory_measured: ports.memory_measured,
            memory_allowance: memory_bytes,
            requests: Some(request_sender),
            worker: Some(worker),
            runtime: None,
            elsewhere: Some(elsewhere),
            _memory: memory,
        })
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
/// enters the budget's scheduling class before it creates the core so every
/// thread the runtime creates for this model inherits that class on Linux
/// (DEC-11; specs/0065, PRI-2).
#[allow(clippy::too_many_arguments)]
fn run_worker(
    runtime: &Arc<DecisionRuntime>,
    priority: ComputePriority,
    threads: NonZeroU32,
    memory_allowance: u64,
    source: ModelSource,
    shapes: &[InputShape],
    device: Device,
    setup: &mpsc::Sender<Result<Ports, WorkerSetupError>>,
    requests: &mpsc::Receiver<InferenceRequest>,
) {
    let (mut compiled, memory_measured, precision) = match set_up(
        runtime,
        priority,
        threads,
        memory_allowance,
        source,
        shapes,
        device,
    ) {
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
        precision,
    };
    if setup.send(Ok(ports)).is_err() {
        return;
    }
    while let Ok(request) = requests.recv() {
        let result = compiled.run(&request.inputs);
        let _ = request.reply.send(result);
    }
}

/// What the worker keeps between requests. The weights tensor of an IR
/// model and the model stay alive because OpenVINO shares the weights with
/// the model it read.
struct CompiledDecisionModel {
    _weights: Option<Tensor>,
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

/// Compiles the model for its device and warms it up, measuring the
/// private memory the process gains from before the core exists to after
/// the first inference, and refuses a growth above the allowance (SEN-15).
/// The device must be among those the core finds (DEV-2), and each device
/// takes the properties it supports (DEV-3): the CPU its thread count,
/// pinning off and f32; the GPU pinning off and f32; the NPU the f32 hint,
/// whose read-back is recorded and not compared, since the hardware
/// computes in f16.
fn set_up(
    runtime: &Arc<DecisionRuntime>,
    priority: ComputePriority,
    threads: NonZeroU32,
    memory_allowance: u64,
    source: ModelSource,
    shapes: &[InputShape],
    device: Device,
) -> Result<(CompiledDecisionModel, u64, String), WorkerSetupError> {
    if priority == ComputePriority::Idle {
        anet_host::enter_idle_class().map_err(WorkerSetupError::IdleClass)?;
    }
    let memory_before =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let core = Core::with_registry(runtime.registry_path()).map_err(WorkerSetupError::Core)?;
    let available = core
        .available_devices()
        .map_err(WorkerSetupError::Devices)?;
    if !device.is_among(&available) {
        return Err(WorkerSetupError::DeviceNotAvailable { device, available });
    }
    let (weights_tensor, model) = match &source {
        ModelSource::Ir { xml, weights } => {
            let weights_tensor = Tensor::from_bytes(weights).map_err(WorkerSetupError::Weights)?;
            let model = core
                .read_model_from_memory(xml, Some(&weights_tensor))
                .map_err(WorkerSetupError::ReadModel)?;
            (Some(weights_tensor), model)
        }
        ModelSource::Onnx { bytes } => {
            let model = core
                .read_model_from_memory(bytes, None)
                .map_err(WorkerSetupError::ReadModel)?;
            (None, model)
        }
    };
    for declared in shapes {
        model
            .reshape_input(&declared.name, &declared.shape)
            .map_err(|source| WorkerSetupError::DeclaredShapeRefused {
                name: declared.name.clone(),
                source,
            })?;
    }
    if model.is_dynamic() {
        return Err(match first_dynamic_port(&model)? {
            Some(name) => WorkerSetupError::DynamicShape { name },
            None => WorkerSetupError::DynamicModel,
        });
    }
    let thread_count = threads.get().to_string();
    let properties: Vec<(&str, &str)> = match device {
        Device::Cpu => vec![
            (THREADS_KEY, thread_count.as_str()),
            (PINNING_KEY, "NO"),
            (PRECISION_KEY, PRECISION),
        ],
        Device::Gpu => vec![(PINNING_KEY, "NO"), (PRECISION_KEY, PRECISION)],
        Device::Npu => vec![(PRECISION_KEY, PRECISION)],
        Device::NpuCard | Device::Board => Vec::new(),
    };
    let device_name = device
        .as_openvino()
        .ok_or_else(|| WorkerSetupError::DeviceNotAvailable {
            device,
            available: available.clone(),
        })?;
    let compiled = core
        .compile(&model, device_name, &properties)
        .map_err(|source| WorkerSetupError::Compile { device, source })?;

    if device == Device::Cpu {
        let applied_threads = read_back(&compiled, THREADS_KEY)?;
        if applied_threads != thread_count {
            return Err(WorkerSetupError::ThreadsNotApplied {
                expected: threads.get(),
                found: applied_threads,
            });
        }
    }
    if matches!(device, Device::Cpu | Device::Gpu) {
        let pinning = read_back(&compiled, PINNING_KEY)?;
        if pinning != "NO" {
            return Err(WorkerSetupError::PinningNotOff { found: pinning });
        }
    }
    let precision = read_back(&compiled, PRECISION_KEY)?;
    if device != Device::Npu && precision != PRECISION {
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
        .map_err(binary_convolution_or_warm_up)?;
    let memory_after =
        anet_host::private_memory_bytes().map_err(WorkerSetupError::PrivateMemory)?;
    let memory_measured = memory_after.saturating_sub(memory_before);
    if memory_measured > memory_allowance {
        return Err(WorkerSetupError::MemoryAboveAllowance {
            measured: memory_measured,
            allowance: memory_allowance,
        });
    }
    Ok((compiled, memory_measured, precision))
}

/// The CPU plugin turns a two-level `FakeQuantize` into its binary convolution, whose kernel
/// exists only for x86 (SSE4.1, AVX2, AVX-512). On arm64 the compile succeeds and the first
/// inference fails converting to 1-bit with "cpu_convert can't convert from: f32 precision to:
/// u1" (OpenVINO 2026.4.1, measured 2026-11-21), so the warm-up names that limit rather than the
/// plugin's internal message (specs/0081 TRE-12).
fn binary_convolution_or_warm_up(error: InferError) -> WorkerSetupError {
    let no_binary_kernel = cfg!(target_arch = "aarch64")
        && matches!(&error, InferError::Inference(_))
        && error.to_string().contains("to: u1");
    if no_binary_kernel {
        WorkerSetupError::BinaryConvolutionUnsupported
    } else {
        WorkerSetupError::WarmUp(error)
    }
}

/// The name of the first input or output whose shape is still dynamic
/// after the declared shapes were applied (FMT-7).
fn first_dynamic_port(model: &Model) -> Result<Option<String>, WorkerSetupError> {
    let ports = model.input_count().map_err(WorkerSetupError::ModelPorts)?;
    for index in 0..ports {
        let port = model.input(index).map_err(WorkerSetupError::ModelPorts)?;
        if port.is_dynamic().map_err(WorkerSetupError::ModelPorts)? {
            return Ok(Some(port.name().map_err(WorkerSetupError::ModelPorts)?));
        }
    }
    let ports = model.output_count().map_err(WorkerSetupError::ModelPorts)?;
    for index in 0..ports {
        let port = model.output(index).map_err(WorkerSetupError::ModelPorts)?;
        if port.is_dynamic().map_err(WorkerSetupError::ModelPorts)? {
            return Ok(Some(port.name().map_err(WorkerSetupError::ModelPorts)?));
        }
    }
    Ok(None)
}

fn with_onnx_header(event: SecurityEvent, header: OnnxHeader) -> SecurityEvent {
    let event = match header.ir_version {
        Some(ir_version) => event.display_field("ir_version", ir_version),
        None => event,
    };
    match header.opset {
        Some(opset) => event.display_field("opset", opset),
        None => event,
    }
}

/// A zero-filled tensor for a port, for the warm-up inference.
fn zero_tensor(port: &TensorSpec) -> NamedTensor {
    let count = port.element_count();
    NamedTensor {
        name: port.name.clone(),
        shape: port.shape.clone(),
        value: match port.kind {
            ElementKind::F32 => TensorValue::F32(vec![0.0; count]),
            ElementKind::F64 => TensorValue::F64(vec![0.0; count]),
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
