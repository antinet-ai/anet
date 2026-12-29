use crate::model::Device;
use crate::openvino::{ApiError, ElementType};
use crate::tensor::ElementKind;
use anet_host::{BudgetError, UnsupportedCpuError};
use anet_trust::errors::{AccessError, SecurityLogError, StoreError};
use anet_trust::{BundleKind, ModelRole, Sha256Digest};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum LoadRuntimeError {
    #[error(transparent)]
    Access(#[from] AccessError),
    #[error(
        "Bundle holds a {role} {kind:?}, but only a base inference runtime bundle can be loaded as the runtime"
    )]
    NotARuntimeBundle { role: ModelRole, kind: BundleKind },
    #[error("Unsupported CPU: {0}")]
    UnsupportedCpu(#[from] UnsupportedCpuError),
    #[error("The runtime descriptor is not usable: {0}")]
    Descriptor(#[from] DescriptorError),
    #[error("Could not read a runtime bundle file: {0}")]
    Store(#[from] StoreError),
    #[error("The engine budget refused the runtime: {0}")]
    Budget(#[from] BudgetError),
    #[error(
        "This process already loaded runtime bundle {digest}; a process keeps its first runtime, so loading another needs a new process"
    )]
    AlreadyLoaded { digest: Sha256Digest },
    #[error("Runtime bundle {digest} is being loaded in this process; its load has not ended yet")]
    LoadInProgress { digest: Sha256Digest },
    #[error(
        "This process's load of runtime bundle {digest} failed after its libraries were opened; a process cannot load a runtime again, so loading one needs a new process"
    )]
    EarlierAttemptFailed { digest: Sha256Digest },
    #[error("Could not load the runtime library {name}: {source}")]
    Library {
        name: String,
        #[source]
        source: libloading::Error,
    },
    #[error("Could not bind the OpenVINO C API from {name}: {reason}")]
    CApiBinding { name: String, reason: String },
    #[error("Could not read the loaded library's version: {0}")]
    Version(#[source] crate::openvino::ApiError),
    #[error(
        "The runtime descriptor declares OpenVINO {declared}, but the loaded library is build {found}"
    )]
    VersionMismatch { declared: String, found: String },
    #[error("The loaded runtime images do not match the verified bundle: {0}")]
    Images(#[from] ImageCheckError),
    #[error(
        "The security log could not record the runtime load, so the runtime was not handed out: {0}"
    )]
    SecurityLog(#[from] SecurityLogError),
    #[error("{refusal}; and the security log could not record it: {log}")]
    SecurityLogAfterRefusal {
        refusal: Box<LoadRuntimeError>,
        #[source]
        log: SecurityLogError,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum DescriptorError {
    #[error("runtime.json is not valid: {0}")]
    Malformed(#[source] serde_json::Error),
    #[error("runtime.json has format version {0}, but this engine reads version 1")]
    UnsupportedFormatVersion(u32),
    #[error("runtime.json lists no library to load")]
    EmptyLoadOrder,
    #[error("runtime.json names {0}, which the signed manifest does not list")]
    FileNotListed(String),
    #[error(
        "runtime.json ends its load order with {0}, but the last library must be the OpenVINO C API library (openvino_c)"
    )]
    CApiNotLast(String),
}

#[derive(Debug, thiserror::Error)]
pub enum ImageCheckError {
    #[error("Could not read the process's mapped images: {0}")]
    ImagesUnreadable(#[source] std::io::Error),
    #[error("Could not inspect the verified runtime file {name}: {source}")]
    FileUnreadable {
        name: String,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "The runtime image {path} is loaded from outside the verified bundle directory {directory}"
    )]
    ImageOutsideBundle { path: PathBuf, directory: PathBuf },
    #[error("The runtime library {name} is not mapped from its verified file at {path}")]
    LibraryNotMappedFromVerifiedFile { name: String, path: PathBuf },
}

#[derive(Debug, thiserror::Error)]
pub enum LoadDecisionModelError {
    #[error(transparent)]
    Access(#[from] AccessError),
    #[error(
        "Bundle holds a {role} {kind:?}, but only base models of an application role can be loaded here, not the explanation model or the runtime"
    )]
    NotADecisionBundle { role: ModelRole, kind: BundleKind },
    #[error(
        "The bundle's entry {entry} must end in .xml (IR), .onnx (ONNX), .trees (tree ensemble) or .hef (compiled for an NPU card)"
    )]
    EntryFormatNotSupported { entry: String },
    #[error("The bundle lists no weights file {name} next to its entry")]
    WeightsNotListed { name: String },
    #[error("The bundle does not list its entry {name}")]
    EntryNotListed { name: String },
    #[error(
        "The memory allowance of {allowance} bytes is below the model's floor of {floor} bytes (the entry once and the weights twice for IR, three times the file for ONNX)"
    )]
    AllowanceBelowFloor { allowance: u64, floor: u64 },
    #[error("The ONNX file was refused before it reached the reader: {0}")]
    Guard(#[from] anet_onnx::OnnxError),
    #[error("The engine budget refused the load: {0}")]
    Budget(#[from] BudgetError),
    #[error(
        "Requested {requested} CPU inference threads, but this machine has {physical} physical cores and at most {cap} may be used: one core stays free for other software wherever there is more than one"
    )]
    ThreadsAbovePhysicalCores {
        requested: u32,
        cap: u32,
        physical: u32,
    },
    #[error("The physical core count limits CPU decision models and could not be read: {0}")]
    CoreCount(#[from] anet_host::CoreCountError),
    #[error("Could not read a model file: {0}")]
    Store(#[from] StoreError),
    #[error("The model's worker could not start: {0}")]
    Worker(#[from] WorkerSetupError),
    #[error("The model's worker ended before it reported its setup")]
    WorkerGone,
    #[error("A {format} model runs on the OpenVINO runtime, and none was given to the load")]
    RuntimeNeeded { format: &'static str },
    #[error(
        "Tree models run on the CPU in this release, and the task names {device}; trees on GPUs and NPUs belong to those targets' own specs (specs/0081, TRE-6)"
    )]
    TreesNeedTheCpu { device: Device },
    #[error(
        "A model compiled for an NPU card (.hef) runs only on the device npu-card, and the task names {device} (specs/0088, NPC-6)"
    )]
    CompiledModelNeedsTheCard { device: Device },
    #[error(
        "The device npu-card runs only models compiled for the card (.hef), and the bundle's entry is {format} (specs/0088, NPC-6)"
    )]
    CardTakesCompiledModels { format: &'static str },
    #[error(
        "The bundle's entry runs on a board's link firmware (.tflite or .micro-trees), so its task names the device board, not {device} (specs/0133, BDG-9)"
    )]
    MicroModelNeedsTheBoard { device: Device },
    #[error(
        "The device board runs only models for the microcontroller tier (.tflite or .micro-trees), and the bundle's entry is {format} (specs/0133, BDG-9)"
    )]
    BoardTakesMicroModels { format: &'static str },
    /// The process that would hold the model refused it, naming its reason (specs/0088 NPC-4).
    #[error("The model's process refused the model ({code}): {message}")]
    RefusedElsewhere { code: String, message: String },
    #[error("The model's process could not be started or failed: {0}")]
    FailedElsewhere(String),
    #[error(
        "The security log could not record the model load, so the model was not handed out: {0}"
    )]
    SecurityLog(#[from] SecurityLogError),
    #[error("{refusal}; and the security log could not record it: {log}")]
    SecurityLogAfterRefusal {
        refusal: Box<LoadDecisionModelError>,
        #[source]
        log: SecurityLogError,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum WorkerSetupError {
    #[error("Could not enter the idle scheduling class: {0}")]
    IdleClass(#[source] std::io::Error),
    #[error(
        "The model uses a binary convolution (1-bit activations and weights), which OpenVINO's CPU plugin runs only on x86 CPUs; this CPU has no kernel for it (specs/0081, TRE-12)"
    )]
    BinaryConvolutionUnsupported,
    #[error(transparent)]
    Trees(#[from] anet_trees::TreesError),
    #[error(
        "A tree model takes one input, features of [rows, {num_feature}] with at least one row, and the task declares {name} with shape {shape:?}"
    )]
    TreesShape {
        name: String,
        shape: Vec<usize>,
        num_feature: u32,
    },
    #[error("Could not create the OpenVINO core from the runtime's plugin registry: {0}")]
    Core(#[source] ApiError),
    #[error("Could not place the weights in a tensor: {0}")]
    Weights(#[source] ApiError),
    #[error("OpenVINO could not read the model: {0}")]
    ReadModel(#[source] ApiError),
    #[error("Could not list the runtime's devices: {0}")]
    Devices(#[source] ApiError),
    #[error(
        "The device {device} is not available to the runtime; it has {available:?} (specs/0025, DEV-2)"
    )]
    DeviceNotAvailable {
        device: Device,
        available: Vec<String>,
    },
    #[error("OpenVINO could not compile the model for {device}: {source}")]
    Compile {
        device: Device,
        #[source]
        source: ApiError,
    },
    #[error("Could not read {key} back from the compiled model: {source}")]
    PropertyReadBack {
        key: &'static str,
        #[source]
        source: ApiError,
    },
    #[error(
        "The compiled model reports {found} inference threads instead of the {expected} requested"
    )]
    ThreadsNotApplied { expected: u32, found: String },
    #[error("The compiled model reports CPU pinning as {found} instead of NO")]
    PinningNotOff { found: String },
    #[error("The compiled model reports inference precision {found} instead of f32")]
    PrecisionNotF32 { found: String },
    #[error("Could not read the process's private memory: {0}")]
    PrivateMemory(#[source] std::io::Error),
    #[error("The warm-up inference failed: {0}")]
    WarmUp(#[source] InferError),
    #[error(
        "Loading the model grew the process's private memory by {measured} bytes, above its allowance of {allowance}"
    )]
    MemoryAboveAllowance { measured: u64, allowance: u64 },
    #[error("Could not read the model's ports: {0}")]
    Ports(#[source] ApiError),
    #[error("The port {name} has element type {element_type:?}, which this engine does not carry")]
    UnsupportedElementType {
        name: String,
        element_type: ElementType,
    },
    #[error(
        "The port {name} has a dynamic dimension after the declared shapes were applied; decision models must have static shapes"
    )]
    DynamicShape { name: String },
    #[error(
        "The declared shape for {name} was refused by OpenVINO (the name is not an input, or the shape does not fit the model): {source}"
    )]
    DeclaredShapeRefused {
        name: String,
        #[source]
        source: ApiError,
    },
    #[error("The model has a dynamic operation although every port is static")]
    DynamicModel,
    #[error("Could not read the model's ports before compiling: {0}")]
    ModelPorts(#[source] ApiError),
    #[error("Could not create the inference request: {0}")]
    Request(#[source] ApiError),
    #[error(transparent)]
    Images(#[from] ImageCheckError),
}

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("The input {name} was not given")]
    MissingInput { name: String },
    #[error("The model has no input named {name}")]
    UnknownInput { name: String },
    #[error("The input {name} was given twice")]
    DuplicateInput { name: String },
    #[error("The input {name} must be {expected}, but {found} was given")]
    ElementTypeMismatch {
        name: String,
        expected: ElementKind,
        found: ElementKind,
    },
    #[error("The input {name} must have shape {expected:?}, but shape {found:?} was given")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
    #[error("The input {name} holds {found} values, but its shape {shape:?} needs {expected}")]
    ValueCountMismatch {
        name: String,
        shape: Vec<usize>,
        expected: usize,
        found: usize,
    },
    #[error("OpenVINO could not run the request: {0}")]
    Inference(#[source] ApiError),
    #[error("The output {name} came back with {found} bytes, but its shape needs {expected}")]
    OutputSizeMismatch {
        name: String,
        expected: usize,
        found: usize,
    },
    #[error("The model's worker has ended")]
    WorkerGone,
    #[error(transparent)]
    Trees(#[from] anet_trees::TreesError),
    /// The process that holds the model refused the inference, naming its reason (specs/0088).
    #[error("The model's process refused the inference ({code}): {message}")]
    RefusedElsewhere { code: String, message: String },
    /// The process that holds the model failed or broke its protocol; the model is unusable and
    /// its task must be loaded again (specs/0088 NPC-10).
    #[error("The model's process failed: {0}")]
    FailedElsewhere(String),
}
