//! The service's errors (specs/0015). Each names the HTTP status and the
//! OpenAI-style error code it is answered with, so a refusal is the same
//! object for every client.

use anet_decide::errors::{LoadDecisionModelError, LoadRuntimeError, WorkerSetupError};
use anet_explain::errors::{EmbedError, InitWorkerError, LoadModelError, Refusal};
use anet_pipeline::PipelineError;
use anet_records::RecordsError;
use anet_trust::errors::{AccessError, KeyError, SecurityLogError, SignError, StoreError};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error(transparent)]
    Access(#[from] AccessError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Sign(#[from] SignError),
    #[error(transparent)]
    SecurityLog(#[from] SecurityLogError),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error("The model could not be loaded: {0}")]
    Load(#[from] LoadModelError),
    #[error("The model's chat worker could not start: {0}")]
    Worker(#[from] InitWorkerError),
    #[error("Request field {field} is not allowed: {reason}")]
    Bound { field: &'static str, reason: String },
    #[error("The request is not valid JSON of the expected shape: {0}")]
    Malformed(String),
    #[error("No model is named {0:?}")]
    UnknownModel(String),
    #[error("The memory of model {model:?} could not be estimated: {error}")]
    Estimate {
        model: String,
        #[source]
        error: anet_explain::errors::MemoryError,
    },
    #[error("Model {model:?} is compiled for an NPU card and cannot be listed: {reason}")]
    CompiledModel { model: String, reason: String },
    #[error("Model {model:?} for {worker} cannot be listed: {reason}")]
    WorkerModel {
        model: String,
        worker: &'static str,
        reason: String,
    },
    #[error("Model {0:?} is busy and its queue is full")]
    QueueFull(String),
    #[error("The session already has its limit of {0} requests in flight")]
    TooManyInFlight(u32),
    #[error("The engine budget cannot hold the model: {0}")]
    Budget(String),
    #[error("Every loaded model is busy, so none can be unloaded to make room")]
    NoIdleModel,
    #[error("The engine failed: {0}")]
    Engine(String),
    #[error("Model {model:?} is a {role} model; this route needs a {wanted} model")]
    ModelRole {
        model: String,
        role: String,
        wanted: &'static str,
    },
    #[error("Model {0:?} is pinned by a loaded task and cannot be unloaded")]
    ModelPinned(String),
    #[error("The embedding failed: {0}")]
    Embed(#[from] EmbedError),
    #[error("No task is named {0:?}")]
    UnknownTask(String),
    #[error("Task {task:?} cannot be loaded: {missing}")]
    TaskNotReady { task: String, missing: String },
    #[error("Task {0:?} is not loaded")]
    TaskNotLoaded(String),
    #[error("Task {0:?} is answering a request; unload it once the request ends")]
    TaskInUse(String),
    #[error("Decision {0} was routed as advice, so it has no explanation")]
    NoExplanation(String),
    #[error("Decision {0} is unknown to this service or its explanation is no longer held")]
    ExplanationUnknown(String),
    #[error("The decision runtime could not be loaded: {0}")]
    RuntimeLoad(#[source] LoadRuntimeError),
    #[error("The decision model could not be loaded: {0}")]
    DecisionModelLoad(#[source] LoadDecisionModelError),
    #[error("The decision loop failed: {0}")]
    Pipeline(#[source] PipelineError),
    #[error(transparent)]
    Records(#[from] RecordsError),
    #[error("The service was started without a records directory, so it holds no decision loop")]
    NoRecords,
    #[error(transparent)]
    Refused(#[from] Refusal),
    #[error("Authentication required: {0}")]
    Unauthenticated(&'static str),
    #[error(
        "The connection is a bound program's, so the request may not also carry a token (specs/0118, PCC-6)"
    )]
    AmbiguousIdentity,
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The listener could not be set up: {0}")]
    Listener(#[source] std::io::Error),
    #[error("The service is shutting down")]
    ShuttingDown,
    #[error("The service's {task} task failed: {source}")]
    BackgroundTask {
        task: &'static str,
        #[source]
        source: tokio::task::JoinError,
    },
    #[error("The worker engine cannot be used as configured: {0}")]
    WorkerConfig(String),
    #[error("The worker process could not be started: {0}")]
    WorkerStart(String),
    #[error("The worker's memory cap could not be applied at {file}: {source}")]
    WorkerCap {
        file: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The model could not be loaded: {0}")]
    WorkerLoad(String),
    #[error("The worker process that held the model is gone: {0}")]
    WorkerExited(String),
    /// A worker refused a model, such as the NPU card worker for want of a card (specs/0094
    /// CCR-2) or the Intel worker for want of the device (specs/0100).
    #[error("{refuser} refused the model ({code}): {message}")]
    CardRefused {
        refuser: &'static str,
        code: String,
        message: String,
    },
    #[error("The vision worker cannot be used as configured: {0}")]
    VisionConfig(String),
    #[error("The vision worker could not be started: {0}")]
    VisionStart(String),
    #[error("The service was started without a vision worker")]
    VisionNotConfigured,
    #[error("The service was started without a typed-decision runner (--typed-runner)")]
    TypedNotConfigured,
    #[error("The typed-decision bundle is not usable: {0}")]
    TypedBundle(String),
    #[error("The typed-decision import was refused: {0}")]
    TypedImportRefused(String),
    #[error("The model import was refused: {0}")]
    ModelImportRefused(String),
    #[error("Another model is being imported; try again when it is done")]
    ModelImportBusy,
    #[error("The bundle is refused: {0}")]
    BundleRefused(String),
    #[error("The bundle is over {limit} bytes")]
    BundleTooLarge { limit: u64 },
    #[error("Typed-decision model {0:?} is not loaded")]
    TypedModelNotLoaded(String),
    #[error("{message}")]
    TypedRefused { code: String, message: String },
    #[error("Part of the state would be dropped to fit the context of {0}")]
    TypedStateTruncated(String),
    #[error("The state is {0} tokens long; the limit is 65536")]
    TypedInputTooLong(usize),
    #[error("The runner of typed-decision model {model:?} failed: {reason}")]
    TypedRunnerFailed { model: String, reason: String },
    #[error(
        "The store holds no typed-decision runtime bundle for this platform; import the signed ONNX Runtime bundle first"
    )]
    TypedRuntimeMissing,
    #[error(
        "The runner of typed-decision model {model:?} held {peak_bytes} bytes, more than the {reserved_bytes} its model reserved, and was stopped"
    )]
    TypedRunnerOverBudget {
        model: String,
        peak_bytes: u64,
        reserved_bytes: u64,
    },
    #[error("The vision worker is not available: {0}")]
    VisionUnavailable(String),
    #[error("The vision worker is serving as many requests as it can; try again")]
    VisionBusy,
    #[error("The vision worker did not answer within {seconds} seconds")]
    VisionTimeout { seconds: u32 },
    #[error("{0}")]
    VisionEgressRefused(String),
    #[error("{0}")]
    VisionListenersRefused(String),
    #[error("The network listener cannot be opened: {0}")]
    NetworkConfig(String),
    #[error("No such console file")]
    ConsoleUnknown,
    #[error("A request made with the session cookie must carry x-anet-request: 1")]
    CrossSiteRequest,
    #[error("All {0} vision file streams are in use")]
    VisionStreamsFull(u32),
    #[error("The vision worker's answer exceeds {limit} bytes")]
    VisionAnswerTooLarge { limit: u64 },
    #[error("No vision route is named {0:?}")]
    VisionRouteUnknown(String),
    #[error("Vision route {route:?} takes {allowed}, not {method}")]
    VisionMethod {
        route: String,
        method: String,
        allowed: &'static str,
    },
    #[error("The request body is over {limit} bytes")]
    VisionBodyTooLarge { limit: u64 },
    #[error("The request body type is not accepted here: {0}")]
    VisionContentType(String),
    #[error("No vision media is named {0:?}")]
    VisionMediaUnknown(String),
    #[error(
        "No live view is named {0:?}: a camera and a task, or - for none, each of letters, digits, '-' or '_'"
    )]
    VisionLiveUnknown(String),
    #[error("The vision worker is kept down: {0}")]
    VisionStartRefused(String),
    #[error("The vision bundle is refused: {0}")]
    VisionBundleRefused(String),
    #[error("The vision bundle is over {limit} bytes")]
    VisionBundleTooLarge { limit: u64 },
    #[error("Another vision bundle is being imported; try again when it is done")]
    VisionImportBusy,
    #[error("The model store has {available} bytes free, and the bundle needs {needed}")]
    VisionImportNoSpace { needed: u64, available: u64 },
    #[error("The active vision models are refused: {0}")]
    VisionModelsRefused(String),
    #[error("The active vision models changed since they were read; read them again")]
    VisionModelsStale,
}

impl ServeError {
    pub fn io(
        action: &'static str,
        path: impl Into<PathBuf>,
    ) -> impl FnOnce(std::io::Error) -> Self {
        let path = path.into();
        move |source| ServeError::Io {
            action,
            path,
            source,
        }
    }

    /// The HTTP status a client gets (specs/0015, SRV-8, SRV-11, SRV-15,
    /// SRV-16, SRV-18).
    pub fn status(&self) -> u16 {
        match self {
            ServeError::Access(AccessError::Refused { .. })
            | ServeError::Pipeline(PipelineError::Access(AccessError::Refused { .. }))
            | ServeError::Records(RecordsError::Access(AccessError::Refused { .. }))
            | ServeError::CrossSiteRequest => 403,
            ServeError::Access(AccessError::Settings { .. }) => 400,
            ServeError::Access(
                AccessError::LoginRefused
                | AccessError::SessionEnded
                | AccessError::UnboundPeer(_)
                | AccessError::UnboundCertificate(_),
            )
            | ServeError::Unauthenticated(_) => 401,
            ServeError::AmbiguousIdentity => 400,
            ServeError::Bound { .. }
            | ServeError::Malformed(_)
            | ServeError::Refused(_)
            | ServeError::ModelRole { .. }
            | ServeError::VisionBundleRefused(_)
            | ServeError::TypedImportRefused(_)
            | ServeError::ModelImportRefused(_)
            | ServeError::BundleRefused(_)
            | ServeError::VisionModelsRefused(_)
            | ServeError::VisionEgressRefused(_)
            | ServeError::VisionListenersRefused(_) => 400,
            ServeError::UnknownModel(_)
            | ServeError::UnknownTask(_)
            | ServeError::TaskNotReady { .. }
            | ServeError::NoExplanation(_)
            | ServeError::ExplanationUnknown(_)
            | ServeError::VisionRouteUnknown(_)
            | ServeError::VisionMediaUnknown(_)
            | ServeError::VisionLiveUnknown(_)
            | ServeError::ConsoleUnknown
            | ServeError::Records(RecordsError::DecisionNeverRecorded(_)) => 404,
            ServeError::VisionMethod { .. } => 405,
            ServeError::TypedBundle(_)
            | ServeError::TypedRefused { .. }
            | ServeError::TypedStateTruncated(_)
            | ServeError::TypedInputTooLong(_) => 422,
            ServeError::VisionBodyTooLarge { .. }
            | ServeError::VisionBundleTooLarge { .. }
            | ServeError::BundleTooLarge { .. } => 413,
            ServeError::VisionImportNoSpace { .. } => 507,
            ServeError::VisionContentType(_) => 415,
            ServeError::VisionAnswerTooLarge { .. } => 502,
            ServeError::VisionTimeout { .. } => 504,
            ServeError::Store(StoreError::BundleNotFound(_)) => 404,
            ServeError::Store(StoreError::BundleLoaded(_) | StoreError::BundleIsBase { .. }) => 409,
            ServeError::ModelPinned(_)
            | ServeError::TaskNotLoaded(_)
            | ServeError::TaskInUse(_)
            | ServeError::TypedModelNotLoaded(_)
            | ServeError::VisionImportBusy
            | ServeError::ModelImportBusy
            | ServeError::VisionModelsStale
            | ServeError::Records(RecordsError::DecisionClosed { .. }) => 409,
            ServeError::QueueFull(_)
            | ServeError::TooManyInFlight(_)
            | ServeError::Access(AccessError::TooManyChallenges { .. }) => 429,
            ServeError::Budget(_)
            | ServeError::NoIdleModel
            | ServeError::ShuttingDown
            | ServeError::NoRecords
            | ServeError::RuntimeLoad(LoadRuntimeError::Budget(_))
            | ServeError::DecisionModelLoad(LoadDecisionModelError::Budget(_))
            | ServeError::DecisionModelLoad(LoadDecisionModelError::Worker(
                WorkerSetupError::DeviceNotAvailable { .. },
            ))
            | ServeError::DecisionModelLoad(LoadDecisionModelError::RefusedElsewhere { .. })
            | ServeError::WorkerExited(_)
            | ServeError::CardRefused { .. }
            | ServeError::VisionNotConfigured
            | ServeError::TypedNotConfigured
            | ServeError::TypedRunnerFailed { .. }
            | ServeError::TypedRuntimeMissing
            | ServeError::TypedRunnerOverBudget { .. }
            | ServeError::VisionUnavailable(_)
            | ServeError::VisionStartRefused(_)
            | ServeError::VisionBusy
            | ServeError::VisionStreamsFull(_) => 503,
            ServeError::WorkerConfig(_)
            | ServeError::WorkerStart(_)
            | ServeError::VisionConfig(_)
            | ServeError::NetworkConfig(_)
            | ServeError::VisionStart(_)
            | ServeError::WorkerCap { .. }
            | ServeError::WorkerLoad(_)
            | ServeError::Access(_)
            | ServeError::Store(_)
            | ServeError::Sign(_)
            | ServeError::SecurityLog(_)
            | ServeError::Key(_)
            | ServeError::Load(_)
            | ServeError::Estimate { .. }
            | ServeError::CompiledModel { .. }
            | ServeError::WorkerModel { .. }
            | ServeError::Worker(_)
            | ServeError::Engine(_)
            | ServeError::Embed(_)
            | ServeError::RuntimeLoad(_)
            | ServeError::DecisionModelLoad(_)
            | ServeError::Pipeline(_)
            | ServeError::Records(_)
            | ServeError::Io { .. }
            | ServeError::Listener(_)
            | ServeError::BackgroundTask { .. } => 500,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            ServeError::Access(AccessError::Refused { .. })
            | ServeError::Pipeline(PipelineError::Access(AccessError::Refused { .. }))
            | ServeError::Records(RecordsError::Access(AccessError::Refused { .. })) => "refused",
            ServeError::Access(AccessError::Settings { .. }) => "settings",
            ServeError::Access(AccessError::LoginRefused) => "login_refused",
            ServeError::Access(AccessError::SessionEnded) => "session_ended",
            ServeError::Access(AccessError::UnboundPeer(_)) => "unbound_peer",
            ServeError::Access(AccessError::UnboundCertificate(_)) => "unbound_certificate",
            ServeError::Access(AccessError::TooManyChallenges { .. }) => "too_many_challenges",
            ServeError::AmbiguousIdentity => "ambiguous_identity",
            ServeError::Unauthenticated(_) => "unauthenticated",
            ServeError::Bound { .. } => "bound",
            ServeError::Malformed(_) => "malformed",
            ServeError::Refused(Refusal::ControlTokenInContent) => "control_token_in_content",
            ServeError::Refused(Refusal::MediaNotSupported) => "media_not_supported",
            ServeError::Refused(Refusal::MediaKindNotSupported { .. }) => {
                "media_kind_not_supported"
            }
            ServeError::Refused(Refusal::AudioSampleRate { .. }) => "audio_sample_rate",
            ServeError::Refused(Refusal::MediaMarkerInContent) => "media_marker_in_content",
            ServeError::Refused(Refusal::ConversationTooLong { .. }) => "conversation_too_long",
            ServeError::Refused(Refusal::UnreadableReasoningInHistory { .. }) => {
                "unreadable_reasoning_in_history"
            }
            ServeError::UnknownModel(_) => "unknown_model",
            ServeError::QueueFull(_) => "queue_full",
            ServeError::TooManyInFlight(_) => "too_many_in_flight",
            ServeError::Budget(_) => "budget",
            ServeError::NoIdleModel => "no_idle_model",
            ServeError::ShuttingDown => "shutting_down",
            ServeError::Access(_) => "access",
            ServeError::Store(StoreError::BundleNotFound(_)) => "bundle_not_found",
            ServeError::Store(StoreError::BundleLoaded(_)) => "bundle_loaded",
            ServeError::Store(StoreError::BundleIsBase { .. }) => "bundle_is_base",
            ServeError::Store(_) => "store",
            ServeError::Sign(_) => "sign",
            ServeError::SecurityLog(_) => "security_log",
            ServeError::Key(_) => "key",
            ServeError::Load(_) => "load",
            ServeError::Estimate { .. } => "estimate",
            ServeError::CompiledModel { .. } => "compiled_model",
            ServeError::WorkerModel { .. } => "worker_model",
            ServeError::Worker(_) => "worker",
            ServeError::Engine(_) => "engine",
            ServeError::ModelRole { .. } => "model_role",
            ServeError::ModelPinned(_) => "model_pinned",
            ServeError::Embed(_) => "embed",
            ServeError::UnknownTask(_) => "unknown_task",
            ServeError::TaskNotReady { .. } => "task_not_ready",
            ServeError::TaskNotLoaded(_) => "task_not_loaded",
            ServeError::TaskInUse(_) => "task_in_use",
            ServeError::NoExplanation(_) => "no_explanation",
            ServeError::ExplanationUnknown(_) => "explanation_unknown",
            ServeError::RuntimeLoad(LoadRuntimeError::Budget(_))
            | ServeError::DecisionModelLoad(LoadDecisionModelError::Budget(_)) => "budget",
            ServeError::RuntimeLoad(_) => "runtime_load",
            ServeError::DecisionModelLoad(LoadDecisionModelError::Worker(
                WorkerSetupError::DeviceNotAvailable { .. },
            )) => "device_not_available",
            ServeError::DecisionModelLoad(_) => "decision_model_load",
            ServeError::Pipeline(_) => "pipeline",
            ServeError::Records(RecordsError::DecisionNeverRecorded(_)) => {
                "decision_never_recorded"
            }
            ServeError::Records(RecordsError::DecisionClosed { .. }) => "decision_closed",
            ServeError::Records(_) => "records",
            ServeError::NoRecords => "no_records",
            ServeError::Io { .. } | ServeError::Listener(_) => "io",
            ServeError::BackgroundTask { .. } => "background_task",
            ServeError::WorkerConfig(_) => "worker_config",
            ServeError::WorkerStart(_) => "worker_start",
            ServeError::WorkerCap { .. } => "worker_cap",
            ServeError::WorkerLoad(_) => "load",
            ServeError::WorkerExited(_) => "worker_exited",
            ServeError::CardRefused { .. } => "card_refused",
            ServeError::VisionConfig(_) => "vision_config",
            ServeError::NetworkConfig(_) => "network_config",
            ServeError::ConsoleUnknown => "unknown_console_file",
            ServeError::CrossSiteRequest => "cross_site_request",
            ServeError::VisionStart(_) => "vision_worker_start",
            ServeError::VisionNotConfigured => "vision_not_configured",
            ServeError::TypedNotConfigured => "typed_not_configured",
            ServeError::TypedBundle(_) => "typed_bundle",
            ServeError::TypedImportRefused(_) => "typed_import_refused",
            ServeError::ModelImportRefused(_) => "model_import_refused",
            ServeError::ModelImportBusy => "model_import_in_progress",
            ServeError::BundleRefused(_) => "bundle_refused",
            ServeError::BundleTooLarge { .. } => "body_too_large",
            ServeError::TypedModelNotLoaded(_) => "model_not_loaded",
            ServeError::TypedRefused { .. } => "typed_refused",
            ServeError::TypedStateTruncated(_) => "state_truncated",
            ServeError::TypedInputTooLong(_) => "input_too_long",
            ServeError::TypedRunnerFailed { .. } => "typed_runner_failed",
            ServeError::TypedRuntimeMissing => "typed_runtime_missing",
            ServeError::TypedRunnerOverBudget { .. } => "typed_runner_over_budget",
            ServeError::VisionUnavailable(_) => "vision_worker_unavailable",
            ServeError::VisionBusy => "vision_worker_busy",
            ServeError::VisionStreamsFull(_) => "vision_streams_full",
            ServeError::VisionTimeout { .. } => "vision_worker_timeout",
            ServeError::VisionAnswerTooLarge { .. } => "vision_answer_too_large",
            ServeError::VisionRouteUnknown(_) => "unknown_route",
            ServeError::VisionMethod { .. } => "method_not_allowed",
            ServeError::VisionBodyTooLarge { .. } => "body_too_large",
            ServeError::VisionContentType(_) => "unsupported_media_type",
            ServeError::VisionMediaUnknown(_) => "unknown_media",
            ServeError::VisionLiveUnknown(_) => "unknown_live_view",
            ServeError::VisionStartRefused(_) => "vision_worker_unavailable",
            ServeError::VisionBundleRefused(_) => "vision_bundle_refused",
            ServeError::VisionBundleTooLarge { .. } => "body_too_large",
            ServeError::VisionImportBusy => "vision_import_in_progress",
            ServeError::VisionImportNoSpace { .. } => "insufficient_storage",
            ServeError::VisionModelsRefused(_) => "vision_models_refused",
            ServeError::VisionModelsStale => "vision_models_stale",
            ServeError::VisionEgressRefused(_) => "vision_egress_refused",
            ServeError::VisionListenersRefused(_) => "vision_listeners_refused",
        }
    }
}
