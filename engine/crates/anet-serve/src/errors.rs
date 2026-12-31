//! The service's errors (specs/0015). Each names the HTTP status and the
//! OpenAI-style error code it is answered with, so a refusal is the same
//! object for every client.

use crate::caller_check::CallerRefusal;
use anet_changes::{DecisionError, StoreFailure};
use anet_connections::ChangeFailure;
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
    Store(StoreError),
    #[error(transparent)]
    Sign(#[from] SignError),
    #[error(transparent)]
    SecurityLog(#[from] SecurityLogError),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error("The model could not be loaded: {0}")]
    Load(#[source] LoadModelError),
    #[error("The model's chat worker could not start: {0}")]
    Worker(InitWorkerError),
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
    #[error("Model {model:?} cannot fill in text before a suffix: {reason}")]
    CannotFillIn {
        model: String,
        reason: anet_explain::infill::CannotFillIn,
    },
    #[error("{0} answers conversations only, not text completions")]
    NoTextCompletion(String),
    #[error(transparent)]
    Catalog(#[from] anet_catalog::CatalogError),
    #[error(
        "The address for editors completes text and holds no conversation: send raw, or a suffix"
    )]
    EditorAnswersNoChat,
    #[error("Model {0:?} is pinned by a loaded task and cannot be unloaded")]
    ModelPinned(String),
    #[error("Model {0:?} is answering a request; remove it once the request ends")]
    ModelAnswering(String),
    #[error(
        "Only a personal site's service stops when asked over its own socket; stop this one where it was started, or with the operating system's service manager"
    )]
    StopNotOffered,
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
    #[error("The service was started without a typed-decision runner (--typed-runner)")]
    TypedNotConfigured,
    #[error("The typed-decision bundle is not usable: {0}")]
    TypedBundle(String),
    #[error("The typed-decision import was refused: {0}")]
    TypedImportRefused(String),
    #[error("The model import was refused: {0}")]
    ModelImportRefused(String),
    #[error("{0} has a newer version in the store than the one this request names; pull it again")]
    NotTheServedVersion(String),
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
    #[error("The network listener cannot be opened: {0}")]
    NetworkConfig(String),
    #[error("No such console file")]
    ConsoleUnknown,
    #[error("A request made with the session cookie must carry x-anet-request: 1")]
    CrossSiteRequest,
    #[error(
        "this address serves models only; settings, stored models, records and figures are reached with the `anet` command or an antinet library, over the site's own socket"
    )]
    OnlyModelsOnLocalAddress,
    #[error(
        "whether apps read the site's connections is set on the machine that runs the service, with `anet connections --for-apps`"
    )]
    AppsSettingOverNetwork,
    #[error(
        "People and programs are managed on the machine that runs the service, with `anet person` and `anet program`"
    )]
    AccountsOverNetwork,
    #[error(
        "This is a personal site, so everything on it is already yours; to give other people and programs access, turn it into an enterprise site with `anet stop` and `anet setup --enterprise`"
    )]
    AccountsOnPersonalSite,
    #[error(
        "Connections are managed on the machine that runs the service, with `anet connect`, `anet connections`, `anet approve` and `anet disconnect`"
    )]
    ConnectionsOverNetwork,
    #[error(
        "The address for editors is opened and closed on the machine that runs the service, with `anet editor`"
    )]
    EditorAddressOverNetwork,
    #[error(
        "Port {0} of this machine is taken by another program; stop that program, or choose another port with `anet editor --port <port>`"
    )]
    EditorPortTaken(u16),
    #[error(
        "The system does not let the service open port {0}; choose another with `anet editor --port <port>`"
    )]
    EditorPortNotAllowed(u16),
    #[error("The request's body did not arrive within {0} seconds")]
    EditorBodyLate(u64),
    #[error(
        "This address answers editors, and {0}; `anet editor` says how to use it, and `anet editor --new-key` makes another key"
    )]
    EditorCaller(#[from] CallerRefusal),
    #[error(
        "The address for editors lists the site's models, completes text and has no other route"
    )]
    EditorRouteUnknown,
    /// A load refused for memory, with what the model needs at each
    /// precision of its cache (specs/0173, KVC-11).
    #[error("{refusal}. {needs}")]
    MemoryRefusal {
        refusal: Box<ServeError>,
        needs: String,
    },
    #[error("This service was started without connections")]
    ConnectionsNotConfigured,
    #[error(transparent)]
    Connection(#[from] crate::connections::ConnectionProblem),
    #[error(transparent)]
    Change(#[from] DecisionError),
    #[error(
        "Changes on a personal site are seen and decided on the machine that runs it, with `anet changes`"
    )]
    ChangesOverPort,
}

impl From<StoreFailure> for ServeError {
    fn from(failure: StoreFailure) -> Self {
        Self::Change(DecisionError::Store(failure))
    }
}

impl ServeError {
    /// What the service's own log says of it, which names no file of a
    /// connected folder (specs/0177, CHG-28).
    pub fn for_the_log(&self) -> String {
        match self {
            Self::Change(DecisionError::NotMade(ChangeFailure::Failed { reason, .. })) => {
                format!("a change could not be made: {reason}")
            }
            other => other.to_string(),
        }
    }
}

/// A caller without the permission is refused as such wherever the check
/// stands, instead of being told that a load or the store failed.
impl From<LoadModelError> for ServeError {
    fn from(error: LoadModelError) -> Self {
        match error {
            LoadModelError::Access(refusal) => ServeError::Access(refusal),
            other => ServeError::Load(other),
        }
    }
}

impl From<StoreError> for ServeError {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::Access(refusal) => ServeError::Access(refusal),
            other => ServeError::Store(other),
        }
    }
}

/// A context the budget refuses is the budget's refusal, as the weights'
/// is, so room is made for it (specs/0162, MST-2).
impl From<InitWorkerError> for ServeError {
    fn from(error: InitWorkerError) -> Self {
        match error {
            InitWorkerError::Budget(refusal) => Self::Load(LoadModelError::Budget(refusal)),
            other => Self::Worker(other),
        }
    }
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
            ServeError::MemoryRefusal { refusal, .. } => refusal.status(),
            ServeError::Access(AccessError::Refused { .. })
            | ServeError::Pipeline(PipelineError::Access(AccessError::Refused { .. }))
            | ServeError::Records(RecordsError::Access(AccessError::Refused { .. }))
            | ServeError::StopNotOffered
            | ServeError::CrossSiteRequest
            | ServeError::OnlyModelsOnLocalAddress
            | ServeError::AppsSettingOverNetwork
            | ServeError::AccountsOverNetwork
            | ServeError::ConnectionsOverNetwork
            | ServeError::ChangesOverPort
            | ServeError::EditorAddressOverNetwork
            | ServeError::EditorCaller(CallerRefusal::ForeignHost | CallerRefusal::WebPage)
            | ServeError::Access(AccessError::EditorAddressNotOffered) => 403,
            ServeError::Access(
                AccessError::Settings { .. }
                | AccessError::UnknownRole(_)
                | AccessError::InvalidPrincipalName { .. }
                | AccessError::NotAPerson(_)
                | AccessError::NotAProgram(_)
                | AccessError::PasswordLength { .. }
                | AccessError::PasswordBlocked { .. }
                | AccessError::NetworkBinding
                | AccessError::InvalidConnectionName(_)
                | AccessError::EditorPort,
            ) => 400,
            ServeError::Access(
                AccessError::UnknownPrincipal(_) | AccessError::UnknownConnection(_),
            ) => 404,
            ServeError::Access(
                AccessError::PrincipalExists(_)
                | AccessError::AccountTaken { .. }
                | AccessError::LastSecurityAdmin
                | AccessError::ConnectionExists(_)
                | AccessError::TooManyConnections(_),
            )
            | ServeError::AccountsOnPersonalSite
            | ServeError::NotTheServedVersion(_)
            | ServeError::EditorPortTaken(_) => 409,
            ServeError::EditorPortNotAllowed(_) => 400,
            ServeError::EditorBodyLate(_) => 408,
            ServeError::Change(error) => match error {
                DecisionError::Unknown(_) => 404,
                DecisionError::WrongState { .. }
                | DecisionError::OtherDigest(_)
                | DecisionError::LeadsElsewhere
                | DecisionError::PlaceUnreachable(_)
                | DecisionError::NotMade(ChangeFailure::OutOfDate { .. })
                | DecisionError::Store(StoreFailure::TooManyWaiting(_)) => 409,
                DecisionError::NotMade(ChangeFailure::Failed { .. } | ChangeFailure::Mixed(_))
                | DecisionError::Store(_) => 500,
            },
            ServeError::Connection(problem) => {
                if problem.is_ours() {
                    500
                } else if problem.waits_for_approval() {
                    409
                } else {
                    400
                }
            }
            ServeError::Access(
                AccessError::LoginRefused
                | AccessError::SessionEnded
                | AccessError::UnboundPeer(_)
                | AccessError::UnboundCertificate(_),
            )
            | ServeError::Unauthenticated(_)
            | ServeError::EditorCaller(CallerRefusal::NoKey) => 401,
            ServeError::AmbiguousIdentity => 400,
            ServeError::Bound { .. }
            | ServeError::Malformed(_)
            | ServeError::Refused(_)
            | ServeError::ModelRole { .. }
            | ServeError::CannotFillIn { .. }
            | ServeError::NoTextCompletion(_)
            | ServeError::EditorAnswersNoChat
            | ServeError::TypedImportRefused(_)
            | ServeError::ModelImportRefused(_)
            | ServeError::BundleRefused(_) => 400,
            ServeError::UnknownModel(_)
            | ServeError::UnknownTask(_)
            | ServeError::TaskNotReady { .. }
            | ServeError::NoExplanation(_)
            | ServeError::ExplanationUnknown(_)
            | ServeError::ConsoleUnknown
            | ServeError::EditorRouteUnknown
            | ServeError::Records(RecordsError::DecisionNeverRecorded(_)) => 404,
            ServeError::TypedBundle(_)
            | ServeError::TypedRefused { .. }
            | ServeError::TypedStateTruncated(_)
            | ServeError::TypedInputTooLong(_) => 422,
            ServeError::BundleTooLarge { .. } => 413,
            ServeError::Store(StoreError::BundleNotFound(_)) => 404,
            ServeError::Store(StoreError::BundleLoaded(_) | StoreError::BundleIsBase { .. }) => 409,
            ServeError::ModelPinned(_)
            | ServeError::ModelAnswering(_)
            | ServeError::TaskNotLoaded(_)
            | ServeError::TaskInUse(_)
            | ServeError::TypedModelNotLoaded(_)
            | ServeError::ModelImportBusy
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
            | ServeError::TypedNotConfigured
            | ServeError::ConnectionsNotConfigured
            | ServeError::TypedRunnerFailed { .. }
            | ServeError::TypedRuntimeMissing
            | ServeError::TypedRunnerOverBudget { .. } => 503,
            ServeError::Catalog(_)
            | ServeError::WorkerConfig(_)
            | ServeError::WorkerStart(_)
            | ServeError::NetworkConfig(_)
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
            ServeError::MemoryRefusal { refusal, .. } => refusal.code(),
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
            ServeError::Refused(Refusal::ToolMarkerInToolText) => "tool_marker_in_tool_text",
            ServeError::Refused(
                Refusal::ConversationTooLong { .. } | Refusal::NoRoomForTheAnswer { .. },
            ) => "conversation_too_long",
            ServeError::Refused(Refusal::UnreadableReasoningInHistory { .. }) => {
                "unreadable_reasoning_in_history"
            }
            ServeError::Refused(Refusal::NoChatTemplate) => "no_chat_template",
            ServeError::UnknownModel(_) => "unknown_model",
            ServeError::QueueFull(_) => "queue_full",
            ServeError::TooManyInFlight(_) => "too_many_in_flight",
            ServeError::Budget(_) => "budget",
            ServeError::NoIdleModel => "no_idle_model",
            ServeError::ShuttingDown => "shutting_down",
            ServeError::Access(AccessError::UnknownPrincipal(_)) => "unknown_account",
            ServeError::Access(AccessError::PrincipalExists(_)) => "name_taken",
            ServeError::Access(AccessError::AccountTaken { .. }) => "account_taken",
            ServeError::Access(AccessError::LastSecurityAdmin) => "last_administrator",
            ServeError::Access(AccessError::InvalidConnectionName(_)) => "invalid_connection_name",
            ServeError::Access(AccessError::UnknownConnection(_)) => "unknown_connection",
            ServeError::Access(AccessError::ConnectionExists(_)) => "connection_name_taken",
            ServeError::Access(AccessError::TooManyConnections(_)) => "too_many_connections",
            ServeError::Access(AccessError::EditorAddressNotOffered) => {
                "editor_address_not_offered"
            }
            ServeError::Access(AccessError::EditorPort) => "editor_port",
            ServeError::Access(_) => "access",
            ServeError::EditorAddressOverNetwork => "editor_address_over_network",
            ServeError::EditorPortTaken(_) => "editor_port_taken",
            ServeError::EditorPortNotAllowed(_) => "editor_port_not_allowed",
            ServeError::EditorBodyLate(_) => "body_late",
            ServeError::EditorCaller(_) => "editor_caller",
            ServeError::EditorRouteUnknown => "unknown_route",
            ServeError::ConnectionsOverNetwork => "connections_over_network",
            ServeError::ConnectionsNotConfigured => "connections_not_configured",
            ServeError::Connection(problem) if problem.waits_for_approval() => "connection_changed",
            ServeError::Connection(_) => "connection_unusable",
            ServeError::ChangesOverPort => "changes_over_port",
            ServeError::Change(error) => match error {
                DecisionError::Unknown(_) => "change_not_found",
                DecisionError::WrongState { .. } => "change_is_over",
                DecisionError::OtherDigest(_) => "change_is_another",
                DecisionError::LeadsElsewhere => "change_leads_elsewhere",
                DecisionError::PlaceUnreachable(_) => "change_place_unreachable",
                DecisionError::NotMade(ChangeFailure::OutOfDate { .. }) => "change_out_of_date",
                DecisionError::NotMade(ChangeFailure::Failed { .. }) => "change_failed",
                DecisionError::NotMade(ChangeFailure::Mixed(_)) => "change_made_in_part",
                DecisionError::Store(_) => "change_store",
            },
            ServeError::AccountsOverNetwork => "accounts_over_network",
            ServeError::AccountsOnPersonalSite => "accounts_on_personal_site",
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
            ServeError::CannotFillIn { .. } => "model_cannot_fill_in",
            ServeError::NoTextCompletion(_) => "model_takes_no_text_completion",
            ServeError::EditorAnswersNoChat => "editor_answers_no_chat",
            ServeError::Catalog(_) => "catalog",
            ServeError::ModelPinned(_) => "model_pinned",
            ServeError::ModelAnswering(_) => "model_answering",
            ServeError::StopNotOffered => "stop_not_offered",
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
            ServeError::NetworkConfig(_) => "network_config",
            ServeError::ConsoleUnknown => "unknown_console_file",
            ServeError::CrossSiteRequest => "cross_site_request",
            ServeError::OnlyModelsOnLocalAddress => "only_models_on_local_address",
            ServeError::AppsSettingOverNetwork => "apps_setting_over_network",
            ServeError::TypedNotConfigured => "typed_not_configured",
            ServeError::TypedBundle(_) => "typed_bundle",
            ServeError::TypedImportRefused(_) => "typed_import_refused",
            ServeError::ModelImportRefused(_) => "model_import_refused",
            ServeError::NotTheServedVersion(_) => "not_the_served_version",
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
        }
    }
}

impl ServeError {
    /// What a measurement lacks of the engine's memory, where this is a
    /// refusal for that (specs/0191, MSR-9).
    pub(crate) fn lacks_room_to_measure(&self) -> Option<u64> {
        match self {
            Self::Estimate { error, .. } | Self::Load(LoadModelError::Memory(error)) => {
                error.lacks_room_to_measure()
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_names_no_file_of_a_change_that_failed() {
        let error = ServeError::Change(DecisionError::NotMade(ChangeFailure::Failed {
            file: Some("health/results.txt".to_string()),
            reason: "no space left".to_string(),
        }));
        assert!(error.to_string().contains("health/results.txt"));
        assert_eq!(
            error.for_the_log(),
            "a change could not be made: no space left"
        );
    }
}
