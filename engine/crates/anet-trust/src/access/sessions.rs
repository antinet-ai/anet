//! Sessions and their limits (ACC-13, ACC-14).

use super::roles::PrincipalKind;
use crate::digest::{Sha256Digest, decode_hex, encode_hex};
use crate::errors::AccessError;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

const SESSION_ID_BYTES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId([u8; SESSION_ID_BYTES]);

impl SessionId {
    fn generate() -> Result<Self, AccessError> {
        let mut bytes = [0u8; SESSION_ID_BYTES];
        SystemRandom::new()
            .fill(&mut bytes)
            .map_err(|_| AccessError::Random)?;
        Ok(Self(bytes))
    }

    pub fn from_hex(text: &str) -> Result<Self, AccessError> {
        let mut bytes = [0u8; SESSION_ID_BYTES];
        decode_hex(text, &mut bytes)
            .ok_or_else(|| AccessError::InvalidSessionId(text.to_string()))?;
        Ok(Self(bytes))
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&encode_hex(&self.0))
    }
}

impl fmt::Debug for SessionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "SessionId({self})")
    }
}

struct SessionHandle {
    id: SessionId,
    principal: String,
    incarnation: u64,
    kind: PrincipalKind,
}

/// The handle a login returns. It names the principal; whether it is still
/// open is decided at every use from the session table (ACC-13).
#[derive(Clone)]
pub struct Session(Arc<SessionHandle>);

impl Session {
    pub fn id(&self) -> SessionId {
        self.0.id
    }

    pub fn principal(&self) -> &str {
        &self.0.principal
    }

    pub fn kind(&self) -> PrincipalKind {
        self.0.kind
    }

    /// The key under which state kept for this session's principal in
    /// memory is held: the name and the principal's number in this
    /// process, so a principal removed and created again under the same
    /// name never reaches the first one's state (specs/0077, EFM-4).
    pub fn cache_owner(&self) -> String {
        cache_owner_key(&self.0.principal, self.0.incarnation)
    }
}

/// A control character cannot appear in a principal's name, so the
/// separator splits the key without ambiguity.
const CACHE_OWNER_SEPARATOR: char = '\n';

pub(crate) fn cache_owner_key(principal: &str, incarnation: u64) -> String {
    format!("{principal}{CACHE_OWNER_SEPARATOR}{incarnation}")
}

/// The principal's name and number in a cache owner key, or `None` for a
/// string that is not one.
pub(crate) fn parse_cache_owner_key(key: &str) -> Option<(&str, u64)> {
    let (principal, incarnation) = key.rsplit_once(CACHE_OWNER_SEPARATOR)?;
    Some((principal, incarnation.parse().ok()?))
}

impl fmt::Debug for Session {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Session")
            .field("id", &self.0.id)
            .field("principal", &self.0.principal)
            .field("kind", &self.0.kind)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEndReason {
    Idle,
    Lifetime,
    PrincipalDisabled,
    PrincipalRemoved,
    PrincipalLocked,
    LoggedOut,
    EndedByAdmin,
    Displaced,
    /// The principal's password or keys were replaced (specs/0120, LCS-30).
    CredentialChanged,
}

impl SessionEndReason {
    pub fn name(self) -> &'static str {
        match self {
            SessionEndReason::Idle => "idle",
            SessionEndReason::Lifetime => "lifetime",
            SessionEndReason::PrincipalDisabled => "principal_disabled",
            SessionEndReason::PrincipalRemoved => "principal_removed",
            SessionEndReason::PrincipalLocked => "principal_locked",
            SessionEndReason::LoggedOut => "logged_out",
            SessionEndReason::EndedByAdmin => "ended_by_admin",
            SessionEndReason::Displaced => "displaced",
            SessionEndReason::CredentialChanged => "credential_changed",
        }
    }
}

/// The site's session limits, changed by a ConfigureAdmin (ACC-13,
/// ACC-14). Zero idle minutes means no idle limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub person_idle_minutes: u32,
    pub person_lifetime_hours: u32,
    pub program_idle_minutes: u32,
    pub program_lifetime_hours: u32,
    pub max_person_sessions: u32,
    /// The local service's bounds and limits (specs/0015). Defaulted so a
    /// settings file written before that spec still opens.
    #[serde(default)]
    pub serve: ServeSettings,
    /// The settings of each registered task, by the task's name
    /// (specs/0023, VEN-1, VEN-11). Defaulted so a settings file written
    /// before that spec still opens.
    #[serde(default)]
    pub tasks: BTreeMap<String, TaskSettings>,
}

/// What a site sets for one decision task (specs/0023): the confidence
/// below which a case goes to a person (specs/0011), the memory the task's
/// decision model may take (specs/0013, SEN-13), and the task's own
/// configuration, which the task alone reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSettings {
    pub threshold: f64,
    pub model_allowance_bytes: u64,
    /// The device the task's model compiles for (specs/0025, DEV-1);
    /// settings written before that spec carry none and mean the CPU.
    #[serde(default)]
    pub device: TaskDevice,
    pub config: serde_json::Value,
}

/// The device a decision task's model runs on (specs/0025).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskDevice {
    #[default]
    Cpu,
    Gpu,
    Npu,
    /// A plug-in NPU card, reached through the card worker (specs/0088 NPC-7).
    #[serde(rename = "npu-card")]
    NpuCard,
    /// A microcontroller board on the machine's USB, reached through its link (specs/0133 BDG-9).
    Board,
}

impl TaskDevice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Npu => "npu",
            Self::NpuCard => "npu-card",
            Self::Board => "board",
        }
    }
}

/// A kind of outbound connection the vision worker opens only when the
/// site switches it on (specs/0033, VEG-1). Cameras need no switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionEgress {
    Mqtt,
    Webhook,
    RemoteModel,
    FileServer,
    ImageDownload,
    AudioDevices,
    Ping,
    OnvifDiscovery,
}

impl VisionEgress {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mqtt => "mqtt",
            Self::Webhook => "webhook",
            Self::RemoteModel => "remote_model",
            Self::FileServer => "file_server",
            Self::ImageDownload => "image_download",
            Self::AudioDevices => "audio_devices",
            Self::Ping => "ping",
            Self::OnvifDiscovery => "onvif_discovery",
        }
    }
}

/// The addresses GB28181 listens on when the site switches it on (specs/0044,
/// GBR-1): SIP on TCP and UDP at one, camera media on TCP and UDP at the
/// other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionGb28181Listeners {
    pub sip_address: std::net::SocketAddrV4,
    pub media_address: std::net::SocketAddrV4,
}

impl VisionGb28181Listeners {
    fn is_valid(&self) -> bool {
        let named = |address: &std::net::SocketAddrV4| {
            !address.ip().is_unspecified() && address.port() >= 1024
        };
        named(&self.sip_address)
            && named(&self.media_address)
            && self.sip_address != self.media_address
    }
}

/// The OpenVINO device an OpenVINO vision build runs its networks on
/// (specs/0037, OVN-3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionOpenvinoDevice {
    #[default]
    Cpu,
    Gpu,
    Npu,
}

/// The device the service loads language models on (specs/0015, SRV-16). The NPU runs models on
/// the Intel language worker from blobs compiled ahead of time (specs/0108 INP-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServeDevice {
    Cpu,
    Gpu,
    Npu,
}

/// The scheduling class the service's models compute in (specs/0065,
/// PRI-1). `Idle` keeps inference from ever slowing the vendor's software.
/// `Normal` lets it compete for the threads the budget gives it, for a
/// machine the site has given to the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServePriority {
    #[default]
    Idle,
    Normal,
}

/// The request bounds, memory limits and scheduling limits of the local
/// service (specs/0015, SRV-11, SRV-16, SRV-17, SRV-18). A ConfigureAdmin
/// changes them through `set_settings`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeSettings {
    pub max_request_bytes: u64,
    pub max_messages: u32,
    pub max_response_tokens: u32,
    pub max_schema_depth: u32,
    pub max_schema_bytes: u64,
    pub max_requests_per_session: u32,
    pub max_loaded_models: u32,
    /// Seconds a model stays loaded after its last request; 0 unloads at
    /// once, a negative value never unloads.
    pub keep_alive_seconds: i64,
    pub max_queue: u32,
    pub context_tokens: u32,
    pub device: ServeDevice,
    /// Whether the runtime's CPU backend may repack weights for speed, at
    /// the cost of a second copy of every repacked tensor (specs/0022,
    /// MEM-8). Defaulted so a settings file written before that spec still
    /// opens.
    #[serde(default = "repack_default")]
    pub repack: bool,
    /// The explanation model a loaded task explains with (specs/0023,
    /// VEN-3); none means no task can be loaded.
    #[serde(default)]
    pub explanation_model: Option<String>,
    /// The language the site's operators read explanations in (VEN-7).
    #[serde(default = "explanation_language_default")]
    pub explanation_language: String,
    #[serde(default = "explanation_context_tokens_default")]
    pub explanation_context_tokens: u32,
    #[serde(default = "max_explanation_tokens_default")]
    pub max_explanation_tokens: u32,
    /// How many explanations the service keeps in memory for reading, and
    /// for how long (VEN-5).
    #[serde(default = "max_retained_explanations_default")]
    pub max_retained_explanations: u32,
    #[serde(default = "explanation_retention_seconds_default")]
    pub explanation_retention_seconds: u64,
    #[serde(default = "max_records_per_read_default")]
    pub max_records_per_read: u32,
    #[serde(default = "max_comment_bytes_default")]
    pub max_comment_bytes: u32,
    /// Days before a day of records may be shredded (specs/0009, REC-6).
    #[serde(default = "records_retention_days_default")]
    pub records_retention_days: u32,
    #[serde(default = "max_tools_default")]
    pub max_tools: u32,
    #[serde(default = "max_tool_calls_default")]
    pub max_tool_calls: u32,
    #[serde(default = "max_embedding_inputs_default")]
    pub max_embedding_inputs: u32,
    /// The bounds on media a chat request carries (specs/0026, VIS-6):
    /// the bytes of one image before decoding, its pixels after, the
    /// seconds of one clip, and the media per request.
    #[serde(default = "max_image_bytes_default")]
    pub max_image_bytes: u64,
    #[serde(default = "max_image_pixels_default")]
    pub max_image_pixels: u64,
    #[serde(default = "max_audio_seconds_default")]
    pub max_audio_seconds: u32,
    #[serde(default = "max_media_per_request_default")]
    pub max_media_per_request: u32,
    #[serde(default = "vision_max_body_bytes_default")]
    pub vision_max_body_bytes: u64,
    #[serde(default = "vision_max_upload_bytes_default")]
    pub vision_max_upload_bytes: u64,
    #[serde(default = "vision_max_answer_bytes_default")]
    pub vision_max_answer_bytes: u64,
    #[serde(default = "vision_max_event_bytes_default")]
    pub vision_max_event_bytes: u64,
    #[serde(default = "vision_request_seconds_default")]
    pub vision_request_seconds: u32,
    /// The vision bundles the worker is handed, one per role, chosen by a
    /// person through `PUT /v1/vision/models` (specs/0032, VMT-7).
    #[serde(default)]
    pub vision_models: Vec<Sha256Digest>,
    #[serde(default = "vision_max_import_bytes_default")]
    pub vision_max_import_bytes: u64,
    #[serde(default = "vision_max_active_bytes_default")]
    pub vision_max_active_bytes: u64,
    /// The largest typed-decision model an import may send over the
    /// connection (specs/0047, TSV-3).
    #[serde(default = "typed_max_import_bytes_default")]
    pub typed_max_import_bytes: u64,
    /// The largest language or embedding model, with its projector, an
    /// import may send over the connection (specs/0067, TMF-5).
    #[serde(default = "model_max_import_bytes_default")]
    pub model_max_import_bytes: u64,
    /// The least memory a loaded typed-decision model reserves (TSV-5); 0
    /// leaves the reservation to the estimate from its files.
    #[serde(default)]
    pub typed_model_allowance_bytes: u64,
    /// File answers stream in credited pieces (specs/0038, VSA-6): the
    /// bytes of one piece, the pieces granted at once, the streams across
    /// the service, the largest declared file and the wait between pieces.
    #[serde(default = "vision_piece_bytes_default")]
    pub vision_piece_bytes: u64,
    #[serde(default = "vision_stream_window_default")]
    pub vision_stream_window: u32,
    #[serde(default = "vision_max_streams_default")]
    pub vision_max_streams: u32,
    #[serde(default = "vision_max_file_bytes_default")]
    pub vision_max_file_bytes: u64,
    #[serde(default = "vision_stream_idle_seconds_default")]
    pub vision_stream_idle_seconds: u32,
    /// The outbound connection kinds the site switched on, and the one
    /// interface ONVIF discovery may probe on (specs/0033, VEG-1).
    #[serde(default)]
    pub vision_egress: Vec<VisionEgress>,
    #[serde(default)]
    pub vision_discovery_interface: Option<String>,
    /// The listeners the vision worker opens only when the site names them
    /// (specs/0044, GBR-1): GB28181's two addresses and the interface the
    /// discovery responder answers on.
    #[serde(default)]
    pub vision_gb28181: Option<VisionGb28181Listeners>,
    #[serde(default)]
    pub vision_responder_interface: Option<String>,
    /// The device an OpenVINO vision build runs on (specs/0037, OVN-3).
    #[serde(default)]
    pub vision_openvino_device: VisionOpenvinoDevice,
    /// The connections the network listener holds at once (specs/0035,
    /// NET-4).
    #[serde(default = "max_network_connections_default")]
    pub max_network_connections: u32,
    /// How many requests a language model computes in the same steps
    /// (specs/0063, SCH-3). It is 1 until a measurement on the site's
    /// hardware shows shared steps are faster (MEA-1).
    #[serde(default = "sequences_per_model_default")]
    pub sequences_per_model: u32,
    /// How many finished prompts and answers a language model keeps for
    /// later requests of the same principal to start from (PCH-1); 0
    /// keeps none.
    #[serde(default = "cached_prefixes_per_model_default")]
    pub cached_prefixes_per_model: u32,
    /// Seconds after which a waiting request goes before every later
    /// arrival (SCH-7).
    #[serde(default = "waiting_limit_seconds_default")]
    pub waiting_limit_seconds: u32,
    /// The context cells kept free for a request's answer when it is
    /// admitted, where its own token limit is not smaller (SCH-9).
    #[serde(default = "output_reserve_tokens_default")]
    pub output_reserve_tokens: u32,
    /// The most prompt tokens one step reads while some request of the
    /// model is decoding (specs/0117, PRC-2). The decoding requests get
    /// one token for each such step, so a smaller value shortens the
    /// pauses in a running answer and lengthens the time until every
    /// answer is done.
    #[serde(default = "prompt_chunk_tokens_default")]
    pub prompt_chunk_tokens: u32,
    /// The most tokens the engine drafts from a request's own context and
    /// verifies beside its next token (specs/0063, SPD-1); 0 switches
    /// drafting off. The engine drafts fewer, or none, where its own
    /// measurements say drafting does not pay (SPD-3).
    #[serde(default = "draft_tokens_default")]
    pub draft_tokens: u32,
    /// Takes effect on models loaded after a change (specs/0065, PRI-5).
    #[serde(default)]
    pub compute_priority: ServePriority,
    /// The host memory, in megabytes, a language model may hold of
    /// finished prompts and answers (specs/0065, HPS-2); 0 keeps none. It
    /// is reserved from the engine's budget when the model loads. Unset,
    /// it is the state of one whole context of the model, within what the
    /// budget leaves after the model (specs/0077, EFM-10).
    #[serde(default)]
    pub prefix_store_megabytes: Option<u32>,
    /// How long, in seconds, a chat model's stored prefixes wait in host
    /// memory after the model unloads, for its next load with the same
    /// settings to start from (specs/0143, PRK-5); 0 keeps none.
    #[serde(default = "prefix_park_seconds_default")]
    pub prefix_park_seconds: u32,
    /// Chat template settings per model name, such as `enable_thinking`,
    /// applied to every chat request to that model and overridden one by
    /// one by the settings a request sends (specs/0091, TPD-1).
    #[serde(default)]
    pub template_defaults: BTreeMap<String, BTreeMap<String, bool>>,
}

fn draft_tokens_default() -> u32 {
    8
}

fn sequences_per_model_default() -> u32 {
    1
}

fn cached_prefixes_per_model_default() -> u32 {
    16
}

fn waiting_limit_seconds_default() -> u32 {
    30
}

fn output_reserve_tokens_default() -> u32 {
    512
}

fn prompt_chunk_tokens_default() -> u32 {
    512
}

fn repack_default() -> bool {
    true
}

fn explanation_language_default() -> String {
    "English".to_string()
}

fn explanation_context_tokens_default() -> u32 {
    2048
}

fn max_explanation_tokens_default() -> u32 {
    160
}

fn max_retained_explanations_default() -> u32 {
    4096
}

fn explanation_retention_seconds_default() -> u64 {
    86_400
}

fn max_records_per_read_default() -> u32 {
    1000
}

fn max_comment_bytes_default() -> u32 {
    1024
}

fn records_retention_days_default() -> u32 {
    30
}

fn prefix_park_seconds_default() -> u32 {
    86_400
}

fn max_tools_default() -> u32 {
    32
}

fn max_tool_calls_default() -> u32 {
    4
}

fn max_image_bytes_default() -> u64 {
    4 << 20
}

fn max_image_pixels_default() -> u64 {
    4_000_000
}

fn max_audio_seconds_default() -> u32 {
    30
}

fn max_media_per_request_default() -> u32 {
    4
}

fn max_embedding_inputs_default() -> u32 {
    64
}

fn vision_max_body_bytes_default() -> u64 {
    1 << 20
}

fn vision_max_upload_bytes_default() -> u64 {
    10 << 20
}

fn vision_max_answer_bytes_default() -> u64 {
    64 << 20
}

fn vision_max_event_bytes_default() -> u64 {
    64 << 10
}

fn vision_request_seconds_default() -> u32 {
    120
}

fn vision_max_import_bytes_default() -> u64 {
    256 << 20
}

fn typed_max_import_bytes_default() -> u64 {
    4 << 30
}

fn model_max_import_bytes_default() -> u64 {
    64 << 30
}

fn vision_max_active_bytes_default() -> u64 {
    512 << 20
}

fn vision_piece_bytes_default() -> u64 {
    1 << 20
}

fn vision_stream_window_default() -> u32 {
    4
}

fn vision_max_streams_default() -> u32 {
    16
}

fn vision_max_file_bytes_default() -> u64 {
    4 << 30
}

fn vision_stream_idle_seconds_default() -> u32 {
    30
}

fn max_network_connections_default() -> u32 {
    64
}

/// A Linux network interface name: at most 15 bytes (IFNAMSIZ less its
/// terminator) of a conservative alphabet.
fn is_interface_name(name: &str) -> bool {
    (1..=15).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
}

impl ServeSettings {
    pub const MAX_REQUEST_BYTES: u64 = 64 << 20;
    pub const MAX_RESPONSE_TOKENS: u32 = 32_768;
    pub const MAX_SCHEMA_DEPTH: u32 = 64;
    pub const MIN_CONTEXT_TOKENS: u32 = 512;
    pub const MAX_CONTEXT_TOKENS: u32 = 262_144;
    pub const MAX_VISION_REQUEST_SECONDS: u32 = 3600;
    pub const MAX_VISION_MODELS: usize = 32;
    pub const MAX_VISION_IMPORT_BYTES: u64 = 4 << 30;
    pub const MAX_TYPED_IMPORT_BYTES: u64 = 16 << 30;
    pub const MAX_MODEL_IMPORT_BYTES: u64 = 1 << 40;
    pub const MAX_TYPED_MODEL_ALLOWANCE_BYTES: u64 = 64 << 30;
    pub const MAX_VISION_ACTIVE_BYTES: u64 = 64 << 30;
    pub const MIN_VISION_PIECE_BYTES: u64 = 64 << 10;
    pub const MAX_VISION_PIECE_BYTES: u64 = 16 << 20;
    pub const MAX_VISION_STREAM_WINDOW: u32 = 64;
    pub const MAX_VISION_STREAMS: u32 = 256;
    pub const MAX_VISION_FILE_BYTES: u64 = 64 << 30;
    pub const MAX_NETWORK_CONNECTIONS: u32 = 1024;
    pub const MAX_SEQUENCES_PER_MODEL: u32 = 64;
    pub const MAX_PREFIX_STORE_MEGABYTES: u32 = 65_536;
    pub const MIN_PROMPT_CHUNK_TOKENS: u32 = 16;
    pub const MAX_DRAFT_TOKENS: u32 = 32;
    pub const MAX_TEMPLATE_DEFAULT_MODELS: usize = 64;
    pub const MAX_TEMPLATE_MODEL_NAME_BYTES: usize = 128;
    pub const MAX_TEMPLATE_SETTINGS: usize = 16;
    pub const MAX_TEMPLATE_SETTING_NAME_BYTES: usize = 64;
    /// A week: parked prefixes hold the content of prompts, so they are
    /// never kept longer than a working week's pause.
    pub const MAX_PREFIX_PARK_SECONDS: u32 = 7 * 86_400;

    pub fn validate(&self) -> Result<(), AccessError> {
        let reason = if self.max_request_bytes == 0
            || self.max_request_bytes > Self::MAX_REQUEST_BYTES
        {
            "the request size limit must be between 1 byte and 64 MiB"
        } else if self.max_messages == 0 {
            "a request must be allowed at least one message"
        } else if self.max_response_tokens == 0
            || self.max_response_tokens > Self::MAX_RESPONSE_TOKENS
        {
            "the response token limit must be between 1 and 32768"
        } else if self.max_schema_depth == 0 || self.max_schema_depth > Self::MAX_SCHEMA_DEPTH {
            "the schema depth limit must be between 1 and 64"
        } else if self.max_schema_bytes == 0 || self.max_schema_bytes > self.max_request_bytes {
            "the schema size limit must be between 1 byte and the request size limit"
        } else if self.max_requests_per_session == 0 {
            "a session must be allowed at least one request in flight"
        } else if self.max_loaded_models == 0 {
            "at least one model must be allowed to load"
        } else if self.max_queue == 0 {
            "the queue must hold at least one request"
        } else if self.context_tokens < Self::MIN_CONTEXT_TOKENS
            || self.context_tokens > Self::MAX_CONTEXT_TOKENS
        {
            "the context size must be between 512 and 262144 tokens"
        } else if self
            .explanation_model
            .as_deref()
            .is_some_and(|name| name.is_empty())
        {
            "the explanation model name must not be empty"
        } else if self.explanation_language.trim().is_empty() {
            "the explanation language must not be empty"
        } else if self.explanation_context_tokens < Self::MIN_CONTEXT_TOKENS
            || self.explanation_context_tokens > Self::MAX_CONTEXT_TOKENS
        {
            "the explanation context size must be between 512 and 262144 tokens"
        } else if self.max_explanation_tokens == 0
            || self.max_explanation_tokens >= self.explanation_context_tokens
        {
            "the explanation cap must be at least 1 and below the explanation context size"
        } else if self.max_retained_explanations == 0 {
            "at least one explanation must be retained"
        } else if self.prefix_park_seconds > Self::MAX_PREFIX_PARK_SECONDS {
            "stored prefixes may wait at most 604800 seconds after their model unloads"
        } else if self.max_records_per_read == 0 {
            "a records read must be allowed at least one record"
        } else if self.max_tools == 0 {
            "a request must be allowed at least one tool"
        } else if self.max_tool_calls == 0 {
            "an answer must be allowed at least one tool call"
        } else if self.max_image_bytes == 0
            || self.max_image_pixels == 0
            || self.max_audio_seconds == 0
            || self.max_media_per_request == 0
        {
            "the media bounds must each be at least one"
        } else if self.max_embedding_inputs == 0 {
            "an embeddings request must be allowed at least one input"
        } else if [
            self.vision_max_body_bytes,
            self.vision_max_upload_bytes,
            self.vision_max_answer_bytes,
            self.vision_max_event_bytes,
        ]
        .iter()
        .any(|&bound| bound == 0 || bound > Self::MAX_REQUEST_BYTES)
        {
            "the vision bounds must each be between 1 byte and 64 MiB"
        } else if self.vision_request_seconds == 0
            || self.vision_request_seconds > Self::MAX_VISION_REQUEST_SECONDS
        {
            "the vision request wait must be between 1 and 3600 seconds"
        } else if self.vision_models.len() > Self::MAX_VISION_MODELS {
            "at most 32 vision models may be active"
        } else if self
            .vision_models
            .iter()
            .enumerate()
            .any(|(index, digest)| self.vision_models[..index].contains(digest))
        {
            "a vision model must not be active twice"
        } else if self.vision_max_import_bytes == 0
            || self.vision_max_import_bytes > Self::MAX_VISION_IMPORT_BYTES
        {
            "the vision import bound must be between 1 byte and 4 GiB"
        } else if self.vision_max_active_bytes == 0
            || self.vision_max_active_bytes > Self::MAX_VISION_ACTIVE_BYTES
        {
            "the bound on active vision model bytes must be between 1 byte and 64 GiB"
        } else if self.typed_max_import_bytes == 0
            || self.typed_max_import_bytes > Self::MAX_TYPED_IMPORT_BYTES
        {
            "the typed-decision import bound must be between 1 byte and 16 GiB"
        } else if self.model_max_import_bytes == 0
            || self.model_max_import_bytes > Self::MAX_MODEL_IMPORT_BYTES
        {
            "the model import bound must be between 1 byte and 1 TiB"
        } else if self.typed_model_allowance_bytes > Self::MAX_TYPED_MODEL_ALLOWANCE_BYTES {
            "the typed-decision model allowance must be at most 64 GiB"
        } else if self.vision_piece_bytes < Self::MIN_VISION_PIECE_BYTES
            || self.vision_piece_bytes > Self::MAX_VISION_PIECE_BYTES
        {
            "the vision piece size must be between 64 KiB and 16 MiB"
        } else if self.vision_stream_window == 0
            || self.vision_stream_window > Self::MAX_VISION_STREAM_WINDOW
        {
            "the vision stream window must be between 1 and 64 pieces"
        } else if self.vision_max_streams == 0 || self.vision_max_streams > Self::MAX_VISION_STREAMS
        {
            "the vision streams at once must be between 1 and 256"
        } else if self.vision_max_file_bytes == 0
            || self.vision_max_file_bytes > Self::MAX_VISION_FILE_BYTES
        {
            "the largest vision file must be between 1 byte and 64 GiB"
        } else if self.vision_stream_idle_seconds == 0
            || self.vision_stream_idle_seconds > Self::MAX_VISION_REQUEST_SECONDS
        {
            "the vision stream idle bound must be between 1 and 3600 seconds"
        } else if self
            .vision_egress
            .iter()
            .enumerate()
            .any(|(index, kind)| self.vision_egress[..index].contains(kind))
        {
            "an outbound connection kind must not be switched on twice"
        } else if self
            .vision_discovery_interface
            .as_deref()
            .is_some_and(|name| !is_interface_name(name))
        {
            "the discovery interface must be 1 to 15 letters, digits, '.', '-' or '_'"
        } else if self
            .vision_gb28181
            .is_some_and(|listeners| !listeners.is_valid())
        {
            "the GB28181 addresses must each name an IPv4 address other than 0.0.0.0 with a port from 1024, and differ"
        } else if self
            .vision_responder_interface
            .as_deref()
            .is_some_and(|name| !is_interface_name(name))
        {
            "the responder interface must be 1 to 15 letters, digits, '.', '-' or '_'"
        } else if self.max_network_connections == 0
            || self.max_network_connections > Self::MAX_NETWORK_CONNECTIONS
        {
            "the network connections at once must be between 1 and 1024"
        } else if self.sequences_per_model == 0
            || self.sequences_per_model > Self::MAX_SEQUENCES_PER_MODEL
        {
            "the requests a model computes at once must be between 1 and 64"
        } else if self.cached_prefixes_per_model > Self::MAX_SEQUENCES_PER_MODEL {
            "the cached prefixes of a model must be at most 64"
        } else if self.waiting_limit_seconds == 0 {
            "the waiting limit must be at least 1 second"
        } else if self.output_reserve_tokens == 0 {
            "the output reserve must be at least 1 token"
        } else if self.prompt_chunk_tokens < Self::MIN_PROMPT_CHUNK_TOKENS {
            "the prompt chunk must be at least 16 tokens"
        } else if self.draft_tokens > Self::MAX_DRAFT_TOKENS {
            "the drafted tokens must be at most 32"
        } else if self
            .prefix_store_megabytes
            .is_some_and(|megabytes| megabytes > Self::MAX_PREFIX_STORE_MEGABYTES)
        {
            "the prefix store must be at most 65536 megabytes"
        } else if let Some(reason) = self.template_defaults_refusal() {
            reason
        } else {
            return Ok(());
        };
        Err(AccessError::Settings { reason })
    }
}

impl ServeSettings {
    /// TPD-2: the bounds of the per-model template settings.
    fn template_defaults_refusal(&self) -> Option<&'static str> {
        if self.template_defaults.len() > Self::MAX_TEMPLATE_DEFAULT_MODELS {
            return Some("template settings may be given for at most 64 models");
        }
        for (model, settings) in &self.template_defaults {
            if model.is_empty() || model.len() > Self::MAX_TEMPLATE_MODEL_NAME_BYTES {
                return Some("a model with template settings is named in 1 to 128 bytes");
            }
            if settings.len() > Self::MAX_TEMPLATE_SETTINGS {
                return Some("a model takes at most 16 template settings");
            }
            if settings
                .keys()
                .any(|name| name.is_empty() || name.len() > Self::MAX_TEMPLATE_SETTING_NAME_BYTES)
            {
                return Some("a template setting is named in 1 to 64 bytes");
            }
        }
        None
    }
}

impl TaskSettings {
    pub fn validate(&self) -> Result<(), AccessError> {
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(AccessError::Settings {
                reason: "a task's threshold must be between 0 and 1",
            });
        }
        if self.model_allowance_bytes == 0 {
            return Err(AccessError::Settings {
                reason: "a task's model allowance must be at least one byte",
            });
        }
        Ok(())
    }
}

impl Default for ServeSettings {
    fn default() -> Self {
        Self {
            max_request_bytes: 1 << 20,
            max_messages: 64,
            max_response_tokens: 2048,
            max_schema_depth: 16,
            max_schema_bytes: 64 << 10,
            max_requests_per_session: 2,
            max_loaded_models: 1,
            keep_alive_seconds: 7200,
            max_queue: 16,
            context_tokens: 4096,
            device: ServeDevice::Cpu,
            repack: true,
            explanation_model: None,
            explanation_language: explanation_language_default(),
            explanation_context_tokens: explanation_context_tokens_default(),
            max_explanation_tokens: max_explanation_tokens_default(),
            max_retained_explanations: max_retained_explanations_default(),
            explanation_retention_seconds: explanation_retention_seconds_default(),
            max_records_per_read: max_records_per_read_default(),
            max_comment_bytes: max_comment_bytes_default(),
            records_retention_days: records_retention_days_default(),
            max_tools: max_tools_default(),
            max_tool_calls: max_tool_calls_default(),
            max_embedding_inputs: max_embedding_inputs_default(),
            max_image_bytes: max_image_bytes_default(),
            max_image_pixels: max_image_pixels_default(),
            max_audio_seconds: max_audio_seconds_default(),
            max_media_per_request: max_media_per_request_default(),
            vision_max_body_bytes: vision_max_body_bytes_default(),
            vision_max_upload_bytes: vision_max_upload_bytes_default(),
            vision_max_answer_bytes: vision_max_answer_bytes_default(),
            vision_max_event_bytes: vision_max_event_bytes_default(),
            vision_request_seconds: vision_request_seconds_default(),
            vision_models: Vec::new(),
            vision_max_import_bytes: vision_max_import_bytes_default(),
            vision_max_active_bytes: vision_max_active_bytes_default(),
            typed_max_import_bytes: typed_max_import_bytes_default(),
            model_max_import_bytes: model_max_import_bytes_default(),
            typed_model_allowance_bytes: 0,
            vision_piece_bytes: vision_piece_bytes_default(),
            vision_stream_window: vision_stream_window_default(),
            vision_max_streams: vision_max_streams_default(),
            vision_max_file_bytes: vision_max_file_bytes_default(),
            vision_stream_idle_seconds: vision_stream_idle_seconds_default(),
            vision_egress: Vec::new(),
            vision_discovery_interface: None,
            vision_gb28181: None,
            vision_responder_interface: None,
            vision_openvino_device: VisionOpenvinoDevice::Cpu,
            max_network_connections: max_network_connections_default(),
            sequences_per_model: sequences_per_model_default(),
            cached_prefixes_per_model: cached_prefixes_per_model_default(),
            waiting_limit_seconds: waiting_limit_seconds_default(),
            output_reserve_tokens: output_reserve_tokens_default(),
            prompt_chunk_tokens: prompt_chunk_tokens_default(),
            draft_tokens: draft_tokens_default(),
            compute_priority: ServePriority::default(),
            prefix_store_megabytes: None,
            prefix_park_seconds: prefix_park_seconds_default(),
            template_defaults: BTreeMap::new(),
        }
    }
}

impl Settings {
    pub const MAX_IDLE_MINUTES: u32 = 60;
    pub const MAX_LIFETIME_HOURS: u32 = 24;
    pub const MAX_PERSON_SESSIONS: u32 = 10;

    pub fn validate(&self) -> Result<(), AccessError> {
        let reason = if self.person_idle_minutes == 0 {
            "a person's idle limit must be at least one minute"
        } else if self.person_idle_minutes > Self::MAX_IDLE_MINUTES
            || self.program_idle_minutes > Self::MAX_IDLE_MINUTES
        {
            "an idle limit must be at most 60 minutes"
        } else if self.person_lifetime_hours == 0 || self.program_lifetime_hours == 0 {
            "a session lifetime must be at least one hour"
        } else if self.person_lifetime_hours > Self::MAX_LIFETIME_HOURS
            || self.program_lifetime_hours > Self::MAX_LIFETIME_HOURS
        {
            "a session lifetime must be at most 24 hours"
        } else if self.max_person_sessions == 0 {
            "a person must be allowed at least one session"
        } else if self.max_person_sessions > Self::MAX_PERSON_SESSIONS {
            "a person may be allowed at most 10 sessions"
        } else {
            self.serve.validate()?;
            for task in self.tasks.values() {
                task.validate()?;
            }
            return Ok(());
        };
        Err(AccessError::Settings { reason })
    }

    fn idle_limit(&self, kind: PrincipalKind) -> Option<Duration> {
        let minutes = match kind {
            PrincipalKind::Person => self.person_idle_minutes,
            PrincipalKind::Program => self.program_idle_minutes,
        };
        (minutes > 0).then(|| Duration::minutes(i64::from(minutes)))
    }

    fn lifetime(&self, kind: PrincipalKind) -> Duration {
        let hours = match kind {
            PrincipalKind::Person => self.person_lifetime_hours,
            PrincipalKind::Program => self.program_lifetime_hours,
        };
        Duration::hours(i64::from(hours))
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            person_idle_minutes: 15,
            person_lifetime_hours: 12,
            program_idle_minutes: 0,
            program_lifetime_hours: 24,
            max_person_sessions: 2,
            serve: ServeSettings::default(),
            tasks: BTreeMap::new(),
        }
    }
}

struct OpenSession {
    session: Session,
    /// Position in the order sessions were opened, which decides
    /// displacement (ACC-14) even when two open in the same instant.
    opened: u64,
    created: DateTime<Utc>,
    last_used: DateTime<Utc>,
}

impl OpenSession {
    /// The limit this session is over at `now`, if any (ACC-13).
    fn limit_reached(&self, settings: &Settings, now: DateTime<Utc>) -> Option<SessionEndReason> {
        let kind = self.session.kind();
        if now.signed_duration_since(self.created) > settings.lifetime(kind) {
            Some(SessionEndReason::Lifetime)
        } else if settings
            .idle_limit(kind)
            .is_some_and(|limit| now.signed_duration_since(self.last_used) > limit)
        {
            Some(SessionEndReason::Idle)
        } else {
            None
        }
    }
}

#[derive(Default)]
pub(crate) struct SessionTable {
    open: BTreeMap<SessionId, OpenSession>,
    next_opened: u64,
}

impl SessionTable {
    pub(crate) fn open(
        &mut self,
        principal: &str,
        incarnation: u64,
        kind: PrincipalKind,
        now: DateTime<Utc>,
    ) -> Result<Session, AccessError> {
        let session = Session(Arc::new(SessionHandle {
            id: SessionId::generate()?,
            principal: principal.to_string(),
            incarnation,
            kind,
        }));
        let opened = self.next_opened;
        self.next_opened += 1;
        self.open.insert(
            session.id(),
            OpenSession {
                session: session.clone(),
                opened,
                created: now,
                last_used: now,
            },
        );
        Ok(session)
    }

    /// Whether the session is still open under the limits, marking it used
    /// now if so; otherwise why it is over, after removing it.
    pub(crate) fn touch(
        &mut self,
        id: SessionId,
        settings: &Settings,
        now: DateTime<Utc>,
    ) -> Result<Session, Option<SessionEndReason>> {
        let Some(open) = self.open.get_mut(&id) else {
            return Err(None);
        };
        match open.limit_reached(settings, now) {
            Some(reason) => {
                self.open.remove(&id);
                Err(Some(reason))
            }
            None => {
                open.last_used = now;
                Ok(open.session.clone())
            }
        }
    }

    /// Takes out every session whose limits ran out, with the limit that
    /// ended it. Without it a session nobody uses again stays in the table
    /// for ever and is later displaced, as if it had still been open
    /// (specs/0144, LCF-26).
    pub(crate) fn remove_expired(
        &mut self,
        settings: &Settings,
        now: DateTime<Utc>,
    ) -> Vec<(Session, SessionEndReason)> {
        let expired: Vec<(SessionId, SessionEndReason)> = self
            .open
            .iter()
            .filter_map(|(id, open)| Some((*id, open.limit_reached(settings, now)?)))
            .collect();
        expired
            .into_iter()
            .filter_map(|(id, reason)| Some((self.open.remove(&id)?.session, reason)))
            .collect()
    }

    pub(crate) fn remove(&mut self, id: SessionId) -> Option<Session> {
        self.open.remove(&id).map(|open| open.session)
    }

    pub(crate) fn get(&self, id: SessionId) -> Option<&Session> {
        self.open.get(&id).map(|open| &open.session)
    }

    pub(crate) fn of_principal(&self, principal: &str) -> Vec<SessionId> {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .map(|open| open.session.id())
            .collect()
    }

    /// The oldest open session of a principal, for displacement (ACC-14).
    pub(crate) fn oldest_of_principal(&self, principal: &str) -> Option<SessionId> {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .min_by_key(|open| open.opened)
            .map(|open| open.session.id())
    }

    pub(crate) fn count_of_principal(&self, principal: &str) -> usize {
        self.open
            .values()
            .filter(|open| open.session.principal() == principal)
            .count()
    }
}

#[cfg(test)]
mod serve_device_tests {
    use super::ServeDevice;

    /// specs/0108 INP-6: the NPU is read and written in lower case, as the other devices are.
    #[test]
    fn the_npu_is_a_serve_device() {
        let device: ServeDevice = serde_json::from_str(r#""npu""#).unwrap();
        assert_eq!(device, ServeDevice::Npu);
        assert_eq!(
            serde_json::to_string(&ServeDevice::Npu).unwrap(),
            r#""npu""#
        );
        assert!(serde_json::from_str::<ServeDevice>(r#""NPU""#).is_err());
        assert!(serde_json::from_str::<ServeDevice>(r#""tpu""#).is_err());
    }
}

#[cfg(test)]
mod task_device_tests {
    use super::{TaskDevice, TaskSettings};

    /// specs/0025 DEV-1: settings written before the device existed mean
    /// the CPU; a named device is kept and written back in lower case.
    #[test]
    fn a_task_without_a_device_means_the_cpu() {
        let without: TaskSettings =
            serde_json::from_str(r#"{"threshold":0.5,"model_allowance_bytes":1,"config":{}}"#)
                .unwrap();
        assert_eq!(without.device, TaskDevice::Cpu);
        let with: TaskSettings = serde_json::from_str(
            r#"{"threshold":0.5,"model_allowance_bytes":1,"device":"npu","config":{}}"#,
        )
        .unwrap();
        assert_eq!(with.device, TaskDevice::Npu);
        let written = serde_json::to_value(&with).unwrap();
        assert_eq!(written["device"], "npu");
        let card: TaskSettings = serde_json::from_str(
            r#"{"threshold":0.5,"model_allowance_bytes":1,"device":"npu-card","config":{}}"#,
        )
        .unwrap();
        assert_eq!(card.device, TaskDevice::NpuCard);
        assert_eq!(serde_json::to_value(&card).unwrap()["device"], "npu-card");
        assert_eq!(TaskDevice::NpuCard.as_str(), "npu-card");
        let board: TaskSettings = serde_json::from_str(
            r#"{"threshold":0.5,"model_allowance_bytes":1,"device":"board","config":{}}"#,
        )
        .unwrap();
        assert_eq!(board.device, TaskDevice::Board);
        assert_eq!(serde_json::to_value(&board).unwrap()["device"], "board");
        assert_eq!(TaskDevice::Board.as_str(), "board");
        let unknown: Result<TaskSettings, _> = serde_json::from_str(
            r#"{"threshold":0.5,"model_allowance_bytes":1,"device":"tpu","config":{}}"#,
        );
        assert!(unknown.is_err());
    }
}

#[cfg(test)]
mod priority_and_store_tests {
    use super::{ServePriority, ServeSettings};
    use std::collections::BTreeMap;

    /// specs/0065, PRI-1 and HPS-2: settings written before the priority
    /// and the store's limit existed mean the idle class and the default
    /// limit; a named priority is kept and written back in lower case.
    #[test]
    fn settings_without_a_priority_mean_the_idle_class() {
        let mut written = serde_json::to_value(ServeSettings::default()).unwrap();
        for field in ["compute_priority", "prefix_store_megabytes"] {
            written.as_object_mut().unwrap().remove(field);
        }
        let older: ServeSettings = serde_json::from_value(written.clone()).unwrap();
        assert_eq!(older.compute_priority, ServePriority::Idle);
        assert_eq!(older.prefix_store_megabytes, None);

        written["compute_priority"] = "normal".into();
        let normal: ServeSettings = serde_json::from_value(written.clone()).unwrap();
        assert_eq!(normal.compute_priority, ServePriority::Normal);
        assert_eq!(
            serde_json::to_value(&normal).unwrap()["compute_priority"],
            "normal"
        );
        normal.validate().unwrap();

        written["compute_priority"] = "realtime".into();
        assert!(serde_json::from_value::<ServeSettings>(written).is_err());
    }

    /// specs/0138 KAD-1: a model stays loaded two hours after its last
    /// request unless the site says otherwise.
    #[test]
    fn a_model_stays_loaded_two_hours_by_default() {
        assert_eq!(ServeSettings::default().keep_alive_seconds, 7200);
    }

    /// specs/0091 TPD-1 and TPD-2.
    #[test]
    fn template_defaults_open_round_trip_and_are_bounded() {
        let mut written = serde_json::to_value(ServeSettings::default()).unwrap();
        written.as_object_mut().unwrap().remove("template_defaults");
        let opened: ServeSettings = serde_json::from_value(written).unwrap();
        assert!(opened.template_defaults.is_empty());

        let thinking_off: BTreeMap<String, bool> = [("enable_thinking".to_string(), false)].into();
        let mut settings = ServeSettings::default();
        settings
            .template_defaults
            .insert("assistant".to_string(), thinking_off.clone());
        settings.validate().unwrap();
        let round_trip: ServeSettings =
            serde_json::from_value(serde_json::to_value(&settings).unwrap()).unwrap();
        assert_eq!(round_trip.template_defaults, settings.template_defaults);

        let refused = |change: &dyn Fn(&mut ServeSettings)| {
            let mut changed = settings.clone();
            change(&mut changed);
            changed.validate().unwrap_err().to_string()
        };
        let too_many_models = refused(&|changed| {
            for index in 0..=ServeSettings::MAX_TEMPLATE_DEFAULT_MODELS {
                changed
                    .template_defaults
                    .insert(format!("model-{index}"), thinking_off.clone());
            }
        });
        assert!(
            too_many_models.contains("at most 64 models"),
            "{too_many_models}"
        );
        let empty_name = refused(&|changed| {
            changed
                .template_defaults
                .insert(String::new(), thinking_off.clone());
        });
        assert!(empty_name.contains("1 to 128 bytes"), "{empty_name}");
        let long_name = refused(&|changed| {
            changed
                .template_defaults
                .insert("m".repeat(129), thinking_off.clone());
        });
        assert!(long_name.contains("1 to 128 bytes"), "{long_name}");
        let too_many_settings = refused(&|changed| {
            let many = (0..=ServeSettings::MAX_TEMPLATE_SETTINGS)
                .map(|index| (format!("setting_{index}"), true))
                .collect();
            changed
                .template_defaults
                .insert("assistant".to_string(), many);
        });
        assert!(
            too_many_settings.contains("at most 16"),
            "{too_many_settings}"
        );
        let long_setting = refused(&|changed| {
            changed
                .template_defaults
                .insert("assistant".to_string(), [("s".repeat(65), true)].into());
        });
        assert!(long_setting.contains("1 to 64 bytes"), "{long_setting}");
    }

    #[test]
    fn the_prefix_store_limit_is_bounded() {
        let mut settings = ServeSettings {
            prefix_store_megabytes: Some(0),
            ..ServeSettings::default()
        };
        settings.validate().unwrap();
        settings.prefix_store_megabytes = None;
        settings.validate().unwrap();
        settings.prefix_store_megabytes = Some(ServeSettings::MAX_PREFIX_STORE_MEGABYTES + 1);
        assert!(settings.validate().is_err());
    }
}

#[cfg(test)]
mod vision_bound_tests {
    use super::ServeSettings;

    fn gb28181(sip: &str, media: &str) -> super::VisionGb28181Listeners {
        super::VisionGb28181Listeners {
            sip_address: sip.parse().unwrap(),
            media_address: media.parse().unwrap(),
        }
    }

    #[test]
    fn vision_bounds_default_and_are_validated() {
        let mut written = serde_json::to_value(ServeSettings::default()).unwrap();
        for field in [
            "vision_max_body_bytes",
            "vision_max_upload_bytes",
            "vision_max_answer_bytes",
            "vision_max_event_bytes",
            "vision_request_seconds",
            "vision_models",
            "vision_max_import_bytes",
            "vision_max_active_bytes",
            "vision_piece_bytes",
            "vision_stream_window",
            "vision_max_streams",
            "vision_max_file_bytes",
            "vision_stream_idle_seconds",
            "vision_egress",
            "vision_discovery_interface",
            "vision_gb28181",
            "vision_responder_interface",
            "vision_openvino_device",
        ] {
            written.as_object_mut().unwrap().remove(field);
        }
        let older: ServeSettings = serde_json::from_value(written).unwrap();
        assert_eq!(older.vision_max_body_bytes, 1 << 20);
        assert_eq!(older.vision_max_upload_bytes, 10 << 20);
        assert_eq!(older.vision_max_answer_bytes, 64 << 20);
        assert_eq!(older.vision_max_event_bytes, 64 << 10);
        assert_eq!(older.vision_request_seconds, 120);
        assert!(older.vision_models.is_empty());
        assert_eq!(older.vision_max_import_bytes, 256 << 20);
        assert_eq!(older.vision_max_active_bytes, 512 << 20);
        assert_eq!(older.vision_piece_bytes, 1 << 20);
        assert_eq!(older.vision_stream_window, 4);
        assert_eq!(older.vision_max_streams, 16);
        assert_eq!(older.vision_max_file_bytes, 4 << 30);
        assert_eq!(older.vision_stream_idle_seconds, 30);
        assert!(older.vision_egress.is_empty());
        assert_eq!(older.vision_discovery_interface, None);
        assert_eq!(older.vision_gb28181, None);
        assert_eq!(older.vision_responder_interface, None);
        assert_eq!(
            older.vision_openvino_device,
            super::VisionOpenvinoDevice::Cpu
        );
        assert!(older.validate().is_ok());

        let refused: [fn(&mut ServeSettings); 28] = [
            |settings| settings.vision_max_body_bytes = 0,
            |settings| settings.vision_max_upload_bytes = ServeSettings::MAX_REQUEST_BYTES + 1,
            |settings| settings.vision_max_answer_bytes = 0,
            |settings| settings.vision_max_event_bytes = 0,
            |settings| settings.vision_request_seconds = 0,
            |settings| {
                settings.vision_request_seconds = ServeSettings::MAX_VISION_REQUEST_SECONDS + 1
            },
            |settings| {
                settings.vision_models = (0..=ServeSettings::MAX_VISION_MODELS)
                    .map(|index| crate::Sha256Digest::of_bytes(&index.to_le_bytes()))
                    .collect()
            },
            |settings| {
                let digest = crate::Sha256Digest::of_bytes(b"model");
                settings.vision_models = vec![digest, digest];
            },
            |settings| settings.vision_max_import_bytes = 0,
            |settings| {
                settings.vision_max_import_bytes = ServeSettings::MAX_VISION_IMPORT_BYTES + 1
            },
            |settings| settings.vision_max_active_bytes = 0,
            |settings| settings.vision_piece_bytes = ServeSettings::MIN_VISION_PIECE_BYTES - 1,
            |settings| settings.vision_piece_bytes = ServeSettings::MAX_VISION_PIECE_BYTES + 1,
            |settings| settings.vision_stream_window = 0,
            |settings| settings.vision_stream_window = ServeSettings::MAX_VISION_STREAM_WINDOW + 1,
            |settings| settings.vision_max_streams = 0,
            |settings| settings.vision_max_file_bytes = ServeSettings::MAX_VISION_FILE_BYTES + 1,
            |settings| settings.vision_stream_idle_seconds = 0,
            |settings| {
                settings.vision_stream_idle_seconds = ServeSettings::MAX_VISION_REQUEST_SECONDS + 1
            },
            |settings| {
                settings.vision_egress = vec![super::VisionEgress::Ping, super::VisionEgress::Ping]
            },
            |settings| settings.vision_discovery_interface = Some("eth0;rm".to_string()),
            |settings| settings.vision_discovery_interface = Some("a".repeat(16)),
            |settings| settings.vision_gb28181 = Some(gb28181("0.0.0.0:5060", "10.0.0.2:9000")),
            |settings| settings.vision_gb28181 = Some(gb28181("10.0.0.2:5060", "10.0.0.2:80")),
            |settings| settings.vision_gb28181 = Some(gb28181("10.0.0.2:5060", "10.0.0.2:5060")),
            |settings| settings.vision_gb28181 = Some(gb28181("10.0.0.2:5060", "0.0.0.0:9000")),
            |settings| settings.vision_responder_interface = Some("eth0;rm".to_string()),
            |settings| settings.vision_responder_interface = Some(String::new()),
        ];
        let mut unknown = serde_json::to_value(ServeSettings::default()).unwrap();
        unknown["vision_egress"] = serde_json::json!(["telnet"]);
        assert!(serde_json::from_value::<ServeSettings>(unknown).is_err());
        for change in refused {
            let mut settings = ServeSettings::default();
            change(&mut settings);
            assert!(settings.validate().is_err());
        }
    }
}

#[cfg(test)]
mod prompt_chunk_tests {
    use super::ServeSettings;

    /// specs/0117 PRC-3: settings that do not name the chunk mean 512
    /// tokens, and a site may set it from 16 up.
    #[test]
    fn the_prompt_chunk_defaults_to_512_and_is_settable_from_16() {
        assert_eq!(ServeSettings::default().prompt_chunk_tokens, 512);
        let mut written = serde_json::to_value(ServeSettings::default()).unwrap();
        written
            .as_object_mut()
            .unwrap()
            .remove("prompt_chunk_tokens");
        let unnamed: ServeSettings = serde_json::from_value(written).unwrap();
        assert_eq!(unnamed.prompt_chunk_tokens, 512);

        assert_eq!(ServeSettings::MIN_PROMPT_CHUNK_TOKENS, 16);
        let smallest = ServeSettings {
            prompt_chunk_tokens: ServeSettings::MIN_PROMPT_CHUNK_TOKENS,
            ..ServeSettings::default()
        };
        smallest.validate().unwrap();

        let too_small = ServeSettings {
            prompt_chunk_tokens: ServeSettings::MIN_PROMPT_CHUNK_TOKENS - 1,
            ..ServeSettings::default()
        };
        assert!(
            too_small
                .validate()
                .unwrap_err()
                .to_string()
                .contains("the prompt chunk must be at least 16 tokens")
        );
    }
}
