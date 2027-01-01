//! The wire types of the API (specs/0015, SRV-9, SRV-10, SRV-12; specs/0023,
//! VEN-12, VEN-16, VEN-22): the OpenAI chat-completions subset the service
//! reads and the objects it answers with. Unknown request fields are
//! ignored, never passed on.

use super::connected::{Evidence, NotOffered};
use super::drafting_status::DraftingStatus;
use super::long_conversation::AnswerRoom;
use super::sampling_details::SamplingFields;
use super::stream::FinishReason;
use super::thinking_budget::MessagesThinking;
use super::tools::tool_choice_is_none;
use crate::fit::{CacheOutlook, eight_bit_notice};
use crate::text_completion::TextCompletionFacts;
use anet_explain::infill::InfillFormat;
use anet_explain::memory::PrecisionReason;
use anet_trust::{CachePrecision, ModelLimits};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ApiMessage>,
    pub max_tokens: Option<u32>,
    /// The current OpenAI name of `max_tokens`, which the official .NET
    /// client sends instead of it (specs/0058, MCT-1).
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    /// The smallest probability a word may have beside the likeliest one,
    /// as apps written for local engines send it (specs/0202, SMP-17).
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    /// What makers and other engines call `repeat_penalty`.
    pub repetition_penalty: Option<f32>,
    pub repeat_last_n: Option<i32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub stream: Option<bool>,
    pub stop: Option<StopSpec>,
    pub seed: Option<u32>,
    pub response_format: Option<ResponseFormat>,
    pub chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,
    pub keep_alive: Option<i64>,
    /// Read as JSON and bounded in `tools.rs` (VEN-13), so a malformed tool
    /// is refused naming it and not the whole request.
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
    pub parallel_tool_calls: Option<bool>,
    /// The thinking budget in tokens (specs/0136, TBG-4); read as JSON and
    /// bounded in `thinking_budget.rs` so a wrong value is refused naming it.
    pub thinking_budget_tokens: Option<serde_json::Value>,
    /// `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, each
    /// standing for a thinking budget (TBG-4).
    pub reasoning_effort: Option<serde_json::Value>,
    /// Set by the Messages translation from its `thinking` and
    /// `output_config`; never read from a chat-completions request.
    #[serde(skip)]
    pub messages_thinking: Option<MessagesThinking>,
    /// Set from the header of [`super::long_conversation`]; never read from
    /// a chat-completions request.
    #[serde(skip)]
    pub refuse_without_room_for: Option<AnswerRoom>,
}

impl ChatCompletionRequest {
    /// Whether the request brings no tools, wants none and asks for no
    /// answer shape, so that the engine may use its own (specs/0170, CNX-2,
    /// CNX-3).
    pub fn leaves_tools_to_the_engine(&self) -> bool {
        let brings_tools = match &self.tools {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::Array(tools)) => !tools.is_empty(),
            Some(_) => true,
        };
        !brings_tools
            && !tool_choice_is_none(self.tool_choice.as_ref())
            && self.response_format.is_none()
    }
}

#[derive(Debug, Deserialize)]
pub struct ApiMessage {
    pub role: String,
    /// Null for an assistant message that only calls tools (VEN-12).
    #[serde(default)]
    pub content: serde_json::Value,
    pub tool_calls: Option<serde_json::Value>,
    pub tool_call_id: Option<String>,
    /// An assistant message's reasoning, as an answer returned it
    /// (specs/0139, RSN-7).
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Set by the Messages translation for a `tool_result` block whose
    /// tool failed (VEN-12); never read from a chat-completions request.
    #[serde(skip)]
    pub is_error: bool,
}

impl ApiMessage {
    pub fn text(role: &str, content: String) -> Self {
        Self {
            role: role.to_string(),
            content: serde_json::Value::String(content),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            is_error: false,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    pub json_schema: Option<JsonSchemaSpec>,
}

#[derive(Debug, Deserialize)]
pub struct JsonSchemaSpec {
    pub name: Option<String>,
    pub schema: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptTokensDetails,
    pub completion_tokens_details: CompletionTokensDetails,
}

#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

/// The output tokens that were a thinking block withheld from the answer's
/// text under a grammar, counted within `completion_tokens` (specs/0077,
/// EFM-9).
#[derive(Debug, Serialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u32,
}

/// One call the model made (VEN-16): `arguments` is the JSON text of the
/// arguments object, as OpenAI's clients expect.
#[derive(Clone, Debug, Serialize)]
pub struct ToolCallObject {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionCallObject,
}

#[derive(Clone, Debug, Serialize)]
pub struct FunctionCallObject {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct ResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
    /// The model's reasoning, apart from its answer (specs/0139, RSN-5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallObject>>,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: ResponseMessage,
    pub finish_reason: FinishReason,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletion {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    /// What the answer was read from, where it used a connection (specs/0170,
    /// CNX-6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Vec<Evidence>>,
    /// The connections the caller may use that the model was not offered,
    /// each with the reason (specs/0201, WIC-4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connections_not_offered: Option<Vec<NotOffered>>,
}

/// One call's fragment in a stream (VEN-17); the service sends each call
/// whole in one fragment.
#[derive(Debug, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionCallObject,
}

#[derive(Debug, Serialize, Default)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// A piece of the model's reasoning (specs/0139, RSN-5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<FinishReason>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// On the chunk with the finish reason (specs/0170, CNX-6).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Vec<Evidence>>,
    /// On the chunk with the finish reason (specs/0201, WIC-4).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connections_not_offered: Option<Vec<NotOffered>>,
}

#[derive(Debug, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: String,
    /// `explanation` or `embedding` (VEN-20).
    pub role: String,
    pub digest: String,
    /// The SHA-256 of each weight file, in order, so a caller sees whether
    /// a file it knows by digest is stored already (specs/0161, PFR-9).
    pub files: Vec<String>,
    pub version: u64,
    pub bytes: u64,
    /// What loading the model at the site's context size reserves; absent
    /// while the model is not measured yet (specs/0191, MSR-12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_bytes: Option<u64>,
    /// `vision` and `audio` as the model's projector reads them; empty
    /// for a text-only model (specs/0026, VIS-8).
    pub media: Vec<&'static str>,
    pub loaded: bool,
    /// Whether the site's policy allows the caller to chat with the model
    /// now, so that a screen offers only that (specs/0199, TSC-36).
    pub may_chat: bool,
    /// Whether the model writes its tool calls in its own format
    /// (specs/0170, TCL-1); absent for a model without chat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_own_tool_format: Option<bool>,
    /// How the model completes text without a conversation; absent for a
    /// model that does not (specs/0172, FIM-22).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_completion: Option<TextCompletionFields>,
    /// The values a request that names none is answered with, and where
    /// each comes from (specs/0202, SMP-19); absent for a model that draws
    /// no words in this engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingFields>,
    /// What the model is served with: a loaded model's are those it was
    /// loaded with (specs/0171, CDA-14).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<ModelLimits>,
    /// What a loaded model is given when it is loaded again, where that
    /// differs from `limits`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits_when_loaded_again: Option<ModelLimits>,
    /// Whether the context follows from the model and the machine, since
    /// neither the site nor the model's own limits name one (specs/0182,
    /// RFW-7).
    pub context_follows_the_machine: bool,
    /// How a chat model's cache is kept (specs/0173, KVC-11).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache: Option<CacheFields>,
    /// The drafter stored with a chat model, and what one would find beside
    /// the model, so `anet pull` knows whether to bring one (specs/0174,
    /// DRM-22).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<StoredDrafterFields>,
    /// What the model's file says about itself (specs/0156, CMD-15);
    /// absent for a model whose file is not GGUF.
    #[serde(flatten)]
    pub description: Option<ModelDescriptionFields>,
}

#[derive(Debug, Serialize)]
pub struct StoredDrafterFields {
    /// `null` for a model without a drafter.
    pub sha256: Option<String>,
    pub room: crate::fit::RoomForDrafter,
}

impl From<crate::engine::StoredDrafter> for StoredDrafterFields {
    fn from(drafter: crate::engine::StoredDrafter) -> Self {
        Self {
            sha256: drafter.digest.map(|digest| digest.to_string()),
            room: drafter.room,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TextCompletionFields {
    /// The format a `suffix` is answered in; `null` where the model cannot
    /// fill in, and `cannot_fill_in` says why.
    pub infill_format: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cannot_fill_in: Option<String>,
    /// The model is no chat model (FIM-24).
    pub completion_only: bool,
}

impl From<TextCompletionFacts> for TextCompletionFields {
    fn from(facts: TextCompletionFacts) -> Self {
        Self {
            infill_format: facts.infill.ok().map(InfillFormat::name),
            cannot_fill_in: facts.infill.err().map(|reason| reason.to_string()),
            completion_only: facts.is_completion_only,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CacheFields {
    /// The precision a load is given, or a loaded model has; absent where
    /// only the load can decide it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision: Option<CachePrecision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<PrecisionReason>,
    /// `reason` in words for a person.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason_in_words: Option<&'static str>,
    pub decided_by_the_load: bool,
    /// The memory a load takes at each precision.
    pub needed_bytes_in_full: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needed_bytes_in_eight_bits: Option<u64>,
    /// What the runtime made for a loaded model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub made: Option<MadeCache>,
    /// A sentence for the person who loads the model, where its answers may
    /// differ slightly from those in full precision.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notice: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct MadeCache {
    pub bytes: u64,
    pub rotated: bool,
    pub flash_attention: bool,
}

impl From<CacheOutlook> for CacheFields {
    fn from(outlook: CacheOutlook) -> Self {
        let kept = outlook
            .loaded
            .map(|report| (report.precision, report.reason))
            .or(outlook
                .choice
                .map(|choice| (choice.precision, choice.reason)));
        Self {
            precision: kept.map(|(precision, _)| precision),
            reason: kept.map(|(_, reason)| reason),
            reason_in_words: kept.map(|(_, reason)| reason.sentence()),
            decided_by_the_load: kept.is_none(),
            needed_bytes_in_full: outlook.needs.full_bytes,
            needed_bytes_in_eight_bits: outlook.needs.eight_bit_bytes,
            made: outlook.loaded.map(|report| MadeCache {
                bytes: report.bytes,
                rotated: report.rotated,
                flash_attention: report.flash_attention,
            }),
            notice: outlook
                .loaded
                .filter(|report| report.precision == CachePrecision::EightBit)
                .map(|report| eight_bit_notice(report.reason)),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ModelDescriptionFields {
    pub family: String,
    pub parameters: u64,
    pub parameter_size: String,
    pub quantization: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// By which `anet pull` tells whether a projector fits a stored model
    /// (specs/0178, WPM-15).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_length: Option<u32>,
}

impl From<anet_gguf::ModelDescription> for ModelDescriptionFields {
    fn from(description: anet_gguf::ModelDescription) -> Self {
        Self {
            parameter_size: description.parameter_size(),
            family: description.family,
            parameters: description.parameters,
            quantization: description.quantization,
            context_length: description.context_length,
            embedding_length: description.embedding_length,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

#[derive(Debug, Deserialize)]
pub struct LoginRequest {
    pub name: String,
    pub password: String,
}

#[derive(Debug, Serialize)]
pub struct LoginResponse {
    pub token: String,
}

#[derive(Debug, Deserialize)]
pub struct ModelRequest {
    pub model: String,
}

#[derive(Debug, Deserialize)]
pub struct UnloadRequest {
    pub model: String,
    /// Refuse instead of ending an answer in progress.
    #[serde(default)]
    pub only_when_idle: bool,
}

#[derive(Debug, Serialize)]
pub struct UnloadResponse {
    pub model: String,
    pub unloaded: bool,
}

/// The description at the start of a `POST /v1/models/import` body
/// (specs/0067, TMF-3): the model's name, version and role, and the files
/// whose bytes follow it. No field names a path.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelImportDescription {
    pub name: String,
    /// Left out, the store's next free version for the role (specs/0147, TWI-13).
    #[serde(default)]
    pub version: Option<u64>,
    /// `explanation` (the default) or `embedding` (VEN-20), `micro-chat`, or a task's role for a
    /// board model.
    pub role: Option<String>,
    pub files: Vec<ModelImportFile>,
    /// A task's model that runs on a board; the service adds its device signature (specs/0133).
    #[serde(default)]
    pub for_board: bool,
    /// Set by `anet pull` for a model it downloaded (specs/0147, TWI-15).
    #[serde(default)]
    pub source: Option<super::pull_check::PullSource>,
}

/// `model.gguf`, `mmproj.gguf` for a projector (specs/0026, VIS-1) and
/// `draft.gguf` for a drafter (specs/0146, BDS-3).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelImportFile {
    pub name: String,
    pub size: u64,
}

#[derive(Debug, Serialize)]
pub struct ImportResponse {
    pub name: String,
    pub version: u64,
    pub role: String,
    pub digest: String,
}

#[derive(Debug, Serialize)]
pub struct LoadedModelStatus {
    pub name: String,
    pub in_flight: u32,
    pub idle_seconds: u64,
    pub pinned: bool,
    /// The bytes the budget holds for the model now (specs/0199, TSC-20).
    pub reserved_bytes: u64,
    /// The answer tokens the model has written since the service started,
    /// counted as each is written (specs/0199, TSC-35).
    pub answer_tokens: u64,
    #[serde(flatten)]
    pub drafting: DraftingStatus,
}

#[derive(Debug, Serialize)]
pub struct StatusResponse {
    pub uptime_seconds: u64,
    pub loaded: Vec<LoadedModelStatus>,
    /// Whether language models run in worker processes, where no drafter
    /// is used (specs/0174, DRM-46).
    pub runs_models_in_workers: bool,
    pub budget_bytes: u64,
    pub reserved_bytes: u64,
    pub threads: u32,
    pub waiting: u32,
    /// Whether `anet pull` may bring models in (specs/0147, TWI-6), so the
    /// command can say so before it downloads anything.
    pub allow_pull: bool,
    /// Those of `LoadModel`, `UnloadModel`, `ImportBundle` and
    /// `ManageConnections` that the site's policy allows the caller now, so
    /// that a screen offers only that (specs/0199, TSC-36).
    pub caller_may: Vec<&'static str>,
    /// How long a session of the caller's kind may stay unused before the
    /// site ends it, so that a screen which asks every second does not keep
    /// an unattended person signed in (specs/0199, TSC-45).
    pub session_idle_seconds: u64,
    /// What a model's memory follows from, so the command judges the fit of
    /// a pull as the service will (specs/0161, PFR-3).
    pub load: crate::fit::LoadSettings,
    /// What the store's disk has free, so the command knows whether it holds
    /// a drafter beside the model (specs/0174, DRM-24); `None` where the
    /// disk could not be measured.
    pub store_free_bytes: Option<u64>,
    /// The most bytes the files of one imported model may have.
    pub model_max_import_bytes: u64,
    /// What a pull may bring beside or instead of whole model files
    /// (specs/0178, WPM-25); a service from before it names nothing.
    pub pull_takes: [&'static str; 3],
    /// The signed release the service runs from; `None` for a development
    /// build (specs/0156, CMD-15).
    pub release: Option<u64>,
    /// `crate::build_mark` of the service's executable, by which a command
    /// tells whether the service is its own build (CMD-14).
    pub build: String,
    /// Whether a command started the service in the background.
    pub background: bool,
    pub profile: &'static str,
    /// The address for editors, where the owner switched it on (specs/0172,
    /// FIM-36).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub editor: Option<EditorStatus>,
    /// Where apps built for a local model service reach a personal site;
    /// absent on a site that has no such address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub apps: Option<AppsStatus>,
}

#[derive(Debug, Serialize)]
pub struct AppsStatus {
    pub address: String,
    /// `false` where another program held the port when the service started.
    pub open: bool,
    /// Whether answers there read the site's connections (specs/0196, LAM-10).
    pub read_connections: bool,
}

#[derive(Debug, Serialize)]
pub struct EditorStatus {
    pub port: u16,
    /// False where the port could not be had when the service started.
    pub open: bool,
}

/// `DELETE /v1/models/{name}` (specs/0156, CMD-7).
#[derive(Debug, Serialize)]
pub struct RemovedModel {
    pub model: String,
    pub removed: Vec<RemovedVersion>,
}

#[derive(Debug, Serialize)]
pub struct RemovedVersion {
    pub version: u64,
    pub digest: String,
}

/// `POST /v1/service/stop` (specs/0156, CMD-11).
#[derive(Debug, Serialize)]
pub struct StoppingResponse {
    pub stopping: bool,
}

/// `POST /v1/embeddings` (VEN-22): `input` is read as JSON so that a
/// token-id input is refused naming the field.
#[derive(Debug, Deserialize)]
pub struct EmbeddingsRequest {
    pub model: Option<String>,
    pub input: Option<serde_json::Value>,
    pub encoding_format: Option<String>,
    pub dimensions: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingObject {
    pub object: &'static str,
    pub index: u32,
    pub embedding: EmbeddingValue,
}

/// One vector as the caller asked for it, written into the answer from the
/// vector itself: a JSON value for each number would take several times the
/// vector's memory (specs/0180, CAR-12).
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum EmbeddingValue {
    Numbers(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: EmbeddingsUsage,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error: ErrorObject,
}

#[derive(Debug, Serialize)]
pub struct ErrorObject {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub code: u16,
}
