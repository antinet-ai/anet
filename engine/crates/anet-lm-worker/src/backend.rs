//! What a language-model runtime does for the worker (specs/0107 NAB-5): list its devices, open a
//! model from the sealed copies of its bundle's files, answer one request, and count a prompt's
//! tokens. The protocol handling around it (`worker`) is the same for every runtime.

use anet_worker_channel::sealed::SealedMapping;
use anet_worker_protocol::{GenerationSettings, LanguageKind, RefusalCode};
use std::collections::BTreeMap;

/// Why the worker turned a request down; the worker stays usable.
#[derive(Debug)]
pub struct Refusal {
    pub code: RefusalCode,
    pub message: String,
}

pub fn refusal(code: RefusalCode, message: impl Into<String>) -> Refusal {
    Refusal {
        code,
        message: message.into(),
    }
}

/// A runtime's answer to a call that did not succeed.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// The request or the model is at fault.
    #[error("{0}")]
    Refused(String),
    /// The runtime failed.
    #[error("{0}")]
    Failed(String),
}

/// How an answer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerEnd {
    Finished,
    MaxTokens,
    Aborted,
}

/// The files of one model as the service handed them: each file's name and its sealed copy, in
/// the same order.
pub struct ModelFiles<'a> {
    pub entry: &'a str,
    /// The device the runtime is asked for, such as `CPU`, `GPU` or `NPU`.
    pub device: &'a str,
    pub threads: u32,
    pub context_tokens: u32,
    pub names: Vec<String>,
    pub mappings: Vec<SealedMapping>,
}

/// A model the runtime opened, what it is, and the files it was read with besides its entry.
pub struct Opened<M> {
    pub model: M,
    pub kind: LanguageKind,
    pub resources: Vec<String>,
}

/// A conversation as the chat template reads it: the messages and tool definitions as JSON
/// arrays, and the template's settings, such as `enable_thinking`.
pub struct Prompt<'a> {
    pub messages_json: &'a str,
    pub tools_json: &'a str,
    pub template_settings: &'a BTreeMap<String, bool>,
    /// Whether the request carries tools, so a runtime without them can refuse.
    pub has_tools: bool,
}

/// One answer to ask for.
pub struct AnswerRequest<'a> {
    pub prompt: Prompt<'a>,
    pub settings: &'a GenerationSettings,
    /// A JSON schema the answer must match (specs/0108 INP-2, INP-3).
    pub json_schema: Option<&'a str>,
}

/// What the worker hears of an answer while the runtime writes it.
pub struct AnswerEvents<'a> {
    /// The prompt's token count, once it is read.
    pub on_prompted: &'a mut dyn FnMut(u32),
    /// Each piece of text as it comes; false stops the answer.
    pub on_piece: &'a mut dyn FnMut(&str) -> bool,
}

/// A language-model runtime the worker can drive, one model per worker process.
pub trait LanguageBackend: Sized {
    /// The runtime and its version, as the worker reports them when it starts.
    const RUNTIME: &'static str;
    /// How refusals name the worker, such as "the Intel language worker".
    const LABEL: &'static str;

    /// The devices the runtime can run a model on.
    fn devices() -> Result<Vec<String>, RuntimeError>;

    /// The model built from the sealed copies; the mappings must live as long as the model.
    fn open(files: ModelFiles<'_>) -> Result<Opened<Self>, Refusal>;

    /// One answer from an empty context; returns the tokens generated and how the answer ended.
    fn generate(
        &mut self,
        request: &AnswerRequest<'_>,
        events: AnswerEvents<'_>,
    ) -> Result<(u32, AnswerEnd), RuntimeError>;

    /// The prompt's token count, without generating.
    fn count(&mut self, prompt: &Prompt<'_>) -> Result<u32, RuntimeError>;
}
