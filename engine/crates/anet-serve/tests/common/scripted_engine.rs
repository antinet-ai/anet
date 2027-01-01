//! An engine whose answers a test writes out round by round, and which keeps every prompt it
//! was given.

use anet_explain::chat::{Completion, CompletionStart, TokenStreamAsync};
use anet_explain::errors::{Refusal, RequestError};
use anet_explain::llm::WriteOutput;
use anet_explain::tool_conversation::{ToolCall, ToolChoice, ToolConversation};
use anet_serve::ServeError;
use anet_serve::engine::{
    CompletionHandle, CompletionOptions, Conversation, EmbeddingBatch, EmbeddingPart, Engine,
    LoadedSummary, ModelHost, ModelInfo, UnloadReason,
};
use anet_serve::sampling::ModelSampling;
use anet_serve::text_completion::{TextCompletion, TextCompletionFacts};
use anet_trust::{ModelLimits, ModelRole, Session, Sha256Digest};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::mpsc::UnboundedSender;

pub const MODEL: &str = "scripted";
/// Text no prompt may hold, as a real model refuses its own markers.
pub const MARKER: &str = "<|marker|>";
/// What the engine says it read of any text to complete.
pub const PROMPT_TOKENS: u32 = 12;
/// Text the model's vocabulary takes for a token of its own.
pub const CONTROL_TOKEN: &str = "<|control|>";
/// Text of a tool that the model's template cannot render.
pub const UNRENDERABLE: &str = "<|unrenderable|>";
const BYTES_IN_A_TOKEN: usize = 4;

#[derive(Clone)]
pub enum Written {
    Reasoning(&'static str),
    Text(&'static str),
    Call(&'static str, Value),
    /// The answer ends here because the context is full.
    RoomEnds,
    /// The answer goes no further while the engine lives.
    Waits,
}

type Embedder = Arc<dyn Fn(EmbeddingPart<'_>) -> Result<EmbeddingBatch, ServeError> + Send + Sync>;

pub struct ScriptedEngine {
    embedder: Mutex<Option<Embedder>>,
    rounds: Mutex<VecDeque<Vec<Written>>>,
    prompts: Mutex<Vec<(Conversation, CompletionOptions)>>,
    completions: Mutex<Vec<TextCompletion>>,
    warmed: Mutex<Vec<Option<i64>>>,
    text_completion: Mutex<Option<TextCompletionFacts>>,
    sampling: Mutex<Option<ModelSampling>>,
    has_own_tool_format: Option<bool>,
    context_tokens: u32,
    refuses_held_calls: AtomicBool,
    loads: Mutex<()>,
    waiting: Mutex<Vec<UnboundedSender<WriteOutput>>>,
    metrics: Arc<anet_serve::metrics::Metrics>,
}

impl ScriptedEngine {
    pub fn new(
        has_own_tool_format: Option<bool>,
        context_tokens: u32,
        rounds: Vec<Vec<Written>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            embedder: Mutex::default(),
            rounds: Mutex::new(rounds.into()),
            prompts: Mutex::default(),
            completions: Mutex::default(),
            warmed: Mutex::default(),
            text_completion: Mutex::default(),
            sampling: Mutex::default(),
            has_own_tool_format,
            context_tokens,
            refuses_held_calls: AtomicBool::new(false),
            loads: Mutex::default(),
            waiting: Mutex::default(),
            metrics: Arc::default(),
        })
    }

    /// Every part of an embeddings request is answered by `embedder`.
    pub fn embed_with(
        &self,
        embedder: impl Fn(EmbeddingPart<'_>) -> Result<EmbeddingBatch, ServeError>
        + Send
        + Sync
        + 'static,
    ) {
        *self.embedder.lock().unwrap() = Some(Arc::new(embedder));
    }

    /// The next requests are answered from these rounds.
    pub fn answer_with(&self, rounds: Vec<Vec<Written>>) {
        *self.rounds.lock().unwrap() = rounds.into();
        self.prompts.lock().unwrap().clear();
    }

    /// From now on it fails where an answer has to start with a call.
    pub fn cannot_be_held_to_a_call(&self) {
        self.refuses_held_calls.store(true, Ordering::Relaxed);
    }

    pub fn draws_with(&self, sampling: ModelSampling) {
        *self.sampling.lock().unwrap() = Some(sampling);
    }

    pub fn completes_text(&self, facts: TextCompletionFacts) {
        *self.text_completion.lock().unwrap() = Some(facts);
    }

    /// Every text completion so far.
    pub fn completions(&self) -> Vec<TextCompletion> {
        self.completions.lock().unwrap().clone()
    }

    /// The keep-alive of every request that only loaded the model.
    pub fn warmed(&self) -> Vec<Option<i64>> {
        self.warmed.lock().unwrap().clone()
    }

    /// The conversation of every completion since the script was set.
    pub fn prompts(&self) -> Vec<Conversation> {
        let prompts = self.prompts.lock().unwrap();
        prompts.iter().map(|(prompt, _)| prompt.clone()).collect()
    }

    /// What each of them was to be answered with.
    pub fn options(&self) -> Vec<CompletionOptions> {
        let prompts = self.prompts.lock().unwrap();
        prompts.iter().map(|(_, options)| options.clone()).collect()
    }

    /// The same, as a chat template reads it.
    pub fn tool_prompts(&self) -> Vec<ToolConversation> {
        self.prompts()
            .into_iter()
            .map(|prompt| prompt.tools.expect("the prompt has tools"))
            .collect()
    }

    fn info(&self) -> ModelInfo {
        ModelInfo {
            name: MODEL.to_string(),
            role: ModelRole::explanation(),
            digest: Sha256Digest::of_bytes(b"scripted"),
            file_digests: Vec::new(),
            version: 1,
            signer: "vendor".to_string(),
            bytes: 1,
            estimated_bytes: Some(1),
            loaded: true,
            media: Vec::new(),
            prefix_store_megabytes: 0,
            host: ModelHost::Engine,
            description: None,
            has_own_tool_format: self.has_own_tool_format,
            text_completion: *self.text_completion.lock().unwrap(),
            sampling: self.sampling.lock().unwrap().clone(),
            limits: Some(ModelLimits {
                context_tokens: self.context_tokens,
                max_response_tokens: 512,
                max_messages: 64,
                max_tools: 16,
            }),
            limits_when_loaded_again: None,
            context_follows_the_machine: false,
            cache: None,
            drafter: None,
        }
    }

    /// The answer of the script's next round.
    fn next_round(&self, prompt_tokens: u32) -> CompletionHandle {
        let round = self
            .rounds
            .lock()
            .unwrap()
            .pop_front()
            .expect("the script has a round for this prompt");
        let (started, started_receiver) =
            tokio::sync::oneshot::channel::<Result<CompletionStart, RequestError>>();
        let (outputs, output_receiver) = tokio::sync::mpsc::unbounded_channel();
        started
            .send(Ok(CompletionStart {
                prompt_tokens,
                cached_tokens: 0,
                reads_tool_calls: true,
            }))
            .unwrap();
        let waits = round
            .iter()
            .any(|written| matches!(written, Written::Waits));
        let mut end = WriteOutput::Done(String::new());
        for written in round {
            outputs
                .send(match written {
                    Written::Reasoning(text) => WriteOutput::Reasoning(text.to_string()),
                    Written::Text(text) => WriteOutput::Token(text.to_string()),
                    Written::Call(name, arguments) => WriteOutput::ToolCall(ToolCall {
                        name: name.to_string(),
                        arguments,
                    }),
                    Written::RoomEnds => {
                        end = WriteOutput::DoneAtContextLimit(String::new());
                        break;
                    }
                    Written::Waits => break,
                })
                .unwrap();
        }
        if waits {
            self.waiting.lock().unwrap().push(outputs);
        } else {
            outputs.send(end).unwrap();
        }
        CompletionHandle::new(
            Completion {
                started: started_receiver,
                stream: TokenStreamAsync::new(output_receiver),
            },
            Box::new(|_| {}),
            Box::new(|| {}),
        )
    }
}

pub fn tokens_of(conversation: &Conversation) -> u32 {
    let bytes = match &conversation.tools {
        Some(tools) => serde_json::to_vec(tools).unwrap().len(),
        None => conversation.user_message.len(),
    };
    u32::try_from(bytes / BYTES_IN_A_TOKEN).unwrap()
}

fn refuse_what_a_model_would(
    conversation: &Conversation,
    context_tokens: u32,
) -> Result<(), ServeError> {
    let offered = conversation
        .tools
        .as_ref()
        .map_or_else(String::new, |tools| {
            serde_json::to_string(&tools.tools).unwrap()
        });
    if offered.contains(UNRENDERABLE) {
        return Err(ServeError::Engine("the template cannot render".to_string()));
    }
    let tokens = tokens_of(conversation);
    if offered.contains(CONTROL_TOKEN) || conversation.user_message.contains(CONTROL_TOKEN) {
        return Err(ServeError::Refused(Refusal::ControlTokenInContent));
    }
    if tokens > context_tokens {
        return Err(ServeError::Refused(Refusal::ConversationTooLong {
            tokens: tokens.into(),
            context: context_tokens,
        }));
    }
    let tools_hold_marker = conversation
        .tools
        .iter()
        .flat_map(|tools| &tools.tools)
        .any(|tool| tool.to_string().contains(MARKER));
    let holds_marker = conversation
        .tools
        .iter()
        .flat_map(|tools| &tools.messages)
        .any(|message| {
            message["role"] == "tool"
                && message["content"]
                    .as_str()
                    .is_some_and(|text| text.contains(MARKER))
        });
    if holds_marker || tools_hold_marker {
        return Err(ServeError::Refused(Refusal::ToolMarkerInToolText));
    }
    Ok(())
}

impl Engine for ScriptedEngine {
    fn models(&self, _session: &Session) -> Result<Vec<ModelInfo>, ServeError> {
        Ok(vec![self.info()])
    }

    fn load(&self, _session: &Session, name: &str) -> Result<ModelInfo, ServeError> {
        if name != MODEL {
            return Err(ServeError::UnknownModel(name.to_string()));
        }
        Ok(self.info())
    }

    fn with_context(
        &self,
        _session: &Session,
        _name: &str,
        _context_tokens: u32,
    ) -> Result<ModelInfo, ServeError> {
        Ok(self.info())
    }

    fn hold_loads(&self) -> MutexGuard<'_, ()> {
        self.loads.lock().unwrap()
    }

    fn unload(
        &self,
        _session: Option<&Session>,
        _name: &str,
        _reason: UnloadReason,
    ) -> Result<bool, ServeError> {
        Ok(false)
    }

    fn unload_idle(&self, _default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError> {
        Ok(Vec::new())
    }

    fn forget_owners(&self, _is_gone: &dyn Fn(&str) -> bool) -> Result<Vec<String>, ServeError> {
        Ok(Vec::new())
    }

    fn complete(
        &self,
        _session: &Session,
        _name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError> {
        refuse_what_a_model_would(&conversation, self.context_tokens)?;
        let is_held = conversation
            .tools
            .as_ref()
            .is_some_and(|tools| tools.choice == ToolChoice::Required);
        if is_held && self.refuses_held_calls.load(Ordering::Relaxed) {
            return Err(ServeError::Engine("no grammar for calls".to_string()));
        }
        let prompt_tokens = tokens_of(&conversation);
        self.prompts.lock().unwrap().push((conversation, options));
        Ok(self.next_round(prompt_tokens))
    }

    fn complete_text(
        &self,
        _session: &Session,
        _name: &str,
        completion: TextCompletion,
    ) -> Result<CompletionHandle, ServeError> {
        self.completions.lock().unwrap().push(completion);
        Ok(self.next_round(PROMPT_TOKENS))
    }

    fn note_use(&self, _name: &str, keep_alive_seconds: Option<i64>) -> Result<(), ServeError> {
        self.warmed.lock().unwrap().push(keep_alive_seconds);
        Ok(())
    }

    fn count(
        &self,
        _session: &Session,
        _name: &str,
        conversation: Conversation,
        _options: CompletionOptions,
    ) -> Result<u32, ServeError> {
        refuse_what_a_model_would(&conversation, self.context_tokens)?;
        Ok(tokens_of(&conversation))
    }

    fn embed(
        &self,
        _session: &Session,
        name: &str,
        part: EmbeddingPart<'_>,
    ) -> Result<EmbeddingBatch, ServeError> {
        let embedder = self.embedder.lock().unwrap().clone();
        embedder.map_or_else(
            || Err(ServeError::UnknownModel(name.to_string())),
            |embedder| embedder(part),
        )
    }

    fn rerank(
        &self,
        _session: &Session,
        name: &str,
        _request: anet_explain::rank::RankRequest,
    ) -> Result<Vec<anet_explain::rank::RankedDocument>, ServeError> {
        Err(ServeError::UnknownModel(name.to_string()))
    }

    fn pin(&self, _name: &str) -> Result<(), ServeError> {
        Ok(())
    }

    fn unpin(&self, _name: &str) -> Result<(), ServeError> {
        Ok(())
    }

    fn loaded(&self) -> Vec<LoadedSummary> {
        Vec::new()
    }

    fn metrics(&self) -> Arc<anet_serve::metrics::Metrics> {
        Arc::clone(&self.metrics)
    }
}
