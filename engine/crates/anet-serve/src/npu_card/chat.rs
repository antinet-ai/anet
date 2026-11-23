//! Language models on the NPU card behind anet's chat routes (specs/0094): a chat model whose
//! answers come from a card worker holding the model. The worker serves one answer at a time; each
//! answer runs on a thread of its own, which hands the engine the prompt's counts once the worker
//! reports them and then each piece of text. What the card cannot do (a grammar, media, a count
//! without generating) is refused before the worker is asked.

use super::{CardWorker, CardWorkers, failed};
use crate::engine::{ChatModel, RunningCompletion, TemplateTools};
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::MemoryReservation;
use anet_explain::chat::{
    Completion, CompletionRequest, CompletionStart, Message, Role, TokenStreamAsync,
};
use anet_explain::errors::{GenerationFailure, RequestError};
use anet_explain::llm::WriteOutput;
use anet_explain::tokenizer::{MediaItem, MediaKind, Tokenizer};
use anet_npu_card::protocol::{
    Frame, FromWorker, GeneratedCall, GenerationEnd, GenerationSettings, ToWorker,
};
use anet_trust::{ModelStore, Sha256Digest};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// A language model loaded on the card.
pub struct CardChatModel {
    /// The worker that holds the model; `None` once it failed, until the next request loads the
    /// model again (CCR-6).
    worker: Arc<Mutex<Option<CardWorker>>>,
    reload: Arc<dyn Fn() -> Result<CardWorker, ElsewhereError> + Send + Sync>,
    /// The worker executable's SHA-256, recorded as the model's runtime.
    runtime_digest: Sha256Digest,
    /// The frame a vision-language model takes images at; `None` for a text model (specs/0096).
    frame: Option<Frame>,
    _reservation: MemoryReservation,
}

/// What a card language model is told about its model when it loads.
pub(crate) struct CardModelSource {
    pub(crate) runtime_digest: Sha256Digest,
    pub(crate) workers: CardWorkers,
    pub(crate) store: Arc<ModelStore>,
    pub(crate) digest: Sha256Digest,
    pub(crate) memory_bytes: u64,
}

impl CardChatModel {
    /// CCR-2: starts a card worker and loads the model on the card from the sealed copy.
    pub(crate) fn load(
        source: CardModelSource,
        reservation: MemoryReservation,
    ) -> Result<Self, ServeError> {
        let runtime_digest = source.runtime_digest;
        let source = Arc::new(source);
        let (worker, frame) = start_language_worker(&source).map_err(card_error)?;
        let reload_source = Arc::clone(&source);
        // A worker started again must load the same kind of model at the same frame.
        let reload = Arc::new(move || {
            let (worker, reloaded) = start_language_worker(&reload_source)?;
            if reloaded != frame {
                return Err(failed(format!(
                    "loaded the model again with the frame {reloaded:?} instead of {frame:?}"
                )));
            }
            Ok(worker)
        });
        Ok(Self {
            worker: Arc::new(Mutex::new(Some(worker))),
            reload,
            runtime_digest,
            frame,
            _reservation: reservation,
        })
    }

    pub(crate) fn runtime_digest(&self) -> Sha256Digest {
        self.runtime_digest
    }
}

fn start_language_worker(
    source: &CardModelSource,
) -> Result<(CardWorker, Option<Frame>), ElsewhereError> {
    let bundle = source
        .store
        .verified_bundle(source.digest)
        .map_err(|error| failed(format!("cannot be handed the model: {error}")))?;
    let entry = bundle.entry_name().to_string();
    let (mut worker, _started) = CardWorker::start(
        &source.workers.config.executable,
        &source.workers.config.cgroup_directory,
        bundle,
        source.memory_bytes,
    )?;
    let frame = worker.load_language(&entry)?;
    Ok((worker, frame))
}

/// A refusal by the card worker (no card, the wrong card) is the machine's state, answered 503;
/// a failure of the worker is the engine's.
pub(crate) fn card_error(error: ElsewhereError) -> ServeError {
    match error {
        ElsewhereError::Refused { code, message } => ServeError::CardRefused { code, message },
        ElsewhereError::Failed(message) => ServeError::Engine(message),
    }
}

fn not_on_the_card(what: &str) -> ServeError {
    ServeError::Bound {
        field: "model",
        reason: format!("the model runs on an NPU card, which cannot {what}"),
    }
}

fn role_name(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
    }
}

fn chat_message(role: &str, content: &str) -> String {
    serde_json::json!({ "role": role, "content": content }).to_string()
}

/// The sampling step the engine builds from a request's tools, which the card leaves out: its
/// chat library reads the calls in the model's own format instead (specs/0095 CTC-2).
const GRAMMAR_STEP: &str = "grammar";

/// CCR-3, CCR-5 and specs/0095 CTC-2: the request as the card worker takes it, or what the card
/// cannot do. With `tools`, the API checks the calls against the same schema the grammar holds
/// (CTC-3).
fn generate_message(
    request: &CompletionRequest,
    tools: Option<&TemplateTools>,
    frame: Option<Frame>,
) -> Result<(ToWorker, Vec<Vec<u8>>), ServeError> {
    let frames = match frame {
        None if !request.media.is_empty() => {
            return Err(not_on_the_card("read images or audio with a text model"));
        }
        None => Vec::new(),
        Some(_) if tools.is_some() => {
            return Err(not_on_the_card("call tools with a vision-language model"));
        }
        Some(frame) => card_frames(&request.media, frame)?,
    };
    let sampler = request.sampler_config.plain_settings();
    let unsupported = sampler
        .unsupported
        .iter()
        .find(|step| !(tools.is_some() && **step == GRAMMAR_STEP));
    if let Some(step) = unsupported {
        return Err(not_on_the_card(&format!(
            "apply the sampling step {step}, which response formats need"
        )));
    }
    let max_tokens = request
        .max_response_tokens
        .ok_or_else(|| ServeError::Bound {
            field: "max_tokens",
            reason: "a model on an NPU card needs a token limit".to_string(),
        })?;
    let temperature = if sampler.greedy {
        0.0
    } else {
        sampler.temperature.ok_or_else(|| ServeError::Bound {
            field: "temperature",
            reason: "a sampled answer on an NPU card needs a temperature".to_string(),
        })?
    };
    let top_k = match sampler.top_k {
        Some(top_k) => Some(u32::try_from(top_k).map_err(|_| ServeError::Bound {
            field: "top_k",
            reason: format!("{top_k} is not a token count"),
        })?),
        None => None,
    };
    let (messages, tool_definitions) = match tools {
        Some(tools) => (
            tools
                .messages
                .iter()
                .map(|message| message.to_string())
                .collect(),
            tools.tools.iter().map(|tool| tool.to_string()).collect(),
        ),
        None => {
            // A vision-language model reads each message as text and image parts (CVL-3).
            let message = |role: &str, content: &str| match frame {
                Some(_) => vision_message(role, content),
                None => chat_message(role, content),
            };
            let mut messages = Vec::with_capacity(request.history.len() + 2);
            if let Some(system) = &request.system_prompt {
                messages.push(message("system", system));
            }
            for Message::Message { role, content } in &request.history {
                messages.push(message(role_name(role), content));
            }
            messages.push(message("user", &request.user_message));
            (messages, Vec::new())
        }
    };
    let template_settings: BTreeMap<String, bool> = request
        .template_variables
        .iter()
        .flatten()
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    let settings = GenerationSettings {
        max_tokens: max_tokens.get(),
        temperature,
        top_p: sampler.top_p,
        top_k,
        seed: (!sampler.greedy).then_some(sampler.seed),
    };
    settings.check().map_err(|reason| ServeError::Bound {
        field: "model",
        reason,
    })?;
    Ok((
        ToWorker::Generate {
            owner: request.owner.clone(),
            messages,
            template_settings,
            tools: tool_definitions,
            settings,
        },
        frames,
    ))
}

/// A message whose content is split at each medium's marker into text and image parts, in the
/// order the media were given (specs/0096 CVL-3).
fn vision_message(role: &str, content: &str) -> String {
    let mut parts = Vec::new();
    for (index, text) in content.split(Tokenizer::media_marker()).enumerate() {
        if index > 0 {
            parts.push(serde_json::json!({ "type": "image" }));
        }
        if !text.is_empty() {
            parts.push(serde_json::json!({ "type": "text", "text": text }));
        }
    }
    serde_json::json!({ "role": role, "content": parts }).to_string()
}

/// Each image resized to the model's frame (CVL-3); audio is refused (CVL-4).
fn card_frames(media: &[MediaItem], frame: Frame) -> Result<Vec<Vec<u8>>, ServeError> {
    media
        .iter()
        .map(|item| match &item.kind {
            MediaKind::Image { width, height, rgb } => {
                let image = anet_media::DecodedImage {
                    width: *width,
                    height: *height,
                    rgb: rgb.clone(),
                };
                anet_media::resize_rgb(&image, frame.width, frame.height)
                    .map(|resized| resized.rgb)
                    .map_err(|error| ServeError::Bound {
                        field: "messages",
                        reason: error.to_string(),
                    })
            }
            MediaKind::Audio { .. } => Err(not_on_the_card("read audio")),
        })
        .collect()
}

/// specs/0095 CTC-3: the card's answer in the engine's tool answer format, so the API checks it
/// against the request's tools as it checks a GGUF model's.
fn tool_answer_text(content: &str, calls: &[GeneratedCall]) -> Result<String, ElsewhereError> {
    let answer = if calls.is_empty() {
        serde_json::json!({ "response": content })
    } else {
        let mut parsed = Vec::with_capacity(calls.len());
        for call in calls {
            let arguments: serde_json::Value =
                serde_json::from_str(&call.arguments).map_err(|error| {
                    failed(format!(
                        "returned arguments for {:?} that are not JSON: {error}",
                        call.name
                    ))
                })?;
            parsed.push(serde_json::json!({ "name": call.name, "arguments": arguments }));
        }
        serde_json::json!({ "tool_calls": parsed })
    };
    Ok(answer.to_string())
}

impl CardChatModel {
    fn answer(
        &self,
        request: CompletionRequest,
        tools: Option<TemplateTools>,
    ) -> Result<RunningCompletion, ServeError> {
        let (message, frames) = generate_message(&request, tools.as_ref(), self.frame)?;
        let (started_sender, started) = tokio::sync::oneshot::channel();
        let (tokens, stream) = tokio::sync::mpsc::unbounded_channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let answer = Answer {
            worker: Arc::clone(&self.worker),
            reload: Arc::clone(&self.reload),
            message,
            frames,
            with_tools: tools.is_some(),
            started: Some(started_sender),
            tokens,
            stopped: Arc::clone(&stopped),
        };
        std::thread::Builder::new()
            .name("anet-serve card answer".to_string())
            .spawn(move || answer.run())
            .map_err(|error| {
                ServeError::Engine(format!("the card answer could not start: {error}"))
            })?;
        Ok(RunningCompletion {
            completion: Completion {
                started,
                stream: TokenStreamAsync::new(stream),
            },
            stop: Box::new(move || stopped.store(true, Ordering::SeqCst)),
            failure: None,
        })
    }
}

impl ChatModel for CardChatModel {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        self.answer(request, None)
    }

    fn complete_with_tools(
        &self,
        request: CompletionRequest,
        tools: TemplateTools,
    ) -> Result<RunningCompletion, ServeError> {
        self.answer(request, Some(tools))
    }

    fn count(&self, _request: CompletionRequest) -> Result<usize, ServeError> {
        Err(not_on_the_card(
            "count a prompt's tokens without answering it",
        ))
    }

    /// The worker continues a conversation only for the owner of the answer before it (CCR-4), and
    /// a forgotten owner asks nothing more, so nothing of theirs is left to drop.
    fn forget_owner(&self, _owner: &str) -> Result<(), ServeError> {
        Ok(())
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        let mut worker = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        if worker.is_none() {
            *worker = Some((self.reload)().map_err(card_error)?);
        }
        Ok(())
    }
}

/// One answer, run on its own thread while the worker is held.
struct Answer {
    worker: Arc<Mutex<Option<CardWorker>>>,
    reload: Arc<dyn Fn() -> Result<CardWorker, ElsewhereError> + Send + Sync>,
    message: ToWorker,
    /// One frame per image, for a vision-language model.
    frames: Vec<Vec<u8>>,
    /// With tools the answer goes back whole in the engine's tool answer format (CTC-3).
    with_tools: bool,
    started: Option<tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>>,
    tokens: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    /// Set when the caller stops listening: the card finishes the answer, which is bounded by its
    /// token limit, and nothing more is sent.
    stopped: Arc<AtomicBool>,
}

impl Answer {
    fn run(mut self) {
        let held = Arc::clone(&self.worker);
        let mut slot = held.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            match (self.reload)() {
                Ok(worker) => *slot = Some(worker),
                Err(error) => {
                    self.fail(error.to_string());
                    return;
                }
            }
        }
        let Some(worker) = slot.as_mut() else {
            return;
        };
        if let Err(error) = self.converse(worker) {
            // CCR-6: a worker that failed is not asked again; the next request loads the model anew.
            *slot = None;
            self.fail(error.to_string());
        }
    }

    fn converse(&mut self, worker: &mut CardWorker) -> Result<(), ElsewhereError> {
        let request = worker.send(&self.message, std::mem::take(&mut self.frames), &[])?;
        let mut text = String::new();
        // The API counts the answer's tokens by the tokens it is handed.
        let mut tokens_sent: u32 = 0;
        loop {
            let (reply, _) = worker.receive(request)?;
            match reply {
                FromWorker::Prompted {
                    prompt_tokens,
                    cached_tokens,
                } => {
                    if let Some(started) = self.started.take() {
                        // The caller may have gone; the answer still completes on the card.
                        let _ = started.send(Ok(CompletionStart {
                            prompt_tokens,
                            cached_tokens,
                        }));
                    }
                }
                FromWorker::Piece { text: piece } => {
                    text.push_str(&piece);
                    if !self.with_tools {
                        self.send_token(piece, &mut tokens_sent);
                    }
                }
                FromWorker::Generated {
                    end,
                    pieces,
                    tool_calls,
                } => {
                    // A capped answer is handed on as written, which the API reports as cut at its
                    // limit; a finished one with tools in the engine's tool answer format.
                    let text = if self.with_tools && end != GenerationEnd::MaxTokens {
                        tool_answer_text(&text, &tool_calls)?
                    } else {
                        text
                    };
                    if self.with_tools {
                        self.send_token(text.clone(), &mut tokens_sent);
                    }
                    while tokens_sent < pieces {
                        self.send_token(String::new(), &mut tokens_sent);
                    }
                    let _ = self.tokens.send(WriteOutput::Done(text));
                    return Ok(());
                }
                FromWorker::Refused { code, message } => {
                    let refusal =
                        RequestError::Failed(format!("the NPU card refused ({code}): {message}"));
                    match self.started.take() {
                        Some(started) => {
                            let _ = started.send(Err(refusal));
                        }
                        None => {
                            let _ = self.tokens.send(WriteOutput::Failed(
                                GenerationFailure::Interrupted(refusal.to_string()),
                            ));
                        }
                    }
                    return Ok(());
                }
                FromWorker::Failed { message } => {
                    return Err(failed(format!("failed: {message}")));
                }
                other => {
                    return Err(failed(format!(
                        "answered a generation with {}",
                        super::describe(&other)
                    )));
                }
            }
        }
    }

    fn send_token(&self, text: String, tokens_sent: &mut u32) {
        *tokens_sent = tokens_sent.saturating_add(1);
        if !self.stopped.load(Ordering::SeqCst) {
            let _ = self.tokens.send(WriteOutput::Token(text));
        }
    }

    /// The answer ends with the worker named: before it started, as a failed start; after, as an
    /// interrupted answer.
    fn fail(&mut self, message: String) {
        match self.started.take() {
            Some(started) => {
                let _ = started.send(Err(RequestError::Failed(message)));
            }
            None => {
                let _ = self
                    .tokens
                    .send(WriteOutput::Failed(GenerationFailure::Interrupted(message)));
            }
        }
    }
}
