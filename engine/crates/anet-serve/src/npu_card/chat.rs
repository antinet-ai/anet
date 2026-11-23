//! Language models on the NPU card behind anet's chat routes (specs/0094): a chat model whose
//! answers come from a card worker holding the model. The worker serves one answer at a time; each
//! answer runs on a thread of its own, which hands the engine the prompt's counts once the worker
//! reports them and then each piece of text. What the card cannot do (a grammar, media, a count
//! without generating) is refused before the worker is asked.

use super::chat_request::{generate_message, not_on_the_card, tool_answer_text};
use super::{CardWorker, CardWorkers, failed};
use crate::engine::{ChatModel, RunningCompletion, TemplateTools};
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::MemoryReservation;
use anet_explain::chat::{Completion, CompletionRequest, CompletionStart, TokenStreamAsync};
use anet_explain::errors::{GenerationFailure, RequestError};
use anet_explain::llm::WriteOutput;
use anet_npu_card::protocol::{Frame, FromWorker, GenerationEnd, LanguageKind, ToWorker};
use anet_trust::{ModelStore, Sha256Digest};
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
        let (worker, kind) = start_language_worker(&source).map_err(card_error)?;
        let frame = match kind {
            LanguageKind::Text => None,
            LanguageKind::Vision { frame } => Some(frame),
            LanguageKind::Speech => {
                return Err(ServeError::Engine(
                    "the model is a speech-to-text model, which answers transcriptions, not chat; sign it with the role transcription".to_string(),
                ));
            }
        };
        let reload_source = Arc::clone(&source);
        // A worker started again must load the same kind of model at the same frame.
        let reload = Arc::new(move || {
            let (worker, reloaded) = start_language_worker(&reload_source)?;
            if reloaded != kind {
                return Err(failed(format!(
                    "loaded the model again as {reloaded:?} instead of {kind:?}"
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

pub(super) fn start_language_worker(
    source: &CardModelSource,
) -> Result<(CardWorker, LanguageKind), ElsewhereError> {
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
    let kind = worker.load_language(&entry)?;
    Ok((worker, kind))
}

/// A refusal by the card worker (no card, the wrong card) is the machine's state, answered 503;
/// a failure of the worker is the engine's.
pub(crate) fn card_error(error: ElsewhereError) -> ServeError {
    match error {
        ElsewhereError::Refused { code, message } => ServeError::CardRefused { code, message },
        ElsewhereError::Failed(message) => ServeError::Engine(message),
    }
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
