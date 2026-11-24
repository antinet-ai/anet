//! Language models in a worker behind anet's chat routes (specs/0094, specs/0100): the NPU card
//! worker, or the Intel language worker, which speaks the same protocol. A chat model whose
//! answers come from a card worker holding the model. The worker serves one answer at a time; each
//! answer runs on a thread of its own, which hands the engine the prompt's counts once the worker
//! reports them and then each piece of text. What the card cannot do (a grammar, media, a count
//! without generating) is refused before the worker is asked.

use super::chat_request::{generate_message, not_on, tool_answer_text};
use super::{CardWorker, CardWorkers};
use crate::engine::{ChatModel, RunningCompletion, TemplateTools};
use crate::errors::ServeError;
use anet_decide::elsewhere::ElsewhereError;
use anet_explain::MemoryReservation;
use anet_explain::chat::{Completion, CompletionRequest, CompletionStart, TokenStreamAsync};
use anet_explain::errors::{GenerationFailure, RequestError};
use anet_explain::llm::WriteOutput;
use anet_trust::{ModelStore, Sha256Digest};
use anet_worker_protocol::{Frame, FromWorker, GenerationEnd, LanguageKind, ToWorker};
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
    /// Where the model runs, for refusals.
    host: &'static str,
    refuser: &'static str,
    takes_tools: bool,
    _reservation: MemoryReservation,
}

/// The worker a language model loads in.
#[derive(Clone)]
pub(crate) enum LanguageLauncher {
    Card(CardWorkers),
    /// The Intel worker, on the runtime device it is asked for, with the engine's thread budget
    /// (specs/0100 ILM-4).
    Intel {
        workers: crate::lm_worker::IntelWorkers,
        device: &'static str,
        threads: u32,
    },
}

impl LanguageLauncher {
    /// Where the model runs, as the chat routes name it in refusals.
    pub(crate) fn host(&self) -> &'static str {
        match self {
            Self::Card(_) => "an NPU card",
            Self::Intel { .. } => crate::lm_worker::INTEL_HOST,
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Card(_) => super::CARD_WORKER_LABEL,
            Self::Intel { .. } => crate::lm_worker::INTEL_WORKER_LABEL,
        }
    }

    /// Who a refusal of the model comes from.
    fn refuser(&self) -> &'static str {
        match self {
            Self::Card(_) => "The NPU card",
            Self::Intel { .. } => "The Intel language worker",
        }
    }

    /// The card's chat library reads tool calls in the model's own format (specs/0095); the Intel
    /// worker takes none yet (specs/0100 ILM-7).
    fn takes_tools(&self) -> bool {
        matches!(self, Self::Card(_))
    }
}

/// What a worker's language model is told about its model when it loads.
pub(crate) struct CardModelSource {
    pub(crate) runtime_digest: Sha256Digest,
    pub(crate) launcher: LanguageLauncher,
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
        let host = source.launcher.host();
        let refuser = source.launcher.refuser();
        let takes_tools = source.launcher.takes_tools();
        let label = source.launcher.label();
        let source = Arc::new(source);
        let (worker, kind) =
            start_language_worker(&source).map_err(|error| worker_error(refuser, error))?;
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
                return Err(ElsewhereError::Failed(format!(
                    "{label} loaded the model again as {reloaded:?} instead of {kind:?}"
                )));
            }
            Ok(worker)
        });
        Ok(Self {
            worker: Arc::new(Mutex::new(Some(worker))),
            reload,
            runtime_digest,
            frame,
            host,
            refuser,
            takes_tools,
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
        .map_err(|error| {
            ElsewhereError::Failed(format!(
                "{} cannot be handed the model: {error}",
                source.launcher.label()
            ))
        })?;
    let entry = bundle.entry_name().to_string();
    match &source.launcher {
        LanguageLauncher::Card(workers) => {
            let (mut worker, _started) =
                CardWorker::start(workers.launch(), bundle, source.memory_bytes)?;
            let kind = worker.load_language(&entry)?;
            Ok((worker, kind))
        }
        LanguageLauncher::Intel {
            workers,
            device,
            threads,
        } => {
            let (mut worker, _started) =
                CardWorker::start(workers.launch(*threads), bundle, source.memory_bytes)?;
            let kind = worker.load_language_files(&entry, device, *threads)?;
            Ok((worker, kind))
        }
    }
}

/// A refusal by the card worker (no card, the wrong card) is the machine's state, answered 503;
/// a failure of the worker is the engine's.
pub(crate) fn card_error(error: ElsewhereError) -> ServeError {
    worker_error("The NPU card", error)
}

/// A worker's refusal is the machine's state, answered 503; its failure is the engine's.
pub(crate) fn worker_error(refuser: &'static str, error: ElsewhereError) -> ServeError {
    match error {
        ElsewhereError::Refused { code, message } => ServeError::CardRefused {
            refuser,
            code,
            message,
        },
        ElsewhereError::Failed(message) => ServeError::Engine(message),
    }
}

impl CardChatModel {
    fn answer(
        &self,
        request: CompletionRequest,
        tools: Option<TemplateTools>,
    ) -> Result<RunningCompletion, ServeError> {
        if tools.is_some() && !self.takes_tools {
            return Err(not_on(self.host, "call tools"));
        }
        let (message, frames) = generate_message(&request, tools.as_ref(), self.frame, self.host)?;
        let (started_sender, started) = tokio::sync::oneshot::channel();
        let (tokens, stream) = tokio::sync::mpsc::unbounded_channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let answer = Answer {
            worker: Arc::clone(&self.worker),
            reload: Arc::clone(&self.reload),
            message,
            frames,
            with_tools: tools.is_some(),
            refuser: self.refuser,
            started: Some(started_sender),
            tokens,
            stopped: Arc::clone(&stopped),
        };
        std::thread::Builder::new()
            .name("anet-serve worker answer".to_string())
            .spawn(move || answer.run())
            .map_err(|error| {
                ServeError::Engine(format!("the worker's answer could not start: {error}"))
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
        Err(not_on(
            self.host,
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
            *worker = Some((self.reload)().map_err(|error| worker_error(self.refuser, error))?);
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
    /// Who a refusal mid-answer comes from.
    refuser: &'static str,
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
                    let refusal = RequestError::Failed(format!(
                        "{} refused ({code}): {message}",
                        self.refuser
                    ));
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
                    return Err(worker.failed(format!("failed: {message}")));
                }
                other => {
                    return Err(worker.failed(format!(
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
