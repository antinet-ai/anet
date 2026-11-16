//! The engine thread of one loaded chat model (specs/0063, SCH-1 to SCH-12
//! and REP-1). It owns the model's context, plans each step with the
//! scheduler, runs it, and chooses every request's next token from the
//! step's logits. Requests reach it over a channel and get their tokens
//! back over one each.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anet_engine::{
    EndReason, EntryOutcome, NewRequest, PlannedWork, RequestId, Scheduler, SchedulerSettings,
    StepPlan, SubmitError,
};
use tracing::{debug, error, info};

pub use anet_engine::RequestClass;

use crate::chat::{request_messages, Completion, CompletionRequest, Message, TokenStreamAsync};
use crate::context_shift::shifted_messages;
use crate::engine_request::{ActiveRequest, PromptPiece};
use crate::errors::{
    EngineRequestError, GenerationFailure, InitWorkerError, Refusal, RequestError, SharedStepError,
};
use crate::llm::{Model, WriteOutput};
use crate::shared_steps::{LogitsRow, SharedStepContext, StepEntry};
use crate::template::{select_template, ChatTemplate, ChatTemplateContext};
use crate::token_selection::{ThinkingGate, ThinkingMarkers};
use crate::tokenizer::{Tokenizer, TokenizerChunk, TokenizerChunks};

const THINKING_TEMPLATE_VARIABLE: &str = "enable_thinking";

#[derive(Debug, Clone)]
pub struct EngineSettings {
    pub context_cells: u32,
    pub sequence_count: NonZeroU32,
    pub max_waiting: u32,
    pub waiting_limit: Duration,
    pub output_reserve_cells: u32,
    pub starting_prompt_chunk: u32,
}

/// A completion the engine has taken, and the number to cancel it by.
pub struct EngineCompletion {
    pub completion: Completion,
    pub request: RequestId,
}

enum Command {
    Complete {
        id: RequestId,
        request: Box<CompletionRequest>,
        class: RequestClass,
        started_tx:
            tokio::sync::oneshot::Sender<Result<crate::chat::CompletionStart, RequestError>>,
        output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    },
    Count {
        request: Box<CompletionRequest>,
        reply: tokio::sync::oneshot::Sender<Result<usize, RequestError>>,
    },
    Cancel(RequestId),
    Shutdown,
}

struct EngineShared {
    commands: Sender<Command>,
    next_request: AtomicU64,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Drop for EngineShared {
    fn drop(&mut self) {
        // The thread may already have ended.
        let _ = self.commands.send(Command::Shutdown);
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let panicked = thread.is_some_and(|thread| thread.join().is_err());
        if panicked {
            error!("The engine thread panicked");
        }
    }
}

/// The handle to a model's engine thread. The thread ends when the last
/// handle is dropped.
#[derive(Clone)]
pub struct ModelEngine {
    shared: Arc<EngineShared>,
}

impl ModelEngine {
    pub fn start(model: Arc<Model>, settings: EngineSettings) -> Result<Self, InitWorkerError> {
        let (commands, command_queue) = std::sync::mpsc::channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("anet-engine".to_string())
            .spawn(move || run_engine_thread(&model, &settings, &command_queue, &ready_tx))
            .map_err(InitWorkerError::Spawn)?;
        ready_rx.recv().map_err(|_| InitWorkerError::NoResponse)??;
        Ok(Self {
            shared: Arc::new(EngineShared {
                commands,
                next_request: AtomicU64::new(0),
                thread: Mutex::new(Some(thread)),
            }),
        })
    }

    pub fn complete(&self, request: CompletionRequest, class: RequestClass) -> EngineCompletion {
        let id = RequestId(self.shared.next_request.fetch_add(1, Ordering::SeqCst));
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output_rx) = tokio::sync::mpsc::unbounded_channel();
        // If the thread is gone the channels close, which the caller sees
        // as a worker that went away.
        let _ = self.shared.commands.send(Command::Complete {
            id,
            request: Box::new(request),
            class,
            started_tx,
            output_tx,
        });
        EngineCompletion {
            completion: Completion {
                started,
                stream: TokenStreamAsync::new(output_rx),
            },
            request: id,
        }
    }

    /// Ends a request within one step and frees its sequence (SCH-11).
    pub fn cancel(&self, request: RequestId) {
        let _ = self.shared.commands.send(Command::Cancel(request));
    }

    /// The tokens the model would read for `request`.
    pub fn count(
        &self,
        request: CompletionRequest,
    ) -> tokio::sync::oneshot::Receiver<Result<usize, RequestError>> {
        let (reply, reply_rx) = tokio::sync::oneshot::channel();
        let _ = self.shared.commands.send(Command::Count {
            request: Box::new(request),
            reply,
        });
        reply_rx
    }
}

fn run_engine_thread(
    model: &Model,
    settings: &EngineSettings,
    command_queue: &Receiver<Command>,
    ready_tx: &std::sync::mpsc::SyncSender<Result<(), InitWorkerError>>,
) {
    let mut engine = match EngineThread::new(model, settings) {
        Ok(engine) => engine,
        Err(error) => {
            let _ = ready_tx.send(Err(error));
            return;
        }
    };
    if ready_tx.send(Ok(())).is_err() {
        return;
    }
    let mut has_work = false;
    loop {
        let command = if has_work {
            match command_queue.try_recv() {
                Ok(command) => Some(command),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return,
            }
        } else {
            match command_queue.recv() {
                Ok(command) => Some(command),
                Err(_) => return,
            }
        };
        match command {
            Some(Command::Shutdown) => return,
            Some(command) => {
                engine.handle(command);
                has_work = true;
            }
            None => has_work = engine.step(),
        }
    }
}

struct EngineThread<'model> {
    context: SharedStepContext<'model>,
    scheduler: Scheduler,
    active: HashMap<RequestId, ActiveRequest>,
    tokenizer: Tokenizer<'model>,
    chat_template: ChatTemplate,
    thinking_markers: Option<ThinkingMarkers>,
    started_at: Instant,
}

impl<'model> EngineThread<'model> {
    fn new(model: &'model Model, settings: &EngineSettings) -> Result<Self, InitWorkerError> {
        let chat_template = select_template(&model.language_model)?;
        let context =
            SharedStepContext::new(model, settings.context_cells, settings.sequence_count)?;
        let scheduler = Scheduler::new(SchedulerSettings {
            sequence_count: settings.sequence_count.get(),
            context_cells: context.context_cells(),
            max_waiting: settings.max_waiting,
            waiting_limit: settings.waiting_limit,
            output_reserve_cells: settings.output_reserve_cells,
            starting_prompt_chunk: settings.starting_prompt_chunk,
        });
        let thinking_markers = ThinkingMarkers::of(&model.language_model)
            .map_err(|error| InitWorkerError::ThinkingMarkers(error.to_string()))?;
        Ok(Self {
            context,
            scheduler,
            active: HashMap::new(),
            tokenizer: Tokenizer::new(&model.language_model)
                .with_projector(model.projector_context()),
            chat_template,
            thinking_markers,
            started_at: Instant::now(),
        })
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Complete {
                id,
                request,
                class,
                started_tx,
                output_tx,
            } => match self.accept(id, *request, class) {
                Ok((prompt, token_selector)) => {
                    self.active.insert(
                        id,
                        ActiveRequest::new(prompt, token_selector, started_tx, output_tx),
                    );
                }
                Err(error) => {
                    // The caller may have stopped waiting.
                    let _ = started_tx.send(Err(error.into_request_error()));
                }
            },
            Command::Count { request, reply } => {
                let counted = self
                    .render(&request)
                    .map(|prompt| prompt.n_tokens())
                    .map_err(EngineRequestError::into_request_error);
                let _ = reply.send(counted);
            }
            Command::Cancel(id) => self.drop_request(id),
            Command::Shutdown => {}
        }
    }

    /// Renders a request, builds its token selector and gives it to the
    /// scheduler.
    fn accept(
        &mut self,
        id: RequestId,
        request: CompletionRequest,
        class: RequestClass,
    ) -> Result<(TokenizerChunks, crate::token_selection::TokenSelector), EngineRequestError> {
        let prompt = self.render(&request)?;
        let prompt_tokens = prompt.n_tokens() as u32;
        let thinking_disabled = request
            .template_variables
            .as_ref()
            .and_then(|variables| variables.get(THINKING_TEMPLATE_VARIABLE))
            == Some(&false);
        let empty_tail: &[llama_cpp_2::token::LlamaToken] = &[];
        let prompt_tail = prompt
            .iter()
            .last()
            .map_or(empty_tail, |chunk| match chunk {
                TokenizerChunk::Text(tokens, _) => tokens.as_slice(),
                TokenizerChunk::Media(..) => empty_tail,
            });
        let language_model = &self.context.model().language_model;
        let thinking_gate = ThinkingGate::for_prompt(
            language_model,
            self.thinking_markers,
            thinking_disabled,
            prompt_tail,
        );
        let token_selector = request
            .sampler_config
            .to_token_selector(language_model, thinking_gate)?;
        let cells_after_prompt = self.context.context_cells().saturating_sub(prompt_tokens);
        let output_limit = request
            .max_response_tokens
            .map_or(cells_after_prompt, NonZeroU32::get);
        self.scheduler
            .submit(
                NewRequest {
                    id,
                    class,
                    cached_prefix_tokens: 0,
                    uncached_prompt_tokens: prompt_tokens,
                    output_limit,
                },
                self.started_at.elapsed(),
            )
            .map_err(|error| match error {
                SubmitError::QueueFull { waiting } => EngineRequestError::QueueFull { waiting },
                SubmitError::NeverFits { needed, .. } => {
                    EngineRequestError::Refused(Refusal::ConversationTooLong {
                        tokens: needed.saturating_sub(1),
                        context: self.context.context_cells(),
                    })
                }
                other => EngineRequestError::Scheduler(other.to_string()),
            })?;
        Ok((prompt, token_selector))
    }

    /// The request's conversation as the model reads it, shortened where
    /// it would not leave room for one answer token (specs/0052).
    fn render(&self, request: &CompletionRequest) -> Result<TokenizerChunks, EngineRequestError> {
        let template_context =
            ChatTemplateContext::new(request.template_variables.clone().unwrap_or_default());
        let render_messages = |messages: &[Message]| {
            self.tokenizer.tokenize_conversation(
                &self.chat_template,
                messages,
                &template_context,
                &request.media,
            )
        };
        let messages = request_messages(
            request.system_prompt.clone(),
            request.history.clone(),
            request.user_message.clone(),
        );
        let prompt = render_messages(&messages)?;
        let context_cells = self.context.context_cells();
        if (prompt.n_tokens() as u64) < u64::from(context_cells) {
            return Ok(prompt);
        }
        let shortened = shifted_messages(
            &messages,
            context_cells,
            !request.media.is_empty(),
            |messages| Ok(render_messages(messages)?.n_tokens()),
        )?;
        Ok(render_messages(&shortened)?)
    }

    fn drop_request(&mut self, id: RequestId) {
        self.scheduler.cancel(id);
        self.active.remove(&id);
    }

    fn fail_request(&mut self, id: RequestId, error: &(dyn std::error::Error + 'static)) {
        error!(request = id.0, "The request failed: {error}");
        self.scheduler.cancel(id);
        if let Some(request) = self.active.remove(&id) {
            request.fail(error);
        }
    }

    fn fail_every_request(&mut self, error: &SharedStepError) {
        let ids: Vec<RequestId> = self.active.keys().copied().collect();
        for id in ids {
            self.fail_request(id, error);
        }
    }

    /// Plans and runs one step. Returns whether there was anything to do.
    fn step(&mut self) -> bool {
        let Some(plan) = self.scheduler.plan_step(self.started_at.elapsed()) else {
            return false;
        };
        if let Err(error) = self.run_plan(&plan) {
            self.fail_every_request(&error);
        }
        true
    }

    fn run_plan(&mut self, plan: &StepPlan) -> Result<(), SharedStepError> {
        for sequence in &plan.cleared_sequences {
            self.context.remove_from(*sequence, 0)?;
        }
        for suspended in &plan.suspended {
            info!(
                request = suspended.0,
                "Suspended the request to free context cells"
            );
        }
        for ended in &plan.ended {
            if let Some(request) = self.active.remove(&ended.request) {
                request.finish(ended.reason == EndReason::ContextFull);
            }
        }

        let mut outcomes = Vec::with_capacity(plan.entries.len());
        let mut batched: Vec<(RequestId, u32, u32, Vec<i32>, bool)> = Vec::new();
        for entry in &plan.entries {
            let Some(request) = self.active.get_mut(&entry.request) else {
                continue;
            };
            match entry.work {
                PlannedWork::ReadPrompt {
                    first_token_index,
                    tokens,
                } => match request.piece_at(first_token_index, tokens) {
                    Some(PromptPiece::Media(media)) => {
                        let position_after = self.context.read_media(
                            entry.sequence,
                            entry.first_position,
                            &media,
                        )?;
                        outcomes.push((
                            entry.request,
                            EntryOutcome::PromptRead {
                                tokens: position_after - entry.first_position,
                            },
                        ));
                    }
                    Some(PromptPiece::Tokens(piece_tokens)) => {
                        let read = piece_tokens.len() as u32;
                        let reaches_the_end =
                            first_token_index + read == request.positions_to_read();
                        outcomes.push((entry.request, EntryOutcome::PromptRead { tokens: read }));
                        batched.push((
                            entry.request,
                            entry.sequence,
                            entry.first_position,
                            piece_tokens,
                            reaches_the_end,
                        ));
                    }
                    None => {
                        return Err(SharedStepError::PromptIndexOutOfRange {
                            index: first_token_index,
                        });
                    }
                },
                PlannedWork::DecodeNext => {
                    let Some(chosen) = request.chosen_token.take() else {
                        continue;
                    };
                    request.record_decoded(chosen.token.0);
                    outcomes.push((entry.request, EntryOutcome::Decoded));
                    batched.push((
                        entry.request,
                        entry.sequence,
                        entry.first_position,
                        vec![chosen.token.0],
                        true,
                    ));
                }
            }
        }

        let step_entries: Vec<StepEntry<'_>> = batched
            .iter()
            .map(
                |(_, sequence, first_position, tokens, wants_logits)| StepEntry {
                    sequence: *sequence,
                    first_position: *first_position,
                    tokens,
                    wants_logits: *wants_logits,
                },
            )
            .collect();
        let step_started_at = Instant::now();
        let rows = if step_entries.is_empty() {
            Vec::new()
        } else {
            self.context.run_step(&step_entries)?
        };
        let step_seconds = step_started_at.elapsed().as_secs_f64();
        debug!(
            entries = step_entries.len(),
            seconds = step_seconds,
            "Step done"
        );

        let ended = self.scheduler.record_step(plan, step_seconds, &outcomes);
        for ended_request in &ended {
            if let Some(request) = self.active.remove(&ended_request.request) {
                request.finish(false);
            }
        }
        for ((id, ..), row) in batched.iter().zip(rows) {
            if let Some(row) = row {
                self.choose_next_token(*id, row);
            }
        }
        Ok(())
    }

    /// Chooses a request's next token from its logits of the step that
    /// just ran, before another step overwrites them, and sends its text.
    fn choose_next_token(&mut self, id: RequestId, row: LogitsRow) {
        let Some(request) = self.active.get_mut(&id) else {
            return;
        };
        request.report_started(0);
        if request.chosen_token.is_some() {
            // A resumed request already chose this token before it was
            // suspended.
            return;
        }
        let selected = match self.context.select_token(&mut request.token_selector, row) {
            Ok(selected) => selected,
            Err(error) => {
                self.fail_request(id, &error);
                return;
            }
        };
        let language_model = &self.context.model().language_model;
        if language_model.is_eog_token(selected.token) {
            if selected.withheld {
                self.fail_request(id, &GenerationFailure::AnswerEndedInsideThinking);
                return;
            }
            self.scheduler.cancel(id);
            if let Some(request) = self.active.remove(&id) {
                request.finish(false);
            }
            return;
        }
        match request.emit(language_model, selected) {
            Ok(true) => request.chosen_token = Some(selected),
            Ok(false) => self.drop_request(id),
            Err(error) => self.fail_request(id, &error),
        }
    }
}

#[cfg(test)]
#[path = "engine_loop_tests.rs"]
mod tests;
