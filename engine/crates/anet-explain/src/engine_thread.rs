//! What the engine thread does with each request and each step
//! (specs/0063, SCH-1 to SCH-12, REP-1 and PCH-1 to PCH-8).

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use anet_engine::{
    EndReason, EntryOutcome, NewRequest, PlannedWork, PrefixCache, RequestClass, RequestId,
    Scheduler, SchedulerSettings, StepPlan, SubmitError,
};
use tracing::{debug, error, info};

use crate::chat::{request_messages, CompletionRequest, Message};
use crate::context_shift::shifted_messages;
use crate::engine_keeper::EngineKeeper;
use crate::engine_loop::{Command, EngineSettings};
use crate::engine_request::{ActiveRequest, PositionKey, PromptPiece};
use crate::errors::{
    EngineRequestError, GenerationFailure, InitWorkerError, Refusal, SharedStepError,
};
use crate::llm::Model;
use crate::shared_steps::{LogitsRow, SharedStepContext, StepEntry};
use crate::template::{select_template, ChatTemplate, ChatTemplateContext};
use crate::token_selection::{ThinkingGate, ThinkingMarkers};
use crate::tokenizer::{Tokenizer, TokenizerChunk, TokenizerChunks};

const THINKING_TEMPLATE_VARIABLE: &str = "enable_thinking";

pub(crate) struct EngineThread<'model> {
    context: SharedStepContext<'model>,
    scheduler: Scheduler,
    active: HashMap<RequestId, ActiveRequest>,
    prefix_cache: PrefixCache<PositionKey>,
    tokenizer: Tokenizer<'model>,
    chat_template: ChatTemplate,
    thinking_markers: Option<ThinkingMarkers>,
    started_at: Instant,
    /// The model again, to hand to a thread that compiles a grammar, and
    /// the engine's own queue, where that thread puts the request back.
    shared_model: Arc<Model>,
    commands: Sender<Command>,
}

impl<'model> EngineThread<'model> {
    pub(crate) fn new(
        shared_model: &'model Arc<Model>,
        settings: &EngineSettings,
        commands: Sender<Command>,
    ) -> Result<Self, InitWorkerError> {
        let model: &'model Model = shared_model;
        let chat_template = select_template(&model.language_model)?;
        // A model whose memory cannot be cut at a position (recurrent
        // layers) gets no parking sequences, so nothing is cached for it
        // and every prompt is read anew (PCH-5).
        let shape = model.shape();
        let memory_can_be_cut = !(0..shape.n_layer).any(|layer| shape.is_recurrent(layer));
        let parking_sequences = if memory_can_be_cut {
            settings.cached_sequences
        } else {
            0
        };
        let running_sequences = settings.sequence_count.get();
        let all_sequences = NonZeroU32::new(running_sequences + parking_sequences)
            .ok_or(InitWorkerError::ContextSizeZero)?;
        let context = SharedStepContext::new(model, settings.context_cells, all_sequences)?;
        let scheduler = Scheduler::new(SchedulerSettings {
            sequence_count: running_sequences,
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
            prefix_cache: PrefixCache::new(
                (running_sequences..running_sequences + parking_sequences).collect(),
            ),
            tokenizer: Tokenizer::new(&model.language_model)
                .with_projector(model.projector_context()),
            chat_template,
            thinking_markers,
            started_at: Instant::now(),
            shared_model: Arc::clone(shared_model),
            commands,
        })
    }

    pub(crate) fn handle(&mut self, command: Command) {
        match command {
            Command::Complete {
                id,
                request,
                class,
                grammar_is_ready,
                started_tx,
                output_tx,
            } => {
                let command = Command::Complete {
                    id,
                    request,
                    class,
                    grammar_is_ready: true,
                    started_tx,
                    output_tx,
                };
                let command = if grammar_is_ready {
                    command
                } else {
                    match self.compile_grammar_elsewhere(command) {
                        Some(command_to_handle_here) => command_to_handle_here,
                        None => return,
                    }
                };
                let Command::Complete {
                    id,
                    request,
                    class,
                    started_tx,
                    output_tx,
                    ..
                } = command
                else {
                    return;
                };
                let owner = request.owner.clone();
                let reads_from_cache = !request.fresh_context;
                match self.accept(id, *request, class) {
                    Ok((prompt, token_selector)) => {
                        self.active.insert(
                            id,
                            ActiveRequest::new(
                                owner,
                                reads_from_cache,
                                prompt,
                                token_selector,
                                started_tx,
                                output_tx,
                            ),
                        );
                    }
                    Err(error) => {
                        // The caller may have stopped waiting.
                        let _ = started_tx.send(Err(error.into_request_error()));
                    }
                }
            }
            Command::Count { request, reply } => {
                let counted = self
                    .render(&request, false)
                    .map(|prompt| prompt.n_tokens())
                    .map_err(EngineRequestError::into_request_error);
                let _ = reply.send(counted);
            }
            Command::Cancel(id) => self.drop_request(id),
            Command::CancelEvery => {
                let ids: Vec<RequestId> = self.active.keys().copied().collect();
                for id in ids {
                    self.drop_request(id);
                }
            }
            Command::ForgetOwner(owner) => {
                let evictions = self.prefix_cache.forget_owner(&owner);
                let mut first_error = None;
                self.keeper(&mut first_error).apply(&evictions);
                if let Some(error) = first_error {
                    self.fail_every_request(&error);
                }
            }
            Command::Shutdown => {}
        }
    }

    /// Hands a request whose grammar is not compiled yet to a thread that
    /// compiles it and puts the request back in the engine's queue, so
    /// the other requests keep their steps meanwhile (GRD-8). Returns the
    /// command when there is nothing to compile, or no thread for it.
    fn compile_grammar_elsewhere(&self, command: Command) -> Option<Command> {
        let Command::Complete { request, .. } = &command else {
            return Some(command);
        };
        let Ok(Some(source)) = request.sampler_config.grammar_source() else {
            return Some(command);
        };
        let already_compiled = self
            .shared_model
            .grammar_engine()
            .and_then(|grammars| grammars.is_compiled(source));
        if !matches!(already_compiled, Ok(false)) {
            return Some(command);
        }
        let source = source.clone();
        let model = Arc::clone(&self.shared_model);
        let commands = self.commands.clone();
        // The thread and the engine share one slot for the command: the
        // thread takes it when it starts, and the engine takes it back if
        // the thread could not be started.
        let handed_over = Arc::new(std::sync::Mutex::new(Some(command)));
        let for_the_thread = Arc::clone(&handed_over);
        let spawned = std::thread::Builder::new()
            .name("anet-engine grammar".to_string())
            .spawn(move || {
                let command = for_the_thread
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                // A grammar that does not compile is reported by the
                // engine thread when it builds the request's selector.
                let _ = model
                    .grammar_engine()
                    .and_then(|grammars| grammars.constraint(&source));
                if let Some(command) = command {
                    // The engine may have shut down meanwhile.
                    let _ = commands.send(command);
                }
            });
        match spawned {
            Ok(_) => None,
            Err(_) => handed_over
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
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
        let prompt = self.render(&request, true)?;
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
            .to_token_selector(self.context.model(), thinking_gate)?;
        let cells_after_prompt = self.context.context_cells().saturating_sub(prompt_tokens);
        let output_limit = request
            .max_response_tokens
            .map_or(cells_after_prompt, NonZeroU32::get);
        self.scheduler
            .submit(
                NewRequest {
                    id,
                    class,
                    prompt_tokens,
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

    /// The request's conversation as the model reads it. A completion
    /// shortens one that would not leave room for one answer token
    /// (specs/0052); a count reports the conversation as it was sent.
    fn render(
        &self,
        request: &CompletionRequest,
        shorten_to_fit: bool,
    ) -> Result<TokenizerChunks, EngineRequestError> {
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
        if !shorten_to_fit || (prompt.n_tokens() as u64) < u64::from(context_cells) {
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

    fn keeper<'a>(
        &'a mut self,
        first_error: &'a mut Option<SharedStepError>,
    ) -> EngineKeeper<'a, 'model> {
        EngineKeeper {
            context: &mut self.context,
            prefix_cache: &mut self.prefix_cache,
            active: &mut self.active,
            first_error,
        }
    }

    /// Plans and runs one step. Returns whether there was anything to do.
    pub(crate) fn step(&mut self) -> bool {
        let now = self.started_at.elapsed();
        let mut keeper_error = None;
        let plan = {
            let mut keeper = EngineKeeper {
                context: &mut self.context,
                prefix_cache: &mut self.prefix_cache,
                active: &mut self.active,
                first_error: &mut keeper_error,
            };
            self.scheduler.plan_step(now, &mut keeper)
        };
        if let Some(error) = keeper_error {
            self.fail_every_request(&error);
            return true;
        }
        let Some(plan) = plan else {
            return false;
        };
        if let Err(error) = self.run_plan(&plan) {
            self.fail_every_request(&error);
        }
        true
    }

    fn run_plan(&mut self, plan: &StepPlan) -> Result<(), SharedStepError> {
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
                PlannedWork::ReadPrompt { tokens } => {
                    match request.piece_at(entry.first_position, tokens) {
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
                                entry.first_position + read == request.positions_to_read();
                            outcomes
                                .push((entry.request, EntryOutcome::PromptRead { tokens: read }));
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
                                index: entry.first_position,
                            });
                        }
                    }
                }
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

        // The logits of this step are used before anything else touches
        // the context: a request that ends here may be parked by the
        // scheduler's record below, which changes cells, not logits.
        let mut keeper_error = None;
        let ended = {
            let mut keeper = EngineKeeper {
                context: &mut self.context,
                prefix_cache: &mut self.prefix_cache,
                active: &mut self.active,
                first_error: &mut keeper_error,
            };
            self.scheduler
                .record_step(plan, step_seconds, &outcomes, &mut keeper)
        };
        if let Some(error) = keeper_error {
            return Err(error);
        }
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
        request.report_started();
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
            let mut keeper_error = None;
            {
                let mut keeper = EngineKeeper {
                    context: &mut self.context,
                    prefix_cache: &mut self.prefix_cache,
                    active: &mut self.active,
                    first_error: &mut keeper_error,
                };
                self.scheduler.end_request(id, &mut keeper);
            }
            if let Some(request) = self.active.remove(&id) {
                request.finish(false);
            }
            if let Some(error) = keeper_error {
                self.fail_every_request(&error);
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
