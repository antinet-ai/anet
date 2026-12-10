//! What the engine thread does with each request and each step
//! (specs/0063, SCH-1 to SCH-12, REP-1 and PCH-1 to PCH-8).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use anet_engine::{
    DraftTuner, NewRequest, RequestClass, RequestId, Scheduler, SchedulerSettings, SubmitError,
};
use tracing::error;

use crate::chat::{request_messages, CompletionRequest, Message, Role};
use crate::context_shift::shifted_messages;
use crate::engine_loop::{Command, EngineSettings, EngineStats};
use crate::engine_request::{ActiveRequest, CacheUse};
use crate::errors::{EngineRequestError, InitWorkerError, Refusal, SharedStepError};
use crate::llm::Model;
use crate::prefix_store::PrefixStore;
use crate::reasoning_split::{split_earlier_answer, ReasoningFormat, ReasoningReader};
use crate::shared_steps::SharedStepContext;
use crate::template::{select_template, ChatTemplate, ChatTemplateContext};
use crate::token_selection::{ThinkingGate, ThinkingMarkers};
use crate::tokenizer::{Tokenizer, TokenizerChunk, TokenizerChunks};

const THINKING_TEMPLATE_VARIABLE: &str = "enable_thinking";

/// The tokens a step may draft ahead. A refused draft is cut out of the
/// model's memory again; a model with recurrent layers can be cut back only
/// as far as the runtime kept snapshots of their state, and one with none
/// drafts nothing (specs/0120, LCS-16; specs/0146, BDS-10).
fn draft_limit(has_recurrent_layers: bool, rollback_tokens: u32, max_draft_tokens: u32) -> u32 {
    if has_recurrent_layers {
        max_draft_tokens.min(rollback_tokens)
    } else {
        max_draft_tokens
    }
}

#[path = "engine_steps.rs"]
mod steps;

/// A request the scheduler took, with what its answer is read with.
struct AcceptedRequest {
    prompt: TokenizerChunks,
    answer_token_limit: u32,
    token_selector: crate::token_selection::TokenSelector,
    reasoning: ReasoningReader,
    shared_head_end: Option<u32>,
}

pub(crate) struct EngineThread<'model> {
    context: SharedStepContext<'model>,
    scheduler: Scheduler,
    active: HashMap<RequestId, ActiveRequest>,
    /// The requests handed to a grammar thread and not back yet. Such a
    /// request is in neither `active` nor the scheduler, so a cancel finds
    /// it here (specs/0120, LCS-17).
    compiling_grammar: HashSet<RequestId>,
    prefix_store: PrefixStore,
    tokenizer: Tokenizer<'model>,
    chat_template: ChatTemplate,
    thinking_markers: Option<ThinkingMarkers>,
    reasoning_format: Option<ReasoningFormat>,
    started_at: Instant,
    /// The model again, to hand to a thread that compiles a grammar, and
    /// the engine's own queue, where that thread puts the request back.
    shared_model: Arc<Model>,
    commands: Sender<Command>,
    draft_tuner: DraftTuner,
    stats: EngineStats,
}

impl<'model> EngineThread<'model> {
    pub(crate) fn new(
        shared_model: &'model Arc<Model>,
        settings: &EngineSettings,
        commands: Sender<Command>,
        parked: Option<PrefixStore>,
    ) -> Result<Self, InitWorkerError> {
        let model: &'model Model = shared_model;
        let chat_template = select_template(&model.language_model)?;
        let shape = model.shape();
        let has_recurrent_layers = (0..shape.n_layer).any(|layer| shape.is_recurrent(layer));
        let running_sequences = settings.sequence_count.get();
        let context = SharedStepContext::with_rollback(
            model,
            settings.context_cells,
            settings.sequence_count,
            settings.max_draft_tokens,
        )?;
        let prefix_store = match parked {
            Some(parked) => parked,
            None => PrefixStore::new(model, settings.prefix_store_bytes, settings.stored_prefixes)?,
        };
        let scheduler = Scheduler::new(SchedulerSettings {
            sequence_count: running_sequences,
            context_cells: context.context_cells(),
            max_waiting: settings.max_waiting,
            waiting_limit: settings.waiting_limit,
            output_reserve_cells: settings.output_reserve_cells,
            prompt_chunk_beside_answers: settings.prompt_chunk_beside_answers,
            prompt_chunk_without_answers: context.micro_batch_tokens(),
            max_draft_tokens: draft_limit(
                has_recurrent_layers,
                context.rollback_tokens(),
                settings.max_draft_tokens,
            ),
        });
        let thinking_markers = ThinkingMarkers::of(&model.language_model)
            .map_err(|error| InitWorkerError::ThinkingMarkers(error.to_string()))?;
        let reasoning_format = ReasoningFormat::of(
            &model.language_model,
            chat_template.source(),
            thinking_markers,
        )
        .map_err(|error| InitWorkerError::ThinkingMarkers(error.to_string()))?;
        Ok(Self {
            context,
            scheduler,
            active: HashMap::new(),
            compiling_grammar: HashSet::new(),
            prefix_store,
            tokenizer: Tokenizer::new(&model.language_model)
                .with_projector(model.projector_context()),
            chat_template,
            thinking_markers,
            reasoning_format,
            started_at: Instant::now(),
            shared_model: Arc::clone(shared_model),
            commands,
            draft_tuner: DraftTuner::new(),
            stats: EngineStats::default(),
        })
    }

    /// The stored prefixes, ready to wait for the model's next load
    /// (specs/0143, PRK-1). Requests still running end with the engine.
    pub(crate) fn into_prefix_store(self) -> PrefixStore {
        let mut prefix_store = self.prefix_store;
        prefix_store.prepare_to_park();
        prefix_store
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
                    // Only a grammar thread sends a request with its
                    // grammar ready; one cancelled meanwhile is dropped
                    // here, which closes its caller's channels.
                    if !self.compiling_grammar.remove(&id) {
                        return;
                    }
                    command
                } else {
                    match self.compile_grammar_elsewhere(command) {
                        Some(command_to_handle_here) => command_to_handle_here,
                        None => {
                            self.compiling_grammar.insert(id);
                            return;
                        }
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
                    Ok(AcceptedRequest {
                        prompt,
                        answer_token_limit,
                        token_selector,
                        reasoning,
                        shared_head_end,
                    }) => {
                        self.active.insert(
                            id,
                            ActiveRequest::new(
                                CacheUse {
                                    owner,
                                    reads_from_cache,
                                    shared_head_end,
                                },
                                prompt,
                                answer_token_limit,
                                token_selector,
                                reasoning,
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
            Command::Tokens { request, reply } => {
                let tokens = self
                    .render(&request, false)
                    .map(|prompt| prompt.token_ids())
                    .map_err(EngineRequestError::into_request_error);
                let _ = reply.send(tokens);
            }
            Command::Stats(reply) => {
                // The asker may have stopped waiting.
                let _ = reply.send(EngineStats {
                    stored_prefixes: self.prefix_store.entry_count() as u64,
                    stored_prefix_bytes: self.prefix_store.held_bytes(),
                    spare_prefix_bytes: self.prefix_store.spare_bytes(),
                    ..self.stats
                });
            }
            Command::Cancel(id) => {
                self.compiling_grammar.remove(&id);
                self.drop_request(id);
            }
            Command::CancelEvery => {
                self.compiling_grammar.clear();
                let ids: Vec<RequestId> = self.active.keys().copied().collect();
                for id in ids {
                    self.drop_request(id);
                }
            }
            Command::ForgetOwner(owner) => {
                self.prefix_store.forget_owner(&owner);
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
    ) -> Result<AcceptedRequest, EngineRequestError> {
        let prompt = self.render(&request, true)?;
        let prompt_tokens = prompt.n_tokens() as u32;
        let prompt_cells = prompt.n_cells() as u32;
        let shared_head_end = if self.prefix_store.stores_shared_heads()
            && !request.fresh_context
            && request.media.is_empty()
        {
            self.shared_head_end(&request, prompt_tokens)?
        } else {
            None
        };
        let thinking_disabled = request
            .template_variables
            .as_ref()
            .and_then(|variables| variables.get(THINKING_TEMPLATE_VARIABLE))
            == Some(&false);
        let empty_tail: &[anet_lm::token::LmToken] = &[];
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
        let has_grammar = request.sampler_config.grammar_source()?.is_some();
        let reasoning = ReasoningReader::for_prompt(
            language_model,
            self.reasoning_format,
            has_grammar,
            prompt_tail,
        );
        let cells_after_prompt = self.context.context_cells().saturating_sub(prompt_cells);
        let output_limit = request
            .max_response_tokens
            .map_or(cells_after_prompt, NonZeroU32::get);
        self.scheduler
            .submit(
                NewRequest {
                    id,
                    class,
                    prompt_tokens,
                    prompt_cells,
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
        Ok(AcceptedRequest {
            prompt,
            answer_token_limit: output_limit,
            token_selector,
            reasoning,
            shared_head_end,
        })
    }

    /// Where the rendered conversation stops being the same whatever the
    /// user message says: its system prompt, its history and the user
    /// turn's opening. Two probe messages that differ from their first
    /// character find it. `None` where nothing before the last prompt
    /// token is shared.
    fn shared_head_end(
        &self,
        request: &CompletionRequest,
        prompt_tokens: u32,
    ) -> Result<Option<u32>, EngineRequestError> {
        let probe = |user_message: &str| -> Result<Vec<Option<i32>>, EngineRequestError> {
            let probe_request = CompletionRequest {
                user_message: user_message.to_string(),
                ..request.clone()
            };
            Ok(self.render(&probe_request, false)?.token_ids())
        };
        let first = probe("A")?;
        let second = probe("B")?;
        let shared = first
            .iter()
            .zip(&second)
            .take_while(|(left, right)| left == right)
            .count() as u32;
        let head_end = shared.min(prompt_tokens.saturating_sub(1));
        Ok((head_end > 0).then_some(head_end))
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
            ChatTemplateContext::new(request.template_variables.clone().unwrap_or_default())
                .with_reasoning_effort(request.sampler_config.reasoning_effort());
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
            self.history_with_reasoning_apart(&request.history)?,
            request.user_message.clone(),
        );
        let prompt = render_messages(&messages)?;
        let context_cells = self.context.context_cells();
        if !shorten_to_fit || (prompt.n_cells() as u64) < u64::from(context_cells) {
            return Ok(prompt);
        }
        let shortened = shifted_messages(
            &messages,
            context_cells,
            !request.media.is_empty(),
            |messages| Ok(render_messages(messages)?.n_cells()),
        )?;
        Ok(render_messages(&shortened)?)
    }

    /// The history with each earlier answer whose content still holds the
    /// model's reasoning markup given as reasoning and content apart, as
    /// the chat template expects (specs/0139, RSN-8).
    fn history_with_reasoning_apart(
        &self,
        history: &[Message],
    ) -> Result<Vec<Message>, EngineRequestError> {
        let mut apart = Vec::with_capacity(history.len());
        for (index, message) in history.iter().enumerate() {
            if *message.role() != Role::Assistant || message.reasoning().is_some() {
                apart.push(message.clone());
                continue;
            }
            let split =
                split_earlier_answer(self.reasoning_format, message.content()).map_err(|_| {
                    EngineRequestError::Refused(Refusal::UnreadableReasoningInHistory {
                        message: u32::try_from(index).unwrap_or(u32::MAX),
                    })
                })?;
            apart.push(match split {
                Some((reasoning, content)) => Message::new_assistant_with_reasoning(
                    content,
                    (!reasoning.is_empty()).then_some(reasoning),
                ),
                None => message.clone(),
            });
        }
        Ok(apart)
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
}

#[cfg(test)]
mod tests {
    use super::draft_limit;

    #[test]
    fn a_model_whose_memory_cannot_be_cut_drafts_nothing() {
        assert_eq!(draft_limit(false, 0, 8), 8);
        assert_eq!(draft_limit(false, 0, 0), 0);
        assert_eq!(draft_limit(true, 0, 8), 0);
    }

    #[test]
    fn a_recurrent_model_drafts_as_far_as_its_snapshots_reach() {
        assert_eq!(draft_limit(true, 8, 8), 8);
        assert_eq!(draft_limit(true, 4, 8), 4);
        assert_eq!(draft_limit(true, 8, 0), 0);
    }
}
