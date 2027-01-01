//! What the engine thread does with each request and each step
//! (specs/0063, SCH-1 to SCH-12, REP-1 and PCH-1 to PCH-8).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use anet_engine::{
    AnswerEnding, DraftTuner, NewRequest, RequestClass, RequestId, Scheduler, SchedulerSettings,
    SubmitError, WindowLayers,
};
use anet_host::CompletionShare;
use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;
use serde_json::Value;
use tracing::{error, info};

use crate::call_reader::{CallReader, CallStart};
use crate::calls_in_thinking::{CallWords, CallsInThinking};
use crate::chat::{request_messages, CompletionRequest, Message, Role};
use crate::context_facts::ContextFacts;
use crate::context_shift::shifted_messages;
use crate::drafter_plan::DrafterSetting;
use crate::drafting_report::{DraftedTokens, LastDraftingReport};
use crate::effort_words::{EffortWords, GivenEffort};
use crate::engine_loop::{Command, EngineSettings, EngineStats};
use crate::engine_request::{ActiveRequest, AnswerClose, AnswerReaders, CacheUse};
use crate::errors::{
    EngineRequestError, InitWorkerError, Refusal, SelectTemplateError, SharedStepError,
    ToolCallError,
};
use crate::framed_thinking::{FramedThinking, ThinkingFormat, ThinkingKind};
use crate::llm::Model;
use crate::marked_thinking::{AskedOfThinking, MarkedThinking};
use crate::memory;
use crate::own_tool_format::{CallReading, OwnToolFormat};
use crate::prefix_store::PrefixStore;
use crate::prompt_tokens::PromptTokens;
use crate::reasoning_split::{
    split_earlier_answer, AnswerContent, ReasoningFormat, ReasoningReader,
};
use crate::refused_calls::{CallStarts, RefusedCalls};
use crate::sampler_config::AnswerPlace;
use crate::sampler_config::ReasoningEffort;
use crate::shared_steps::SharedStepContext;
use crate::template::{select_template, ChatTemplate, TemplateSettings};
use crate::template_clock::TemplateClock;
use crate::template_thinking::{leave_thinking_off, leaves_thinking_off};
use crate::text_prompt::VocabularyMarks;
use crate::token_selection::{ThinkingGate, ThinkingMarkers};
use crate::tokenizer::{Tokenizer, ToolConversationTokens};
use crate::tool_conversation::{
    role_of, MessageRole, ToolChoice, ToolConversation, CONTENT_KEY, REASONING_KEY,
};

const THINKING_TEMPLATE_VARIABLE: &str = "enable_thinking";

/// The tokens a step may draft ahead. A refused draft is cut out of the
/// model's memory again; where the runtime cannot cut tokens out, a sequence
/// is taken back only as far as the context kept earlier states, and not at
/// all where it kept none (specs/0120, LCS-16; specs/0146, BDS-10;
/// specs/0192, FAM-9).
fn draft_limit(cuts_tokens: bool, rollback_tokens: u32, max_draft_tokens: u32) -> u32 {
    if cuts_tokens {
        max_draft_tokens
    } else {
        max_draft_tokens.min(rollback_tokens)
    }
}

#[path = "conversation_rendering.rs"]
mod rendering;

#[path = "engine_steps.rs"]
mod steps;

#[path = "text_requests.rs"]
pub mod text_requests;

pub(crate) use rendering::{system_clock, WallClock};
use rendering::{text_without_opening, RenderedConversation, RenderingToAnswer};

/// A request the scheduler took, with what its answer is read with.
struct AcceptedRequest {
    prompt: PromptTokens,
    answer_token_limit: u32,
    token_selector: crate::token_selection::TokenSelector,
    reasoning: ReasoningReader,
    calls: Option<CallReader>,
    cache_use: CacheUse,
}

/// The loaded model's own tool format, and the tokens only its template may
/// write (specs/0170, TCL-1 and TCL-7).
struct LoadedToolFormat {
    format: OwnToolFormat,
    /// Whether the start of a call ends the model's thinking (specs/0190,
    /// THK-7).
    finds_calls_in_thinking: bool,
    marker_tokens: HashSet<LmToken>,
    /// Whether the model's own template thinks only where it is told to.
    leaves_thinking_off: bool,
}

impl LoadedToolFormat {
    fn of(
        model: &Model,
        chat_template: &ChatTemplate,
        thinking_markers: Option<ThinkingMarkers>,
    ) -> Result<Option<Self>, ToolCallError> {
        let Ok(Ok(template_text)) = model
            .language_model
            .chat_template(None)
            .map(|template| template.to_string())
        else {
            return Ok(None);
        };
        let Some(format) = OwnToolFormat::of(
            &template_text,
            chat_template.bos_token(),
            chat_template.eos_token(),
            Some(&model.language_model),
        ) else {
            return Ok(None);
        };
        let reasoning_markers: Vec<LmToken> = thinking_markers
            .map(|markers| vec![markers.open(), markers.close()])
            .unwrap_or_default();
        let marker_tokens = format.marker_tokens(&model.language_model, &reasoning_markers)?;
        Ok(Some(Self {
            finds_calls_in_thinking: format.finds_a_call_in_thinking(&model.language_model),
            format,
            marker_tokens,
            leaves_thinking_off: leaves_thinking_off(chat_template),
        }))
    }
}

/// The words that start a call, `None` where the format has none.
fn call_words(
    model: &LmModel,
    reading: &CallReading,
) -> Result<Option<Rc<CallWords>>, ToolCallError> {
    let words: Vec<String> = reading
        .text_ends_at
        .iter()
        .filter_map(|trigger| trigger.word.clone())
        .collect();
    Ok(CallWords::of(model, &words)?.map(Rc::new))
}

/// What is kept of a request while its grammar is compiled.
struct WaitingForItsGrammar {
    owner: String,
    owner_is_removed: bool,
}

pub(crate) struct EngineThread<'model> {
    context: SharedStepContext<'model>,
    scheduler: Scheduler,
    active: HashMap<RequestId, ActiveRequest>,
    /// Those of `active` that are text completions (specs/0172).
    completions: HashSet<RequestId>,
    /// The requests handed to a grammar thread and not back yet. Such a
    /// request is in neither `active` nor the scheduler, so a cancel finds
    /// it here (specs/0120, LCS-17).
    compiling_grammar: HashMap<RequestId, WaitingForItsGrammar>,
    prefix_store: PrefixStore,
    tokenizer: Tokenizer<'model>,
    /// `None` for a model that answers text completions only (specs/0172,
    /// FIM-23).
    chat_template: Option<ChatTemplate>,
    /// The infill marks of the vocabulary, each of which ends a completion.
    infill_marks: VocabularyMarks,
    completion_share: CompletionShare,
    thinking_markers: Option<ThinkingMarkers>,
    reasoning_format: Option<ReasoningFormat>,
    /// How the model marks its thinking, where that is a way of its own
    /// (specs/0190, THK-1).
    thinking_format: Option<ThinkingFormat>,
    /// The marks of a model that thinks in channel messages, by which its
    /// thinking is ended (specs/0190, THK-10).
    channel_marks: Option<ThinkingFormat>,
    /// The effort words of a template that reads one.
    effort_words: Option<EffortWords>,
    tool_format: Option<LoadedToolFormat>,
    /// What starts a call in the model's format, which an answer without
    /// tools may not hold (specs/0170, TCL-16).
    call_starts: Option<Arc<CallStarts>>,
    started_at: Instant,
    /// The model again, to hand to a thread that compiles a grammar, and
    /// the engine's own queue, where that thread puts the request back.
    shared_model: Arc<Model>,
    commands: Sender<Command>,
    draft_tuner: DraftTuner,
    /// Whether anything is ever drafted: the site may draft nothing, and
    /// some models cannot take a refused draft back.
    drafts_answers: bool,
    drafting: LastDraftingReport,
    finished_drafts: DraftedTokens,
    stats: EngineStats,
    is_being_unloaded: bool,
    /// The requests a step found nobody reading. Their caller may have said
    /// just before that the answer is complete, so they are abandoned at
    /// the next step, once the commands sent until then are carried out
    /// (specs/0172, FIM-27).
    unread: Vec<RequestId>,
    /// The time each request is rendered with (specs/0176, RDO-6).
    wall_clock: WallClock,
}

impl<'model> EngineThread<'model> {
    pub(crate) fn new(
        shared_model: &'model Arc<Model>,
        settings: &EngineSettings,
        commands: Sender<Command>,
        parked: Option<PrefixStore>,
    ) -> Result<Self, InitWorkerError> {
        let model: &'model Model = shared_model;
        let chat_template = match select_template(&model.language_model) {
            Ok(template) => Some(template),
            Err(SelectTemplateError::ChatTemplate(anet_lm::ChatTemplateError::MissingTemplate)) => {
                None
            }
            Err(error) => return Err(error.into()),
        };
        let infill_marks = VocabularyMarks::of(&model.language_model)
            .map_err(|error| InitWorkerError::InfillMarks(error.to_string()))?;
        let shape = model.shape();
        let cuts_tokens = shape.cuts_tokens();
        let running_sequences = settings.sequence_count.get();
        let drafter_setting = DrafterSetting::of(shape, settings, model.placement);
        let store_bytes = match &parked {
            Some(_) => 0,
            None => {
                PrefixStore::reserved_for(settings.prefix_store_bytes, settings.stored_prefixes)
            }
        };
        let target_bytes =
            memory::context_memory(shape, &drafter_setting.target_layout(None))?.reservation();
        model.drafter_slot().decide(
            &drafter_setting,
            model.budget.free_bytes(),
            target_bytes.saturating_add(store_bytes),
        );
        let layout = drafter_setting.target_layout(model.drafter_slot().block_size());
        let mut context = SharedStepContext::with_layout(model, &layout)?;
        let window_layers = shape.has_window_layers().then(|| WindowLayers {
            micro_batch: context.micro_batch_tokens(),
            beside_recurrent_layers: !cuts_tokens,
        });
        let mut prefix_store = match parked {
            Some(parked) => parked.taken_back_by(model)?,
            None => PrefixStore::new(model, settings.prefix_store_bytes, settings.stored_prefixes)?,
        };
        prefix_store.set_completion_only(settings.completion_only || chat_template.is_none());
        context.start_drafter(&drafter_setting)?;
        let max_draft_tokens = draft_limit(
            cuts_tokens,
            context.rollback_tokens(),
            settings.max_draft_tokens,
        );
        let scheduler = Scheduler::new(SchedulerSettings {
            sequence_count: running_sequences,
            has_completion_sequence: context.sequence_count() > running_sequences,
            context_cells: context.context_cells(),
            max_waiting: settings.max_waiting,
            waiting_limit: settings.waiting_limit,
            output_reserve_cells: settings.output_reserve_cells,
            prompt_chunk_beside_answers: settings.prompt_chunk_beside_answers,
            prompt_chunk_without_answers: context.micro_batch_tokens(),
            max_draft_tokens,
            window_layers,
        });
        let thinking_markers = ThinkingMarkers::of(&model.language_model)
            .map_err(|error| InitWorkerError::ThinkingMarkers(error.to_string()))?;
        let (reasoning_format, tool_format) = match &chat_template {
            Some(chat_template) => (
                ReasoningFormat::of(
                    &model.language_model,
                    chat_template.source(),
                    thinking_markers,
                )
                .map_err(|error| InitWorkerError::ThinkingMarkers(error.to_string()))?,
                LoadedToolFormat::of(model, chat_template, thinking_markers)?,
            ),
            None => (None, None),
        };
        let (thinking_format, thinking_kind) = match &chat_template {
            Some(chat_template) => ThinkingFormat::of(
                &model.language_model,
                chat_template.source(),
                chat_template.bos_token(),
                chat_template.eos_token(),
                reasoning_format,
            ),
            None => (None, ThinkingKind::None),
        };
        let channel_marks = chat_template
            .as_ref()
            .filter(|_| thinking_kind == ThinkingKind::ChannelMessages)
            .and_then(|chat_template| {
                ThinkingFormat::of_channel_messages(
                    &model.language_model,
                    chat_template.source(),
                    chat_template.bos_token(),
                    chat_template.eos_token(),
                )
            });
        info!(
            thinking = thinking_kind.description(),
            "How the model thinks"
        );
        let reasoning_format = reasoning_format.filter(|_| thinking_format.is_none());
        let thinking_markers = thinking_markers.filter(|_| thinking_format.is_none());
        let call_starts = CallStarts::of(
            &model.language_model,
            reasoning_format,
            tool_format.as_ref().map(|loaded| &loaded.format),
        )?;
        Ok(Self {
            context,
            scheduler,
            active: HashMap::new(),
            completions: HashSet::new(),
            compiling_grammar: HashMap::new(),
            prefix_store,
            tokenizer: Tokenizer::new(&model.language_model)
                .with_projector(model.projector_context()),
            infill_marks,
            completion_share: CompletionShare::of(&model.budget),
            thinking_markers,
            reasoning_format,
            thinking_format,
            channel_marks,
            effort_words: chat_template
                .as_ref()
                .and_then(|template| EffortWords::of(&model.language_model, template)),
            chat_template,
            tool_format,
            call_starts: call_starts.map(Arc::new),
            started_at: Instant::now(),
            shared_model: Arc::clone(shared_model),
            commands,
            draft_tuner: DraftTuner::new(model.drafter().map(|drafter| drafter.facts(model))),
            drafts_answers: max_draft_tokens > 0,
            drafting: LastDraftingReport::default(),
            finished_drafts: DraftedTokens::default(),
            stats: EngineStats::default(),
            is_being_unloaded: false,
            unread: Vec::new(),
            wall_clock: system_clock(),
        })
    }

    pub(crate) fn drafting(&self) -> LastDraftingReport {
        self.drafting.clone()
    }

    #[cfg(test)]
    pub(crate) fn waits_for_its_grammar(&self, request: RequestId) -> bool {
        self.compiling_grammar.contains_key(&request)
    }

    #[cfg(test)]
    pub(crate) fn prefix_store(&mut self) -> &mut PrefixStore {
        &mut self.prefix_store
    }

    pub(crate) fn with_wall_clock(mut self, wall_clock: WallClock) -> Self {
        self.wall_clock = wall_clock;
        self
    }

    pub(crate) fn context_facts(&self) -> ContextFacts {
        self.context.facts()
    }

    /// The stored prefixes. Requests still running end with the engine.
    pub(crate) fn into_prefix_store(self) -> PrefixStore {
        self.prefix_store
    }

    pub(crate) fn handle(&mut self, mut command: Command) {
        if let Command::Complete { request, .. }
        | Command::Count { request, .. }
        | Command::Tokens { request, .. } = &mut command
        {
            let leaves_it_off = self
                .tool_conversation(request)
                .is_some_and(|(format, _)| format.leaves_thinking_off);
            if leaves_it_off {
                leave_thinking_off(request);
            }
        }
        match command {
            Command::Complete {
                id,
                request,
                class,
                grammar_is_ready,
                started_tx,
                output_tx,
            } => {
                let owner = request.owner.clone();
                let mut owner_is_removed = false;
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
                    let Some(waited) = self.compiling_grammar.remove(&id) else {
                        return;
                    };
                    owner_is_removed = waited.owner_is_removed;
                    command
                } else {
                    match self.compile_grammar_elsewhere(command) {
                        Some(command_to_handle_here) => command_to_handle_here,
                        None => {
                            self.compiling_grammar.insert(
                                id,
                                WaitingForItsGrammar {
                                    owner,
                                    owner_is_removed: false,
                                },
                            );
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
                match self.accept(id, *request, class) {
                    Ok(AcceptedRequest {
                        prompt,
                        answer_token_limit,
                        token_selector,
                        reasoning,
                        calls,
                        cache_use,
                    }) => {
                        self.add_active(
                            id,
                            ActiveRequest::new(
                                cache_use,
                                prompt,
                                answer_token_limit,
                                token_selector,
                                AnswerReaders { reasoning, calls },
                                started_tx,
                                output_tx,
                            ),
                        );
                        if owner_is_removed {
                            self.forget_owner(&owner);
                        }
                    }
                    Err(error) => {
                        // The caller may have stopped waiting.
                        let _ = started_tx.send(Err(error.into_request_error()));
                    }
                }
            }
            Command::CompleteText(command) => self.complete_text(*command),
            Command::Count { request, reply } => {
                let counted = self
                    .render_as_sent(&request, &self.present_clock())
                    .map(|prompt| prompt.n_positions())
                    .map_err(EngineRequestError::into_request_error);
                let _ = reply.send(counted);
            }
            Command::Tokens { request, reply } => {
                let tokens = self
                    .render_as_sent(&request, &self.present_clock())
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
                if let Err(error) = self.abandon_request(id) {
                    self.fail_every_request(&error);
                }
            }
            Command::Finish(id) => {
                if let Err(error) = self.finish_request(id, AnswerClose::ByItsCaller) {
                    self.fail_every_request(&error);
                }
            }
            Command::CancelEvery => {
                self.compiling_grammar.clear();
                let ids: Vec<RequestId> = self.active.keys().copied().collect();
                for id in ids {
                    self.drop_request(id);
                }
            }
            Command::FreeDrafter(reply) => {
                self.free_drafter_for_room();
                // The asker may have stopped waiting.
                let _ = reply.send(());
            }
            Command::BeginUnload => self.is_being_unloaded = true,
            Command::ForgetOwner(owner) => self.forget_owner(&owner),
            Command::Shutdown => {}
        }
    }

    /// Drops what is kept of a principal that was disabled or removed. Its
    /// requests go on and leave nothing, those included whose grammar is
    /// still being compiled.
    fn forget_owner(&mut self, owner: &str) {
        self.prefix_store.forget_owner(owner);
        self.draft_tuner.forget_principal(owner);
        self.report_drafting();
        for request in self.active.values_mut() {
            if request.owner == owner {
                request.keep_nothing();
            }
        }
        for waiting in self.compiling_grammar.values_mut() {
            if waiting.owner == owner {
                waiting.owner_is_removed = true;
            }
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
        if self.offered_tools(request).is_some() {
            return Some(command);
        }
        let Some(source) = &request.sampler_config.grammar else {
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
        let rendering = self.render_to_answer(&request)?;
        let conversation = rendering.conversation_mark();
        let RenderingToAnswer {
            prompt,
            message_end,
            clock,
            earlier_day,
        } = rendering;
        let prompt_tokens = prompt.n_positions() as u32;
        let prompt_cells = prompt.n_cells() as u32;
        let shared_head_end = if self.prefix_store.stores_shared_heads()
            && !request.fresh_context
            && request.media.is_empty()
        {
            self.shared_head_end(&request, prompt_tokens, &clock)?
        } else {
            None
        };
        let thinking_disabled = request
            .template_variables
            .as_ref()
            .and_then(|variables| variables.get(THINKING_TEMPLATE_VARIABLE))
            == Some(&false);
        let prompt_tail = prompt.text_after_media();
        let language_model = &self.context.model().language_model;
        // Some templates ignore the switch, so it settles nothing where the
        // answer is free to open a block (specs/0184, RTA-8).
        let thinking_gate = |answer_starts_with_its_grammar: bool| {
            ThinkingGate::for_prompt(
                language_model,
                self.thinking_markers,
                thinking_disabled && answer_starts_with_its_grammar,
                &prompt_tail,
            )
        };
        let cells_after_prompt = self.context.context_cells().saturating_sub(prompt_cells);
        let output_limit = request
            .max_response_tokens
            .map_or(cells_after_prompt, NonZeroU32::get);
        let answer_room = output_limit.min(cells_after_prompt);
        let place = AnswerPlace {
            room_tokens: answer_room,
            context_tokens: self.context.context_cells(),
            prompt: &prompt,
        };
        let read_answer_as = |content: AnswerContent| {
            ReasoningReader::for_prompt(
                language_model,
                self.reasoning_format,
                content,
                &prompt_tail,
            )
        };
        let effort = self.given_effort(&request);
        let settings = template_settings(&request, effort, &clock);
        // The library writes the prompt of a conversation with tools itself, so
        // it knows how that opens the answer, also after a tool's result.
        let written_by_the_library = self.tool_conversation(&request).is_some();
        let thinking_format = self
            .thinking_format
            .as_ref()
            .filter(|format| format.reads_answers(language_model, &settings));
        let framed_thinking = thinking_format.map(|format| {
            format
                .for_prompt(language_model, &settings, &prompt_tail)
                .or_else(|| {
                    written_by_the_library
                        .then(|| format.first_opening(language_model, &settings))
                        .flatten()
                })
        });
        let channel_thinking = self
            .channel_marks
            .as_ref()
            .and_then(|format| format.for_prompt(language_model, &settings, &prompt_tail));
        let asked_of_thinking = AskedOfThinking {
            limit: request
                .sampler_config
                .marked_thinking_limit(answer_room, effort.is_known),
            is_switched_off: thinking_disabled,
            ..AskedOfThinking::default()
        };
        let follow = |thinking: Option<&FramedThinking>, asked: AskedOfThinking| {
            thinking
                .or(channel_thinking.as_ref())
                .map(|framed| MarkedThinking::new(language_model, &framed.marks, asked))
                .transpose()
        };
        let (token_selector, reasoning, calls) = match self.offered_tools(&request) {
            Some((format, tools)) => {
                let reading = format
                    .format
                    .call_reading(language_model, tools, &settings)?;
                let words = call_words(language_model, &reading)?;
                let words_in_thinking = words.clone().filter(|_| format.finds_calls_in_thinking);
                let may_call = tools.choice != ToolChoice::NoCall;
                let calls_in_thinking = match &words_in_thinking {
                    _ if !may_call => CallsInThinking::AreBarred,
                    Some(words) => CallsInThinking::EndIt(Rc::clone(words)),
                    None => CallsInThinking::AreThoughts,
                };
                let framed_thinking = framed_thinking.flatten();
                let starts_in_thinking = match &calls_in_thinking {
                    CallsInThinking::EndIt(words) => Some(words.of_several_tokens()),
                    CallsInThinking::AreBarred | CallsInThinking::AreThoughts => None,
                };
                let marked_thinking = follow(
                    framed_thinking.as_ref(),
                    AskedOfThinking {
                        calls: words,
                        calls_end_it: format.finds_calls_in_thinking,
                        may_call,
                        must_call: matches!(
                            tools.choice,
                            ToolChoice::Required | ToolChoice::Named(_)
                        ),
                        ..asked_of_thinking
                    },
                )?;
                let selector = request.sampler_config.to_tool_call_selector(
                    language_model,
                    reading.constraint,
                    reading.covers_the_turn,
                    thinking_gate(reading.covers_the_turn),
                    place,
                );
                let selector = selector
                    .with_calls_in_thinking(calls_in_thinking)
                    .following_marks(marked_thinking);
                let reasoning = read_answer_as(AnswerContent::TextAndCalls);
                let start = CallStart::of(&reading.text_ends_at, reasoning.calls_are_messages());
                let mut calls = CallReader::new(reading.reader, start);
                if let Some(starts) = starts_in_thinking {
                    calls = calls.with_calls_in_thinking(starts);
                }
                if let Some(framed) = framed_thinking {
                    calls = calls.reading_thinking(framed.marks);
                }
                (selector, reasoning, Some(calls))
            }
            None => {
                let has_a_form = request.sampler_config.grammar.is_some();
                let framed = match framed_thinking {
                    Some(None) => return Err(EngineRequestError::UnknownOpeningOfTheAnswer),
                    Some(framed) => framed,
                    None => None,
                };
                let marks = framed
                    .as_ref()
                    .or(channel_thinking.as_ref())
                    .map(|framed| Rc::clone(&framed.marks));
                let thinking_before_its_form = match marks.filter(|_| has_a_form) {
                    Some(marks) => {
                        MarkedThinking::new(language_model, &marks, asked_of_thinking.clone())?
                            .held_to_a_form(language_model, &marks)?
                    }
                    None => None,
                };
                let gate = match &thinking_before_its_form {
                    Some(_) => ThinkingGate::Closed,
                    None => thinking_gate(has_a_form),
                };
                let selector =
                    request
                        .sampler_config
                        .to_token_selector(self.context.model(), gate, place)?;
                if thinking_before_its_form.is_some() {
                    let selector = selector.following_marks(thinking_before_its_form);
                    let calls =
                        framed.map(|framed| CallReader::of_thinking(framed.reader, framed.marks));
                    (selector, read_answer_as(AnswerContent::Text), calls)
                } else if has_a_form {
                    (selector, read_answer_as(AnswerContent::UnderGrammar), None)
                } else {
                    let reasoning = read_answer_as(AnswerContent::Text);
                    let refused_calls = self.refused_calls(&request, &reasoning);
                    let has_a_limit = asked_of_thinking.limit.is_some() || thinking_disabled;
                    let marked_thinking = has_a_limit
                        .then(|| follow(framed.as_ref(), asked_of_thinking))
                        .transpose()?
                        .flatten();
                    let calls =
                        framed.map(|framed| CallReader::of_thinking(framed.reader, framed.marks));
                    let selector = selector
                        .refusing_calls(refused_calls)
                        .following_marks(marked_thinking);
                    (selector, reasoning, calls)
                }
            }
        };
        let token_selector =
            token_selector.after_block_closed_by_prompt(ThinkingGate::block_closed_by_prompt(
                language_model,
                self.thinking_markers,
                &prompt_tail,
            ));
        self.submit(NewRequest {
            id,
            class,
            prompt_tokens,
            prompt_cells,
            output_limit,
        })?;
        Ok(AcceptedRequest {
            prompt,
            answer_token_limit: output_limit,
            token_selector,
            reasoning,
            calls,
            cache_use: CacheUse {
                owner: request.owner,
                reads_from_cache: !request.fresh_context,
                shared_head_end,
                save_point_at: self.prefix_store.save_point_for(message_end),
                conversation,
                earlier_day,
            },
        })
    }

    fn submit(&mut self, request: NewRequest) -> Result<(), EngineRequestError> {
        self.scheduler
            .submit(request, self.started_at.elapsed())
            .map_err(|error| match error {
                SubmitError::QueueFull { waiting } => EngineRequestError::QueueFull { waiting },
                SubmitError::NeverFits { needed, .. } => {
                    EngineRequestError::Refused(Refusal::ConversationTooLong {
                        tokens: needed.saturating_sub(1),
                        context: self.context.context_cells(),
                    })
                }
                other => EngineRequestError::Scheduler(other.to_string()),
            })
    }

    /// The effort word the chat template is given for the request's.
    fn given_effort(&self, request: &CompletionRequest) -> GivenEffort {
        let asked = request.sampler_config.reasoning_effort;
        let (Some(words), Some(template), Some(asked)) =
            (&self.effort_words, &self.chat_template, asked)
        else {
            return GivenEffort::NONE;
        };
        let variables = request.template_variables.as_ref();
        words.given_for(template, variables, asked, || {
            self.prompt_leaves_no_thinking(template, variables)
        })
    }

    /// Whether a prompt under `variables` and without an effort has the model
    /// answer at once.
    fn prompt_leaves_no_thinking(
        &self,
        template: &ChatTemplate,
        variables: Option<&HashMap<String, bool>>,
    ) -> bool {
        let model = &self.context.model().language_model;
        let settings = TemplateSettings {
            variables,
            ..TemplateSettings::none()
        };
        let question = [Message::new_user("trial".to_string())];
        let Ok(prompt) = template.render(&question, &settings) else {
            return false;
        };
        let Ok(tokens) = model.str_to_token(&prompt, AddBos::Never) else {
            return false;
        };
        if let Some(format) = &self.thinking_format {
            return format
                .for_prompt(model, &settings, &tokens)
                .is_some_and(|framed| framed.marks.prompt_closes_thinking);
        }
        ThinkingGate::block_closed_by_prompt(model, self.thinking_markers, &tokens).is_some()
    }

    /// The conversation with tools the request is answered from, and the
    /// model's format for it; `None` where the request has none or the model
    /// has no format of its own (specs/0170, TCL-2 and TCL-8).
    fn tool_conversation<'request>(
        &self,
        request: &'request CompletionRequest,
    ) -> Option<(&LoadedToolFormat, &'request ToolConversation)> {
        self.tool_format.as_ref().zip(request.tools.as_ref())
    }

    /// As [`Self::tool_conversation`], where the answer may call a tool.
    fn offered_tools<'request>(
        &self,
        request: &'request CompletionRequest,
    ) -> Option<(&LoadedToolFormat, &'request ToolConversation)> {
        self.tool_conversation(request)
            .filter(|(_, tools)| tools.offers_tools())
    }

    /// The rule against calls in the answer to a request in which the model
    /// may call no tool; `None` where the request offers some, or nothing
    /// starts a call by itself in the model's format (specs/0170, TCL-16).
    fn refused_calls(
        &self,
        request: &CompletionRequest,
        reasoning: &ReasoningReader,
    ) -> Option<RefusedCalls> {
        let offers_tools = request
            .tools
            .as_ref()
            .is_some_and(ToolConversation::offers_tools);
        let starts = self.call_starts.as_ref().filter(|_| !offers_tools)?;
        Some(RefusedCalls::new(
            Arc::clone(starts),
            reasoning.is_in_thinking_block(),
        ))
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
        clock: &TemplateClock,
    ) -> Result<Option<u32>, EngineRequestError> {
        let probe = |user_message: &str| -> Result<Vec<Option<i32>>, EngineRequestError> {
            let probe_request = with_last_user_message(request, user_message);
            Ok(self.render_as_sent(&probe_request, clock)?.token_ids())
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

    /// The tokens of the conversation as it was sent.
    fn render_as_sent(
        &self,
        request: &CompletionRequest,
        clock: &TemplateClock,
    ) -> Result<PromptTokens, EngineRequestError> {
        Ok(self.render(request, false, clock)?.prompt)
    }

    /// The request's conversation as the model reads it. A completion
    /// shortens one that would not leave room for one answer token
    /// (specs/0052) and learns where the newest message ends; a count
    /// reports the conversation as it was sent.
    fn render(
        &self,
        request: &CompletionRequest,
        to_answer: bool,
        clock: &TemplateClock,
    ) -> Result<RenderedConversation, EngineRequestError> {
        if let Some((format, tools)) = self.tool_conversation(request) {
            return self.render_with_tools(format, tools, request, to_answer, clock);
        }
        let Some(chat_template) = &self.chat_template else {
            return Err(EngineRequestError::Refused(Refusal::NoChatTemplate));
        };
        let settings = template_settings(request, self.given_effort(request), clock);
        let render_messages = |messages: &[Message]| {
            self.tokenizer
                .tokenize_conversation(chat_template, messages, &settings, &request.media)
        };
        let messages = request_messages(
            request.system_prompt.clone(),
            self.history_with_reasoning_apart(&request.history, &settings)?,
            request.user_message.clone(),
        );
        let with_message_end = |prompt: PromptTokens, messages: &[Message]| {
            self.with_message_end(prompt, request, clock, || {
                text_without_opening(chat_template, messages, &settings)
            })
        };
        let prompt = render_messages(&messages)?;
        if !to_answer {
            return Ok(RenderedConversation::as_sent(prompt));
        }
        let context_cells = self.context.context_cells();
        if !must_be_shortened(&prompt, request, context_cells)? {
            return with_message_end(prompt, &messages);
        }
        let shortened = shifted_messages(
            &messages,
            context_cells,
            !request.media.is_empty(),
            |messages| Ok(render_messages(messages)?.n_cells()),
        )?;
        with_message_end(render_messages(&shortened)?, &shortened)
    }

    /// As [`Self::render`], for a conversation with tools in the model's own
    /// format (specs/0170, TCL-2).
    fn render_with_tools(
        &self,
        format: &LoadedToolFormat,
        conversation: &ToolConversation,
        request: &CompletionRequest,
        to_answer: bool,
        clock: &TemplateClock,
    ) -> Result<RenderedConversation, EngineRequestError> {
        let settings = template_settings(request, self.given_effort(request), clock);
        let render_messages = |messages: &[Value]| {
            self.tokenizer.tokenize_tool_conversation(
                &format.format,
                &format.marker_tokens,
                conversation,
                messages,
                &settings,
                &request.media,
            )
        };
        let messages = conversation
            .messages
            .iter()
            .enumerate()
            .map(|(index, message)| self.with_reasoning_apart(index, message, &settings))
            .collect::<Result<Vec<Value>, EngineRequestError>>()?;
        let with_message_end = |conversation: ToolConversationTokens| {
            let ToolConversationTokens {
                prompt,
                without_opening,
            } = conversation;
            self.with_message_end(prompt, request, clock, || without_opening)
        };
        let rendered = render_messages(&messages)?;
        if !to_answer {
            return Ok(RenderedConversation::as_sent(rendered.prompt));
        }
        let context_cells = self.context.context_cells();
        if !must_be_shortened(&rendered.prompt, request, context_cells)? {
            return with_message_end(rendered);
        }
        let shortened = shifted_messages(
            &messages,
            context_cells,
            !request.media.is_empty(),
            |messages| Ok(render_messages(messages)?.prompt.n_cells()),
        )?;
        with_message_end(render_messages(&shortened)?)
    }

    /// As [`Self::history_with_reasoning_apart`], for one message of a
    /// conversation with tools.
    fn with_reasoning_apart(
        &self,
        index: usize,
        message: &Value,
        settings: &TemplateSettings<'_>,
    ) -> Result<Value, EngineRequestError> {
        let mut message = message.clone();
        if role_of(&message) != MessageRole::Assistant || message.get(REASONING_KEY).is_some() {
            return Ok(message);
        }
        let Some(content) = message.get(CONTENT_KEY).and_then(Value::as_str) else {
            return Ok(message);
        };
        if let Some((reasoning, content)) = self.split_earlier_answer(index, content, settings)? {
            message[CONTENT_KEY] = Value::String(content);
            if !reasoning.is_empty() {
                message[REASONING_KEY] = Value::String(reasoning);
            }
        }
        Ok(message)
    }

    fn split_earlier_answer(
        &self,
        index: usize,
        content: &str,
        settings: &TemplateSettings<'_>,
    ) -> Result<Option<(String, String)>, EngineRequestError> {
        if let Some(format) = &self.thinking_format {
            let model = &self.context.model().language_model;
            return Ok(format.split_earlier_answer(model, settings, content));
        }
        split_earlier_answer(self.reasoning_format, content).map_err(|_| {
            EngineRequestError::Refused(Refusal::UnreadableReasoningInHistory {
                message: u32::try_from(index).unwrap_or(u32::MAX),
            })
        })
    }

    /// The history with each earlier answer whose content still holds the
    /// model's reasoning markup given as reasoning and content apart, as
    /// the chat template expects (specs/0139, RSN-8).
    fn history_with_reasoning_apart(
        &self,
        history: &[Message],
        settings: &TemplateSettings<'_>,
    ) -> Result<Vec<Message>, EngineRequestError> {
        let mut apart = Vec::with_capacity(history.len());
        for (index, message) in history.iter().enumerate() {
            if *message.role() != Role::Assistant || message.reasoning().is_some() {
                apart.push(message.clone());
                continue;
            }
            apart.push(
                match self.split_earlier_answer(index, message.content(), settings)? {
                    Some((reasoning, content)) => Message::new_assistant_with_reasoning(
                        content,
                        (!reasoning.is_empty()).then_some(reasoning),
                    ),
                    None => message.clone(),
                },
            );
        }
        Ok(apart)
    }

    /// Ends a request with its model; nothing of it is kept.
    fn drop_request(&mut self, id: RequestId) {
        self.scheduler.cancel(id);
        self.prefix_store.drop_pending_rewind_point(id);
        self.remove_active(id, AnswerEnding::Failed);
    }

    fn fail_request(&mut self, id: RequestId, error: &(dyn std::error::Error + 'static)) {
        error!(request = id.0, "The request failed: {error}");
        self.scheduler.cancel(id);
        self.prefix_store.drop_pending_rewind_point(id);
        if let Some(request) = self.remove_active(id, AnswerEnding::Failed) {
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

fn template_settings<'request>(
    request: &'request CompletionRequest,
    effort: GivenEffort,
    clock: &TemplateClock,
) -> TemplateSettings<'request> {
    TemplateSettings {
        variables: request.template_variables.as_ref(),
        reasoning_effort: effort.word.map(ReasoningEffort::word),
        clock: clock.clone(),
    }
}

/// Whether turns have to go before the prompt can be answered. A request
/// that keeps its turns is refused instead, with the tokens its prompt and
/// the room it asks for take.
fn must_be_shortened(
    prompt: &PromptTokens,
    request: &CompletionRequest,
    context_cells: u32,
) -> Result<bool, EngineRequestError> {
    let prompt_cells = prompt.n_cells() as u64;
    let Some(room) = request.refuse_without_room_for else {
        return Ok(prompt_cells >= u64::from(context_cells));
    };
    let tokens = prompt_cells.saturating_add(u64::from(room.get()));
    if tokens > u64::from(context_cells) {
        return Err(EngineRequestError::Refused(Refusal::NoRoomForTheAnswer {
            tokens,
            context: context_cells,
        }));
    }
    Ok(false)
}

/// `request` with its last user message replaced, in both forms its
/// conversation comes in.
fn with_last_user_message(request: &CompletionRequest, user_message: &str) -> CompletionRequest {
    let mut request = CompletionRequest {
        user_message: user_message.to_string(),
        ..request.clone()
    };
    let last_from_the_user = request.tools.as_mut().and_then(|conversation| {
        conversation
            .messages
            .iter_mut()
            .rfind(|message| role_of(message) == MessageRole::User)
    });
    if let Some(message) = last_from_the_user {
        message[CONTENT_KEY] = Value::String(user_message.to_string());
    }
    request
}

#[cfg(test)]
mod tests {
    use super::draft_limit;

    #[test]
    fn a_model_whose_memory_cannot_be_cut_drafts_nothing() {
        assert_eq!(draft_limit(true, 0, 8), 8);
        assert_eq!(draft_limit(true, 0, 0), 0);
        assert_eq!(draft_limit(false, 0, 8), 0);
    }

    #[test]
    fn a_recurrent_model_drafts_as_far_as_its_snapshots_reach() {
        assert_eq!(draft_limit(false, 8, 8), 8);
        assert_eq!(draft_limit(false, 4, 8), 4);
        assert_eq!(draft_limit(false, 8, 0), 0);
    }
}
