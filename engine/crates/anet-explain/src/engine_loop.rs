//! The engine thread of one loaded chat model (specs/0063, SCH-1 to SCH-12
//! and REP-1). It owns the model's context, plans each step with the
//! scheduler, runs it, and chooses every request's next token from the
//! step's logits. Requests reach it over a channel and get their tokens
//! back over one each.

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use tracing::error;

pub use anet_engine::{RequestClass, RequestId};

use crate::budget::SpareMemory;
use crate::chat::{Completion, CompletionRequest, TokenStreamAsync};
use crate::context_facts::CacheReport;
use crate::drafter_slot::{DrafterReport, DrafterSlot};
use crate::drafting_report::{DraftedTokens, LastDraftingReport, PrincipalDrafting};
use crate::engine_thread::{
    system_clock, text_requests::TextCompletionRequest, EngineThread, WallClock,
};
use crate::errors::{InitWorkerError, RequestError};
use crate::llm::{Model, WriteOutput};
use crate::memory::CacheChoice;
use crate::prefix_park::{ParkPlace, ParkTag, PrefixPark};
use crate::template_clock::RenderingTime;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSettings {
    pub context_cells: u32,
    /// How many requests may be computed at once.
    pub sequence_count: NonZeroU32,
    /// How many finished prompts and answers are kept, outside the
    /// context, for later requests of the same principal to start from,
    /// and the most host memory they may hold together (specs/0065,
    /// HPS-2). Either at 0 keeps none.
    pub stored_prefixes: u32,
    pub prefix_store_bytes: u64,
    pub max_waiting: u32,
    pub waiting_limit: Duration,
    pub output_reserve_cells: u32,
    /// The most prompt tokens one step reads while some request is
    /// decoding (specs/0117, PRC-2).
    pub prompt_chunk_beside_answers: u32,
    /// The most tokens drafted beside a request's next token (specs/0063,
    /// SPD-1); 0 switches drafting off.
    pub max_draft_tokens: u32,
    /// How the cache is kept, decided once for the load (specs/0173,
    /// KVC-9).
    pub cache: CacheChoice,
    /// Whether the model is for text completion only, as a model whose file
    /// has no chat template always is (specs/0172, FIM-24 and FIM-29).
    pub completion_only: bool,
}

/// What the engine has decoded and drafted since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineStats {
    /// Steps in which a request's next token was decoded, counted once
    /// per request.
    pub decode_turns: u64,
    /// Answer tokens decoded, the accepted drafts among them.
    pub decoded_tokens: u64,
    pub drafted_tokens: u64,
    pub accepted_draft_tokens: u64,
    /// Those of both that the model's drafter wrote; the others were copied
    /// from the text.
    pub from_the_drafter: DraftedTokens,
    /// The finished sequences kept outside the context now, and the host
    /// memory they hold (specs/0065, HPS-2).
    pub stored_prefixes: u64,
    pub stored_prefix_bytes: u64,
    /// The wiped buffers of states that left the store, kept for later
    /// stores (specs/0077, EFM-13).
    pub spare_prefix_bytes: u64,
}

/// A completion the engine has taken, and the number to cancel it by.
pub struct EngineCompletion {
    pub completion: Completion,
    pub request: RequestId,
}

pub(crate) struct TextCommand {
    pub(crate) id: RequestId,
    pub(crate) request: TextCompletionRequest,
    pub(crate) started_tx: StartedSender,
    pub(crate) output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
}

type StartedSender =
    tokio::sync::oneshot::Sender<Result<crate::chat::CompletionStart, RequestError>>;

pub(crate) enum Command {
    Complete {
        id: RequestId,
        request: Box<CompletionRequest>,
        class: RequestClass,
        /// Whether the request's grammar, where it has one, was compiled
        /// already, off the engine thread (specs/0063, GRD-8).
        grammar_is_ready: bool,
        started_tx: StartedSender,
        output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    },
    CompleteText(Box<TextCommand>),
    Count {
        request: Box<CompletionRequest>,
        reply: tokio::sync::oneshot::Sender<Result<usize, RequestError>>,
    },
    Tokens {
        request: Box<CompletionRequest>,
        reply: tokio::sync::oneshot::Sender<Result<Vec<Option<i32>>, RequestError>>,
    },
    Cancel(RequestId),
    Finish(RequestId),
    CancelEvery,
    BeginUnload,
    FreeDrafter(Sender<()>),
    Stats(tokio::sync::oneshot::Sender<EngineStats>),
    ForgetOwner(String),
    Shutdown,
}

struct EngineShared {
    commands: Sender<Command>,
    next_request: AtomicU64,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    cache: CacheReport,
    drafter: Arc<SpareDrafter>,
    drafting: LastDraftingReport,
}

/// What an engine's thread tells once it runs.
struct Started {
    cache: CacheReport,
    drafting: LastDraftingReport,
}

/// A model's drafter as memory another model can have (specs/0174, DRM-24).
struct SpareDrafter {
    slot: DrafterSlot,
    commands: Sender<Command>,
}

impl SpareMemory for SpareDrafter {
    fn spare_bytes(&self) -> u64 {
        self.slot.held_bytes()
    }

    /// Between two steps, and the answers go on without the drafter.
    fn give_back(&self) -> bool {
        let (reply, freed) = std::sync::mpsc::channel();
        let was_asked = self.commands.send(Command::FreeDrafter(reply)).is_ok();
        // The engine may have given the drafter up by itself before it was
        // asked. One that has ended answers nothing.
        was_asked && freed.recv().is_ok() && self.slot.held_bytes() == 0
    }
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
        Self::start_with_park(model, settings, None)
    }

    /// Starts the engine with the prefixes parked for `park`'s tag, where
    /// there are any, and parks its own there when it shuts down
    /// (specs/0143, PRK-1, PRK-2). Without a tag it does neither and still
    /// hears from the park which principals went (PCH-8).
    pub fn start_with_park(
        model: Arc<Model>,
        settings: EngineSettings,
        park: Option<(Arc<PrefixPark>, Option<ParkTag>)>,
    ) -> Result<Self, InitWorkerError> {
        Self::start_with_clock(model, settings, park, system_clock())
    }

    /// As [`Self::start`], with every prompt rendered at `time`, for a
    /// measurement whose prompts have to stay the same for days (specs/0173).
    pub fn start_at(
        model: Arc<Model>,
        settings: EngineSettings,
        time: RenderingTime,
    ) -> Result<Self, InitWorkerError> {
        Self::start_with_clock(model, settings, None, Arc::new(move || time))
    }

    /// As [`Self::start_with_park`], with the time `wall_clock` tells.
    pub(crate) fn start_with_clock(
        model: Arc<Model>,
        settings: EngineSettings,
        park: Option<(Arc<PrefixPark>, Option<ParkTag>)>,
        wall_clock: WallClock,
    ) -> Result<Self, InitWorkerError> {
        let slot = model.drafter_slot().clone();
        let budget = Arc::clone(model.budget());
        let (commands, command_queue) = std::sync::mpsc::channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("anet-engine".to_string())
            .spawn({
                let commands = commands.clone();
                move || {
                    run_engine_thread(
                        &model,
                        &settings,
                        park,
                        wall_clock,
                        commands,
                        &command_queue,
                        &ready_tx,
                    )
                }
            })
            .map_err(InitWorkerError::Spawn)?;
        let started = ready_rx.recv().map_err(|_| InitWorkerError::NoResponse)??;
        let drafter = Arc::new(SpareDrafter {
            slot,
            commands: commands.clone(),
        });
        if drafter.slot.loaded().is_some() {
            let spare: Arc<dyn SpareMemory> = drafter.clone();
            budget.add_spare(&spare);
        }
        Ok(Self {
            shared: Arc::new(EngineShared {
                commands,
                next_request: AtomicU64::new(0),
                thread: Mutex::new(Some(thread)),
                cache: started.cache,
                drafter,
                drafting: started.drafting,
            }),
        })
    }

    /// How the runtime made the model's cache.
    pub fn cache(&self) -> CacheReport {
        self.shared.cache
    }

    /// The drafter of the model's bundle and what became of it (specs/0174,
    /// DRM-25 and DRM-26).
    pub fn drafter(&self) -> Option<DrafterReport> {
        self.shared.drafter.slot.report()
    }

    /// How drafting goes, as `principal` may see it (DRM-26); `None` until
    /// the first answer and for a model that drafts nothing.
    pub fn drafting_of(&self, principal: &str) -> Option<PrincipalDrafting> {
        let report = self.shared.drafting.get()?;
        Some(report.for_principal(principal))
    }

    /// Starts a completion. Only the cached prefixes of the request's
    /// owner are reused for it (PCH-2), and none where it asks for a fresh
    /// context.
    pub fn complete(&self, request: CompletionRequest, class: RequestClass) -> EngineCompletion {
        self.start_request(|id, started_tx, output_tx| Command::Complete {
            id,
            request: Box::new(request),
            class,
            grammar_is_ready: false,
            started_tx,
            output_tx,
        })
    }

    /// Starts a completion of a text that no chat template writes
    /// (specs/0172, FIM-1 and FIM-13).
    pub fn complete_text(&self, request: TextCompletionRequest) -> EngineCompletion {
        self.start_request(|id, started_tx, output_tx| {
            Command::CompleteText(Box::new(TextCommand {
                id,
                request,
                started_tx,
                output_tx,
            }))
        })
    }

    fn start_request(
        &self,
        command: impl FnOnce(
            RequestId,
            StartedSender,
            tokio::sync::mpsc::UnboundedSender<WriteOutput>,
        ) -> Command,
    ) -> EngineCompletion {
        let id = RequestId(self.shared.next_request.fetch_add(1, Ordering::SeqCst));
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output_rx) = tokio::sync::mpsc::unbounded_channel();
        // If the thread is gone the channels close, which the caller sees
        // as a worker that went away.
        let _ = self
            .shared
            .commands
            .send(command(id, started_tx, output_tx));
        EngineCompletion {
            completion: Completion {
                started,
                stream: TokenStreamAsync::new(output_rx),
            },
            request: id,
        }
    }

    /// Ends a request whose caller found the answer complete, as at a stop
    /// string. It is kept as an answer the model ended (specs/0172,
    /// FIM-27).
    pub fn finish(&self, request: RequestId) {
        let _ = self.shared.commands.send(Command::Finish(request));
    }

    /// Ends a request whose caller left, within one step, and frees its
    /// sequence (SCH-11). What it read is kept for the caller's next
    /// request (specs/0172, FIM-28).
    pub fn cancel(&self, request: RequestId) {
        let _ = self.shared.commands.send(Command::Cancel(request));
    }

    /// Ends every request the engine has, as when its model is unloaded.
    pub fn cancel_every_request(&self) {
        let _ = self.shared.commands.send(Command::CancelEvery);
    }

    /// Says that the model is being unloaded: the answers in progress go
    /// on, and one whose caller leaves now is not kept (specs/0172,
    /// FIM-28).
    pub fn begin_unload(&self) {
        let _ = self.shared.commands.send(Command::BeginUnload);
    }

    /// What the engine has decoded and drafted so far.
    pub fn stats(&self) -> tokio::sync::oneshot::Receiver<EngineStats> {
        let (reply, reply_rx) = tokio::sync::oneshot::channel();
        let _ = self.shared.commands.send(Command::Stats(reply));
        reply_rx
    }

    /// Drops every cached prefix of `owner` (PCH-8).
    pub fn forget_owner(&self, owner: &str) {
        let _ = self
            .shared
            .commands
            .send(Command::ForgetOwner(owner.to_string()));
    }

    /// The tokens the model would read for `request`, a medium's
    /// positions as `None`.
    pub fn tokens(
        &self,
        request: CompletionRequest,
    ) -> tokio::sync::oneshot::Receiver<Result<Vec<Option<i32>>, RequestError>> {
        let (reply, reply_rx) = tokio::sync::oneshot::channel();
        let _ = self.shared.commands.send(Command::Tokens {
            request: Box::new(request),
            reply,
        });
        reply_rx
    }

    /// How many tokens the model would read for `request`.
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
    model: &Arc<Model>,
    settings: &EngineSettings,
    park: Option<(Arc<PrefixPark>, Option<ParkTag>)>,
    wall_clock: WallClock,
    commands: Sender<Command>,
    command_queue: &Receiver<Command>,
    ready_tx: &std::sync::mpsc::SyncSender<Result<Started, InitWorkerError>>,
) {
    let (place, parked) = match park {
        Some((park, tag)) => {
            let (place, parked) = ParkPlace::take(park, tag, commands.clone());
            (Some(place), parked)
        }
        None => (None, None),
    };
    let mut engine = match EngineThread::new(model, settings, commands, parked) {
        Ok(engine) => engine.with_wall_clock(wall_clock),
        Err(error) => {
            let _ = ready_tx.send(Err(error));
            return;
        }
    };
    let cache = CacheReport::of(settings.cache, &engine.context_facts());
    let started = Started {
        cache,
        drafting: engine.drafting(),
    };
    if ready_tx.send(Ok(started)).is_err() {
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
            Some(Command::Shutdown) => {
                if let Some(place) = place {
                    place.park(engine.into_prefix_store(), command_queue);
                }
                return;
            }
            Some(command) => {
                engine.handle(command);
                engine.count_completions();
                has_work = true;
            }
            None => has_work = engine.step(),
        }
    }
}

#[cfg(test)]
#[path = "engine_loop_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "engine_reasoning_tests.rs"]
mod reasoning_tests;

#[cfg(test)]
#[path = "engine_text_tests.rs"]
mod text_tests;

#[cfg(test)]
#[path = "engine_tool_tests.rs"]
mod tool_tests;
