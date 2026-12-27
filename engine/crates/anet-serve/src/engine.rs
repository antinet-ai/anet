//! The engine boundary (specs/0015, SRV-20) and the engine behind it. The
//! bookkeeping every engine shares (the catalogue, making room, pins, the
//! keep-alive and the unload record) is `ManagedEngine`; what holds a loaded
//! model is its `ModelRuntime`: `anet-explain` in this process, each model
//! with its chat worker or, for an embedding model or a reranker, its
//! embedding worker (specs/0023, VEN-20, VEN-24; specs/0149, RRK-10), or a
//! worker process (specs/0028).

use crate::cache_owners::CacheOwners;
use crate::errors::ServeError;
use crate::fit::{
    CacheOutlook, Companions, ContextRoom, LoadSettings, RoomForDrafter, ServedAs, WeightReading,
};
use crate::load_plan::{plan_chat_load, plan_pooled_load};
use crate::npu_card::CardWorkers;
use crate::npu_card::runtime::WithCard;
use crate::room::HeldMemory;
use crate::text_completion::{TextCompletion, TextCompletionFacts};
use crate::worker::protocol::{WireEngineSettings, WirePriority, prefix_store_megabytes_for};
use anet_explain::chat::{Completion, CompletionRequest, MediaItem, Message};
use anet_explain::drafter_slot::DrafterReport;
use anet_explain::drafting_report::PrincipalDrafting;
use anet_explain::embed::{Embedding, EmbeddingHandle};
use anet_explain::engine_loop::{EngineCompletion, ModelEngine, RequestClass};
use anet_explain::errors::{EmbedError, LoadModelError, RequestError};
use anet_explain::llm::{ComputeDevice, get_model, load_unrecorded};
use anet_explain::memory::CacheChoice;
use anet_explain::prefix_park::{ParkTag, PrefixPark};
use anet_explain::rank::{RankRequest, RankedDocument};
use anet_explain::sampler_config::SamplerConfig;
use anet_explain::tool_conversation::ToolConversation;
use anet_explain::{CacheReport, EngineBudget, TextCompletionRequest};
use anet_npu_card::compiled::CompiledKind;
use anet_trust::{
    AccessControl, BundleSummary, CachePrecision, ModelLimits, ModelRole, ModelStore,
    SecurityEvent, SecurityEventKind, SecurityLog, ServeDevice, ServeSettings, Session,
    Sha256Digest,
};
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const SOURCE: &str = env!("CARGO_PKG_NAME");

/// One model as the API lists it (SRV-14): named by the entry file's stem,
/// with the highest imported version winning a shared name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub role: ModelRole,
    pub digest: Sha256Digest,
    /// The SHA-256 of each weight file, in order (specs/0161, PFR-9).
    pub file_digests: Vec<Sha256Digest>,
    pub version: u64,
    pub signer: String,
    pub bytes: u64,
    /// What a load at the site's context size reserves from the budget,
    /// estimated from the file's header (specs/0022, MEM-10).
    pub estimated_bytes: u64,
    pub loaded: bool,
    /// What the bundle's projector reads, from its header: `vision`,
    /// `audio`, or nothing for a text-only model (specs/0026, VIS-8).
    pub media: Vec<&'static str>,
    /// The host memory, in megabytes, a load of this chat model reserves
    /// for its stored prefixes, counted in `estimated_bytes`; 0 for an
    /// embedding model (specs/0077, EFM-10).
    pub prefix_store_megabytes: u32,
    /// Where the model runs: the engine, the NPU card worker (specs/0094,
    /// CCR-1) or a language worker (specs/0100 ILM-4, specs/0107 NAB-6).
    pub host: ModelHost,
    /// What the model's file says about itself (specs/0156, CMD-15);
    /// `None` for a model whose file is not GGUF.
    pub description: Option<anet_gguf::ModelDescription>,
    /// Whether tools are written and calls read in the format the model
    /// brings (specs/0170, TCL-1); `None` for a model that answers no chat
    /// in this engine.
    pub has_own_tool_format: Option<bool>,
    /// How the model completes text without a conversation (specs/0172,
    /// FIM-20 to FIM-24); `None` for a model that does not in this engine.
    pub text_completion: Option<TextCompletionFacts>,
    /// The context, output, messages and tools the model is served with: a
    /// loaded model's are those it was loaded with (specs/0171, CDA-14).
    /// `None` for a model whose limits its device sets.
    pub limits: Option<ModelLimits>,
    /// What a listed model's next load gives it, where that differs from
    /// `limits`.
    pub limits_when_loaded_again: Option<ModelLimits>,
    /// Whether the site left the context open, so that it follows from the
    /// model and the machine (specs/0182, RFW-7).
    pub context_follows_the_machine: bool,
    /// How a chat model's cache is kept (specs/0173, KVC-11); `None` for a
    /// model without a chat context in this engine.
    pub cache: Option<CacheOutlook>,
    /// `None` for a model without a chat context in this engine.
    pub drafter: Option<StoredDrafter>,
}

/// The drafter in a chat model's bundle and what one would find there
/// (specs/0174, DRM-22).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredDrafter {
    /// `None` for a bundle without a drafter.
    pub digest: Option<Sha256Digest>,
    pub room: RoomForDrafter,
}

impl ModelInfo {
    /// Whether the model is no chat model (specs/0172, FIM-24).
    pub fn is_completion_only(&self) -> bool {
        self.text_completion
            .is_some_and(|facts| facts.is_completion_only)
    }
}

/// The runtime a language model loads in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelHost {
    Engine,
    NpuCard,
    /// A board plugged in over USB (specs/0073, DGW-3).
    Board,
    LanguageWorker(crate::lm_worker::LanguageRuntime),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnloadReason {
    Idle,
    Requested,
    /// Asked for by a caller that must not end anyone's answer
    /// (specs/0171, CDA-15).
    RequestedWhenIdle,
    MakingRoom,
    Stopped,
}

impl UnloadReason {
    pub fn name(self) -> &'static str {
        match self {
            UnloadReason::Idle => "idle",
            UnloadReason::Requested | UnloadReason::RequestedWhenIdle => "requested",
            UnloadReason::MakingRoom => "making_room",
            UnloadReason::Stopped => "stopped",
        }
    }
}

/// The messages of one request, already bounded (SRV-10, SRV-11).
#[derive(Clone, Debug)]
pub struct Conversation {
    pub system_prompt: Option<String>,
    pub history: Vec<Message>,
    pub user_message: String,
    /// The media behind the markers in the messages, in marker order
    /// (specs/0026, VIS-3).
    pub media: Vec<MediaItem>,
    /// Where tools are in effect, or the messages hold calls or results,
    /// the conversation as the model's own chat template takes it
    /// (specs/0095, CTC-1; specs/0170, TCL-2).
    pub tools: Option<ToolConversation>,
}

#[derive(Clone, Debug)]
pub struct CompletionOptions {
    pub max_tokens: NonZeroU32,
    pub sampler: SamplerConfig,
    pub template_variables: Option<HashMap<String, bool>>,
    /// The request's own keep-alive, applied to the model afterwards
    /// (SRV-17); `None` keeps the site's setting.
    pub keep_alive_seconds: Option<i64>,
    /// Clears the model's context before the prompt, so the completion
    /// reads from an empty cache (specs/0023, VEN-8).
    pub fresh_context: bool,
    /// As [`CompletionRequest::refuse_without_room_for`].
    pub refuse_without_room_for: Option<NonZeroU32>,
}

/// The unit vectors of one embeddings request and the tokens they took
/// (VEN-22, VEN-24).
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingBatch {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u32,
    /// The bundle that computed them. Vectors of two versions of a model
    /// cannot be compared, so no answer holds both (specs/0180, CAR-11).
    pub bundle: Sha256Digest,
}

/// Inputs of an embeddings request that are computed together.
#[derive(Clone, Copy, Debug)]
pub struct EmbeddingPart<'request> {
    pub inputs: &'request [String],
    /// The inputs of the request before these, by which a faulty one is
    /// named.
    pub inputs_before: usize,
}

/// What the engine reports about a loaded model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedSummary {
    pub name: String,
    /// The loaded bundle, which need not be the listed version of the name.
    pub digest: Sha256Digest,
    pub in_flight: u32,
    pub idle: Duration,
    /// Held by a loaded task, so never unloaded for idleness or room
    /// (VEN-29).
    pub pinned: bool,
    /// The keep-alive a request set for this model, which replaces the
    /// site's until the model unloads; `None` when no request set one.
    pub keep_alive_seconds: Option<i64>,
    /// The limits it was loaded with, which hold until it is loaded again.
    pub limits: Option<ModelLimits>,
    /// What it reads besides text, as `ModelInfo::media` names it.
    pub media: Vec<&'static str>,
}

/// Says why a completion ended without finishing, once it has; `None`
/// while it runs and after it finished in order (specs/0028, WRK-10).
pub type FailureSource = Box<dyn Fn() -> Option<ServeError> + Send + Sync>;

/// Why a generation is ended before the model ended its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlyEnd {
    /// The caller has the whole answer it asked for, as at a stop string
    /// (specs/0172, FIM-27).
    AnswerComplete,
    /// The caller left, or cannot use the answer (specs/0172, FIM-28).
    Abandoned,
}

pub type EndCompletion = Box<dyn Fn(EarlyEnd) + Send + Sync>;

/// A generation in progress. Dropping it before its answer has ended
/// abandons it, wherever the request is by then: waiting, reading its
/// prompt or writing (specs/0172, FIM-25). Dropping it then runs the
/// engine's release (the in-flight count).
pub struct CompletionHandle {
    pub completion: Completion,
    end: Option<EndCompletion>,
    ended_early: bool,
    release: Option<Box<dyn FnOnce() + Send>>,
    failure: Option<FailureSource>,
    cache_precision: Option<CachePrecision>,
}

impl CompletionHandle {
    pub fn new(
        completion: Completion,
        end: EndCompletion,
        release: Box<dyn FnOnce() + Send>,
    ) -> Self {
        Self {
            completion,
            end: Some(end),
            ended_early: false,
            release: Some(release),
            failure: None,
            cache_precision: None,
        }
    }

    /// The precision of the cache the answer is computed with (specs/0173,
    /// KVC-12).
    pub fn cache_precision(&self) -> Option<CachePrecision> {
        self.cache_precision
    }

    pub fn with_cache_precision(mut self, precision: Option<CachePrecision>) -> Self {
        self.cache_precision = precision;
        self
    }

    pub fn with_failure_source(mut self, failure: FailureSource) -> Self {
        self.failure = Some(failure);
        self
    }

    pub fn end(&mut self, why: EarlyEnd) {
        self.ended_early = true;
        if let Some(end) = &self.end {
            end(why);
        }
    }

    /// Why the completion's stream ended early, if its runtime can tell.
    /// A stream that merely stops is otherwise read as a finished answer.
    pub fn failure(&self) -> Option<ServeError> {
        self.failure.as_ref().and_then(|failure| failure())
    }
}

impl Drop for CompletionHandle {
    fn drop(&mut self) {
        if !self.ended_early && !self.completion.stream.has_ended() {
            self.end(EarlyEnd::Abandoned);
        }
        // The ending may hold the last handle to an unloaded model's
        // engine, which parks what it stored as it goes. The release lets
        // the owner's stored prefixes be dropped for good, so it comes last
        // (specs/0063, PCH-8).
        drop(self.end.take());
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

struct InFlightGuard {
    in_flight: Arc<AtomicU32>,
    last_used: Arc<Mutex<Instant>>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        *self
            .last_used
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
    }
}

/// The one way the service reaches inference (SRV-20). A worker in another
/// process or a child server implements the same trait.
pub trait Engine: Send + Sync {
    fn models(&self, session: &Session) -> Result<Vec<ModelInfo>, ServeError>;
    /// Loads a model by name, making room under the budget first (SRV-16).
    /// Blocking: a load takes seconds.
    fn load(&self, session: &Session, name: &str) -> Result<ModelInfo, ServeError>;
    /// What the model would be with `context_tokens` in place of its own,
    /// by the estimate a load is judged by (specs/0171, CDA-13). Loads and
    /// stores nothing. Blocking.
    fn with_context(
        &self,
        session: &Session,
        name: &str,
        context_tokens: u32,
    ) -> Result<ModelInfo, ServeError>;
    /// Keeps every load and unload waiting while the guard lives, so what
    /// was found unloaded stays so (specs/0156, CMD-6).
    fn hold_loads(&self) -> MutexGuard<'_, ()>;
    /// Returns whether a model was loaded. A pinned model is refused unless
    /// the service is stopping (VEN-29).
    fn unload(
        &self,
        session: Option<&Session>,
        name: &str,
        reason: UnloadReason,
    ) -> Result<bool, ServeError>;
    /// Unloads every unpinned model idle past its keep-alive (SRV-17) and
    /// returns their names.
    fn unload_idle(&self, default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError>;
    /// Drops, from every loaded language model, the cached prefixes of the
    /// principals `is_gone` says are disabled or removed, and returns
    /// those principals (specs/0063, PCH-8).
    fn forget_owners(&self, is_gone: &dyn Fn(&str) -> bool) -> Result<Vec<String>, ServeError>;
    /// A chat completion on a loaded explanation model. The session is the
    /// one the API layer authorised; the service's explainer passes the
    /// deciding session, which may have ended by then (VEN-8), so an engine
    /// treats it as already authorised.
    fn complete(
        &self,
        session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError>;
    /// As [`Self::complete`], of a text that no chat template writes
    /// (specs/0172).
    fn complete_text(
        &self,
        session: &Session,
        name: &str,
        completion: TextCompletion,
    ) -> Result<CompletionHandle, ServeError>;
    /// Notes that a request wanted a loaded language model and no answer
    /// from it (specs/0172, FIM-11).
    fn note_use(&self, name: &str, keep_alive_seconds: Option<i64>) -> Result<(), ServeError>;
    /// The number of tokens a loaded explanation model would read for the
    /// conversation `complete` would get, without generating and without
    /// changing the model's context (specs/0050, RSP-8). Blocking.
    fn count(
        &self,
        session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<u32, ServeError>;
    /// The unit vectors of `inputs` on a loaded embedding model, one input
    /// per decode (VEN-24). Blocking.
    fn embed(
        &self,
        session: &Session,
        name: &str,
        part: EmbeddingPart<'_>,
    ) -> Result<EmbeddingBatch, ServeError>;
    /// Each document's score against the query on a loaded reranker, in
    /// the request's order (specs/0149, RRK-4). Blocking.
    fn rerank(
        &self,
        session: &Session,
        name: &str,
        request: RankRequest,
    ) -> Result<Vec<RankedDocument>, ServeError>;
    /// Holds a loaded model against idleness and making room (VEN-29);
    /// each pin needs its unpin.
    fn pin(&self, name: &str) -> Result<(), ServeError>;
    fn unpin(&self, name: &str) -> Result<(), ServeError>;
    fn loaded(&self) -> Vec<LoadedSummary>;
    /// The counters behind the metrics page (specs/0150).
    fn metrics(&self) -> Arc<crate::metrics::Metrics>;
    /// How a load on the CPU reads the weight files, which a check of a
    /// model's fit counts (specs/0173, KVC-9).
    fn weight_reading(&self) -> WeightReading {
        WeightReading::default()
    }
    /// The drafters of the loaded chat models and how drafting goes for the
    /// caller, by the models' names (specs/0174, DRM-26).
    fn drafting(&self, _session: &Session) -> BTreeMap<String, ModelDrafting> {
        BTreeMap::new()
    }
    /// Whether language models run in worker processes (DRM-46).
    fn runs_models_in_workers(&self) -> bool {
        false
    }
}

/// What the status tells of a chat model's drafting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelDrafting {
    pub drafter: Option<DrafterReport>,
    pub of_the_caller: Option<PrincipalDrafting>,
}

/// A completion a runtime has started.
pub struct RunningCompletion {
    pub completion: Completion,
    pub end: EndCompletion,
    pub failure: Option<FailureSource>,
}

/// Why the inputs of a call could not be embedded: one input itself
/// (VEN-23), named by its place in the call, or the engine.
pub enum EmbedFailure {
    Input { index: usize, reason: String },
    Engine(ServeError),
}

pub trait ChatModel: Send + Sync + 'static {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError>;

    /// Completes a text that no chat template writes (specs/0172). A model
    /// whose [`ModelInfo::text_completion`] is `None` is never asked.
    fn complete_text(
        &self,
        request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError>;

    /// The tokens the model would read for `request`, as `complete` would
    /// render it (specs/0050, RSP-8). Blocking.
    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError>;

    /// Drops every cached prefix of the principal `owner` (specs/0063,
    /// PCH-8).
    fn forget_owner(&self, owner: &str) -> Result<(), ServeError>;

    /// Says that the model is being unloaded while a request may still
    /// hold it, so nothing of a caller that leaves now is kept (specs/0172,
    /// FIM-28).
    fn begin_unload(&self);

    /// How the model's cache was made; `None` for a model whose device
    /// keeps a cache of its own (specs/0173, KVC-11).
    fn cache(&self) -> Option<CacheReport> {
        None
    }

    /// The drafter of the model's bundle and what became of it; `None` for
    /// a bundle without one (specs/0174, DRM-26).
    fn drafter(&self) -> Option<DrafterReport> {
        None
    }

    /// How drafting goes for `owner`; `None` for a model whose answers are
    /// not drafted in this engine (DRM-26).
    fn drafting_of(&self, _owner: &str) -> Option<PrincipalDrafting> {
        None
    }

    /// Makes a loaded model servable again where its runtime can lose it
    /// (specs/0028, WRK-10). Blocking, like a load.
    fn ensure_ready(&self) -> Result<(), ServeError> {
        Ok(())
    }
}

/// Why a rerank failed: one document itself, named by its place, the
/// query, or the engine (RRK-7).
pub enum RankFailure {
    Document { index: usize, reason: String },
    Query(String),
    Engine(ServeError),
}

pub trait RankingModel: Send + Sync + 'static {
    /// Each document's score against the query, several pairs per step
    /// (RRK-10).
    fn rank(&self, request: RankRequest) -> Result<Vec<RankedDocument>, RankFailure>;

    /// As `ChatModel::ensure_ready`.
    fn ensure_ready(&self) -> Result<(), ServeError> {
        Ok(())
    }
}

pub trait EmbeddingModel: Send + Sync + 'static {
    /// The embeddings of `inputs` in their order, computed several per
    /// step (specs/0063, KVM-1).
    fn embed_many(&self, inputs: &[String]) -> Result<Vec<Embedding>, EmbedFailure>;

    /// As `ChatModel::ensure_ready`.
    fn ensure_ready(&self) -> Result<(), ServeError> {
        Ok(())
    }
}

/// What a runtime hands back for a loaded bundle; dropping it unloads the
/// model.
pub enum RuntimeModel<R: ModelRuntime + ?Sized> {
    Chat(Arc<R::Chat>),
    Embedding(Arc<R::Embedding>),
    Ranking(Arc<R::Ranking>),
}

impl<R: ModelRuntime + ?Sized> RuntimeModel<R> {
    fn share(&self) -> Self {
        match self {
            Self::Chat(chat) => Self::Chat(Arc::clone(chat)),
            Self::Embedding(embedding) => Self::Embedding(Arc::clone(embedding)),
            Self::Ranking(ranking) => Self::Ranking(Arc::clone(ranking)),
        }
    }

    fn cache(&self) -> Option<CacheReport> {
        match self {
            Self::Chat(chat) => chat.cache(),
            Self::Embedding(_) | Self::Ranking(_) => None,
        }
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        match self {
            Self::Chat(chat) => chat.ensure_ready(),
            Self::Embedding(embedding) => embedding.ensure_ready(),
            Self::Ranking(ranking) => ranking.ensure_ready(),
        }
    }
}

/// What holds the loaded models of a `ManagedEngine`.
pub trait ModelRuntime: Send + Sync + 'static {
    type Chat: ChatModel;
    type Embedding: EmbeddingModel;
    type Ranking: RankingModel;

    /// Loads the bundle `info` names for `session` under the budget. A
    /// refusal of the budget is `ServeError::Load(LoadModelError::Budget)`,
    /// which the engine answers by making room (specs/0162, MST-2).
    fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError>;

    /// The memory the engine's budget holds in all.
    fn budget_bytes(&self) -> u64;

    /// What of it is held now.
    fn reserved_bytes(&self) -> u64;

    /// Frees the drafters of the loaded models and answers whether there was
    /// one (specs/0174, DRM-24). Their models go on without them.
    fn free_spare_memory(&self) -> bool;

    /// What that would give back to the budget.
    fn spare_bytes(&self) -> u64;

    /// Whether its language models run in worker processes.
    fn runs_in_workers(&self) -> bool;

    /// Whether a CPU language-model load reads the stored file through
    /// verified chunks instead of a sealed copy (specs/0137, CVL-2), which
    /// decides what the listing states as its peak (CVL-5).
    fn reads_verified_chunks(&self) -> bool;

    /// Where the runtime keeps a chat model's stored prefixes after the
    /// model unloads (specs/0143); `None` for a runtime whose models keep
    /// them in another process.
    fn prefix_park(&self) -> Option<&PrefixPark>;

    /// Whether the board serves the bundle `digest` now (specs/0144, LCF-7); a board chat model
    /// the engine holds counts as loaded only while it does.
    fn board_serves(&self, digest: Sha256Digest) -> bool;
}

struct LoadedModel<R: ModelRuntime> {
    info: ModelInfo,
    runtime_model: RuntimeModel<R>,
    in_flight: Arc<AtomicU32>,
    last_used: Arc<Mutex<Instant>>,
    keep_alive_override: Option<i64>,
    pins: u32,
}

impl<R: ModelRuntime> LoadedModel<R> {
    fn idle(&self) -> Option<Duration> {
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            return None;
        }
        Some(
            self.last_used
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .elapsed(),
        )
    }

    fn pinned(&self) -> bool {
        self.pins > 0
    }

    fn take_in_flight(&mut self, keep_alive_seconds: Option<i64>) -> InFlightGuard {
        if let Some(keep_alive) = keep_alive_seconds {
            self.keep_alive_override = Some(keep_alive);
        }
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        *self
            .last_used
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
        InFlightGuard {
            in_flight: Arc::clone(&self.in_flight),
            last_used: Arc::clone(&self.last_used),
        }
    }
}

/// The models of this process (specs/0015).
pub struct InProcessRuntime {
    store: Arc<ModelStore>,
    budget: Arc<EngineBudget>,
    prefix_park: Arc<PrefixPark>,
}

/// A request that asks for a fresh context is one whose answer must be
/// reproducible (specs/0023, VEN-8), so it is computed in steps of its own
/// (specs/0063, REP-1); every other request shares steps.
pub(crate) fn request_class(request: &CompletionRequest) -> RequestClass {
    if request.fresh_context {
        RequestClass::Exact
    } else {
        RequestClass::Standard
    }
}

impl ChatModel for ModelEngine {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        let class = request_class(&request);
        let running = ModelEngine::complete(self, request, class);
        Ok(running_in(self, running))
    }

    fn complete_text(
        &self,
        request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        Ok(running_in(self, ModelEngine::complete_text(self, request)))
    }

    fn forget_owner(&self, owner: &str) -> Result<(), ServeError> {
        ModelEngine::forget_owner(self, owner);
        Ok(())
    }

    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError> {
        ModelEngine::count(self, request)
            .blocking_recv()
            .map_err(|_| ServeError::Engine("the model's worker is gone".to_string()))?
            .map_err(|error| match error {
                RequestError::Refused(refusal) => ServeError::Refused(refusal),
                RequestError::Failed(text) => ServeError::Engine(text),
                queue_full @ RequestError::QueueFull { .. } => {
                    ServeError::Engine(queue_full.to_string())
                }
            })
    }

    fn begin_unload(&self) {
        ModelEngine::begin_unload(self);
    }

    fn cache(&self) -> Option<CacheReport> {
        Some(ModelEngine::cache(self))
    }

    fn drafter(&self) -> Option<DrafterReport> {
        ModelEngine::drafter(self)
    }

    fn drafting_of(&self, owner: &str) -> Option<PrincipalDrafting> {
        ModelEngine::drafting_of(self, owner)
    }
}

fn running_in(engine: &ModelEngine, running: EngineCompletion) -> RunningCompletion {
    let engine = engine.clone();
    let request = running.request;
    RunningCompletion {
        completion: running.completion,
        end: Box::new(move |why| match why {
            EarlyEnd::AnswerComplete => engine.finish(request),
            EarlyEnd::Abandoned => engine.cancel(request),
        }),
        failure: None,
    }
}

/// The request a runtime gets for a bounded conversation, for a completion
/// and for a count alike, so both read the same prompt.
fn completion_request(
    conversation: Conversation,
    options: CompletionOptions,
    owner: &str,
) -> CompletionRequest {
    CompletionRequest {
        owner: owner.to_string(),
        system_prompt: conversation.system_prompt,
        history: conversation.history,
        user_message: conversation.user_message,
        tools: conversation.tools,
        media: conversation.media,
        sampler_config: options.sampler,
        max_response_tokens: Some(options.max_tokens),
        template_variables: options.template_variables,
        fresh_context: options.fresh_context,
        refuse_without_room_for: options.refuse_without_room_for,
    }
}

impl EmbeddingModel for EmbeddingHandle {
    fn embed_many(&self, inputs: &[String]) -> Result<Vec<Embedding>, EmbedFailure> {
        EmbeddingHandle::embed_many(self, inputs).map_err(|failure| match failure.error {
            EmbedError::TooLong { .. } | EmbedError::Tokenize(_) => EmbedFailure::Input {
                index: failure.index,
                reason: failure.error.to_string(),
            },
            other => EmbedFailure::Engine(ServeError::Embed(other)),
        })
    }
}

impl RankingModel for EmbeddingHandle {
    fn rank(&self, request: RankRequest) -> Result<Vec<RankedDocument>, RankFailure> {
        EmbeddingHandle::rank(self, request).map_err(|failure| {
            if !failure.error.is_input_fault() {
                return RankFailure::Engine(ServeError::Engine(failure.error.to_string()));
            }
            match failure.document {
                Some(index) => RankFailure::Document {
                    index,
                    reason: failure.error.to_string(),
                },
                None => RankFailure::Query(failure.error.to_string()),
            }
        })
    }
}

impl InProcessRuntime {
    /// Refuses a load whose weights, context and stored prefixes do not fit
    /// together, before any weight is read. They are reserved one after the
    /// other, so without this a context that does not fit would be refused
    /// only once the weights were in memory (specs/0162, MST-2). Drafters
    /// that are in the way go here, so the files are not verified again for
    /// them (specs/0174, DRM-24).
    fn ensure_room(&self, peak_bytes: u64) -> Result<(), ServeError> {
        let whole_load = self
            .budget
            .reserve_making_room(peak_bytes, "The model with its context")
            .map_err(LoadModelError::from)?;
        drop(whole_load);
        Ok(())
    }

    fn load_pooled(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let mut bundle = self.store.verified_bundle(info.digest)?;
        // Nothing is written with a pooled model, so nothing is drafted.
        drop(bundle.take_drafter());
        let (device, planned) = plan_pooled_load(&bundle, settings)?;
        self.ensure_room(planned.peak(0))?;
        let model = Arc::new(get_model(
            session,
            bundle,
            device,
            self.budget.threads(),
            &self.budget,
        )?);
        // An input or a pair is at most the model's context, within the
        // site's context size (VEN-24, RRK-7).
        let context_tokens = model.max_ctx().min(settings.context_tokens);
        if info.role.is_reranking() {
            let ranking = EmbeddingHandle::start_reranker(model, context_tokens)?;
            Ok(RuntimeModel::Ranking(Arc::new(ranking)))
        } else {
            let embedding = EmbeddingHandle::start(model, context_tokens)?;
            Ok(RuntimeModel::Embedding(Arc::new(embedding)))
        }
    }

    fn load_chat(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        // A language model is read once into the runtime's buffers, on the
        // CPU or a GPU, so it is verified in chunks and read in place instead
        // of through a sealed copy held beside them (specs/0137, CVL-2;
        // specs/0140, TBR-4).
        let bundle = self.store.verified_bundle_chunked(info.digest)?;
        let plan = plan_chat_load(&bundle, info, settings, &self.budget)?;
        let engine_settings = plan.engine.for_context(settings.context_tokens);
        let park_tag = ParkTag {
            model: info.digest.to_string(),
            settings: engine_settings.clone(),
        };
        // Parked prefixes of another model or configuration can never be
        // used by this load, so their memory is freed before it reserves its
        // own (specs/0143, PRK-3).
        if settings.prefix_park_seconds == 0 {
            self.prefix_park.release();
        } else {
            self.prefix_park.release_unless(&park_tag);
        }
        self.ensure_room(plan.peak(self.prefix_park.reserved_bytes()))?;
        let (model, record) = load_unrecorded(
            session,
            bundle,
            plan.device,
            self.budget.threads(),
            &self.budget,
        )?;
        let facts = model.loaded_facts();
        let park_tag = (settings.prefix_park_seconds > 0).then_some(park_tag);
        let engine = ModelEngine::start_with_park(
            Arc::new(model),
            engine_settings,
            Some((Arc::clone(&self.prefix_park), park_tag)),
        )
        .map_err(|refusal| record.start_refusal_recorded(refusal))?;
        // A load that cannot be recorded is not handed out (specs/0003,
        // LOG-6).
        record
            .record_loaded(
                &facts
                    .with_cache(engine.cache())
                    .with_drafter(engine.drafter()),
                None,
            )
            .map_err(LoadModelError::SecurityLog)?;
        Ok(RuntimeModel::Chat(Arc::new(engine)))
    }
}

impl ModelRuntime for InProcessRuntime {
    type Chat = ModelEngine;
    type Embedding = EmbeddingHandle;
    type Ranking = EmbeddingHandle;

    fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        self.budget
            .set_compute_priority(WirePriority::of(settings.compute_priority).compute_priority());
        if info.role.is_pooled() {
            self.load_pooled(session, info, settings)
        } else {
            self.load_chat(session, info, settings)
        }
    }

    fn budget_bytes(&self) -> u64 {
        self.budget.memory_bytes()
    }

    fn reserved_bytes(&self) -> u64 {
        self.budget.reserved_bytes()
    }

    fn free_spare_memory(&self) -> bool {
        self.budget.free_every_spare()
    }

    fn spare_bytes(&self) -> u64 {
        self.budget.spare_bytes()
    }

    fn runs_in_workers(&self) -> bool {
        false
    }

    fn reads_verified_chunks(&self) -> bool {
        anet_trust::MODEL_FILES_ARE_SEALED_COPIES
    }

    fn prefix_park(&self) -> Option<&PrefixPark> {
        Some(&self.prefix_park)
    }

    fn board_serves(&self, _digest: Sha256Digest) -> bool {
        false
    }
}

/// The device the site's settings name for language models the engine runs itself (SRV-16); the
/// NPU runs only models compiled for it on the Intel language worker (specs/0108 INP-6). A GPU
/// load is told the context the model will be served with (specs/0126, MOE-9).
pub fn compute_device(settings: &ServeSettings, pooled: bool) -> Result<ComputeDevice, ServeError> {
    match settings.device {
        ServeDevice::Cpu => Ok(ComputeDevice::Cpu {
            repack: settings.repack,
        }),
        ServeDevice::Gpu => Ok(ComputeDevice::Gpu {
            serving: LoadSettings::of(settings, WeightReading::default()).serving_context(pooled),
        }),
        ServeDevice::Npu => Err(ServeError::Engine(
            "the site's serve.device is npu, and the engine runs GGUF models on the cpu or gpu only; models for the NPU are OpenVINO IR with an NPU blob compiled on the build machine".to_string(),
        )),
    }
}

/// The device a new site's language models run on, and a sentence for the
/// person setting it up (specs/0140, TBR-3): the GPU in a CUDA build that
/// finds a discrete NVIDIA card with a new enough driver, else the CPU.
pub fn new_site_device() -> (ServeDevice, String) {
    match anet_explain::memory::usable_cuda_card() {
        Ok(Some(card)) => (
            ServeDevice::Gpu,
            format!("language models run on the GPU ({card})"),
        ),
        Ok(None) => (
            ServeDevice::Cpu,
            "language models run on the CPU".to_string(),
        ),
        Err(reason) => (
            ServeDevice::Cpu,
            format!("language models run on the CPU, because the GPU cannot be used: {reason}"),
        ),
    }
}

pub struct ManagedEngine<R: ModelRuntime> {
    store: Arc<ModelStore>,
    access: Arc<AccessControl>,
    log: Arc<SecurityLog>,
    runtime: R,
    loaded: Mutex<HashMap<String, LoadedModel<R>>>,
    /// Held for the whole of a load, so two requests for the same cold
    /// model load it once and `loaded` is never locked across a load.
    loading: Mutex<()>,
    cache_owners: Arc<CacheOwners>,
    /// What the service's metrics page counts (specs/0150).
    metrics: Arc<crate::metrics::Metrics>,
}

/// The engine whose language models live in this process, with the NPU
/// card's beside them (specs/0094).
pub type InProcessEngine = ManagedEngine<WithCard<InProcessRuntime>>;

impl ManagedEngine<WithCard<InProcessRuntime>> {
    pub fn new(
        store: Arc<ModelStore>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        budget: Arc<EngineBudget>,
        card_workers: Option<CardWorkers>,
        language_workers: crate::lm_worker::LanguageWorkerSet,
        boards: crate::board::Boards,
    ) -> Self {
        let runtime = InProcessRuntime {
            store: Arc::clone(&store),
            budget: Arc::clone(&budget),
            prefix_park: Arc::new(PrefixPark::new()),
        };
        let runtime = WithCard::new(
            runtime,
            card_workers,
            language_workers,
            boards,
            Arc::clone(&store),
            budget,
        );
        Self::with_runtime(store, access, log, runtime)
    }
}

impl<R: ModelRuntime> ManagedEngine<R> {
    /// The chat model loaded under `name`, held in use until the guard is
    /// dropped; an embedding model under that name is the wrong role.
    fn chat_model(
        &self,
        name: &str,
        keep_alive_seconds: Option<i64>,
    ) -> Result<(Arc<R::Chat>, InFlightGuard), ServeError> {
        let mut loaded = self.lock_loaded();
        let model = loaded
            .get_mut(name)
            .ok_or_else(|| ServeError::Engine(format!("model {name:?} is not loaded")))?;
        let chat = match &model.runtime_model {
            RuntimeModel::Chat(chat) => Arc::clone(chat),
            RuntimeModel::Embedding(_) | RuntimeModel::Ranking(_) => {
                return Err(ServeError::ModelRole {
                    model: name.to_string(),
                    role: model.info.role.to_string(),
                    wanted: ModelRole::EXPLANATION,
                });
            }
        };
        let in_flight = model.take_in_flight(keep_alive_seconds);
        Ok((chat, in_flight))
    }

    pub fn with_runtime(
        store: Arc<ModelStore>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        runtime: R,
    ) -> Self {
        Self {
            store,
            access,
            log,
            runtime,
            loaded: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
            cache_owners: Arc::new(CacheOwners::default()),
            metrics: Arc::new(crate::metrics::Metrics::default()),
        }
    }

    fn lock_loaded(&self) -> MutexGuard<'_, HashMap<String, LoadedModel<R>>> {
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The language-model bundles by name, highest version per name.
    fn catalogue(&self, session: &Session) -> Result<Vec<(String, BundleSummary)>, ServeError> {
        let by_name = served_versions(self.store.list(session)?);
        let mut entries: Vec<(String, BundleSummary)> = by_name.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(entries)
    }

    fn resolve(
        &self,
        session: &Session,
        name: &str,
        settings: &ServeSettings,
    ) -> Result<ModelInfo, ServeError> {
        let summary = self.served_bundle(session, name)?;
        self.info_of(name, summary, false, None, settings, settings)
    }

    fn served_bundle(&self, session: &Session, name: &str) -> Result<BundleSummary, ServeError> {
        self.catalogue(session)?
            .into_iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, summary)| summary)
            .ok_or_else(|| ServeError::UnknownModel(name.to_string()))
    }

    /// The listing's view of one bundle, with the estimate of what loading
    /// it at `settings`, the model's own, reserves (MEM-10). A drafter is
    /// loaded with the next load, so its room follows from
    /// `when_loaded_again`.
    fn info_of(
        &self,
        name: &str,
        summary: BundleSummary,
        loaded: bool,
        report: Option<CacheReport>,
        settings: &ServeSettings,
        when_loaded_again: &ServeSettings,
    ) -> Result<ModelInfo, ServeError> {
        let differing = |now: ModelLimits, again: ModelLimits| (now != again).then_some(again);
        if summary.role.is_micro_chat() {
            return Ok(board_model_info(name, summary, loaded));
        }
        if runs_on_card(&summary.entry) {
            let mut info = card_model_info(name, summary, loaded)?;
            info.limits = Some(settings.limits());
            info.limits_when_loaded_again =
                differing(settings.limits(), when_loaded_again.limits());
            return Ok(info);
        }
        if let Some(runtime) = crate::lm_worker::LanguageRuntime::of_entry(&summary.entry) {
            let mut info = language_model_info(name, summary, loaded, runtime, settings.limits())?;
            info.limits_when_loaded_again =
                differing(settings.limits(), when_loaded_again.limits());
            return Ok(info);
        }
        // A chat model's context has a sequence for every request it
        // computes at once (specs/0063), and its load reserves the store
        // of its finished prompts beside it (specs/0065, HPS-8); an
        // embedding model's or a reranker's context has its own count and
        // no store.
        let pooled = summary.role.is_pooled();
        let unreadable = |error: anet_explain::errors::MemoryError| ServeError::Estimate {
            model: name.to_string(),
            error,
        };
        let header = merged_header(&summary.part_paths).map_err(unreadable)?;
        let description = anet_gguf::ModelDescription::of_header(&header)
            .map_err(|error| unreadable(anet_explain::errors::MemoryError::from(error)))?;
        let has_own_tool_format = if pooled {
            None
        } else {
            let answer = anet_explain::has_own_tool_format(&header)
                .map_err(|error| unreadable(anet_explain::errors::MemoryError::from(error)))?;
            Some(answer)
        };
        let text_completion = if pooled {
            None
        } else {
            let digests = &summary.part_digests;
            Some(TextCompletionFacts::of(&header, name, digests, settings)?)
        };
        let companions = if pooled {
            Companions::default()
        } else {
            companions_of(&summary).map_err(unreadable)?
        };
        let served_as = match text_completion {
            None => ServedAs::Pooled,
            Some(facts) if facts.is_completion_only => ServedAs::CompletionOnly,
            Some(_) => ServedAs::Chat,
        };
        let context_follows_the_machine = when_loaded_again.context_follows_the_machine();
        let sized = |settings: &ServeSettings| {
            self.sized_settings(settings, &header, companions, served_as)
                .map_err(unreadable)
        };
        let (settings, when_loaded_again) = (&sized(settings)?, &sized(when_loaded_again)?);
        let load_settings = LoadSettings::of(settings, self.weight_reading());
        let (estimated_bytes, prefix_store_megabytes, cache, drafter) = if pooled {
            let bytes = pooled_estimate(&load_settings, &header).map_err(unreadable)?;
            (bytes, 0, None, None)
        } else {
            let mut cache = load_settings
                .outlook(&header, companions, self.runtime.budget_bytes())
                .map_err(unreadable)?;
            cache.loaded = report;
            let load_at = |precision| {
                let reservation = load_settings.chat_reservation(&header, companions, precision)?;
                let megabytes = prefix_store_megabytes_for(
                    settings.prefix_store_megabytes,
                    reservation.state_bytes,
                    self.runtime.budget_bytes(),
                    reservation.kept(),
                );
                let store_bytes = WireEngineSettings::of(settings, megabytes, CacheChoice::FULL)
                    .prefix_store_bytes();
                Ok((reservation.peak(store_bytes), megabytes))
            };
            if cache.needs.eight_bit_bytes.is_some() {
                let (bytes, _) = load_at(CachePrecision::EightBit).map_err(unreadable)?;
                cache.eight_bit_load_bytes = Some(bytes);
            }
            let precision = cache.listed_precision();
            let (bytes, megabytes) = load_at(precision).map_err(unreadable)?;
            let budget_bytes = self.runtime.budget_bytes();
            let drafter = StoredDrafter {
                digest: summary.drafter_digest,
                room: LoadSettings::of(when_loaded_again, self.weight_reading())
                    .room_in_the_next_load(&header, companions, budget_bytes)
                    .map_err(unreadable)?,
            };
            (bytes, megabytes, Some(cache), Some(drafter))
        };
        let media = match &summary.projector_path {
            Some(path) => projector_media(path).map_err(|error| ServeError::Estimate {
                model: name.to_string(),
                error: anet_explain::errors::MemoryError::from(error),
            })?,
            None => Vec::new(),
        };
        Ok(ModelInfo {
            name: name.to_string(),
            role: summary.role,
            digest: summary.digest,
            file_digests: summary.part_digests,
            version: summary.version,
            signer: summary.signer,
            bytes: summary.bytes,
            estimated_bytes,
            loaded,
            media,
            prefix_store_megabytes,
            host: ModelHost::Engine,
            description: Some(description),
            has_own_tool_format,
            text_completion,
            limits: Some(settings.limits()),
            limits_when_loaded_again: differing(settings.limits(), when_loaded_again.limits()),
            context_follows_the_machine,
            cache,
            drafter,
        })
    }

    /// `settings` with the context and the answer limit a model is served
    /// with where the site left them open (specs/0182, RFW-1 and RFW-4).
    fn sized_settings(
        &self,
        settings: &ServeSettings,
        header: &anet_gguf::GgufHeader,
        companions: Companions,
        served_as: ServedAs,
    ) -> Result<ServeSettings, anet_explain::errors::MemoryError> {
        let context_tokens = LoadSettings::of(settings, self.weight_reading())
            .sized_for(header, companions, served_as, self.runtime.budget_bytes())?
            .context_tokens;
        Ok(with_context_of(settings, context_tokens))
    }

    /// Loads `info` with the limits it is listed with. Where the site left
    /// the context open and others hold the memory for it, the model is
    /// tried once more with the context that has room (specs/0182, RFW-3).
    fn load_as_listed_or_shorter(
        &self,
        session: &Session,
        info: ModelInfo,
        settings: &ServeSettings,
    ) -> Result<(ModelInfo, RuntimeModel<R>), ServeError> {
        let of_the_model = |info: &ModelInfo| match info.limits {
            Some(limits) => settings.clone().with_limits(limits),
            None => settings.clone(),
        };
        let refusal = match self.load_making_room(session, &info, &of_the_model(&info)) {
            Ok(runtime_model) => return Ok((info, runtime_model)),
            Err(refusal) => refusal,
        };
        let Some(shortened) = self.settings_beside_others(session, &info, settings, &refusal)?
        else {
            return Err(refusal);
        };
        tracing::warn!(
            model = %info.name,
            context_tokens = shortened.context_tokens,
            refusal = refusal.for_the_log(),
            "less memory is asked for, since others hold what the whole context needs"
        );
        let mut info = self.resolve(session, &info.name, &shortened)?;
        info.context_follows_the_machine = true;
        let runtime_model = self.load_making_room(session, &info, &shortened)?;
        Ok((info, runtime_model))
    }

    /// The settings `info` can be loaded with beside what others hold, its
    /// conversation store included; `None` where asking for less cannot help.
    fn settings_beside_others(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
        refusal: &ServeError,
    ) -> Result<Option<ServeSettings>, ServeError> {
        let Some(refused_at) = info
            .limits
            .filter(|_| info.context_follows_the_machine && !info.role.is_pooled())
            .map(|limits| limits.context_tokens)
        else {
            return Ok(None);
        };
        let on_a_card = settings.device == ServeDevice::Gpu;
        let Some(lacking) = crate::room::lacks_memory(refusal, on_a_card) else {
            return Ok(None);
        };
        let summary = self.served_bundle(session, &info.name)?;
        let load = LoadSettings::of(settings, self.weight_reading());
        let free_bytes = self.free_bytes();
        let shorter = || {
            let header = merged_header(&summary.part_paths)?;
            let companions = companions_of(&summary)?;
            let context = match lacking {
                crate::room::LacksMemory::OnTheCard => LoadSettings::least_chat_context(&header)?,
                crate::room::LacksMemory::InTheBudget => {
                    load.chat_context_in(&header, companions, ContextRoom::Free(free_bytes))?
                }
            };
            let store = load.store_megabytes_within(&header, companions, context, free_bytes)?;
            Ok((context, store))
        };
        let (context, store) = shorter().map_err(|error| ServeError::Estimate {
            model: info.name.clone(),
            error,
        })?;
        let has_a_smaller_store = lacking == crate::room::LacksMemory::InTheBudget
            && settings.prefix_store_megabytes.is_none()
            && store < info.prefix_store_megabytes;
        if context > refused_at || (context == refused_at && !has_a_smaller_store) {
            return Ok(None);
        }
        let mut shortened = with_context_of(settings, context);
        shortened.prefix_store_megabytes.get_or_insert(store);
        Ok(Some(shortened))
    }

    /// Starts an answer of a loaded chat model for the session's owner. The
    /// model stays in use until the handle is dropped.
    fn start_on(
        &self,
        session: &Session,
        name: &str,
        keep_alive_seconds: Option<i64>,
        start: impl FnOnce(&R::Chat, &str) -> Result<RunningCompletion, ServeError>,
    ) -> Result<CompletionHandle, ServeError> {
        let (chat, in_flight) = self.chat_model(name, keep_alive_seconds)?;
        let owner = session.cache_owner();
        let owner_completion = self.cache_owners.begin_completion(&owner);
        let running = start(&chat, &owner)?;
        let cache_precision = chat.cache().map(|cache| cache.precision);
        let handle = CompletionHandle::new(
            running.completion,
            running.end,
            Box::new(move || {
                drop(in_flight);
                drop(owner_completion);
            }),
        )
        .with_cache_precision(cache_precision);
        Ok(match running.failure {
            Some(failure) => handle.with_failure_source(failure),
            None => handle,
        })
    }

    /// Unloads the unpinned idle model that has been idle longest, for
    /// room. Called by a load, so under the `loading` mutex.
    fn unload_one_idle(&self, session: &Session) -> Result<(), ServeError> {
        let victim = take_longest_idle(&mut self.lock_loaded());
        match victim {
            Some(model) => self.release(Some(session), model, UnloadReason::MakingRoom),
            None => Err(ServeError::NoIdleModel),
        }
    }

    /// Unloads idle models until one more fits under the site's limit on
    /// loaded models. Called by a load, so under the `loading` mutex.
    fn unload_down_to_room_for_one_more(
        &self,
        session: &Session,
        settings: &ServeSettings,
    ) -> Result<(), ServeError> {
        while self.lock_loaded().len() >= settings.max_loaded_models as usize {
            self.unload_one_idle(session)?;
        }
        Ok(())
    }

    /// Records the unload of a model already taken out of the table and
    /// lets go of its runtime, which can take as long as a worker takes to
    /// stop. The caller holds the `loading` mutex and not the table's lock
    /// (specs/0120, LCS-3).
    fn release(
        &self,
        session: Option<&Session>,
        model: LoadedModel<R>,
        reason: UnloadReason,
    ) -> Result<(), ServeError> {
        if let RuntimeModel::Chat(chat) = &model.runtime_model {
            chat.begin_unload();
        }
        self.record_unloaded(session, &model, reason)?;
        drop(model);
        Ok(())
    }

    fn free_bytes(&self) -> u64 {
        self.runtime
            .budget_bytes()
            .saturating_sub(self.runtime.reserved_bytes())
    }

    /// The runtime's load of `info`, making room while the budget refuses
    /// it: first the drafters, without which their models answer all the
    /// same (specs/0174, DRM-24), then the prefixes parked for a model that
    /// is not loaded, which nothing uses (specs/0143, PRK-3), then idle
    /// models, longest idle first (specs/0162, MST-2).
    fn load_making_room(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<R>, ServeError> {
        let outcome = crate::room::load_making_room(
            || self.runtime.load(session, info, settings),
            |lacking| {
                crate::room::free_one(
                    lacking,
                    &OtherModels {
                        engine: self,
                        session,
                    },
                )
            },
        );
        match (outcome, &info.cache) {
            (Err(refusal @ ServeError::Budget(_)), Some(cache)) => {
                let room = self.free_bytes();
                let eight_bit_would_load = !cache.asks_for_eight_bits()
                    && cache
                        .eight_bit_load_bytes
                        .is_some_and(|bytes| bytes <= room);
                Err(ServeError::MemoryRefusal {
                    refusal: Box::new(refusal),
                    needs: cache.needs_sentence(eight_bit_would_load),
                })
            }
            (outcome, _) => outcome,
        }
    }

    fn lock_loading(&self) -> MutexGuard<'_, ()> {
        self.loading.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn record_unloaded(
        &self,
        session: Option<&Session>,
        model: &LoadedModel<R>,
        reason: UnloadReason,
    ) -> Result<(), ServeError> {
        let mut event = SecurityEvent::new(SecurityEventKind::ModelUnloaded, SOURCE)
            .field("model", model.info.name.as_str())
            .field("bundle", model.info.digest)
            .field("reason", reason.name());
        if let Some(session) = session {
            event = event.field("principal", self.access.pseudonym(session.principal())?);
        }
        self.log.record(event)?;
        self.metrics.count_unload(&model.info.name, reason.name());
        Ok(())
    }

    fn with_pins(&self, name: &str, change: impl FnOnce(&mut u32)) -> Result<(), ServeError> {
        let mut loaded = self.lock_loaded();
        let model = loaded
            .get_mut(name)
            .ok_or_else(|| ServeError::Engine(format!("model {name:?} is not loaded")))?;
        change(&mut model.pins);
        Ok(())
    }
}

/// What the rest of the service holds beside a load.
struct OtherModels<'a, R: ModelRuntime> {
    engine: &'a ManagedEngine<R>,
    session: &'a Session,
}

impl<R: ModelRuntime> HeldMemory for OtherModels<'_, R> {
    fn free_bytes(&self) -> u64 {
        self.engine.free_bytes()
    }

    fn drafter_bytes(&self) -> u64 {
        self.engine.runtime.spare_bytes()
    }

    fn free_drafters(&self) -> bool {
        self.engine.runtime.free_spare_memory()
    }

    fn parked_prefix_bytes(&self) -> u64 {
        self.engine
            .runtime
            .prefix_park()
            .map_or(0, PrefixPark::reserved_bytes)
    }

    /// Drops the store parked for an unloaded model.
    fn release_parked_prefixes(&self) -> bool {
        self.engine
            .runtime
            .prefix_park()
            .is_some_and(PrefixPark::release)
    }

    fn has_idle_model(&self) -> bool {
        longest_idle(&self.engine.lock_loaded()).is_some()
    }

    fn unload_one_idle(&self) -> Result<bool, ServeError> {
        match self.engine.unload_one_idle(self.session) {
            Ok(()) => Ok(true),
            Err(ServeError::NoIdleModel) => Ok(false),
            Err(error) => Err(error),
        }
    }
}

/// Takes the unpinned model with no request in flight that has been idle
/// longest out of the table. The test and the removal share one hold of the
/// table's lock, so a request that began meanwhile keeps its model
/// (specs/0120, LCS-2).
fn take_longest_idle<R: ModelRuntime>(
    loaded: &mut HashMap<String, LoadedModel<R>>,
) -> Option<LoadedModel<R>> {
    let name = longest_idle(loaded)?;
    loaded.remove(&name)
}

fn longest_idle<R: ModelRuntime>(loaded: &HashMap<String, LoadedModel<R>>) -> Option<String> {
    loaded
        .iter()
        .filter(|(_, model)| !model.pinned())
        .filter_map(|(name, model)| model.idle().map(|idle| (idle, name.clone())))
        .max_by_key(|(idle, _)| *idle)
        .map(|(_, name)| name)
}

/// Takes one unpinned model that has been idle past its keep-alive out of
/// the table, under the same rule as `take_longest_idle`. A negative
/// keep-alive keeps a model for ever.
fn take_one_idle_past_keep_alive<R: ModelRuntime>(
    loaded: &mut HashMap<String, LoadedModel<R>>,
    default_keep_alive_seconds: i64,
) -> Option<LoadedModel<R>> {
    let name = loaded
        .iter()
        .filter(|(_, model)| !model.pinned())
        .find(|(_, model)| {
            let keep_alive = model
                .keep_alive_override
                .unwrap_or(default_keep_alive_seconds);
            let Ok(keep_alive) = u64::try_from(keep_alive) else {
                return false;
            };
            model
                .idle()
                .is_some_and(|idle| idle >= Duration::from_secs(keep_alive))
        })
        .map(|(name, _)| name.clone())?;
    loaded.remove(&name)
}

/// Whether the bundle `digest` is the one in memory under `name`. A newer
/// version imported under a loaded name is not loaded until the name is
/// unloaded and loaded again (specs/0120, LCS-4).
fn bundle_is_loaded<R: ModelRuntime>(
    loaded: &HashMap<String, LoadedModel<R>>,
    name: &str,
    digest: Sha256Digest,
) -> bool {
    loaded
        .get(name)
        .is_some_and(|model| model.info.digest == digest)
}

/// Whether a bundle the engine holds is listed as loaded: a board chat model only while the
/// board serves it (specs/0144, LCF-7).
fn listed_as_loaded(
    held_by_engine: bool,
    role: &ModelRole,
    board_serves: impl FnOnce() -> bool,
) -> bool {
    held_by_engine && (!role.is_micro_chat() || board_serves())
}

pub(crate) fn runs_on_card(entry: &str) -> bool {
    matches!(
        anet_decide::model::EntryFormat::from_entry_name(entry),
        Some(anet_decide::model::EntryFormat::Hef)
    )
}

/// A model compiled for an NPU card has no GGUF header to estimate from: its
/// host memory is the sealed copy the worker maps and the runtime's own copy
/// while it sends the model to the card, so twice the entry (CCR-1). What it
/// reads comes from its embedded configuration (specs/0099 SPL-6); a speech
/// model signed with a chat role is refused here, as its load would be.
fn card_model_info(
    name: &str,
    summary: BundleSummary,
    loaded: bool,
) -> Result<ModelInfo, ServeError> {
    let compiled_model = |reason: String| ServeError::CompiledModel {
        model: name.to_string(),
        reason,
    };
    let kind = anet_npu_card::compiled::compiled_kind(&summary.entry_path)
        .map_err(|error| compiled_model(error.to_string()))?;
    let media = match kind {
        CompiledKind::Text => Vec::new(),
        CompiledKind::Vision => vec!["vision"],
        CompiledKind::Speech => {
            return Err(compiled_model(
                "it is a speech-to-text model, which takes the role transcription".to_string(),
            ));
        }
    };
    Ok(card_listing(name, summary, loaded, media))
}

fn companions_of(summary: &BundleSummary) -> Result<Companions, anet_explain::errors::MemoryError> {
    Ok(Companions {
        projector_tensor_bytes: summary
            .projector_path
            .as_deref()
            .map(tensor_bytes_of)
            .transpose()?,
    })
}

/// What the tensors of a GGUF file take, as a load counts a projector's.
pub(crate) fn tensor_bytes_of(path: &Path) -> Result<u64, anet_gguf::GgufError> {
    let header = anet_gguf::read(path)?;
    Ok(header
        .tensors
        .iter()
        .fold(0, |total, tensor| total.saturating_add(tensor.bytes)))
}

/// What the load of an embedding model or a reranker reserves at its peak:
/// what it keeps, and the sealed copy it is read from while its tensors are
/// repacked.
fn pooled_estimate(
    settings: &LoadSettings,
    header: &anet_gguf::GgufHeader,
) -> Result<u64, anet_explain::errors::MemoryError> {
    let estimate = settings.estimate_pooled(header)?;
    let reads_a_copy = matches!(settings.device, ServeDevice::Cpu)
        && anet_trust::MODEL_FILES_ARE_SEALED_COPIES
        && estimate.model.repack > 0;
    let copy_bytes = if reads_a_copy {
        header.data_offset.saturating_add(header.data_size)
    } else {
        0
    };
    Ok(estimate.kept_reservation().saturating_add(copy_bytes))
}

/// The listing of a bundle whose entry runs on the card, reserving twice the entry.
/// A chat model on a board (specs/0073, DGW-3): it runs on the board, so it reserves nothing of the
/// engine's budget; the service holds the file only while it uploads it.
fn board_model_info(name: &str, summary: BundleSummary, loaded: bool) -> ModelInfo {
    ModelInfo {
        name: name.to_string(),
        role: summary.role,
        digest: summary.digest,
        file_digests: summary.part_digests,
        version: summary.version,
        signer: summary.signer,
        bytes: summary.bytes,
        estimated_bytes: 0,
        loaded,
        media: Vec::new(),
        prefix_store_megabytes: 0,
        host: ModelHost::Board,
        description: None,
        has_own_tool_format: None,
        text_completion: None,
        limits: None,
        limits_when_loaded_again: None,
        context_follows_the_machine: false,
        cache: None,
        drafter: None,
    }
}

pub(crate) fn card_listing(
    name: &str,
    summary: BundleSummary,
    loaded: bool,
    media: Vec<&'static str>,
) -> ModelInfo {
    ModelInfo {
        name: name.to_string(),
        role: summary.role,
        digest: summary.digest,
        file_digests: summary.part_digests,
        version: summary.version,
        signer: summary.signer,
        bytes: summary.bytes,
        estimated_bytes: summary.bytes.saturating_mul(2),
        loaded,
        media,
        prefix_store_megabytes: 0,
        host: ModelHost::NpuCard,
        description: None,
        has_own_tool_format: None,
        text_completion: None,
        limits: None,
        limits_when_loaded_again: None,
        context_follows_the_machine: false,
        cache: None,
        drafter: None,
    }
}

/// A language model a language worker runs, listed with what its load there reserves (specs/0100
/// ILM-4, specs/0107 NAB-6); a bundle whose weights or configuration cannot be read is left out.
fn language_model_info(
    name: &str,
    summary: BundleSummary,
    loaded: bool,
    runtime: crate::lm_worker::LanguageRuntime,
    limits: ModelLimits,
) -> Result<ModelInfo, ServeError> {
    let estimated_bytes =
        crate::lm_worker::estimated_bytes(runtime, &summary.entry_path, limits.context_tokens)
            .map_err(|reason| ServeError::WorkerModel {
                model: name.to_string(),
                worker: runtime.label(),
                reason,
            })?;
    Ok(ModelInfo {
        name: name.to_string(),
        role: summary.role,
        digest: summary.digest,
        file_digests: summary.part_digests,
        version: summary.version,
        signer: summary.signer,
        bytes: summary.bytes,
        estimated_bytes,
        loaded,
        media: Vec::new(),
        prefix_store_megabytes: 0,
        host: ModelHost::LanguageWorker(runtime),
        description: None,
        has_own_tool_format: None,
        text_completion: None,
        limits: Some(limits),
        limits_when_loaded_again: None,
        context_follows_the_machine: false,
        cache: None,
        drafter: None,
    })
}

/// `settings` with exactly this context, and the answer limit that goes with
/// it where the site left that open.
fn with_context_of(settings: &ServeSettings, context_tokens: u32) -> ServeSettings {
    let limits = ModelLimits {
        context_tokens,
        max_response_tokens: settings.answer_limit_in(context_tokens),
        ..settings.limits()
    };
    settings.clone().with_limits(limits)
}

/// The header of a model whose tensors may be split over several files.
fn merged_header(
    parts: &[PathBuf],
) -> Result<anet_gguf::GgufHeader, anet_explain::errors::MemoryError> {
    let headers = parts
        .iter()
        .map(|part| anet_gguf::read(part))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(anet_gguf::split::merge_split_parts(headers)?)
}

/// The media a projector's header says it reads (specs/0026, VIS-8).
fn projector_media(path: &Path) -> Result<Vec<&'static str>, anet_gguf::GgufError> {
    let header = anet_gguf::read(path)?;
    let mut media = Vec::new();
    if header.bool("clip.has_vision_encoder")?.unwrap_or(false) {
        media.push("vision");
    }
    if header.bool("clip.has_audio_encoder")?.unwrap_or(false) {
        media.push("audio");
    }
    Ok(media)
}

/// The bundle served under each name: of the language models among
/// `bundles`, the one with the highest version.
pub(crate) fn served_versions(bundles: Vec<BundleSummary>) -> HashMap<String, BundleSummary> {
    let mut by_name: HashMap<String, BundleSummary> = HashMap::new();
    for summary in bundles {
        if !summary.role.is_language_model() && !summary.role.is_micro_chat() {
            continue;
        }
        let name = model_name(&summary.entry);
        match by_name.get(&name) {
            Some(existing) if existing.version >= summary.version => {}
            _ => {
                by_name.insert(name, summary);
            }
        }
    }
    by_name
}

/// The name a bundle is served under: its entry file without the
/// extension, as `anet import --name` writes it.
pub fn model_name(entry: &str) -> String {
    Path::new(entry)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| entry.to_string())
}

impl<R: ModelRuntime> Engine for ManagedEngine<R> {
    /// One bundle whose entry cannot be read is left out of the list and
    /// logged, so it does not hide the others (CCR-1); loading it by name
    /// still answers its error.
    fn models(&self, session: &Session) -> Result<Vec<ModelInfo>, ServeError> {
        let site = self.access.settings().serve;
        if site.device == ServeDevice::Gpu {
            // The first look for the card starts the runtime, which no
            // request that needs the table is to wait for.
            anet_explain::memory::gpu_traits();
        }
        let loaded = self.lock_loaded();
        let mut models = Vec::new();
        for (name, summary) in self.catalogue(session)? {
            let digest = summary.digest;
            let is_loaded = listed_as_loaded(
                bundle_is_loaded(&loaded, &name, digest),
                &summary.role,
                || self.runtime.board_serves(digest),
            );
            let loaded_limits = loaded
                .get(&name)
                .filter(|_| is_loaded)
                .and_then(|model| model.info.limits);
            let report = loaded
                .get(&name)
                .filter(|_| is_loaded)
                .and_then(|model| model.runtime_model.cache());
            let when_loaded_again = site.clone().for_model(&name);
            let settings = match loaded_limits {
                Some(limits) => site.clone().with_limits(limits),
                None => when_loaded_again.clone(),
            };
            let info = self.info_of(
                &name,
                summary,
                is_loaded,
                report,
                &settings,
                &when_loaded_again,
            );
            match info {
                Ok(info) => models.push(info),
                Err(
                    error @ (ServeError::Estimate { .. }
                    | ServeError::CompiledModel { .. }
                    | ServeError::WorkerModel { .. }),
                ) => {
                    tracing::warn!(model = %name, bundle = %digest, %error, "model left out of the list");
                }
                Err(error) => return Err(error),
            }
        }
        Ok(models)
    }

    fn load(&self, session: &Session, name: &str) -> Result<ModelInfo, ServeError> {
        let _loading = self.lock_loading();
        let already_loaded = self
            .lock_loaded()
            .get(name)
            .map(|model| (model.info.clone(), model.runtime_model.share()));
        if let Some((info, runtime_model)) = already_loaded {
            runtime_model.ensure_ready()?;
            return Ok(info);
        }
        let settings = self.access.settings().serve.for_model(name);
        let info = self.resolve(session, name, &settings)?;
        let loaded = self
            .unload_down_to_room_for_one_more(session, &settings)
            .and_then(|()| self.load_as_listed_or_shorter(session, info, &settings));
        // Counted only once the store has resolved the name, so a caller
        // cannot make a series by naming a model (specs/0150, MET-8).
        self.metrics
            .count_load(name, if loaded.is_ok() { "loaded" } else { "refused" });
        let (mut info, runtime_model) = loaded?;
        info.loaded = true;
        if let Some(cache) = &mut info.cache {
            cache.loaded = runtime_model.cache();
        }
        self.lock_loaded().insert(
            name.to_string(),
            LoadedModel {
                info: info.clone(),
                runtime_model,
                in_flight: Arc::new(AtomicU32::new(0)),
                last_used: Arc::new(Mutex::new(Instant::now())),
                keep_alive_override: None,
                pins: 0,
            },
        );
        Ok(info)
    }

    fn with_context(
        &self,
        session: &Session,
        name: &str,
        context_tokens: u32,
    ) -> Result<ModelInfo, ServeError> {
        let settings = self.access.settings().serve.for_model(name);
        let limits = ModelLimits {
            context_tokens,
            ..settings.limits()
        };
        let settings = settings.with_limits(limits);
        settings.validate()?;
        self.resolve(session, name, &settings)
    }

    fn metrics(&self) -> Arc<crate::metrics::Metrics> {
        Arc::clone(&self.metrics)
    }

    fn weight_reading(&self) -> WeightReading {
        WeightReading::of_runtime(self.runtime.reads_verified_chunks())
    }

    fn drafting(&self, session: &Session) -> BTreeMap<String, ModelDrafting> {
        let owner = session.cache_owner();
        self.lock_loaded()
            .iter()
            .filter_map(|(name, model)| match &model.runtime_model {
                RuntimeModel::Chat(chat) => Some((
                    name.clone(),
                    ModelDrafting {
                        drafter: chat.drafter(),
                        of_the_caller: chat.drafting_of(&owner),
                    },
                )),
                RuntimeModel::Embedding(_) | RuntimeModel::Ranking(_) => None,
            })
            .collect()
    }

    fn runs_models_in_workers(&self) -> bool {
        self.runtime.runs_in_workers()
    }

    fn hold_loads(&self) -> MutexGuard<'_, ()> {
        self.lock_loading()
    }

    fn unload(
        &self,
        session: Option<&Session>,
        name: &str,
        reason: UnloadReason,
    ) -> Result<bool, ServeError> {
        let _loading = self.lock_loading();
        let model = {
            let mut loaded = self.lock_loaded();
            let Some(model) = loaded.get(name) else {
                return Ok(false);
            };
            if model.pinned() && reason != UnloadReason::Stopped {
                return Err(ServeError::ModelPinned(name.to_string()));
            }
            if reason == UnloadReason::RequestedWhenIdle
                && model.in_flight.load(Ordering::SeqCst) > 0
            {
                return Err(ServeError::ModelAnswering(name.to_string()));
            }
            loaded
                .remove(name)
                .ok_or_else(|| ServeError::Engine(format!("model {name:?} vanished")))?
        };
        self.release(session, model, reason)?;
        Ok(true)
    }

    fn forget_owners(&self, is_gone: &dyn Fn(&str) -> bool) -> Result<Vec<String>, ServeError> {
        let gone = self.cache_owners.owners_that(is_gone);
        if gone.is_empty() {
            return Ok(gone);
        }
        let chat_models: Vec<Arc<R::Chat>> = self
            .lock_loaded()
            .values()
            .filter_map(|model| match &model.runtime_model {
                RuntimeModel::Chat(chat) => Some(Arc::clone(chat)),
                RuntimeModel::Embedding(_) | RuntimeModel::Ranking(_) => None,
            })
            .collect();
        for owner in &gone {
            for chat in &chat_models {
                chat.forget_owner(owner)?;
            }
            if let Some(park) = self.runtime.prefix_park() {
                park.forget_owner(owner);
            }
            self.cache_owners.dropped_prefixes_of(owner);
        }
        Ok(gone)
    }

    fn unload_idle(&self, default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError> {
        // The sweep runs on the service's timer, which must not wait for a
        // load that takes minutes: while one runs, this sweep is skipped
        // and the next one finds the same idle models (specs/0120, LCS-3).
        let _loading = match self.loading.try_lock() {
            Ok(loading) => loading,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Ok(Vec::new()),
        };
        if let Some(park) = self.runtime.prefix_park() {
            let longest_wait = self.access.settings().serve.prefix_park_seconds;
            park.expire(Duration::from_secs(u64::from(longest_wait)));
        }
        let mut unloaded = Vec::new();
        loop {
            let expired =
                take_one_idle_past_keep_alive(&mut self.lock_loaded(), default_keep_alive_seconds);
            let Some(model) = expired else {
                return Ok(unloaded);
            };
            let name = model.info.name.clone();
            self.release(None, model, UnloadReason::Idle)?;
            unloaded.push(name);
        }
    }

    fn complete(
        &self,
        session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError> {
        self.start_on(session, name, options.keep_alive_seconds, |chat, owner| {
            chat.complete(completion_request(conversation, options, owner))
        })
    }

    fn complete_text(
        &self,
        session: &Session,
        name: &str,
        completion: TextCompletion,
    ) -> Result<CompletionHandle, ServeError> {
        self.start_on(
            session,
            name,
            completion.keep_alive_seconds,
            |chat, owner| {
                chat.complete_text(TextCompletionRequest {
                    owner: owner.to_string(),
                    prompt: completion.prompt,
                    sampler_config: completion.sampler,
                    max_response_tokens: completion.max_tokens,
                    fresh_context: false,
                })
            },
        )
    }

    fn note_use(&self, name: &str, keep_alive_seconds: Option<i64>) -> Result<(), ServeError> {
        self.chat_model(name, keep_alive_seconds).map(drop)
    }

    fn count(
        &self,
        session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<u32, ServeError> {
        // The model stays in use while it counts, so it is not unloaded
        // underneath the count.
        let (chat, _in_flight) = self.chat_model(name, options.keep_alive_seconds)?;
        let tokens = chat.count(completion_request(
            conversation,
            options,
            &session.cache_owner(),
        ))?;
        u32::try_from(tokens)
            .map_err(|_| ServeError::Engine(format!("a count of {tokens} tokens overflows")))
    }

    fn embed(
        &self,
        _session: &Session,
        name: &str,
        part: EmbeddingPart<'_>,
    ) -> Result<EmbeddingBatch, ServeError> {
        let mut loaded = self.lock_loaded();
        let model = loaded
            .get_mut(name)
            .ok_or_else(|| ServeError::Engine(format!("model {name:?} is not loaded")))?;
        let embedding_model = match &model.runtime_model {
            RuntimeModel::Embedding(embedding_model) => Arc::clone(embedding_model),
            RuntimeModel::Chat(_) | RuntimeModel::Ranking(_) => {
                return Err(ServeError::ModelRole {
                    model: name.to_string(),
                    role: model.info.role.to_string(),
                    wanted: ModelRole::EMBEDDING,
                });
            }
        };
        let bundle = model.info.digest;
        let _in_flight = model.take_in_flight(None);
        drop(loaded);
        let embeddings =
            embedding_model
                .embed_many(part.inputs)
                .map_err(|failure| match failure {
                    EmbedFailure::Input { index, reason } => ServeError::Bound {
                        field: "input",
                        reason: format!("input {}: {reason}", part.inputs_before + index),
                    },
                    EmbedFailure::Engine(error) => error,
                })?;
        let mut vectors = Vec::with_capacity(embeddings.len());
        let mut prompt_tokens: u32 = 0;
        for embedding in embeddings {
            prompt_tokens = prompt_tokens.saturating_add(embedding.tokens);
            vectors.push(embedding.vector);
        }
        Ok(EmbeddingBatch {
            vectors,
            prompt_tokens,
            bundle,
        })
    }

    fn rerank(
        &self,
        _session: &Session,
        name: &str,
        request: RankRequest,
    ) -> Result<Vec<RankedDocument>, ServeError> {
        let mut loaded = self.lock_loaded();
        let model = loaded
            .get_mut(name)
            .ok_or_else(|| ServeError::Engine(format!("model {name:?} is not loaded")))?;
        let ranking_model = match &model.runtime_model {
            RuntimeModel::Ranking(ranking_model) => Arc::clone(ranking_model),
            RuntimeModel::Chat(_) | RuntimeModel::Embedding(_) => {
                return Err(ServeError::ModelRole {
                    model: name.to_string(),
                    role: model.info.role.to_string(),
                    wanted: ModelRole::RERANKING,
                });
            }
        };
        let _in_flight = model.take_in_flight(None);
        drop(loaded);
        ranking_model
            .rank(request)
            .map_err(|failure| match failure {
                RankFailure::Document { index, reason } => ServeError::Bound {
                    field: "documents",
                    reason: format!("document {index}: {reason}"),
                },
                RankFailure::Query(reason) => ServeError::Bound {
                    field: "query",
                    reason,
                },
                RankFailure::Engine(error) => error,
            })
    }

    fn pin(&self, name: &str) -> Result<(), ServeError> {
        self.with_pins(name, |pins| *pins = pins.saturating_add(1))
    }

    fn unpin(&self, name: &str) -> Result<(), ServeError> {
        self.with_pins(name, |pins| *pins = pins.saturating_sub(1))
    }

    fn loaded(&self) -> Vec<LoadedSummary> {
        let loaded = self.lock_loaded();
        let mut summaries: Vec<LoadedSummary> = loaded
            .iter()
            .map(|(name, model)| LoadedSummary {
                name: name.clone(),
                digest: model.info.digest,
                in_flight: model.in_flight.load(Ordering::SeqCst),
                idle: model.idle().unwrap_or(Duration::ZERO),
                pinned: model.pinned(),
                keep_alive_seconds: model.keep_alive_override,
                limits: model.info.limits,
                media: model.info.media.clone(),
            })
            .collect();
        summaries.sort_by(|a, b| a.name.cmp(&b.name));
        summaries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubChat;
    struct StubEmbedding;
    struct StubRuntime;

    impl ChatModel for StubChat {
        fn complete(&self, _request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
            Err(ServeError::Engine("the stub completes nothing".to_string()))
        }

        fn complete_text(
            &self,
            _request: TextCompletionRequest,
        ) -> Result<RunningCompletion, ServeError> {
            Err(ServeError::Engine("the stub completes nothing".to_string()))
        }

        fn count(&self, _request: CompletionRequest) -> Result<usize, ServeError> {
            Ok(0)
        }

        fn forget_owner(&self, _owner: &str) -> Result<(), ServeError> {
            Ok(())
        }

        fn begin_unload(&self) {}
    }

    impl EmbeddingModel for StubEmbedding {
        fn embed_many(&self, _inputs: &[String]) -> Result<Vec<Embedding>, EmbedFailure> {
            Ok(Vec::new())
        }
    }

    impl RankingModel for StubEmbedding {
        fn rank(&self, _request: RankRequest) -> Result<Vec<RankedDocument>, RankFailure> {
            Ok(Vec::new())
        }
    }

    impl ModelRuntime for StubRuntime {
        type Chat = StubChat;
        type Embedding = StubEmbedding;
        type Ranking = StubEmbedding;

        fn load(
            &self,
            _session: &Session,
            _info: &ModelInfo,
            _settings: &ServeSettings,
        ) -> Result<RuntimeModel<Self>, ServeError> {
            Err(ServeError::Engine("the stub loads nothing".to_string()))
        }

        fn budget_bytes(&self) -> u64 {
            0
        }

        fn reserved_bytes(&self) -> u64 {
            0
        }

        fn free_spare_memory(&self) -> bool {
            false
        }

        fn spare_bytes(&self) -> u64 {
            0
        }

        fn runs_in_workers(&self) -> bool {
            false
        }

        fn reads_verified_chunks(&self) -> bool {
            false
        }

        fn prefix_park(&self) -> Option<&PrefixPark> {
            None
        }

        fn board_serves(&self, _digest: Sha256Digest) -> bool {
            false
        }
    }

    type Table = HashMap<String, LoadedModel<StubRuntime>>;

    /// specs/0144 LCF-7: a board chat model the engine holds is listed as loaded only while the
    /// board serves it; other models as the engine holds them.
    #[test]
    fn a_board_model_is_listed_loaded_only_while_the_board_serves_it() {
        let board_chat = ModelRole::new(ModelRole::MICRO_CHAT).unwrap();
        let explanation = ModelRole::new(ModelRole::EXPLANATION).unwrap();
        assert!(!listed_as_loaded(true, &board_chat, || false));
        assert!(listed_as_loaded(true, &board_chat, || true));
        assert!(!listed_as_loaded(false, &board_chat, || true));
        assert!(listed_as_loaded(true, &explanation, || false));
        assert!(!listed_as_loaded(false, &explanation, || true));
    }

    fn digest_of(version: u64) -> Sha256Digest {
        Sha256Digest::of_bytes(&version.to_le_bytes())
    }

    fn add_model(table: &mut Table, name: &str, version: u64, idle_for: Duration) {
        let info = ModelInfo {
            name: name.to_string(),
            role: ModelRole::new(ModelRole::EXPLANATION).unwrap(),
            digest: digest_of(version),
            file_digests: Vec::new(),
            version,
            signer: "test".to_string(),
            bytes: 0,
            estimated_bytes: 0,
            loaded: true,
            media: Vec::new(),
            prefix_store_megabytes: 0,
            host: ModelHost::Engine,
            description: None,
            has_own_tool_format: None,
            text_completion: None,
            limits: None,
            limits_when_loaded_again: None,
            context_follows_the_machine: false,
            cache: None,
            drafter: None,
        };
        table.insert(
            name.to_string(),
            LoadedModel {
                info,
                runtime_model: RuntimeModel::Chat(Arc::new(StubChat)),
                in_flight: Arc::new(AtomicU32::new(0)),
                last_used: Arc::new(Mutex::new(
                    Instant::now()
                        .checked_sub(idle_for)
                        .expect("the machine has been up longer than the test's idle time"),
                )),
                keep_alive_override: None,
                pins: 0,
            },
        );
    }

    fn names(table: &Table) -> Vec<&str> {
        let mut names: Vec<&str> = table.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn room_is_made_from_the_longest_idle_model_and_never_from_one_in_use() {
        let mut table = Table::new();
        add_model(&mut table, "busy", 1, Duration::from_secs(900));
        add_model(&mut table, "pinned", 1, Duration::from_secs(800));
        add_model(&mut table, "older", 1, Duration::from_secs(600));
        add_model(&mut table, "newer", 1, Duration::from_secs(60));
        let in_use = table.get_mut("busy").unwrap().take_in_flight(None);
        table.get_mut("pinned").unwrap().pins = 1;

        let taken = take_longest_idle(&mut table).unwrap();
        assert_eq!(taken.info.name, "older");
        let taken = take_longest_idle(&mut table).unwrap();
        assert_eq!(taken.info.name, "newer");
        assert!(take_longest_idle(&mut table).is_none());
        assert_eq!(names(&table), ["busy", "pinned"]);

        drop(in_use);
        let taken = take_longest_idle(&mut table).unwrap();
        assert_eq!(taken.info.name, "busy");
    }

    #[test]
    fn the_idle_sweep_leaves_a_model_with_a_request_in_flight() {
        let mut table = Table::new();
        add_model(&mut table, "busy", 1, Duration::from_secs(900));
        add_model(&mut table, "idle", 1, Duration::from_secs(900));
        add_model(&mut table, "fresh", 1, Duration::ZERO);
        add_model(&mut table, "kept", 1, Duration::from_secs(900));
        let in_use = table.get_mut("busy").unwrap().take_in_flight(None);
        table.get_mut("kept").unwrap().keep_alive_override = Some(-1);

        let taken = take_one_idle_past_keep_alive(&mut table, 300).unwrap();
        assert_eq!(taken.info.name, "idle");
        assert!(take_one_idle_past_keep_alive(&mut table, 300).is_none());
        assert_eq!(names(&table), ["busy", "fresh", "kept"]);

        // A keep-alive of 0 unloads a model the moment its last request
        // ends, and not a moment before.
        assert!(
            take_one_idle_past_keep_alive(&mut table, 0)
                .is_some_and(|model| model.info.name == "fresh")
        );
        assert!(take_one_idle_past_keep_alive(&mut table, 0).is_none());
        drop(in_use);
        assert!(
            take_one_idle_past_keep_alive(&mut table, 0)
                .is_some_and(|model| model.info.name == "busy")
        );
    }

    #[test]
    fn a_bundle_is_loaded_only_when_its_own_digest_is_in_memory() {
        let mut table = Table::new();
        add_model(&mut table, "model", 1, Duration::ZERO);

        assert!(bundle_is_loaded(&table, "model", digest_of(1)));
        assert!(!bundle_is_loaded(&table, "model", digest_of(2)));
        assert!(!bundle_is_loaded(&table, "other", digest_of(1)));
    }
}
