//! The engine's runtime with language models in workers beside it (specs/0094 CCR-2, specs/0100
//! ILM-4, specs/0107 NAB-6): a chat model whose bundle entry is compiled for the card loads through
//! the card worker, one in OpenVINO IR through the Intel language worker, one in the AMD NPU format
//! through the AMD NPU language worker, and every other model through the runtime it wraps, so the
//! engine's budget, keep-alive, pins and caller bookkeeping stay one.

use super::CardWorkers;
use crate::engine::{
    ChatModel, ModelHost, ModelInfo, ModelRuntime, RunningCompletion, RuntimeModel,
};
use crate::errors::ServeError;
use crate::lm_worker::{LanguageRuntime, LanguageWorkerSet, LanguageWorkers};
use anet_explain::chat::CompletionRequest;
use anet_explain::{EngineBudget, TextCompletionRequest};
use anet_trust::{ModelStore, ServeSettings, Session};
use std::sync::Arc;

/// `R` with the card's language models beside it.
pub struct WithCard<R> {
    inner: R,
    /// The card worker `anet serve --npu-card-worker` names; without it a card model is refused.
    card: Option<CardWorkers>,
    /// The language workers `anet serve --lm-worker` and `--npu-lm-worker` name; without a
    /// runtime's worker its models are refused naming the option.
    language: LanguageWorkerSet,
    /// The board chat models run on (specs/0073).
    boards: crate::board::Boards,
    /// The store a board model's file and device signature are read from.
    board_store: Arc<ModelStore>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    store: Arc<ModelStore>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    budget: Arc<EngineBudget>,
}

impl<R> WithCard<R> {
    pub fn new(
        inner: R,
        card: Option<CardWorkers>,
        language: LanguageWorkerSet,
        boards: crate::board::Boards,
        store: Arc<ModelStore>,
        budget: Arc<EngineBudget>,
    ) -> Self {
        let board_store = Arc::clone(&store);
        // Elsewhere the card worker is refused when the service starts, so
        // no card model loads and nothing here needs the store or budget.
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        drop((store, budget));
        Self {
            inner,
            card,
            language,
            boards,
            board_store,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            store,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            budget,
        }
    }
}

/// A chat model of the wrapped runtime, or one on the card.
pub enum MixedChat<C> {
    Base(Arc<C>),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    Card(super::chat::CardChatModel),
    Board(crate::board::BoardChatModel),
}

impl<C: ChatModel> ChatModel for MixedChat<C> {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        match self {
            Self::Base(chat) => chat.complete(request),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.complete(request),
            Self::Board(chat) => chat.complete(request),
        }
    }

    fn complete_text(
        &self,
        request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        match self {
            Self::Base(chat) => chat.complete_text(request),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.complete_text(request),
            Self::Board(chat) => chat.complete_text(request),
        }
    }

    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError> {
        match self {
            Self::Base(chat) => chat.count(request),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.count(request),
            Self::Board(chat) => chat.count(request),
        }
    }

    fn forget_owner(&self, owner: &str) -> Result<(), ServeError> {
        match self {
            Self::Base(chat) => chat.forget_owner(owner),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.forget_owner(owner),
            Self::Board(chat) => chat.forget_owner(owner),
        }
    }

    fn begin_unload(&self) {
        match self {
            Self::Base(chat) => chat.begin_unload(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.begin_unload(),
            Self::Board(chat) => chat.begin_unload(),
        }
    }

    fn cache(&self) -> Option<anet_explain::CacheReport> {
        match self {
            Self::Base(chat) => chat.cache(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.cache(),
            Self::Board(chat) => chat.cache(),
        }
    }

    fn drafter(&self) -> Option<anet_explain::drafter_slot::DrafterReport> {
        match self {
            Self::Base(chat) => chat.drafter(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.drafter(),
            Self::Board(chat) => chat.drafter(),
        }
    }

    fn drafting_of(&self, owner: &str) -> Option<anet_explain::drafting_report::PrincipalDrafting> {
        match self {
            Self::Base(chat) => chat.drafting_of(owner),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.drafting_of(owner),
            Self::Board(chat) => chat.drafting_of(owner),
        }
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        match self {
            Self::Base(chat) => chat.ensure_ready(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.ensure_ready(),
            Self::Board(chat) => chat.ensure_ready(),
        }
    }
}

impl<R: ModelRuntime> ModelRuntime for WithCard<R> {
    type Chat = MixedChat<R::Chat>;
    type Embedding = R::Embedding;
    type Ranking = R::Ranking;

    fn memory_account(&self) -> Arc<EngineBudget> {
        self.inner.memory_account()
    }

    fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
        memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        match info.host {
            ModelHost::NpuCard => {
                let workers = self.card_workers(info)?.clone();
                return self.load_on_card(session, info, workers, settings, memory);
            }
            ModelHost::LanguageWorker(runtime) => {
                let workers = self.language_workers(info, runtime)?.clone();
                return self.load_on_language_worker(session, info, workers, settings, memory);
            }
            // A model on a board reserves nothing of the engine's memory.
            ModelHost::Board => return self.load_on_board(session, info),
            ModelHost::Engine => {}
        }
        Ok(match self.inner.load(session, info, settings, memory)? {
            RuntimeModel::Chat(chat) => RuntimeModel::Chat(Arc::new(MixedChat::Base(chat))),
            RuntimeModel::Embedding(embedding) => RuntimeModel::Embedding(embedding),
            RuntimeModel::Ranking(ranking) => RuntimeModel::Ranking(ranking),
        })
    }

    fn budget_bytes(&self) -> u64 {
        self.inner.budget_bytes()
    }

    fn reserved_bytes(&self) -> u64 {
        self.inner.reserved_bytes()
    }

    fn free_spare_memory(&self) -> bool {
        self.inner.free_spare_memory()
    }

    fn spare_bytes(&self) -> u64 {
        self.inner.spare_bytes()
    }

    fn runs_in_workers(&self) -> bool {
        self.inner.runs_in_workers()
    }

    fn reads_verified_chunks(&self) -> bool {
        self.inner.reads_verified_chunks()
    }

    fn prefix_park(&self) -> Option<&anet_explain::prefix_park::PrefixPark> {
        self.inner.prefix_park()
    }

    fn board_serves(&self, digest: anet_trust::Sha256Digest) -> bool {
        self.boards.serves(digest)
    }
}

impl<R: ModelRuntime> WithCard<R> {
    /// specs/0073 DGW-5: a board model loads only for a caller permitted to load it, and its bytes
    /// and device signature come from the verified bundle.
    fn load_on_board(
        &self,
        session: &Session,
        info: &ModelInfo,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let chat = self
            .boards
            .load(session, info, Arc::clone(&self.board_store))?;
        Ok(RuntimeModel::Chat(Arc::new(MixedChat::Board(chat))))
    }

    fn card_workers(&self, info: &ModelInfo) -> Result<&CardWorkers, ServeError> {
        if info.role.is_pooled() {
            return Err(ServeError::Engine(format!(
                "model {:?} is an embedding model or a reranker compiled for an NPU card; the card runs chat models only",
                info.name
            )));
        }
        self.card.as_ref().ok_or_else(|| {
            ServeError::Engine(format!(
                "model {:?} is compiled for an NPU card, and the service was started without --npu-card-worker",
                info.name
            ))
        })
    }

    fn language_workers(
        &self,
        info: &ModelInfo,
        runtime: LanguageRuntime,
    ) -> Result<&LanguageWorkers, ServeError> {
        if info.role.is_pooled() {
            return Err(ServeError::Engine(format!(
                "model {:?} is an embedding model or a reranker in {}; {} runs chat models only",
                info.name,
                runtime.format(),
                runtime.label()
            )));
        }
        self.language.get(runtime).ok_or_else(|| {
            ServeError::Engine(format!(
                "model {:?} is in {}, and the service was started without {}",
                info.name,
                runtime.format(),
                runtime.option()
            ))
        })
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_card(
        &self,
        session: &Session,
        info: &ModelInfo,
        workers: CardWorkers,
        settings: &ServeSettings,
        memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let launcher = super::chat::LanguageLauncher::Card(workers);
        self.load_in_worker(session, info, launcher, "npu-card", settings, memory)
    }

    /// specs/0100 ILM-4, specs/0107 NAB-6: on the runtime's device for the site's setting, with
    /// the engine's thread budget and the site's context size.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_language_worker(
        &self,
        session: &Session,
        info: &ModelInfo,
        workers: LanguageWorkers,
        settings: &ServeSettings,
        memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let runtime = workers.runtime;
        let launcher = super::chat::LanguageLauncher::Files {
            workers,
            device: crate::lm_worker::device_name(runtime, settings.device),
            threads: self.budget.threads().get(),
            context_tokens: settings.context_tokens,
        };
        self.load_in_worker(
            session,
            info,
            launcher,
            crate::lm_worker::logged_device(runtime, settings.device),
            settings,
            memory,
        )
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_card(
        &self,
        _session: &Session,
        info: &ModelInfo,
        _workers: CardWorkers,
        _settings: &ServeSettings,
        _memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        Err(ServeError::Engine(format!(
            "model {:?} is compiled for an NPU card, which this service runs on Linux only",
            info.name
        )))
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_language_worker(
        &self,
        _session: &Session,
        info: &ModelInfo,
        workers: LanguageWorkers,
        _settings: &ServeSettings,
        _memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        Err(ServeError::Engine(format!(
            "model {:?} runs on {}, which this service runs on Linux only",
            info.name,
            workers.runtime.label()
        )))
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_in_worker(
        &self,
        session: &Session,
        info: &ModelInfo,
        launcher: super::chat::LanguageLauncher,
        device: &str,
        settings: &ServeSettings,
        memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        use super::chat::{CardChatModel, CardModelSource};
        use anet_explain::errors::LoadModelError;
        use anet_explain::llm::authorize_load;
        let memory_bytes = info.estimated_bytes.ok_or_else(|| {
            ServeError::Engine(format!("what {:?} takes is not known", info.name))
        })?;
        let bundle = self.store.verified_bundle(info.digest)?;
        authorize_load(session, &bundle)?;
        let security_log = Arc::clone(bundle.security_log());
        drop(bundle);
        // A refusal of the budget is the engine's to answer by making room (SRV-16).
        let reservation = memory
            .reserve(memory_bytes, "A language model in a worker")
            .map_err(LoadModelError::from)?;
        let runtime_digest = match &launcher {
            super::chat::LanguageLauncher::Card(workers) => workers.digest,
            super::chat::LanguageLauncher::Files { workers, .. } => workers.digest,
        };
        let source = CardModelSource {
            runtime_digest,
            launcher,
            store: Arc::clone(&self.store),
            digest: info.digest,
            memory_bytes,
        };
        let loaded = CardChatModel::load(source, reservation);
        super::record_worker_load(
            &security_log,
            info.digest,
            &info.role,
            info.version,
            device,
            crate::sampling::logged_sampling(info, settings),
            loaded.as_ref().map(CardChatModel::runtime_digest),
        )?;
        Ok(RuntimeModel::Chat(Arc::new(MixedChat::Card(loaded?))))
    }
}
