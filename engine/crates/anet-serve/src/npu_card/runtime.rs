//! The engine's runtime with language models in workers beside it (specs/0094 CCR-2, specs/0100
//! ILM-4): a chat model whose bundle entry is compiled for the card loads through the card worker,
//! one in OpenVINO IR through the Intel language worker, and every other model through the runtime
//! it wraps, so the engine's budget, keep-alive, pins and caller bookkeeping stay one.

use super::CardWorkers;
use crate::engine::{
    ChatModel, ModelHost, ModelInfo, ModelRuntime, RunningCompletion, RuntimeModel, TemplateTools,
};
use crate::errors::ServeError;
use crate::lm_worker::IntelWorkers;
use anet_explain::EngineBudget;
use anet_explain::chat::CompletionRequest;
use anet_trust::{ModelStore, ServeSettings, Session};
use std::sync::Arc;

/// `R` with the card's language models beside it.
pub struct WithCard<R> {
    inner: R,
    /// The card worker `anet serve --npu-card-worker` names; without it a card model is refused.
    card: Option<CardWorkers>,
    /// The Intel worker `anet serve --lm-worker` names; without it an IR model is refused.
    intel: Option<IntelWorkers>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    store: Arc<ModelStore>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    budget: Arc<EngineBudget>,
}

impl<R> WithCard<R> {
    pub fn new(
        inner: R,
        card: Option<CardWorkers>,
        intel: Option<IntelWorkers>,
        store: Arc<ModelStore>,
        budget: Arc<EngineBudget>,
    ) -> Self {
        // Elsewhere the card worker is refused when the service starts, so
        // no card model loads and nothing here needs the store or budget.
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        drop((store, budget));
        Self {
            inner,
            card,
            intel,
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
}

impl<C: ChatModel> ChatModel for MixedChat<C> {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        match self {
            Self::Base(chat) => chat.complete(request),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.complete(request),
        }
    }

    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError> {
        match self {
            Self::Base(chat) => chat.count(request),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.count(request),
        }
    }

    fn forget_owner(&self, owner: &str) -> Result<(), ServeError> {
        match self {
            Self::Base(chat) => chat.forget_owner(owner),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.forget_owner(owner),
        }
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        match self {
            Self::Base(chat) => chat.ensure_ready(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.ensure_ready(),
        }
    }
    fn complete_with_tools(
        &self,
        request: CompletionRequest,
        tools: TemplateTools,
    ) -> Result<RunningCompletion, ServeError> {
        match self {
            Self::Base(chat) => chat.complete_with_tools(request, tools),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            Self::Card(chat) => chat.complete_with_tools(request, tools),
        }
    }
}

impl<R: ModelRuntime> ModelRuntime for WithCard<R> {
    type Chat = MixedChat<R::Chat>;
    type Embedding = R::Embedding;

    fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        match info.host {
            ModelHost::NpuCard => {
                let workers = self.card_workers(info)?.clone();
                return self.load_on_card(session, info, workers);
            }
            ModelHost::IntelWorker => {
                let workers = self.intel_workers(info)?.clone();
                return self.load_on_intel(session, info, workers, settings);
            }
            ModelHost::Engine => {}
        }
        Ok(match self.inner.load(session, info, settings)? {
            RuntimeModel::Chat(chat) => RuntimeModel::Chat(Arc::new(MixedChat::Base(chat))),
            RuntimeModel::Embedding(embedding) => RuntimeModel::Embedding(embedding),
        })
    }

    fn budget_bytes(&self) -> u64 {
        self.inner.budget_bytes()
    }
}

impl<R: ModelRuntime> WithCard<R> {
    fn card_workers(&self, info: &ModelInfo) -> Result<&CardWorkers, ServeError> {
        if info.role.is_embedding() {
            return Err(ServeError::Engine(format!(
                "model {:?} is an embedding model compiled for an NPU card; the card runs chat models only",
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

    fn intel_workers(&self, info: &ModelInfo) -> Result<&IntelWorkers, ServeError> {
        if info.role.is_embedding() {
            return Err(ServeError::Engine(format!(
                "model {:?} is an embedding model in OpenVINO IR; the Intel language worker runs chat models only",
                info.name
            )));
        }
        self.intel.as_ref().ok_or_else(|| {
            ServeError::Engine(format!(
                "model {:?} is in OpenVINO IR, and the service was started without --lm-worker",
                info.name
            ))
        })
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_card(
        &self,
        session: &Session,
        info: &ModelInfo,
        workers: CardWorkers,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let launcher = super::chat::LanguageLauncher::Card(workers);
        self.load_in_worker(session, info, launcher, "npu-card")
    }

    /// specs/0100 ILM-4: on the site's device, with the engine's thread budget.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_intel(
        &self,
        session: &Session,
        info: &ModelInfo,
        workers: IntelWorkers,
        settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let launcher = super::chat::LanguageLauncher::Intel {
            workers,
            device: crate::lm_worker::device_name(settings.device),
            threads: self.budget.threads().get(),
        };
        self.load_in_worker(
            session,
            info,
            launcher,
            crate::lm_worker::logged_device(settings.device),
        )
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_card(
        &self,
        _session: &Session,
        info: &ModelInfo,
        _workers: CardWorkers,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        Err(ServeError::Engine(format!(
            "model {:?} is compiled for an NPU card, which this service runs on Linux only",
            info.name
        )))
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_intel(
        &self,
        _session: &Session,
        info: &ModelInfo,
        _workers: IntelWorkers,
        _settings: &ServeSettings,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        Err(ServeError::Engine(format!(
            "model {:?} runs on the Intel language worker, which this service runs on Linux only",
            info.name
        )))
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_in_worker(
        &self,
        session: &Session,
        info: &ModelInfo,
        launcher: super::chat::LanguageLauncher,
        device: &str,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        use super::chat::{CardChatModel, CardModelSource};
        use anet_explain::errors::LoadModelError;
        use anet_explain::llm::authorize_load;
        let bundle = self.store.verified_bundle(info.digest)?;
        authorize_load(session, &bundle)?;
        let security_log = Arc::clone(bundle.security_log());
        drop(bundle);
        // A refusal of the budget is the engine's to answer by making room (SRV-16).
        let reservation = self
            .budget
            .reserve(info.estimated_bytes, "A language model in a worker")
            .map_err(LoadModelError::from)?;
        let runtime_digest = match &launcher {
            super::chat::LanguageLauncher::Card(workers) => workers.digest,
            super::chat::LanguageLauncher::Intel { workers, .. } => workers.digest,
        };
        let source = CardModelSource {
            runtime_digest,
            launcher,
            store: Arc::clone(&self.store),
            digest: info.digest,
            memory_bytes: info.estimated_bytes,
        };
        let loaded = CardChatModel::load(source, reservation);
        super::record_worker_load(
            &security_log,
            info.digest,
            &info.role,
            info.version,
            device,
            loaded.as_ref().map(CardChatModel::runtime_digest),
        )?;
        Ok(RuntimeModel::Chat(Arc::new(MixedChat::Card(loaded?))))
    }
}
