//! The engine's runtime with language models on the NPU card beside it (specs/0094 CCR-2): a chat
//! model whose bundle entry is compiled for the card loads through the card worker, and every other
//! model through the runtime it wraps, so the engine's budget, keep-alive, pins and caller
//! bookkeeping stay one.

use super::CardWorkers;
use crate::engine::{
    ChatModel, ModelInfo, ModelRuntime, RunningCompletion, RuntimeModel, TemplateTools,
};
use crate::errors::ServeError;
use anet_explain::EngineBudget;
use anet_explain::chat::CompletionRequest;
use anet_trust::{ModelStore, ServeSettings, Session};
use std::sync::Arc;

#[cfg(any(target_os = "linux", target_os = "android"))]
const SOURCE: &str = env!("CARGO_PKG_NAME");

/// `R` with the card's language models beside it.
pub struct WithCard<R> {
    inner: R,
    /// The card worker `anet serve --npu-card-worker` names; without it a card model is refused.
    card: Option<CardWorkers>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    store: Arc<ModelStore>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    budget: Arc<EngineBudget>,
}

impl<R> WithCard<R> {
    pub fn new(
        inner: R,
        card: Option<CardWorkers>,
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
        if info.runs_on_card {
            return self.load_on_card(session, info);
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

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_card(
        &self,
        session: &Session,
        info: &ModelInfo,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        use super::chat::{CardChatModel, CardModelSource};
        use anet_explain::errors::LoadModelError;
        use anet_explain::llm::authorize_load;
        use anet_trust::{SecurityEvent, SecurityEventKind};
        let workers = self.card_workers(info)?.clone();
        let bundle = self.store.verified_bundle(info.digest)?;
        authorize_load(session, &bundle)?;
        let security_log = Arc::clone(bundle.security_log());
        drop(bundle);
        // A refusal of the budget is the engine's to answer by making room (SRV-16).
        let reservation = self
            .budget
            .reserve(info.estimated_bytes, "A language model on an NPU card")
            .map_err(LoadModelError::from)?;
        let source = CardModelSource {
            runtime_digest: workers.digest,
            workers,
            store: Arc::clone(&self.store),
            digest: info.digest,
            memory_bytes: info.estimated_bytes,
        };
        let loaded = CardChatModel::load(source, reservation);
        let kind = if loaded.is_ok() {
            SecurityEventKind::ModelLoaded
        } else {
            SecurityEventKind::ModelLoadRefused
        };
        let event = SecurityEvent::new(kind, SOURCE)
            .field("bundle", info.digest)
            .field("role", info.role.as_str())
            .field("version", info.version)
            .field("device", "npu-card");
        let event = match &loaded {
            Ok(model) => event.field("runtime", model.runtime_digest()),
            Err(error) => event.display_field("error", error),
        };
        security_log.record(event)?;
        Ok(RuntimeModel::Chat(Arc::new(MixedChat::Card(loaded?))))
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_card(
        &self,
        _session: &Session,
        info: &ModelInfo,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        self.card_workers(info)?;
        Err(ServeError::Engine(format!(
            "model {:?} is compiled for an NPU card, which this service runs on Linux only",
            info.name
        )))
    }
}
