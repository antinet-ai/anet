//! The engine boundary (specs/0015, SRV-20) and the in-process engine
//! behind it: `anet-explain` models loaded through the signed store under
//! the one budget of the process, each with its chat worker.

use crate::errors::ServeError;
use anet_explain::EngineBudget;
use anet_explain::chat::{ChatBuilder, ChatHandleAsync, Completion, CompletionRequest, Message};
use anet_explain::errors::LoadModelError;
use anet_explain::llm::{ComputeDevice, get_model};
use anet_explain::memory::LoadEstimate;
use anet_explain::sampler_config::SamplerConfig;
use anet_trust::{
    AccessControl, BundleSummary, ModelStore, SecurityEvent, SecurityEventKind, SecurityLog,
    ServeDevice, Session, Sha256Digest,
};
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const SOURCE: &str = env!("CARGO_PKG_NAME");

/// One model as the API lists it (SRV-14): named by the entry file's stem,
/// with the highest imported version winning a shared name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub digest: Sha256Digest,
    pub version: u64,
    pub signer: String,
    pub bytes: u64,
    /// What a load at the site's context size reserves from the budget,
    /// estimated from the file's header (specs/0022, MEM-10).
    pub estimated_bytes: u64,
    pub loaded: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnloadReason {
    Idle,
    Requested,
    MakingRoom,
    Stopped,
}

impl UnloadReason {
    pub fn name(self) -> &'static str {
        match self {
            UnloadReason::Idle => "idle",
            UnloadReason::Requested => "requested",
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
}

#[derive(Clone, Debug)]
pub struct CompletionOptions {
    pub max_tokens: NonZeroU32,
    pub sampler: SamplerConfig,
    pub template_variables: Option<HashMap<String, bool>>,
    /// The request's own keep-alive, applied to the model afterwards
    /// (SRV-17); `None` keeps the site's setting.
    pub keep_alive_seconds: Option<i64>,
}

/// What the engine reports about a loaded model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedSummary {
    pub name: String,
    pub in_flight: u32,
    pub idle: Duration,
}

/// A generation in progress. Dropping it runs the engine's release (the
/// in-process engine's in-flight count); `stop` ends the generation early
/// (for stop strings).
pub struct CompletionHandle {
    pub completion: Completion,
    stop: Box<dyn Fn() + Send + Sync>,
    release: Option<Box<dyn FnOnce() + Send>>,
}

impl CompletionHandle {
    pub fn new(
        completion: Completion,
        stop: Box<dyn Fn() + Send + Sync>,
        release: Box<dyn FnOnce() + Send>,
    ) -> Self {
        Self {
            completion,
            stop,
            release: Some(release),
        }
    }

    pub fn stop(&self) {
        (self.stop)();
    }
}

impl Drop for CompletionHandle {
    fn drop(&mut self) {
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
    /// Returns whether a model was loaded.
    fn unload(
        &self,
        session: Option<&Session>,
        name: &str,
        reason: UnloadReason,
    ) -> Result<bool, ServeError>;
    /// Unloads every model idle past its keep-alive (SRV-17) and returns
    /// their names.
    fn unload_idle(&self, default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError>;
    fn complete(
        &self,
        session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError>;
    fn loaded(&self) -> Vec<LoadedSummary>;
}

struct LoadedModel {
    info: ModelInfo,
    chat: Arc<ChatHandleAsync>,
    in_flight: Arc<AtomicU32>,
    last_used: Arc<Mutex<Instant>>,
    keep_alive_override: Option<i64>,
}

impl LoadedModel {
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
}

pub struct InProcessEngine {
    store: Arc<ModelStore>,
    access: Arc<AccessControl>,
    log: Arc<SecurityLog>,
    budget: Arc<EngineBudget>,
    loaded: Mutex<HashMap<String, LoadedModel>>,
    /// Held for the whole of a load, so two requests for the same cold
    /// model load it once and `loaded` is never locked across a load.
    loading: Mutex<()>,
}

impl InProcessEngine {
    pub fn new(
        store: Arc<ModelStore>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        budget: Arc<EngineBudget>,
    ) -> Self {
        Self {
            store,
            access,
            log,
            budget,
            loaded: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
        }
    }

    fn lock_loaded(&self) -> MutexGuard<'_, HashMap<String, LoadedModel>> {
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The explanation bundles by name, highest version per name.
    fn catalogue(&self, session: &Session) -> Result<Vec<(String, BundleSummary)>, ServeError> {
        let mut by_name: HashMap<String, BundleSummary> = HashMap::new();
        for summary in self.store.list(session)? {
            if !summary.role.is_explanation() {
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
        let mut entries: Vec<(String, BundleSummary)> = by_name.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(entries)
    }

    fn resolve(&self, session: &Session, name: &str) -> Result<ModelInfo, ServeError> {
        let (_, summary) = self
            .catalogue(session)?
            .into_iter()
            .find(|(candidate, _)| candidate == name)
            .ok_or_else(|| ServeError::UnknownModel(name.to_string()))?;
        self.info_of(name, summary, false)
    }

    /// The listing's view of one bundle, with the estimate of what loading
    /// it at the site's settings reserves (MEM-10).
    fn info_of(
        &self,
        name: &str,
        summary: BundleSummary,
        loaded: bool,
    ) -> Result<ModelInfo, ServeError> {
        let settings = self.access.settings().serve;
        let repack = matches!(settings.device, ServeDevice::Cpu) && settings.repack;
        let estimate = LoadEstimate::for_file(&summary.entry_path, repack, settings.context_tokens)
            .map_err(|error| ServeError::Estimate {
                model: name.to_string(),
                error,
            })?;
        Ok(ModelInfo {
            name: name.to_string(),
            digest: summary.digest,
            version: summary.version,
            signer: summary.signer,
            bytes: summary.bytes,
            estimated_bytes: estimate.reservation(),
            loaded,
        })
    }

    /// Unloads the idle model that has been idle longest, for room.
    fn unload_one_idle(&self, session: &Session) -> Result<(), ServeError> {
        let victim = {
            let loaded = self.lock_loaded();
            loaded
                .iter()
                .filter_map(|(name, model)| model.idle().map(|idle| (idle, name.clone())))
                .max_by_key(|(idle, _)| *idle)
                .map(|(_, name)| name)
        };
        match victim {
            Some(name) => {
                self.unload(Some(session), &name, UnloadReason::MakingRoom)?;
                Ok(())
            }
            None => Err(ServeError::NoIdleModel),
        }
    }

    fn record_unloaded(
        &self,
        session: Option<&Session>,
        model: &LoadedModel,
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
        Ok(())
    }
}

/// The name a bundle is served under: its entry file without the
/// extension, as `anet import --name` writes it.
pub fn model_name(entry: &str) -> String {
    Path::new(entry)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| entry.to_string())
}

impl Engine for InProcessEngine {
    fn models(&self, session: &Session) -> Result<Vec<ModelInfo>, ServeError> {
        let loaded = self.lock_loaded();
        self.catalogue(session)?
            .into_iter()
            .map(|(name, summary)| {
                let is_loaded = loaded.contains_key(&name);
                self.info_of(&name, summary, is_loaded)
            })
            .collect()
    }

    fn load(&self, session: &Session, name: &str) -> Result<ModelInfo, ServeError> {
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = self.lock_loaded().get(name) {
            return Ok(model.info.clone());
        }
        let mut info = self.resolve(session, name)?;
        let settings = self.access.settings().serve;
        while self.lock_loaded().len() >= settings.max_loaded_models as usize {
            self.unload_one_idle(session)?;
        }
        let device = match settings.device {
            ServeDevice::Cpu => ComputeDevice::Cpu {
                repack: settings.repack,
            },
            ServeDevice::Gpu => ComputeDevice::Gpu,
        };
        let threads = self.budget.threads();
        let load = || {
            get_model(
                session,
                self.store.verified_bundle(info.digest)?,
                device,
                threads,
                &self.budget,
            )
            .map_err(ServeError::from)
        };
        let model = match load() {
            Ok(model) => model,
            Err(ServeError::Load(LoadModelError::Budget(first_refusal))) => {
                // One retry after making room (SRV-16); a second refusal is
                // the answer.
                self.unload_one_idle(session)
                    .map_err(|_| ServeError::Budget(first_refusal.to_string()))?;
                load().map_err(|error| match error {
                    ServeError::Load(LoadModelError::Budget(refusal)) => {
                        ServeError::Budget(refusal.to_string())
                    }
                    other => other,
                })?
            }
            Err(error) => return Err(error),
        };
        let chat = ChatBuilder::new(Arc::new(model))
            .with_context_size(settings.context_tokens)
            .try_build_async()?;
        info.loaded = true;
        self.lock_loaded().insert(
            name.to_string(),
            LoadedModel {
                info: info.clone(),
                chat: Arc::new(chat),
                in_flight: Arc::new(AtomicU32::new(0)),
                last_used: Arc::new(Mutex::new(Instant::now())),
                keep_alive_override: None,
            },
        );
        Ok(info)
    }

    fn unload(
        &self,
        session: Option<&Session>,
        name: &str,
        reason: UnloadReason,
    ) -> Result<bool, ServeError> {
        let Some(model) = self.lock_loaded().remove(name) else {
            return Ok(false);
        };
        self.record_unloaded(session, &model, reason)?;
        drop(model);
        Ok(true)
    }

    fn unload_idle(&self, default_keep_alive_seconds: i64) -> Result<Vec<String>, ServeError> {
        let expired: Vec<String> = {
            let loaded = self.lock_loaded();
            loaded
                .iter()
                .filter(|(_, model)| {
                    let keep_alive = model
                        .keep_alive_override
                        .unwrap_or(default_keep_alive_seconds);
                    if keep_alive < 0 {
                        return false;
                    }
                    model
                        .idle()
                        .is_some_and(|idle| idle >= Duration::from_secs(keep_alive as u64))
                })
                .map(|(name, _)| name.clone())
                .collect()
        };
        let mut unloaded = Vec::new();
        for name in expired {
            if self.unload(None, &name, UnloadReason::Idle)? {
                unloaded.push(name);
            }
        }
        Ok(unloaded)
    }

    fn complete(
        &self,
        _session: &Session,
        name: &str,
        conversation: Conversation,
        options: CompletionOptions,
    ) -> Result<CompletionHandle, ServeError> {
        let mut loaded = self.lock_loaded();
        let model = loaded
            .get_mut(name)
            .ok_or_else(|| ServeError::Engine(format!("model {name:?} is not loaded")))?;
        if let Some(keep_alive) = options.keep_alive_seconds {
            model.keep_alive_override = Some(keep_alive);
        }
        model.in_flight.fetch_add(1, Ordering::SeqCst);
        *model
            .last_used
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
        let in_flight = InFlightGuard {
            in_flight: Arc::clone(&model.in_flight),
            last_used: Arc::clone(&model.last_used),
        };
        let chat = Arc::clone(&model.chat);
        drop(loaded);
        let completion = chat.complete(CompletionRequest {
            system_prompt: conversation.system_prompt,
            history: conversation.history,
            user_message: conversation.user_message,
            sampler_config: options.sampler,
            max_response_tokens: Some(options.max_tokens),
            template_variables: options.template_variables,
        });
        let stop_chat = Arc::clone(&chat);
        Ok(CompletionHandle::new(
            completion,
            Box::new(move || stop_chat.stop_generation()),
            Box::new(move || drop(in_flight)),
        ))
    }

    fn loaded(&self) -> Vec<LoadedSummary> {
        let loaded = self.lock_loaded();
        let mut summaries: Vec<LoadedSummary> = loaded
            .iter()
            .map(|(name, model)| LoadedSummary {
                name: name.clone(),
                in_flight: model.in_flight.load(Ordering::SeqCst),
                idle: model.idle().unwrap_or(Duration::ZERO),
            })
            .collect();
        summaries.sort_by(|a, b| a.name.cmp(&b.name));
        summaries
    }
}
