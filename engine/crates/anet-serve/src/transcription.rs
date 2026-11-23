//! Speech-to-text models (specs/0097): bundles with the role `transcription`, served by name, each
//! loaded on its first clip under the engine's budget and kept until the service stops. Today the
//! only speech runtime is the NPU card's.

use crate::engine::model_name;
use crate::errors::ServeError;
use crate::npu_card::CardWorkers;
use anet_explain::EngineBudget;
use anet_npu_card::protocol::{SpeechSegment, SpeechTask};
use anet_trust::{AccessControl, Action, BundleKind, ModelStore, Resource, SecurityLog, Session};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(any(target_os = "linux", target_os = "android"))]
type SpeechModel = crate::npu_card::speech::CardSpeechModel;

/// Elsewhere the card worker is refused when the service starts, so no speech model ever loads.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub struct SpeechModel;

#[cfg(not(any(target_os = "linux", target_os = "android")))]
impl SpeechModel {
    fn transcribe(
        &self,
        _samples: &[f32],
        _task: SpeechTask,
        _language: Option<String>,
    ) -> Result<Vec<SpeechSegment>, ServeError> {
        Err(ServeError::Engine(
            "speech-to-text models run on an NPU card, which this service runs on Linux only"
                .to_string(),
        ))
    }
}

pub struct Transcriptions {
    store: Arc<ModelStore>,
    access: Arc<AccessControl>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    log: Arc<SecurityLog>,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    budget: Arc<EngineBudget>,
    /// The card worker `--npu-card-worker` names; without it a speech model is refused.
    card: Option<CardWorkers>,
    loaded: Mutex<HashMap<String, Arc<SpeechModel>>>,
    /// Held for the whole of a load, so two clips for one cold model load it once.
    loading: Mutex<()>,
}

impl Transcriptions {
    pub fn new(
        store: Arc<ModelStore>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        budget: Arc<EngineBudget>,
        card: Option<CardWorkers>,
    ) -> Self {
        // Elsewhere the card worker is refused when the service starts, so no speech model loads
        // and nothing here needs the log or the budget.
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        drop((log, budget));
        Self {
            store,
            access,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            log,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            budget,
            card,
            loaded: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
        }
    }

    /// CST-3 and CST-5: the segments of one clip of 16 kHz mono samples. Blocking: a first clip
    /// loads the model.
    pub fn transcribe(
        &self,
        session: &Session,
        name: &str,
        samples: &[f32],
        task: SpeechTask,
        language: Option<String>,
    ) -> Result<Vec<SpeechSegment>, ServeError> {
        self.access
            .authorize(session, Action::Chat, Resource::Model(name))?;
        let model = self.model(session, name)?;
        model.transcribe(samples, task, language)
    }

    fn model(&self, session: &Session, name: &str) -> Result<Arc<SpeechModel>, ServeError> {
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = self
            .loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
        {
            return Ok(Arc::clone(model));
        }
        let model = Arc::new(self.load(session, name)?);
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(name.to_string(), Arc::clone(&model));
        Ok(model)
    }

    /// The highest version of the speech model `name` in the store.
    fn resolve(
        &self,
        session: &Session,
        name: &str,
    ) -> Result<anet_trust::BundleSummary, ServeError> {
        self.store
            .list(session)?
            .into_iter()
            .filter(|summary| {
                summary.role.is_transcription()
                    && summary.kind == BundleKind::Base
                    && model_name(&summary.entry) == name
            })
            .max_by_key(|summary| summary.version)
            .ok_or_else(|| ServeError::UnknownModel(name.to_string()))
    }

    fn load(&self, session: &Session, name: &str) -> Result<SpeechModel, ServeError> {
        let summary = self.resolve(session, name)?;
        self.access
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let Some(workers) = &self.card else {
            return Err(ServeError::Engine(format!(
                "model {name:?} is a speech-to-text model, which runs on an NPU card, and the service was started without --npu-card-worker"
            )));
        };
        self.load_on_card(workers, &summary)
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn load_on_card(
        &self,
        workers: &CardWorkers,
        summary: &anet_trust::BundleSummary,
    ) -> Result<SpeechModel, ServeError> {
        use crate::npu_card::chat::CardModelSource;
        // The sealed copy the worker maps and the runtime's own copy for the card (specs/0094).
        let memory_bytes = summary.bytes.saturating_mul(2);
        let reservation = self
            .budget
            .reserve(memory_bytes, "A speech-to-text model on an NPU card")
            .map_err(|error| ServeError::Budget(error.to_string()))?;
        let source = CardModelSource {
            runtime_digest: workers.digest,
            workers: workers.clone(),
            store: Arc::clone(&self.store),
            digest: summary.digest,
            memory_bytes,
        };
        let loaded = SpeechModel::load(source, reservation);
        crate::npu_card::record_card_load(
            &self.log,
            summary.digest,
            &anet_trust::ModelRole::transcription(),
            summary.version,
            loaded.as_ref().map(SpeechModel::runtime_digest),
        )?;
        loaded
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn load_on_card(
        &self,
        _workers: &CardWorkers,
        summary: &anet_trust::BundleSummary,
    ) -> Result<SpeechModel, ServeError> {
        Err(ServeError::Engine(format!(
            "model {:?} is a speech-to-text model, which runs on an NPU card, which this service runs on Linux only",
            model_name(&summary.entry)
        )))
    }
}
