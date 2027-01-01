//! Speech-to-text models (specs/0097): bundles with the role `transcription`, served by name, each
//! loaded on its first clip under the engine's budget and kept until the service stops. Today the
//! only speech runtime is the NPU card's.

use crate::engine::{ModelInfo, card_listing, model_name, runs_on_card};
use crate::errors::ServeError;
use crate::npu_card::CardWorkers;
use anet_explain::EngineBudget;
use anet_trust::{
    AccessControl, Action, BundleKind, ModelStore, Resource, SecurityLog, Session, Sha256Digest,
};
use anet_worker_protocol::{SpeechSegment, SpeechTask};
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
    loaded: Mutex<HashMap<String, LoadedSpeech>>,
    /// Held for the whole of a load, so two clips for one cold model load it once.
    loading: Mutex<()>,
}

/// A loaded speech model and the bundle it was loaded from, which a newer version of the same
/// name is not.
struct LoadedSpeech {
    digest: Sha256Digest,
    model: Arc<SpeechModel>,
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

    /// SPL-5: the speech models by name, the highest version of each, as `/v1/models` lists them.
    /// A bundle whose entry is not a speech model compiled for the card, the only speech runtime,
    /// is left out with a warning, as its load would be refused.
    pub fn models(&self, session: &Session) -> Result<Vec<ModelInfo>, ServeError> {
        let mut by_name: HashMap<String, anet_trust::BundleSummary> = HashMap::new();
        for summary in self.store.list(session)? {
            if !summary.role.is_transcription() || summary.kind != BundleKind::Base {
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
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let mut entries: Vec<(String, anet_trust::BundleSummary)> = by_name.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut models = Vec::new();
        for (name, summary) in entries {
            match speech_kind(&summary) {
                Ok(()) => {
                    let is_loaded = loaded
                        .get(&name)
                        .is_some_and(|loaded| loaded.digest == summary.digest);
                    models.push(card_listing(&name, summary, is_loaded, vec!["audio"]));
                }
                Err(reason) => {
                    tracing::warn!(model = %name, bundle = %summary.digest, %reason, "model left out of the list");
                }
            }
        }
        Ok(models)
    }

    /// A loaded model answers without waiting for another model's load; a cold one is loaded
    /// once, checked again under the load lock.
    fn model(&self, session: &Session, name: &str) -> Result<Arc<SpeechModel>, ServeError> {
        if let Some(model) = self.loaded_model(name) {
            return Ok(model);
        }
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(model) = self.loaded_model(name) {
            return Ok(model);
        }
        let (digest, model) = self.load(session, name)?;
        let model = Arc::new(model);
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                name.to_string(),
                LoadedSpeech {
                    digest,
                    model: Arc::clone(&model),
                },
            );
        Ok(model)
    }

    fn loaded_model(&self, name: &str) -> Option<Arc<SpeechModel>> {
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .map(|loaded| Arc::clone(&loaded.model))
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

    fn load(
        &self,
        session: &Session,
        name: &str,
    ) -> Result<(Sha256Digest, SpeechModel), ServeError> {
        let summary = self.resolve(session, name)?;
        self.access
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let Some(workers) = &self.card else {
            return Err(ServeError::Engine(format!(
                "model {name:?} is a speech-to-text model, which runs on an NPU card, and the service was started without --npu-card-worker"
            )));
        };
        let model = self.load_on_card(workers, &summary)?;
        Ok((summary.digest, model))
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
            .reserve_making_room(memory_bytes, "A speech-to-text model on an NPU card")
            .map_err(|error| ServeError::Budget(error.to_string()))?;
        let source = CardModelSource {
            runtime_digest: workers.digest,
            launcher: crate::npu_card::chat::LanguageLauncher::Card(workers.clone()),
            store: Arc::clone(&self.store),
            digest: summary.digest,
            memory_bytes,
        };
        let loaded = SpeechModel::load(source, reservation);
        crate::npu_card::record_worker_load(
            &self.log,
            summary.digest,
            &anet_trust::ModelRole::transcription(),
            summary.version,
            "npu-card",
            Vec::new(),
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

fn speech_kind(summary: &anet_trust::BundleSummary) -> Result<(), String> {
    if !runs_on_card(&summary.entry) {
        return Err(
            "a speech-to-text model runs on an NPU card, and its entry is not compiled for one"
                .to_string(),
        );
    }
    match anet_npu_card::compiled::compiled_kind(&summary.entry_path) {
        Ok(anet_npu_card::compiled::CompiledKind::Speech) => Ok(()),
        Ok(kind) => Err(format!(
            "the compiled model is a {kind:?} model, not a speech-to-text model"
        )),
        Err(error) => Err(error.to_string()),
    }
}

/// The listing and the loaded check on the model the store holds; elsewhere than Linux a speech
/// model is a unit, so a test can mark one loaded without a card.
#[cfg(all(test, not(any(target_os = "linux", target_os = "android"))))]
mod tests {
    use super::*;
    use anet_npu_card::testing::{SPEECH_CONFIGURATION, compiled_model_bytes};
    use anet_test_support::{PERSON_PASSWORD, SignedModelSite};
    use anet_trust::sign::{BundleSpec, sign_bundle_directory};
    use anet_trust::{ModelRole, Password};
    use std::num::NonZeroU32;
    use std::time::Duration;

    const SPEECH_MODEL: &str = "speech-model";
    const COMPILED_MODEL_BYTES: usize = 4096;

    struct SpeechSite {
        _site: SignedModelSite,
        transcriptions: Arc<Transcriptions>,
        engineer: Session,
        first: Sha256Digest,
        second: Sha256Digest,
    }

    /// A site holding versions 1 and 2 of one speech model.
    fn speech_site() -> SpeechSite {
        let site = SignedModelSite::prepare(|_| {});
        let opened = site.open();
        let engineer = opened
            .access
            .login_person("engineer", &Password::new(PERSON_PASSWORD))
            .unwrap();
        let import = |version: u64| {
            let source = site.workspace.path().join(format!("speech-{version}"));
            anet_test_support::private_directory(&source);
            let entry = format!("{SPEECH_MODEL}.hef");
            let filler = u8::try_from(version).unwrap();
            std::fs::write(
                source.join(&entry),
                compiled_model_bytes(SPEECH_CONFIGURATION, COMPILED_MODEL_BYTES, filler),
            )
            .unwrap();
            sign_bundle_directory(
                &source,
                &BundleSpec {
                    role: ModelRole::transcription(),
                    kind: BundleKind::Base,
                    version,
                    base_bundle: None,
                    entry,
                },
                &site.vendor_keys,
            )
            .unwrap();
            opened.store.import(&engineer, &source).unwrap()
        };
        let first = import(1);
        let second = import(2);
        let budget = EngineBudget::new(1 << 30, NonZeroU32::new(1).unwrap()).unwrap();
        let transcriptions = Arc::new(Transcriptions::new(
            Arc::new(opened.store),
            opened.access,
            opened.log,
            budget,
            None,
        ));
        SpeechSite {
            _site: site,
            transcriptions,
            engineer,
            first,
            second,
        }
    }

    fn mark_loaded(transcriptions: &Transcriptions, digest: Sha256Digest) {
        transcriptions.loaded.lock().unwrap().insert(
            SPEECH_MODEL.to_string(),
            LoadedSpeech {
                digest,
                model: Arc::new(SpeechModel),
            },
        );
    }

    /// specs/0144 LCF-24: a version imported after the loaded one is listed, and not as loaded.
    #[test]
    fn only_the_loaded_version_is_listed_as_loaded() {
        let site = speech_site();
        mark_loaded(&site.transcriptions, site.first);
        let listed = site.transcriptions.models(&site.engineer).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].digest, site.second);
        assert!(!listed[0].loaded, "version 1 is loaded, not version 2");

        mark_loaded(&site.transcriptions, site.second);
        let listed = site.transcriptions.models(&site.engineer).unwrap();
        assert!(listed[0].loaded);
    }

    /// specs/0144 LCF-24: a loaded speech model answers while another model's load holds the
    /// load lock.
    #[test]
    fn a_loaded_model_does_not_wait_for_another_load() {
        let site = speech_site();
        mark_loaded(&site.transcriptions, site.first);
        let another_load = site.transcriptions.loading.lock().unwrap();
        let (answered_tx, answered_rx) = std::sync::mpsc::channel();
        let transcriptions = Arc::clone(&site.transcriptions);
        let engineer = site.engineer.clone();
        std::thread::spawn(move || {
            let answered = transcriptions.model(&engineer, SPEECH_MODEL).is_ok();
            let _ = answered_tx.send(answered);
        });
        assert_eq!(
            answered_rx.recv_timeout(Duration::from_secs(10)),
            Ok(true),
            "the loaded model waited for the load lock"
        );
        drop(another_load);
    }
}
