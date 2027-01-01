//! The models of a worker process, as the engine's bookkeeping sees them
//! (specs/0028). The service keeps everything that decides and records:
//! it verifies the bundle, checks the permit, reserves the budget and
//! writes the load record. The worker gets the verified files and loads
//! them (WRK-4, WRK-5).

use super::protocol::{ServiceMessage, WireDevice, WireFile, WireProjector};
use super::protocol::{WireEngineSettings, WireModelKind};
use super::supervisor::{Connection, ReleasedWithWorker, Supervisor, WorkerConfig};
use super::transport::SentDescriptor;
use crate::engine::{
    ChatModel, EmbedFailure, EmbeddingModel, ManagedEngine, ModelInfo, ModelRuntime, RankFailure,
    RankingModel, RunningCompletion, RuntimeModel, compute_device,
};
use crate::errors::ServeError;
use crate::load_plan::plan_chat_load;
use crate::npu_card::runtime::WithCard;
use crate::sampling::logged_sampling;
use anet_explain::chat::CompletionRequest;
use anet_explain::drafter_plan::DrafterLeftOut;
use anet_explain::drafter_slot::DrafterReport;
use anet_explain::embed::Embedding;
use anet_explain::errors::LoadModelError;
use anet_explain::llm::{
    ComputeDevice, ContextUse, LoadRecord, LoadedFacts, ModelFiles, ProjectorInfo, ServingContext,
    authorize_load, load_reservation,
};
use anet_explain::memory::{CacheChoice, CachePrecision};
use anet_explain::rank::{RankRequest, RankedDocument};
use anet_explain::tokenizer::ProjectorCapabilities;
use anet_explain::{CacheReport, EngineBudget, MemoryReservation, TextCompletionRequest};
use anet_trust::{ModelStore, ServeSettings, Session, Sha256Digest, VerifiedBundle};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

/// The engine whose language models live in a worker process, with the NPU
/// card's beside them (specs/0094).
pub type WorkerEngine = ManagedEngine<WithCard<WorkerRuntime>>;

impl ManagedEngine<WithCard<WorkerRuntime>> {
    pub fn with_worker(
        parts: crate::service::EngineParts,
        config: WorkerConfig,
    ) -> Result<Self, ServeError> {
        let crate::service::EngineParts {
            store,
            access,
            log,
            budget,
            card_workers,
            language_workers,
            boards,
        } = parts;
        let supervisor = Arc::new(Supervisor::new(
            config,
            Arc::clone(&log),
            Arc::clone(&budget),
        )?);
        let runtime = WorkerRuntime {
            store: Arc::clone(&store),
            budget: Arc::clone(&budget),
            supervisor,
        };
        let runtime = WithCard::new(
            runtime,
            card_workers,
            language_workers,
            boards,
            Arc::clone(&store),
            budget,
        );
        Ok(Self::with_runtime(store, access, log, runtime))
    }
}

pub struct WorkerRuntime {
    store: Arc<ModelStore>,
    budget: Arc<EngineBudget>,
    supervisor: Arc<Supervisor>,
}

/// What a load was asked with, kept so the model can be loaded again in a
/// new worker (WRK-10).
struct LoadParameters {
    name: String,
    bundle: Sha256Digest,
    kind: WireModelKind,
    device: ComputeDevice,
    context_tokens: u32,
    engine: WireEngineSettings,
}

/// What the service holds for a model while a worker has it loaded.
struct Held {
    connection: Arc<Connection>,
    // Kept until the worker lets go of the model (WRK-5), unless the
    // worker read the files and holds none of them (specs/0126, MOE-18).
    _bundle: Option<VerifiedBundle>,
    _reservation: MemoryReservation,
}

/// One model in the worker. Dropping it unloads the model there.
pub struct WorkerModel {
    parameters: LoadParameters,
    /// What the record of a load states of the model's sampling values, as
    /// the site had them when it was first loaded (specs/0202, SMP-21).
    stated: Vec<(String, String)>,
    store: Arc<ModelStore>,
    budget: Arc<EngineBudget>,
    supervisor: Arc<Supervisor>,
    held: Mutex<Option<Held>>,
    /// Kept apart from `held`, which a load in a new worker locks for as
    /// long as it takes: a listing waits for no load, and a request is
    /// recorded with its precision whatever became of the worker since.
    cache: OnceLock<CacheReport>,
    /// Why the bundle's drafter is not used, where it has one.
    drafter: OnceLock<DrafterReport>,
    this: Weak<WorkerModel>,
}

impl ModelRuntime for WorkerRuntime {
    type Chat = WorkerModel;
    type Embedding = WorkerModel;
    type Ranking = WorkerModel;

    fn memory_account(&self) -> Arc<EngineBudget> {
        self.budget.account()
    }

    fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        settings: &ServeSettings,
        memory: &Arc<EngineBudget>,
    ) -> Result<RuntimeModel<Self>, ServeError> {
        let kind = WireModelKind::of_role(&info.role);
        let bundle = self.store.verified_bundle(info.digest)?;
        authorize_load(session, &bundle)?;
        // Decided here for the life of the model, so a load in a new worker
        // keeps the precision (specs/0173, KVC-19).
        let (device, engine) = if kind.is_pooled() {
            (
                compute_device(settings, true)?,
                WireEngineSettings::of(settings, 0, CacheChoice::FULL),
            )
        } else {
            let plan = plan_chat_load(&bundle, info, settings, &self.budget)?;
            (plan.device, plan.engine)
        };
        let model = Arc::new_cyclic(|this| WorkerModel {
            parameters: LoadParameters {
                name: info.name.clone(),
                bundle: info.digest,
                kind,
                device,
                context_tokens: settings.context_tokens,
                engine,
            },
            stated: logged_sampling(info, settings),
            store: Arc::clone(&self.store),
            budget: Arc::clone(memory),
            supervisor: Arc::clone(&self.supervisor),
            held: Mutex::new(None),
            cache: OnceLock::new(),
            drafter: OnceLock::new(),
            this: this.clone(),
        });
        // Held across the load, so a worker that ends before the model is
        // stored releases it once it is (specs/0144, LCF-8).
        let mut held = model.lock_held();
        *held = Some(model.establish(bundle)?);
        drop(held);
        Ok(match kind {
            WireModelKind::Chat => RuntimeModel::Chat(model),
            WireModelKind::Embedding => RuntimeModel::Embedding(model),
            WireModelKind::Reranking => RuntimeModel::Ranking(model),
        })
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
        true
    }

    /// A worker receives sealed copies (specs/0028, WRK-5), which this
    /// spec leaves as they are (specs/0137, CVL-8).
    fn reads_verified_chunks(&self) -> bool {
        false
    }

    /// A worker's stored prefixes live in its own process and end with it
    /// (specs/0143, out of scope).
    fn prefix_park(&self) -> Option<&anet_explain::prefix_park::PrefixPark> {
        None
    }

    fn board_serves(&self, _digest: anet_trust::Sha256Digest) -> bool {
        false
    }
}

impl WorkerModel {
    fn lock_held(&self) -> std::sync::MutexGuard<'_, Option<Held>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The worker that holds this model. A model whose worker went is
    /// loaded again in a new one first, without a new permit: the load it
    /// replaces was permitted (WRK-10).
    fn connection(&self) -> Result<Arc<Connection>, ServeError> {
        let mut held = self.lock_held();
        if let Some(current) = held.as_ref()
            && current.connection.is_alive()
        {
            return Ok(Arc::clone(&current.connection));
        }
        *held = None;
        let restored = self.establish(self.store.verified_bundle(self.parameters.bundle)?)?;
        let connection = Arc::clone(&restored.connection);
        *held = Some(restored);
        Ok(connection)
    }

    /// Everything a load does on the service's side (WRK-4), around the
    /// worker's own load.
    fn establish(&self, mut bundle: VerifiedBundle) -> Result<Held, ServeError> {
        let parameters = &self.parameters;
        let drafter = DrafterReport::left_out_of(&bundle, DrafterLeftOut::WorkerProcesses)?;
        drop(bundle.take_drafter());
        anet_host::ensure_supported_cpu().map_err(LoadModelError::from)?;
        self.budget
            .check_threads(self.budget.threads())
            .map_err(LoadModelError::from)?;
        let (context_use, prefix_store_bytes) = if parameters.kind.is_pooled() {
            (ContextUse::Embedding, 0)
        } else {
            (
                ContextUse::Chat {
                    sequences: parameters.engine.sequences,
                    precision: parameters.engine.cache.precision,
                    draft_tokens: parameters.engine.draft_tokens,
                },
                parameters.engine.prefix_store_bytes(),
            )
        };
        let planned = load_reservation(
            &bundle,
            parameters.device,
            ServingContext {
                tokens: parameters.context_tokens,
                context_use,
            },
        )?;
        let planned_bytes = planned.peak(prefix_store_bytes);
        let mut reservation = self
            .budget
            .reserve(planned_bytes, "The language model in the worker")
            .map_err(LoadModelError::from)?;
        let connection = self.supervisor.acquire()?;
        if let Err(error) = connection.follow_priority(parameters.engine.compute_priority) {
            self.supervisor.release(&connection);
            return Err(error);
        }
        let loaded = self.load_in_worker(&connection, &bundle);
        let (facts, reserved_bytes) = match loaded {
            Ok(loaded) => loaded,
            Err(error) => {
                self.supervisor.release(&connection);
                return Err(error);
            }
        };
        let this: Weak<dyn ReleasedWithWorker> = self.this.clone();
        if let Err(error) = connection.register_model(parameters.name.clone(), this) {
            self.supervisor.release(&connection);
            return Err(error);
        }
        let facts = facts.with_drafter(drafter);
        let recorded = reservation
            .shrink_to(reserved_bytes)
            .map_err(|_| {
                ServeError::WorkerLoad(format!(
                    "the worker reserved {reserved_bytes} bytes for model {:?}, more than the {} the service planned",
                    parameters.name, planned_bytes
                ))
            })
            .and_then(|()| {
                LoadRecord::of(&bundle)
                    .stating(self.stated.clone())
                    .record_loaded(&facts, Some(connection.process_id()))
                    .map_err(|error| ServeError::Load(LoadModelError::SecurityLog(error)))
            });
        if let Err(error) = recorded {
            // A load that cannot be accounted for or recorded is not handed
            // out (specs/0003, LOG-6).
            if let Err(unload) = connection.unload(&parameters.name) {
                tracing::warn!(%unload, "the worker could not unload a model whose load was refused");
            }
            self.supervisor.release(&connection);
            return Err(error);
        }
        // A worker that read the files holds none of them, so the verified
        // copy is let go: on Linux a sealed copy is memory the service's
        // cgroup would otherwise carry for the model's life. A reload
        // verifies the bundle from the store again (WRK-10).
        let bundle = (!facts.files_released).then_some(bundle);
        if let Some(report) = facts.cache {
            self.cache.get_or_init(|| report);
        }
        if let Some(report) = facts.drafter {
            self.drafter.get_or_init(|| report);
        }
        Ok(Held {
            connection,
            _bundle: bundle,
            _reservation: reservation,
        })
    }

    fn load_in_worker(
        &self,
        connection: &Arc<Connection>,
        bundle: &VerifiedBundle,
    ) -> Result<(LoadedFacts, u64), ServeError> {
        let parameters = &self.parameters;
        let projector_digest = ModelFiles::projector(bundle).map(|projector| projector.digest);
        let handed = hand_over(connection, bundle)?;
        let projector = match (handed.projector, projector_digest) {
            (Some(file), Some(digest)) => Some(WireProjector { file, digest }),
            _ => None,
        };
        let message = ServiceMessage::Load {
            name: parameters.name.clone(),
            kind: parameters.kind,
            device: match parameters.device {
                ComputeDevice::Cpu { repack } => WireDevice::Cpu { repack },
                ComputeDevice::Gpu { .. } => WireDevice::Gpu,
            },
            context_tokens: parameters.context_tokens,
            engine: parameters.engine,
            bundle: bundle.digest(),
            version: bundle.version(),
            entry: handed.entry,
            parts: handed.parts,
            projector,
        };
        let reply = connection
            .load(&message, &handed.descriptors)?
            .map_err(|refusal| {
                if refusal.budget {
                    ServeError::Budget(refusal.error)
                } else {
                    ServeError::WorkerLoad(refusal.error)
                }
            })?;
        // The digest in the record is the one the service verified; what
        // the worker says about the projector is recorded as reported.
        let projector = match (reply.projector, projector_digest) {
            (Some(reported), Some(digest)) => Some(ProjectorInfo {
                digest,
                projector_type: reported.projector_type,
                tensor_bytes: reported.tensor_bytes,
                capabilities: ProjectorCapabilities {
                    vision: reported.vision,
                    audio: reported.audio,
                    audio_sample_rate: reported.audio_sample_rate,
                },
            }),
            (None, None) => None,
            _ => {
                return Err(ServeError::WorkerLoad(format!(
                    "the worker and the bundle disagree on whether model {:?} has a projector",
                    parameters.name
                )));
            }
        };
        // KVC-10, for a worker that took the choice and made another cache.
        let planned = (!parameters.kind.is_pooled()).then_some(parameters.engine.cache);
        if !is_as_planned(reply.cache, planned) {
            return Err(ServeError::WorkerLoad(format!(
                "the cache of model {:?} was planned as {planned:?}, and the worker made it as {:?}",
                parameters.name, reply.cache
            )));
        }
        Ok((
            LoadedFacts {
                device: reply.device,
                flash_attention: reply.flash_attention,
                matrix_library: reply.matrix_library,
                projector,
                drafter: None,
                gpu_placement: reply.gpu_placement.map(|placement| (*placement).into()),
                files_released: reply.files_released,
                cache: reply.cache,
            },
            reply.reserved_bytes,
        ))
    }
}

fn is_as_planned(made: Option<CacheReport>, planned: Option<CacheChoice>) -> bool {
    match (made, planned) {
        (Some(made), Some(planned)) => {
            let is_made_for_its_cells = match planned.precision {
                CachePrecision::Full => true,
                CachePrecision::EightBit => made.rotated && made.flash_attention,
            };
            (made.precision, made.reason) == (planned.precision, planned.reason)
                && is_made_for_its_cells
        }
        (None, None) => true,
        _ => false,
    }
}

impl ReleasedWithWorker for WorkerModel {
    fn release_unless_held(&self, gone: &Connection) -> bool {
        let mut held = match self.held.try_lock() {
            Ok(held) => held,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        release_if_on(&mut held, gone);
        true
    }

    fn release_after_worker_exit(&self, gone: &Connection) {
        release_if_on(&mut self.lock_held(), gone);
    }
}

fn release_if_on(held: &mut Option<Held>, gone: &Connection) {
    if held
        .as_ref()
        .is_some_and(|held| std::ptr::eq(Arc::as_ptr(&held.connection), gone))
    {
        *held = None;
    }
}

impl ChatModel for WorkerModel {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        self.connection()?.complete(&self.parameters.name, request)
    }

    fn complete_text(
        &self,
        request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        self.connection()?
            .complete_text(&self.parameters.name, request)
    }

    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError> {
        self.connection()?.count(&self.parameters.name, request)
    }

    fn forget_owner(&self, owner: &str) -> Result<(), ServeError> {
        self.connection()?
            .forget_owner(&self.parameters.name, owner)
    }

    /// The worker ends every request of a model it unloads and keeps
    /// nothing of them.
    fn begin_unload(&self) {}

    fn cache(&self) -> Option<CacheReport> {
        self.cache.get().copied()
    }

    fn drafter(&self) -> Option<DrafterReport> {
        self.drafter.get().cloned()
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        self.connection().map(|_| ())
    }
}

impl RankingModel for WorkerModel {
    fn rank(&self, request: RankRequest) -> Result<Vec<RankedDocument>, RankFailure> {
        self.connection()
            .map_err(RankFailure::Engine)?
            .rank(&self.parameters.name, request)
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        self.connection().map(|_| ())
    }
}

impl EmbeddingModel for WorkerModel {
    fn embed_many(&self, inputs: &[String]) -> Result<Vec<Embedding>, EmbedFailure> {
        self.connection()
            .map_err(EmbedFailure::Engine)?
            .embed_many(&self.parameters.name, inputs)
    }

    fn ensure_ready(&self) -> Result<(), ServeError> {
        self.connection().map(|_| ())
    }
}

impl Drop for WorkerModel {
    fn drop(&mut self) {
        let Some(held) = self.lock_held().take() else {
            return;
        };
        if held.connection.is_alive()
            && let Err(error) = held.connection.unload(&self.parameters.name)
        {
            tracing::warn!(%error, model = %self.parameters.name, "the worker did not confirm an unload");
        }
        let connection = Arc::clone(&held.connection);
        // The service's hold on the files and the budget ends only after
        // the worker's.
        drop(held);
        self.supervisor.release(&connection);
    }
}

/// The verified files as the worker receives them.
struct HandedOver<'bundle> {
    entry: WireFile,
    /// A split model's parts after the entry, in order (specs/0154).
    parts: Vec<WireFile>,
    projector: Option<WireFile>,
    descriptors: Vec<SentDescriptor<'bundle>>,
}

/// On Linux the worker gets the sealed copies themselves, so it reads the
/// bytes that were hashed and can name no file of the store (WRK-5).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn hand_over<'bundle>(
    _connection: &Connection,
    bundle: &'bundle VerifiedBundle,
) -> Result<HandedOver<'bundle>, ServeError> {
    use std::os::fd::AsFd;
    if !bundle.is_sealed_in_memory() {
        return Err(ServeError::WorkerLoad(
            "the bundle's files are not sealed copies, so they cannot be handed to the worker"
                .to_string(),
        ));
    }
    let entry = bundle.file_handle(bundle.entry_name()).ok_or_else(|| {
        ServeError::WorkerLoad("the bundle does not hold its entry file".to_string())
    })?;
    let mut descriptors = vec![entry.as_fd()];
    let projector = bundle
        .file_handle(anet_trust::PROJECTOR_FILE_NAME)
        .map(|projector| {
            descriptors.push(projector.as_fd());
            WireFile::Descriptor { index: 1 }
        });
    let mut parts = Vec::new();
    for part in bundle.model_part_files().into_iter().skip(1) {
        let index = u32::try_from(descriptors.len()).map_err(|_| {
            ServeError::WorkerLoad("the model has too many parts to hand over".to_string())
        })?;
        descriptors.push(part.as_fd());
        parts.push(WireFile::Descriptor { index });
    }
    Ok(HandedOver {
        entry: WireFile::Descriptor { index: 0 },
        parts,
        projector,
        descriptors,
    })
}

/// On Windows the worker gets duplicates of the pinned handles, so the
/// files stay pinned for it and it loads through what was hashed (WRK-5).
#[cfg(windows)]
fn hand_over<'bundle>(
    connection: &Connection,
    bundle: &'bundle VerifiedBundle,
) -> Result<HandedOver<'bundle>, ServeError> {
    let duplicate = |name: &str| -> Result<Option<WireFile>, ServeError> {
        let (Some(file), Some(path)) = (bundle.file_handle(name), bundle.file_path(name)) else {
            return Ok(None);
        };
        let path = path.to_str().ok_or_else(|| {
            ServeError::WorkerLoad(format!("the stored path of {name} is not valid Unicode"))
        })?;
        let value = connection.duplicate_into_worker(file).map_err(|error| {
            ServeError::WorkerLoad(format!(
                "the handle of {name} could not be given to the worker: {error}"
            ))
        })?;
        Ok(Some(WireFile::Handle {
            value,
            path: path.to_string(),
        }))
    };
    let entry = duplicate(bundle.entry_name())?.ok_or_else(|| {
        ServeError::WorkerLoad("the bundle does not hold its entry file".to_string())
    })?;
    let parts = bundle
        .model_part_names()
        .into_iter()
        .skip(1)
        .map(|name| {
            duplicate(name)?.ok_or_else(|| {
                ServeError::WorkerLoad(format!("the bundle does not hold its part {name}"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(HandedOver {
        entry,
        parts,
        projector: duplicate(anet_trust::PROJECTOR_FILE_NAME)?,
        descriptors: Vec::new(),
    })
}

/// Elsewhere the store gives no guard (specs/0002), so the worker gets the
/// verified path, as the in-process engine does.
#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
fn hand_over<'bundle>(
    _connection: &Connection,
    bundle: &'bundle VerifiedBundle,
) -> Result<HandedOver<'bundle>, ServeError> {
    let as_path = |path: &std::path::Path| -> Result<WireFile, ServeError> {
        let path = path.to_str().ok_or_else(|| {
            ServeError::WorkerLoad(format!(
                "the stored path {} is not valid Unicode",
                path.display()
            ))
        })?;
        Ok(WireFile::Path {
            path: path.to_string(),
        })
    };
    Ok(HandedOver {
        entry: as_path(bundle.entry_path())?,
        parts: bundle
            .model_part_paths()
            .into_iter()
            .skip(1)
            .map(as_path)
            .collect::<Result<Vec<_>, _>>()?,
        projector: bundle
            .file_path(anet_trust::PROJECTOR_FILE_NAME)
            .map(as_path)
            .transpose()?,
        descriptors: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_explain::memory::PrecisionReason;

    /// specs/0173 KVC-10.
    #[test]
    fn a_cache_that_was_not_made_as_planned_is_told_apart() {
        let planned = CacheChoice::eight_bit(PrecisionReason::Setting);
        let made = CacheReport {
            precision: CachePrecision::EightBit,
            reason: PrecisionReason::Setting,
            rotated: true,
            flash_attention: true,
            bytes: 34,
        };
        assert!(is_as_planned(Some(made), Some(planned)));
        assert!(is_as_planned(None, None));
        for other in [
            CacheReport {
                precision: CachePrecision::Full,
                ..made
            },
            CacheReport {
                reason: PrecisionReason::NeededToFit,
                ..made
            },
            CacheReport {
                rotated: false,
                ..made
            },
            CacheReport {
                flash_attention: false,
                ..made
            },
        ] {
            assert!(!is_as_planned(Some(other), Some(planned)), "{other:?}");
        }
        assert!(!is_as_planned(None, Some(planned)));
        assert!(!is_as_planned(Some(made), None));
    }
}
