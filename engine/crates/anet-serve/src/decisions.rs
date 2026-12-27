//! The decision loop on the service (specs/0023, VEN-1 to VEN-9, VEN-29):
//! the tasks a product registers, each loaded with its decision model, the
//! runtime and the explanation model, decided through the unchanged
//! pipeline, with the explanations held in memory for reading and the
//! explainer running through the chat engine.

use crate::api::stream::Generation;
use crate::engine::{CompletionOptions, Conversation, Engine};
use crate::errors::ServeError;
use anet_decide::{DecisionModel, DecisionRuntime, Device, EntryFormat, InputShape};
use anet_explain::EngineBudget;
use anet_explain::grammar_engine::GrammarSource;
use anet_explain::sampler_config::SamplerConfig;
use anet_pipeline::{
    Decision, EXPLANATION_GRAMMAR, ExplainError, Explainer, ExplainerIdentity, ExplanationRequest,
    JsonTask, PendingExplanation, Pipeline, PipelineError, Route, TaskError,
    explanation_system_prompt, explanation_user_message,
};
use anet_records::{DecisionId, DecisionRecords, OperatorAction, RecordsError};
use anet_trust::{
    AccessControl, Action, BundleKind, BundleSummary, ModelRole, ModelStore, Resource,
    SecurityEvent, SecurityEventKind, SecurityLog, ServeSettings, Session, Sha256Digest,
    TaskDevice, TaskSettings,
};
use chrono::{DateTime, Utc};
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

const SOURCE: &str = env!("CARGO_PKG_NAME");
const THINKING_VARIABLE: &str = "enable_thinking";

type TaskBuilder =
    Box<dyn Fn(&serde_json::Value) -> Result<Box<dyn ErasedTask>, TaskError> + Send + Sync>;

/// A task the product registers (VEN-1): its name and how to build it
/// from its site settings' `config`.
pub struct TaskRegistration {
    name: &'static str,
    build: TaskBuilder,
}

impl TaskRegistration {
    pub fn of<T: JsonTask + 'static>() -> Self {
        Self {
            name: T::NAME,
            build: Box::new(|config| {
                let task = T::from_config(config)?;
                Ok(Box::new(task) as Box<dyn ErasedTask>)
            }),
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }
}

impl std::fmt::Debug for TaskRegistration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TaskRegistration")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

pub type TaskRegistry = Vec<TaskRegistration>;

/// A built task whose case type the service need not know.
trait ErasedTask: Send + Sync {
    /// The shapes the task's model is fixed to before it compiles
    /// (specs/0024, FMT-12).
    fn input_shapes(&self) -> Vec<InputShape>;

    fn into_pipeline(
        self: Box<Self>,
        model: Arc<DecisionModel>,
        explainer: Arc<dyn Explainer>,
        records: Arc<DecisionRecords>,
        threshold: f64,
    ) -> Result<Box<dyn DecisionSurface>, PipelineError>;
}

impl<T: JsonTask + 'static> ErasedTask for T {
    fn input_shapes(&self) -> Vec<InputShape> {
        anet_pipeline::Task::input_shapes(self)
    }

    fn into_pipeline(
        self: Box<Self>,
        model: Arc<DecisionModel>,
        explainer: Arc<dyn Explainer>,
        records: Arc<DecisionRecords>,
        threshold: f64,
    ) -> Result<Box<dyn DecisionSurface>, PipelineError> {
        let pipeline = Pipeline::new(*self, model, explainer, records, threshold)?;
        Ok(Box::new(pipeline))
    }
}

/// The pipeline with its case parsed from JSON, so the routes are generic
/// over nothing (VEN-4, VEN-6).
trait DecisionSurface: Send + Sync {
    fn decide(
        &self,
        session: &Session,
        case: &serde_json::Value,
        now: DateTime<Utc>,
        caller_request_id: Option<String>,
    ) -> Result<Decision, PipelineError>;

    fn act(
        &self,
        session: &Session,
        decision: DecisionId,
        action: OperatorAction,
        comment: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<(), PipelineError>;
}

impl<T: JsonTask + 'static> DecisionSurface for Pipeline<T> {
    fn decide(
        &self,
        session: &Session,
        case: &serde_json::Value,
        now: DateTime<Utc>,
        caller_request_id: Option<String>,
    ) -> Result<Decision, PipelineError> {
        let case = self.task().parse_case(case)?;
        Pipeline::decide_for_request(self, session, &case, now, caller_request_id)
    }

    fn act(
        &self,
        session: &Session,
        decision: DecisionId,
        action: OperatorAction,
        comment: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<(), PipelineError> {
        Pipeline::act(self, session, decision, action, comment, now)
    }
}

/// What a read of an explanation answers (VEN-5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExplanationOutcome {
    Written(String),
    Failed(String),
}

/// Where one decision's explanation stands (specs/0120, LCS-7). `Handle` is
/// the pipeline's handle; the tests of the slot use a stand-in.
enum SlotState<Handle> {
    /// The decision was advice, so nothing is written for it.
    Advice,
    /// Nobody has read the explanation yet.
    Pending(Handle),
    /// A reader's wait has the handle. The wait holds the slot's lock for
    /// as long as this lasts, so no reader finds it.
    Waiting,
    Done(ExplanationOutcome),
}

/// What a wait gives back.
enum Waited<Handle> {
    /// The explanation, or the error recorded in its place.
    Outcome(Result<String, PipelineError>),
    /// The reader may not read it; the handle was not used.
    Refused(PipelineError, Handle),
}

const WAIT_DID_NOT_FINISH: &str = "the wait for the explanation did not finish";
const EXPLANATION_NOT_RECORDED: &str = "the explanation could not be recorded";

/// One decision's explanation as the service holds it, in memory only.
pub struct ExplanationSlot<Handle = PendingExplanation> {
    state: Arc<tokio::sync::Mutex<SlotState<Handle>>>,
}

/// The slot's lock for the whole of a wait. However the wait ends, a panic
/// included, the slot is left in a state the next reader can use (specs/0120,
/// LCS-10).
struct WaitInProgress<Handle> {
    state: tokio::sync::OwnedMutexGuard<SlotState<Handle>>,
}

impl<Handle> Drop for WaitInProgress<Handle> {
    fn drop(&mut self) {
        if matches!(*self.state, SlotState::Waiting) {
            *self.state =
                SlotState::Done(ExplanationOutcome::Failed(WAIT_DID_NOT_FINISH.to_string()));
        }
    }
}

impl<Handle> WaitInProgress<Handle> {
    fn finish(
        mut self,
        waited: Result<Waited<Handle>, tokio::task::JoinError>,
    ) -> Result<ExplanationOutcome, ServeError> {
        let (next, answer) = match waited {
            Err(error) => (
                SlotState::Done(ExplanationOutcome::Failed(WAIT_DID_NOT_FINISH.to_string())),
                Err(ServeError::Engine(format!(
                    "the explanation wait failed: {error}"
                ))),
            ),
            Ok(Waited::Refused(refusal, pending)) => {
                (SlotState::Pending(pending), Err(pipeline_error(refusal)))
            }
            Ok(Waited::Outcome(written)) => {
                let (outcome, error) = match written {
                    Ok(text) => (ExplanationOutcome::Written(text), None),
                    Err(PipelineError::Explanation { source, .. }) => {
                        (ExplanationOutcome::Failed(source.0), None)
                    }
                    Err(error @ PipelineError::ExplanationLost { .. }) => {
                        (ExplanationOutcome::Failed(error.to_string()), None)
                    }
                    Err(error) => (
                        ExplanationOutcome::Failed(EXPLANATION_NOT_RECORDED.to_string()),
                        Some(error),
                    ),
                };
                let answer = match error {
                    Some(error) => Err(pipeline_error(error)),
                    None => Ok(outcome.clone()),
                };
                (SlotState::Done(outcome), answer)
            }
        };
        *self.state = next;
        answer
    }
}

impl<Handle: Send + 'static> ExplanationSlot<Handle> {
    fn new(state: SlotState<Handle>) -> Self {
        Self {
            state: Arc::new(tokio::sync::Mutex::new(state)),
        }
    }

    /// The explanation, waited for with `wait` by the first reader and
    /// stored for every later one (specs/0120, LCS-8). The wait runs in a
    /// task of its own, which owns the slot until the outcome is stored: a
    /// reader whose request is dropped mid-wait leaves the wait running.
    async fn read(
        &self,
        id: DecisionId,
        wait: impl FnOnce(Handle) -> Waited<Handle> + Send + 'static,
    ) -> Result<ExplanationOutcome, ServeError> {
        let mut state = Arc::clone(&self.state).lock_owned().await;
        match &*state {
            SlotState::Advice => return Err(ServeError::NoExplanation(id.to_string())),
            SlotState::Done(outcome) => return Ok(outcome.clone()),
            SlotState::Pending(_) | SlotState::Waiting => {}
        }
        let SlotState::Pending(pending) = std::mem::replace(&mut *state, SlotState::Waiting) else {
            let outcome = ExplanationOutcome::Failed(WAIT_DID_NOT_FINISH.to_string());
            *state = SlotState::Done(outcome.clone());
            return Ok(outcome);
        };
        let in_progress = WaitInProgress { state };
        tokio::spawn(async move {
            let waited = tokio::task::spawn_blocking(move || wait(pending)).await;
            in_progress.finish(waited)
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the explanation wait failed: {error}")))?
    }
}

/// The explanations of one task, bounded in count and age (VEN-5).
struct ExplanationTable {
    slots: HashMap<DecisionId, Arc<ExplanationSlot>>,
    order: VecDeque<(DecisionId, Instant)>,
    max: usize,
    retention: Duration,
}

impl ExplanationTable {
    fn insert(&mut self, id: DecisionId, state: SlotState<PendingExplanation>) {
        let now = Instant::now();
        while let Some((oldest, at)) = self.order.front() {
            if self.order.len() >= self.max || now.saturating_duration_since(*at) > self.retention {
                self.slots.remove(oldest);
                self.order.pop_front();
            } else {
                break;
            }
        }
        self.slots.insert(id, Arc::new(ExplanationSlot::new(state)));
        self.order.push_back((id, now));
    }
}

/// A task with its pipeline, models and explanations in memory (VEN-3).
pub struct LoadedTask {
    pub name: String,
    pub model_digest: Sha256Digest,
    pub model_version: u64,
    pub runtime_digest: Sha256Digest,
    pub explanation_model: String,
    pub threshold: f64,
    pipeline: Box<dyn DecisionSurface>,
    explanations: Mutex<ExplanationTable>,
}

/// What `decide` answers (VEN-4).
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionAnswer {
    pub id: DecisionId,
    pub time: DateTime<Utc>,
    pub answer: anet_records::Answer,
    pub confidence: f64,
    pub to_person: bool,
}

impl LoadedTask {
    /// Decides one case and keeps its explanation handle for reading.
    pub fn decide(
        &self,
        session: &Session,
        case: &serde_json::Value,
        caller_request_id: Option<String>,
    ) -> Result<DecisionAnswer, ServeError> {
        let now = Utc::now();
        let decision = self
            .pipeline
            .decide(session, case, now, caller_request_id)
            .map_err(pipeline_error)?;
        let (to_person, state) = match decision.route {
            Route::Advice => (false, SlotState::Advice),
            Route::ToPerson(pending) => (true, SlotState::Pending(pending)),
        };
        self.explanations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(decision.id, state);
        Ok(DecisionAnswer {
            id: decision.id,
            time: now,
            answer: decision.verdict.answer,
            confidence: decision.verdict.confidence,
            to_person,
        })
    }

    pub fn act(
        &self,
        session: &Session,
        decision: DecisionId,
        action: OperatorAction,
        comment: Option<String>,
    ) -> Result<(), ServeError> {
        self.pipeline
            .act(session, decision, action, comment, Utc::now())
            .map_err(pipeline_error)
    }

    fn slot(&self, id: DecisionId) -> Result<Arc<ExplanationSlot>, ServeError> {
        self.explanations
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .slots
            .get(&id)
            .map(Arc::clone)
            .ok_or_else(|| ServeError::ExplanationUnknown(id.to_string()))
    }

    /// The explanation of a decision once it is recorded (VEN-5): the first
    /// reader waits on the pipeline's handle, every later reader gets what
    /// it stored. The caller has already been checked for `ReadExplanation`
    /// on the task; the wait checks it again and, refused, leaves the
    /// handle for the next reader.
    pub async fn explanation(
        &self,
        session: &Session,
        id: DecisionId,
    ) -> Result<ExplanationOutcome, ServeError> {
        let slot = self.slot(id)?;
        let session = session.clone();
        slot.read(id, move |pending: PendingExplanation| {
            match pending.try_wait(&session) {
                Ok(outcome) => Waited::Outcome(outcome),
                Err(refused) => Waited::Refused(refused.error, refused.pending),
            }
        })
        .await
    }
}

/// A pipeline error as the client sees it: a refusal keeps its status, a
/// bad case names the field, an action on a decision never recorded or
/// already closed is the client's (specs/0144, LCF-2), and anything else
/// is the engine's (VEN-4).
fn pipeline_error(error: PipelineError) -> ServeError {
    match error {
        PipelineError::Access(error) => ServeError::Access(error),
        PipelineError::Task(TaskError::Case(reason)) => ServeError::Bound {
            field: "case",
            reason,
        },
        PipelineError::Records(
            error @ (RecordsError::DecisionNeverRecorded(_) | RecordsError::DecisionClosed { .. }),
        ) => ServeError::Records(error),
        other => ServeError::Pipeline(other),
    }
}

/// Everything a task load needs from the service (VEN-3).
pub struct LoadParts<'a> {
    pub session: &'a Session,
    pub store: &'a ModelStore,
    pub access: &'a AccessControl,
    pub log: &'a SecurityLog,
    pub budget: &'a Arc<EngineBudget>,
    pub engine: &'a Arc<dyn Engine>,
    pub runtime: tokio::runtime::Handle,
}

/// The registered tasks and the loaded ones.
pub struct Tasks {
    registry: HashMap<&'static str, TaskRegistration>,
    records: Option<Arc<DecisionRecords>>,
    loaded: Mutex<HashMap<String, Arc<LoadedTask>>>,
    /// Held for the whole of a load, so two loads of one task load it once.
    loading: Mutex<()>,
    /// The NPU card worker, for models compiled for a card (specs/0088).
    card_workers: Option<crate::npu_card::CardWorkers>,
    /// The board on the machine's USB, for models of the microcontroller tier (specs/0133).
    boards: crate::board::Boards,
}

/// One registered task as `GET /v1/tasks` lists it (VEN-2).
#[derive(Clone, Debug, PartialEq)]
pub struct TaskListing {
    pub name: String,
    pub configured: bool,
    pub threshold: Option<f64>,
    /// The device the task's settings name (specs/0025, DEV-7).
    pub device: Option<TaskDevice>,
    pub bundle: Option<(Sha256Digest, u64)>,
    pub loaded: bool,
}

impl Tasks {
    pub(crate) fn new(
        registry: TaskRegistry,
        records: Option<Arc<DecisionRecords>>,
        card_workers: Option<crate::npu_card::CardWorkers>,
        boards: crate::board::Boards,
    ) -> Self {
        Self {
            card_workers,
            boards,
            registry: registry
                .into_iter()
                .map(|registration| (registration.name, registration))
                .collect(),
            records,
            loaded: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
        }
    }

    pub fn records(&self) -> Result<&Arc<DecisionRecords>, ServeError> {
        self.records.as_ref().ok_or(ServeError::NoRecords)
    }

    fn registration(&self, name: &str) -> Result<&TaskRegistration, ServeError> {
        self.registry
            .get(name)
            .ok_or_else(|| ServeError::UnknownTask(name.to_string()))
    }

    pub fn loaded(&self, name: &str) -> Result<Arc<LoadedTask>, ServeError> {
        self.registration(name)?;
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .map(Arc::clone)
            .ok_or_else(|| ServeError::TaskNotLoaded(name.to_string()))
    }

    pub fn list(
        &self,
        session: &Session,
        store: &ModelStore,
        settings: &anet_trust::Settings,
    ) -> Result<Vec<TaskListing>, ServeError> {
        let bundles = store.list(session)?;
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        let mut names: Vec<&&'static str> = self.registry.keys().collect();
        names.sort();
        Ok(names
            .into_iter()
            .map(|name| {
                let task_settings = settings.tasks.get(*name);
                TaskListing {
                    name: name.to_string(),
                    configured: task_settings.is_some(),
                    threshold: task_settings.map(|task| task.threshold),
                    device: task_settings.map(|task| task.device),
                    bundle: highest_bundle(&bundles, |role| role.as_str() == *name)
                        .map(|bundle| (bundle.digest, bundle.version)),
                    loaded: loaded.contains_key(*name),
                }
            })
            .collect())
    }

    /// Loads the runtime, the task's model and the explanation model,
    /// builds the pipeline and keeps it (VEN-3). Blocking.
    pub fn load(&self, name: &str, parts: LoadParts<'_>) -> Result<Arc<LoadedTask>, ServeError> {
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        let registration = self.registration(name)?;
        if let Some(task) = self
            .loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
        {
            return Ok(Arc::clone(task));
        }
        let records = Arc::clone(self.records()?);
        parts
            .access
            .authorize(parts.session, Action::LoadModel, Resource::Engine)?;
        let settings = parts.access.settings();
        let not_ready = |missing: String| ServeError::TaskNotReady {
            task: name.to_string(),
            missing,
        };
        let task_settings: &TaskSettings = settings
            .tasks
            .get(name)
            .ok_or_else(|| not_ready("it has no task settings".to_string()))?;
        let explanation_model = settings
            .serve
            .explanation_model
            .clone()
            .ok_or_else(|| not_ready("no explanation model is set".to_string()))?;
        let bundles = parts.store.list(parts.session)?;
        let model_bundle = highest_bundle(&bundles, |role| role.as_str() == name)
            .ok_or_else(|| not_ready(format!("the store holds no bundle of role {name}")))?;
        // A tree model runs on the engine's own tree library, a model compiled for an NPU card in
        // the card worker and a microcontroller model on its board, so none of these tasks needs
        // an OpenVINO runtime bundle in the store (specs/0081 TRE-7, specs/0088, specs/0133).
        let entry_format = EntryFormat::from_entry_name(&model_bundle.entry);
        let runtime = if entry_format
            .is_some_and(|format| format == EntryFormat::Trees || format.runs_elsewhere())
        {
            None
        } else {
            Some(match DecisionRuntime::loaded() {
                Some(runtime) => runtime,
                None => {
                    let bundle = highest_bundle(&bundles, ModelRole::is_inference_runtime)
                        .ok_or_else(|| {
                            not_ready("the store holds no runtime bundle".to_string())
                        })?;
                    DecisionRuntime::load(
                        parts.session,
                        parts.store.verified_bundle(bundle.digest)?,
                        parts.budget,
                    )
                    .map_err(ServeError::RuntimeLoad)?
                }
            })
        };
        let task = (registration.build)(&task_settings.config)
            .map_err(|error| not_ready(format!("its settings do not build the task: {error}")))?;
        let device = device_for(task_settings.device);
        // A CPU model gets every thread the budget allows up to the physical
        // cores less one (specs/0005, DEC-10); other devices ignore the count.
        let threads = match device {
            anet_decide::Device::Cpu => anet_decide::cpu_thread_limit(parts.budget)
                .map_err(ServeError::DecisionModelLoad)?,
            _ => parts.budget.threads(),
        };
        let verified_model = parts.store.verified_bundle(model_bundle.digest)?;
        let loaded = match &runtime {
            None if entry_format == Some(EntryFormat::Hef) => {
                let card_workers = self.card_workers.as_ref().ok_or_else(|| {
                    not_ready(
                        "its model is compiled for an NPU card, and the service was started without --npu-card-worker"
                            .to_string(),
                    )
                })?;
                DecisionModel::load_elsewhere(
                    parts.session,
                    card_workers,
                    verified_model,
                    task_settings.model_allowance_bytes,
                    device,
                    parts.budget,
                )
            }
            None if entry_format.is_some_and(EntryFormat::runs_on_a_board) => {
                let starter = crate::board::BoardStarter::new(
                    &self.boards,
                    parts.session.principal(),
                    parts.log,
                    task.input_shapes(),
                );
                DecisionModel::load_elsewhere(
                    parts.session,
                    &starter,
                    verified_model,
                    task_settings.model_allowance_bytes,
                    device,
                    parts.budget,
                )
            }
            Some(runtime) => DecisionModel::load(
                parts.session,
                runtime,
                verified_model,
                threads,
                task_settings.model_allowance_bytes,
                &task.input_shapes(),
                device,
                parts.budget,
            ),
            None => DecisionModel::load_trees(
                parts.session,
                verified_model,
                threads,
                task_settings.model_allowance_bytes,
                &task.input_shapes(),
                device,
                parts.budget,
            ),
        };
        let model = Arc::new(loaded.map_err(ServeError::DecisionModelLoad)?);
        let explanation_info = parts
            .engine
            .load(parts.session, &explanation_model)
            .map_err(|error| match error {
                ServeError::UnknownModel(model) => not_ready(format!(
                    "the explanation model {model:?} is not in the store"
                )),
                other => other,
            })?;
        parts.engine.pin(&explanation_model)?;
        let built = (|| {
            let explainer = Arc::new(EngineExplainer::new(
                Arc::clone(parts.engine),
                parts.runtime.clone(),
                &explanation_model,
                ExplainerIdentity {
                    digest: explanation_info.digest,
                    version: explanation_info.version,
                },
                &settings.serve,
            )?);
            let pipeline = task
                .into_pipeline(
                    Arc::clone(&model),
                    explainer,
                    Arc::clone(&records),
                    task_settings.threshold,
                )
                .map_err(pipeline_error)?;
            Ok::<Box<dyn DecisionSurface>, ServeError>(pipeline)
        })();
        let pipeline = match built {
            Ok(pipeline) => pipeline,
            Err(error) => {
                parts.engine.unpin(&explanation_model)?;
                return Err(error);
            }
        };
        let task = Arc::new(LoadedTask {
            name: name.to_string(),
            model_digest: model.digest(),
            model_version: model.version(),
            runtime_digest: model.runtime_digest(),
            explanation_model: explanation_model.clone(),
            threshold: task_settings.threshold,
            pipeline,
            explanations: Mutex::new(ExplanationTable {
                slots: HashMap::new(),
                order: VecDeque::new(),
                max: settings.serve.max_retained_explanations as usize,
                retention: Duration::from_secs(settings.serve.explanation_retention_seconds),
            }),
        });
        parts.log.record(
            SecurityEvent::new(SecurityEventKind::TaskLoaded, SOURCE)
                .field("task", name)
                .field("model", task.model_digest)
                .field("runtime", task.runtime_digest)
                .field("explanation_model", explanation_model.as_str())
                .field(
                    "principal",
                    parts.access.pseudonym(parts.session.principal())?,
                ),
        )?;
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(name.to_string(), Arc::clone(&task));
        Ok(task)
    }

    /// Drops the pipeline, which finishes the explanations already queued
    /// (EXP-2), and releases the explanation model's pin. Blocking.
    pub fn unload(
        &self,
        name: &str,
        session: &Session,
        access: &AccessControl,
        log: &SecurityLog,
        engine: &Arc<dyn Engine>,
    ) -> Result<bool, ServeError> {
        let _loading = self.loading.lock().unwrap_or_else(PoisonError::into_inner);
        self.registration(name)?;
        access.authorize(session, Action::UnloadModel, Resource::Engine)?;
        let Some(task) = self.take_unused(name)? else {
            return Ok(false);
        };
        let explanation_model = task.explanation_model.clone();
        let model_digest = task.model_digest;
        drop(task);
        engine.unpin(&explanation_model)?;
        log.record(
            SecurityEvent::new(SecurityEventKind::TaskUnloaded, SOURCE)
                .field("task", name)
                .field("model", model_digest)
                .field("principal", access.pseudonym(session.principal())?),
        )?;
        Ok(true)
    }

    /// Takes the loaded task `name` out of the table, or `None` when it is
    /// not loaded. A reader takes its handle under the table's lock, so with
    /// the lock held the count says whether a request still runs on the
    /// task; while one does, the unload is refused, since the task's
    /// explanation model must stay pinned until it ends (specs/0144, LCF-20).
    fn take_unused(&self, name: &str) -> Result<Option<Arc<LoadedTask>>, ServeError> {
        let mut loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        match loaded.get(name) {
            None => Ok(None),
            Some(task) if Arc::strong_count(task) > 1 => {
                Err(ServeError::TaskInUse(name.to_string()))
            }
            Some(_) => Ok(loaded.remove(name)),
        }
    }

    /// The bundles the loaded tasks run on: each task's model and runtime,
    /// and the decision runtime the process holds (specs/0144, LCF-4).
    pub fn loaded_bundles(&self) -> Vec<Sha256Digest> {
        let loaded = self.loaded.lock().unwrap_or_else(PoisonError::into_inner);
        loaded
            .values()
            .flat_map(|task| [task.model_digest, task.runtime_digest])
            .chain(DecisionRuntime::loaded().map(|runtime| runtime.bundle_digest()))
            .collect()
    }

    /// Unloads every task at shutdown, releasing nothing the engine's own
    /// stop does not release.
    pub fn stop(&self) {
        self.loaded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

fn highest_bundle(
    bundles: &[BundleSummary],
    role_matches: impl Fn(&ModelRole) -> bool,
) -> Option<&BundleSummary> {
    bundles
        .iter()
        .filter(|bundle| bundle.kind == BundleKind::Base && role_matches(&bundle.role))
        .max_by_key(|bundle| bundle.version)
}

/// The explainer of specs/0012 on the service's engine (VEN-7): the same
/// prompts, grammar and checks as `ModelExplainer`, through
/// `Engine::complete` with a fresh context, which the model's engine
/// computes in steps of its own (specs/0063, REP-1).
pub struct EngineExplainer {
    engine: Arc<dyn Engine>,
    runtime: tokio::runtime::Handle,
    model: String,
    identity: ExplainerIdentity,
    language: String,
    context_tokens: u32,
    cap: NonZeroU32,
}

impl EngineExplainer {
    pub fn new(
        engine: Arc<dyn Engine>,
        runtime: tokio::runtime::Handle,
        model: &str,
        identity: ExplainerIdentity,
        settings: &ServeSettings,
    ) -> Result<Self, ServeError> {
        let cap = NonZeroU32::new(settings.max_explanation_tokens).ok_or(ServeError::Engine(
            "the explanation cap is zero".to_string(),
        ))?;
        Ok(Self {
            engine,
            runtime,
            model: model.to_string(),
            identity,
            language: settings.explanation_language.clone(),
            context_tokens: settings.explanation_context_tokens,
            cap,
        })
    }
}

/// The sampler of every explanation: greedy under the explanation grammar.
fn explanation_sampler() -> anet_explain::sampler_config::SamplerConfig {
    SamplerConfig::greedy()
        .with_grammar(GrammarSource::Lark(EXPLANATION_GRAMMAR.to_string()))
        .keeping_room_to_answer()
}

impl Explainer for EngineExplainer {
    fn identity(&self) -> ExplainerIdentity {
        self.identity
    }

    /// Every explanation asks for a fresh context, and `explain` fails
    /// one whose prompt came from a cached prefix all the same.
    fn generation(&self) -> anet_pipeline::GenerationFacts {
        anet_pipeline::GenerationFacts {
            seed: explanation_sampler().seed,
            cached_prefix_used: false,
            speculation_used: false,
            cache_precision: None,
        }
    }

    fn explain(
        &self,
        session: &Session,
        request: &ExplanationRequest,
    ) -> Result<anet_pipeline::WrittenExplanation, ExplainError> {
        let failed = |error: ServeError| ExplainError(error.to_string());
        let sampler = explanation_sampler();
        let handle = self
            .engine
            .complete(
                session,
                &self.model,
                Conversation {
                    system_prompt: Some(explanation_system_prompt(&self.language)),
                    history: Vec::new(),
                    user_message: explanation_user_message(request),
                    media: Vec::new(),
                    tools: None,
                },
                CompletionOptions {
                    max_tokens: self.cap,
                    sampler,
                    template_variables: Some(HashMap::from([(
                        THINKING_VARIABLE.to_string(),
                        false,
                    )])),
                    keep_alive_seconds: None,
                    fresh_context: true,
                    refuse_without_room_for: None,
                },
            )
            .map_err(failed)?;
        let mut generation = self
            .runtime
            .block_on(Generation::start(handle, &self.model, Vec::new(), self.cap))
            .map_err(failed)?;
        if generation.cached_tokens() != 0 {
            generation.stop();
            return Err(ExplainError(format!(
                "The explanation read {} prompt tokens from a cached prefix although it asked for a fresh context",
                generation.cached_tokens()
            )));
        }
        let prompt_tokens = generation.usage().prompt_tokens;
        let cap = self.cap.get();
        if prompt_tokens.saturating_add(cap) > self.context_tokens {
            generation.stop();
            return Err(ExplainError(format!(
                "The prompt of {prompt_tokens} tokens plus the cap of {cap} tokens exceeds the context of {} tokens",
                self.context_tokens
            )));
        }
        let mut text = String::new();
        while let Some(piece) = self.runtime.block_on(generation.next_text()) {
            text.push_str(&piece);
        }
        if let Some(error) = generation.failure() {
            return Err(failed(error));
        }
        if generation.usage().completion_tokens >= cap {
            return Err(ExplainError(format!(
                "The explanation reached the cap of {cap} tokens and was discarded"
            )));
        }
        if text.is_empty() {
            return Err(ExplainError(
                "The explanation model wrote nothing".to_string(),
            ));
        }
        Ok(anet_pipeline::WrittenExplanation {
            text,
            cache_precision: generation.cache_precision(),
        })
    }
}

/// The runtime's device for a task setting (specs/0025, DEV-7).
fn device_for(device: TaskDevice) -> Device {
    match device {
        TaskDevice::Cpu => Device::Cpu,
        TaskDevice::Gpu => Device::Gpu,
        TaskDevice::Npu => Device::Npu,
        TaskDevice::NpuCard => Device::NpuCard,
        TaskDevice::Board => Device::Board,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    type TextSource = mpsc::Receiver<String>;

    fn id() -> DecisionId {
        DecisionId(Sha256Digest::of_bytes(b"a decision"))
    }

    fn pending_slot() -> (ExplanationSlot<TextSource>, mpsc::Sender<String>) {
        let (text, source) = mpsc::channel();
        (ExplanationSlot::new(SlotState::Pending(source)), text)
    }

    fn wait_for_text(source: TextSource) -> Waited<TextSource> {
        Waited::Outcome(Ok(source
            .recv()
            .expect("the test sends a text before it drops the sender")))
    }

    fn never_waits(_source: TextSource) -> Waited<TextSource> {
        panic!("a stored outcome is read without a wait")
    }

    struct NoDecisions;

    impl DecisionSurface for NoDecisions {
        fn decide(
            &self,
            _session: &Session,
            _case: &serde_json::Value,
            _now: DateTime<Utc>,
            _caller_request_id: Option<String>,
        ) -> Result<Decision, PipelineError> {
            unreachable!("the test decides nothing")
        }

        fn act(
            &self,
            _session: &Session,
            _decision: DecisionId,
            _action: OperatorAction,
            _comment: Option<String>,
            _now: DateTime<Utc>,
        ) -> Result<(), PipelineError> {
            unreachable!("the test acts on nothing")
        }
    }

    #[test]
    fn a_task_is_not_unloaded_while_a_reader_holds_it() {
        let tasks = Tasks::new(
            Vec::new(),
            None,
            None,
            crate::board::Boards::new(None, None),
        );
        let task = Arc::new(LoadedTask {
            name: "task".to_string(),
            model_digest: Sha256Digest::of_bytes(b"model"),
            model_version: 1,
            runtime_digest: Sha256Digest::of_bytes(b"runtime"),
            explanation_model: "explainer".to_string(),
            threshold: 0.5,
            pipeline: Box::new(NoDecisions),
            explanations: Mutex::new(ExplanationTable {
                slots: HashMap::new(),
                order: VecDeque::new(),
                max: 1,
                retention: Duration::from_secs(1),
            }),
        });
        tasks
            .loaded
            .lock()
            .unwrap()
            .insert("task".to_string(), Arc::clone(&task));

        assert!(matches!(
            tasks.take_unused("task"),
            Err(ServeError::TaskInUse(name)) if name == "task"
        ));
        assert!(tasks.loaded.lock().unwrap().contains_key("task"));

        drop(task);
        assert!(tasks.take_unused("task").unwrap().is_some());
        assert!(tasks.take_unused("task").unwrap().is_none());
    }

    #[tokio::test]
    async fn a_reader_that_leaves_mid_wait_does_not_take_the_explanation_with_it() {
        let (slot, text) = pending_slot();

        let first = tokio::time::timeout(Duration::from_millis(50), slot.read(id(), wait_for_text));
        assert!(first.await.is_err(), "the first reader gave up waiting");

        text.send("the bearing runs hot".to_string()).unwrap();
        let second = slot.read(id(), never_waits).await.unwrap();
        assert_eq!(
            second,
            ExplanationOutcome::Written("the bearing runs hot".to_string())
        );
    }

    #[tokio::test]
    async fn a_refused_reader_leaves_the_handle_for_the_next_one() {
        let (slot, text) = pending_slot();
        text.send("the bearing runs hot".to_string()).unwrap();

        let refused = slot
            .read(id(), |source| {
                Waited::Refused(
                    PipelineError::Task(TaskError::Case("refused in this test".to_string())),
                    source,
                )
            })
            .await;
        assert!(matches!(refused, Err(ServeError::Bound { .. })));

        let permitted = slot.read(id(), wait_for_text).await.unwrap();
        assert_eq!(
            permitted,
            ExplanationOutcome::Written("the bearing runs hot".to_string())
        );
    }

    #[tokio::test]
    async fn a_lost_explanation_is_a_failure_every_reader_gets() {
        let (slot, _text) = pending_slot();

        let first = slot
            .read(id(), |_source| {
                Waited::Outcome(Err(PipelineError::ExplanationLost { decision: id() }))
            })
            .await
            .unwrap();
        assert!(matches!(first, ExplanationOutcome::Failed(_)));
        assert_eq!(slot.read(id(), never_waits).await.unwrap(), first);
    }

    #[tokio::test]
    async fn a_wait_that_panics_leaves_a_failure_and_not_an_empty_slot() {
        let (slot, _text) = pending_slot();

        let first = slot
            .read(id(), |_source| panic!("the wait fails in this test"))
            .await;
        assert!(matches!(first, Err(ServeError::Engine(_))));

        let second = slot.read(id(), never_waits).await.unwrap();
        assert_eq!(
            second,
            ExplanationOutcome::Failed(WAIT_DID_NOT_FINISH.to_string())
        );
    }

    #[tokio::test]
    async fn advice_has_no_explanation() {
        let slot: ExplanationSlot<TextSource> = ExplanationSlot::new(SlotState::Advice);
        assert!(matches!(
            slot.read(id(), never_waits).await,
            Err(ServeError::NoExplanation(_))
        ));
    }
}
