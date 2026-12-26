//! Typed decisions on the service (specs/0047): decision models that answer typed questions,
//! from signed bundles, each in a runner process behind the private channel, every answer
//! recorded as a decision.

pub(crate) mod runner;

use crate::errors::ServeError;
use anet_host::{EngineBudget, MemoryReservation};
use anet_records::{Answer, DecisionId, DecisionInput, DecisionRecords, InputReference};
use anet_trust::platform::Platform;
use anet_trust::typed::{TYPED_ENTRY_FILE, TYPED_RUNTIME_ENTRY_FILE};
use anet_trust::{
    AccessControl, Action, ModelRole, ModelStore, Resource, SecurityEvent, SecurityEventKind,
    SecurityLog, Session, Sha256Digest, TypedModelEntry, TypedRuntimeEntry, VerifiedBundle,
    check_typed_bundle, check_typed_runtime_bundle,
};
use anet_typed_decision::{
    Calibration, CalibrationFile, Criteria, Question, Questions, answers_from_raw,
};
use runner::{RunnerProcess, RunnerReply, RunnerRuntime};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const SOURCE: &str = env!("CARGO_PKG_NAME");
/// The task name of a typed model in access rules and records (TSV-7, TSV-9).
pub const TYPED_TASK_PREFIX: &str = "typed:";
/// A runner's reservation is its graph and weight bytes times this, plus the overhead below
/// (specs/0048, TRF-7). ONNX Runtime holds the 16-bit weights, their 32-bit casts and the
/// transposed copies at once while it folds the graph, and on Linux the sealed copy of the files
/// stays beside them until the load ends. The highest peak measured is that load of Laya
/// multilingual: 3.8 times the files plus 717 MiB, 5% under the reservation (specs/0169).
const RUNNER_FILE_FACTOR: u64 = 4;
/// What a runner holds beyond its weights: ONNX Runtime, the tokenizer and one request's buffers.
const RUNNER_OVERHEAD_BYTES: u64 = 768 << 20;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn typed_task(name: &str) -> String {
    format!("{TYPED_TASK_PREFIX}{name}")
}

/// One typed model as `GET /v1/typed/models` lists it (TSV-4).
#[derive(Clone, Debug, PartialEq)]
pub struct TypedListing {
    pub name: String,
    pub version: u64,
    pub digest: Sha256Digest,
    pub description: String,
    pub loaded: bool,
    /// For a loaded model, the memory it reserved and the most its runner has reported holding
    /// (specs/0048, TRF-6 and TRF-7).
    pub reserved_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
}

/// A loaded model: its bundle's identity, its calibration and its runner.
pub struct LoadedTypedModel {
    pub name: String,
    pub digest: Sha256Digest,
    pub version: u64,
    entry: TypedModelEntry,
    calibration: Calibration,
    memory_bytes: u64,
    threads: u32,
    /// The ONNX Runtime bundle the runner loads, recorded as every decision's runtime
    /// (specs/0048, TRF-5); a restart verifies this same bundle again.
    runtime_digest: Sha256Digest,
    /// The most memory any of its runners has reported holding.
    peak_bytes: AtomicU64,
    /// `None` after the runner failed; the next decision starts it again (TSV-8).
    runner: Mutex<Option<RunnerProcess>>,
    _reservation: MemoryReservation,
}

/// One request to decide: the id its records are referenced by, the state, the questions in
/// engine form, and whether a state the model could not read whole is refused (TSV-8).
pub struct TypedRequest<'a> {
    pub id: &'a str,
    pub state: &'a Value,
    pub questions: &'a Value,
    pub refuse_cut_state: bool,
    /// The request ID a bound program sent (specs/0118, PCC-10).
    pub caller_request_id: Option<&'a str>,
}

/// What a decision produced: the answers in question order, the reply's facts, and the record
/// of each answer.
pub struct TypedDecision {
    pub model: String,
    pub questions: Questions,
    pub answers: Vec<anet_typed_decision::Answer>,
    pub input_tokens: usize,
    pub state_truncated: bool,
    pub decisions: Vec<DecisionId>,
}

pub struct TypedModels {
    /// The runner executable and its digest, when the service was started with one.
    runner: Option<(PathBuf, Sha256Digest)>,
    store: Arc<ModelStore>,
    access: Arc<AccessControl>,
    log: Arc<SecurityLog>,
    budget: Arc<EngineBudget>,
    loaded: Mutex<HashMap<String, Arc<LoadedTypedModel>>>,
    /// Held for the whole of a load, so two loads of one model load it once.
    loading: Mutex<()>,
}

/// The highest version of each typed model in the store.
struct CatalogueEntry {
    entry: TypedModelEntry,
    digest: Sha256Digest,
    version: u64,
}

impl TypedModels {
    /// `runner` is the runner executable and its SHA-256 (`runner::executable_digest`).
    pub fn new(
        runner: Option<(PathBuf, Sha256Digest)>,
        store: Arc<ModelStore>,
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
        budget: Arc<EngineBudget>,
    ) -> Self {
        Self {
            runner,
            store,
            access,
            log,
            budget,
            loaded: Mutex::new(HashMap::new()),
            loading: Mutex::new(()),
        }
    }

    fn catalogue(&self, session: &Session) -> Result<HashMap<String, CatalogueEntry>, ServeError> {
        let mut by_name: HashMap<String, CatalogueEntry> = HashMap::new();
        for summary in self.store.list(session)? {
            if !summary.role.is_typed_decision() {
                continue;
            }
            let bytes = self
                .store
                .read_verified_file(summary.digest, TYPED_ENTRY_FILE)?;
            let entry = TypedModelEntry::parse(&bytes).map_err(|error| {
                ServeError::TypedBundle(format!("bundle {}: {error}", summary.digest))
            })?;
            match by_name.get(&entry.name) {
                Some(existing) if existing.version >= summary.version => {}
                _ => {
                    by_name.insert(
                        entry.name.clone(),
                        CatalogueEntry {
                            entry,
                            digest: summary.digest,
                            version: summary.version,
                        },
                    );
                }
            }
        }
        Ok(by_name)
    }

    /// Every typed model, by name (TSV-4). The caller checked `ReadModels`.
    pub fn list(&self, session: &Session) -> Result<Vec<TypedListing>, ServeError> {
        let loaded = lock(&self.loaded);
        let mut listing: Vec<TypedListing> = self
            .catalogue(session)?
            .into_values()
            .map(|found| {
                let running = loaded
                    .get(&found.entry.name)
                    .filter(|model| model.digest == found.digest);
                TypedListing {
                    loaded: running.is_some(),
                    reserved_bytes: running.map(|model| model.memory_bytes),
                    peak_bytes: running.map(|model| model.peak_bytes.load(Ordering::Relaxed)),
                    name: found.entry.name,
                    version: found.version,
                    digest: found.digest,
                    description: found.entry.description,
                }
            })
            .collect();
        listing.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(listing)
    }

    fn runner_executable(&self) -> Result<&(PathBuf, Sha256Digest), ServeError> {
        self.runner.as_ref().ok_or(ServeError::TypedNotConfigured)
    }

    /// The highest-version ONNX Runtime bundle built for this machine (specs/0048, TRF-4).
    fn runtime_digest(&self, session: &Session) -> Result<Sha256Digest, ServeError> {
        let host = Platform::host().ok_or(ServeError::TypedRuntimeMissing)?;
        let mut best: Option<(u64, Sha256Digest)> = None;
        for summary in self.store.list(session)? {
            if !summary.role.is_typed_decision_runtime() {
                continue;
            }
            let bytes = self
                .store
                .read_verified_file(summary.digest, TYPED_RUNTIME_ENTRY_FILE)?;
            let entry = TypedRuntimeEntry::parse(&bytes).map_err(|error| {
                ServeError::TypedBundle(format!("runtime bundle {}: {error}", summary.digest))
            })?;
            if entry.platform != host.name() {
                continue;
            }
            if best.is_none_or(|(version, _)| summary.version > version) {
                best = Some((summary.version, summary.digest));
            }
        }
        best.map(|(_, digest)| digest)
            .ok_or(ServeError::TypedRuntimeMissing)
    }

    fn verified_runtime(
        &self,
        digest: Sha256Digest,
    ) -> Result<(VerifiedBundle, TypedRuntimeEntry), ServeError> {
        let bundle = self.store.verified_bundle(digest)?;
        let entry = check_typed_runtime_bundle(&bundle)
            .map_err(|error| ServeError::TypedBundle(error.to_string()))?;
        Ok((bundle, entry))
    }

    /// Reserves the model's memory, verifies its bundle and starts its runner (TSV-5).
    pub fn load(&self, session: &Session, name: &str) -> Result<Arc<LoadedTypedModel>, ServeError> {
        self.access
            .authorize(session, Action::LoadModel, Resource::Engine)?;
        let (executable, _) = self.runner_executable()?;
        let _loading = lock(&self.loading);
        if let Some(model) = lock(&self.loaded).get(name) {
            return Ok(Arc::clone(model));
        }
        let found = self
            .catalogue(session)?
            .remove(name)
            .ok_or_else(|| ServeError::UnknownModel(name.to_string()))?;
        let bundle = self.store.verified_bundle(found.digest)?;
        let entry = check_typed_bundle(&bundle)
            .map_err(|error| ServeError::TypedBundle(error.to_string()))?;
        let calibration = match &entry.calibration {
            Some(file) => {
                let bytes = bundle.read_file(file)?;
                let parsed: CalibrationFile = serde_json::from_slice(&bytes).map_err(|error| {
                    ServeError::TypedBundle(format!("{file} is not a calibration: {error}"))
                })?;
                Calibration::from_file(&parsed).map_err(|error| {
                    ServeError::TypedBundle(format!("{file} is not a valid calibration: {error}"))
                })?
            }
            None => Calibration::default(),
        };
        let file_bytes: u64 = bundle
            .files()
            .iter()
            .filter(|file| file.name == entry.graph || entry.weights.contains(&file.name))
            .map(|file| file.size)
            .sum();
        let settings = self.access.settings().serve;
        let memory_bytes = file_bytes
            .saturating_mul(RUNNER_FILE_FACTOR)
            .saturating_add(RUNNER_OVERHEAD_BYTES)
            .max(settings.typed_model_allowance_bytes);
        let runtime_digest = self.runtime_digest(session)?;
        let (runtime, runtime_entry) = self.verified_runtime(runtime_digest)?;
        let device = runner::runner_device(settings.device, &runtime_entry)?;
        // After the checks that can refuse the load, for it may free the
        // drafters of other models.
        let reservation = self
            .budget
            .reserve_making_room(memory_bytes, "typed-decision model")
            .map_err(|error| ServeError::Budget(error.to_string()))?;
        let threads = anet_decide::cpu_thread_limit(&self.budget)
            .map_err(ServeError::DecisionModelLoad)?
            .get();
        let (runner, peak_bytes) = RunnerProcess::start(
            executable,
            bundle,
            &entry,
            RunnerRuntime {
                bundle: runtime,
                entry: &runtime_entry,
                device,
            },
            memory_bytes,
            threads,
        )?;
        // A runner over budget at load is ended with its process when it is dropped here.
        check_peak(&self.log, name, peak_bytes, memory_bytes)?;
        let (_, executable_digest) = self.runner_executable()?;
        let model = Arc::new(LoadedTypedModel {
            name: name.to_string(),
            digest: found.digest,
            version: found.version,
            entry,
            calibration,
            memory_bytes,
            threads,
            runtime_digest,
            peak_bytes: AtomicU64::new(peak_bytes),
            runner: Mutex::new(Some(runner)),
            _reservation: reservation,
        });
        self.log.record(
            SecurityEvent::new(SecurityEventKind::ModelLoaded, SOURCE)
                .field("model", name)
                .field("role", ModelRole::TYPED_DECISION)
                .field("bundle", found.digest)
                .field("version", found.version)
                .field("reserved_bytes", memory_bytes)
                .field("peak_bytes", peak_bytes)
                .field("runtime", runtime_digest)
                .field("runtime_version", runtime_entry.version.as_str())
                .field("runner", *executable_digest)
                .field("principal", self.access.pseudonym(session.principal())?),
        )?;
        lock(&self.loaded).insert(name.to_string(), Arc::clone(&model));
        Ok(model)
    }

    /// Stops the runner and gives its memory back (TSV-5).
    pub fn unload(&self, session: &Session, name: &str) -> Result<bool, ServeError> {
        self.access
            .authorize(session, Action::UnloadModel, Resource::Engine)?;
        let _loading = lock(&self.loading);
        let Some(model) = lock(&self.loaded).remove(name) else {
            return Ok(false);
        };
        let digest = model.digest;
        // A decision still running holds its own handle and finishes first; the runner stops
        // when the last handle goes.
        drop(model);
        self.log.record(
            SecurityEvent::new(SecurityEventKind::ModelUnloaded, SOURCE)
                .field("model", name)
                .field("role", ModelRole::TYPED_DECISION)
                .field("bundle", digest)
                .field("principal", self.access.pseudonym(session.principal())?),
        )?;
        Ok(true)
    }

    pub fn loaded(&self, name: &str) -> Result<Arc<LoadedTypedModel>, ServeError> {
        lock(&self.loaded)
            .get(name)
            .map(Arc::clone)
            .ok_or_else(|| ServeError::TypedModelNotLoaded(name.to_string()))
    }

    /// Asks the model's runner, starting it again from a fresh verification when it failed
    /// before (TSV-8). Blocking; the caller holds the model's queue turn.
    fn ask(
        &self,
        model: &LoadedTypedModel,
        state: &Value,
        engine_questions: &Value,
    ) -> Result<RunnerReply, ServeError> {
        let mut runner = lock(&model.runner);
        if runner.is_none() {
            let (executable, _) = self.runner_executable()?;
            let bundle = self.store.verified_bundle(model.digest)?;
            check_typed_bundle(&bundle)
                .map_err(|error| ServeError::TypedBundle(error.to_string()))?;
            let (runtime, runtime_entry) = self.verified_runtime(model.runtime_digest)?;
            let device =
                runner::runner_device(self.access.settings().serve.device, &runtime_entry)?;
            let (started, peak_bytes) = RunnerProcess::start(
                executable,
                bundle,
                &model.entry,
                RunnerRuntime {
                    bundle: runtime,
                    entry: &runtime_entry,
                    device,
                },
                model.memory_bytes,
                model.threads,
            )?;
            model.peak_bytes.fetch_max(peak_bytes, Ordering::Relaxed);
            check_peak(&self.log, &model.name, peak_bytes, model.memory_bytes)?;
            *runner = Some(started);
        }
        let process = runner.as_mut().expect("started above");
        match process.decide(state, engine_questions) {
            Ok(RunnerReply::Decided {
                raw,
                peak_resident_bytes,
            }) => {
                model
                    .peak_bytes
                    .fetch_max(peak_resident_bytes, Ordering::Relaxed);
                if let Err(error) = check_peak(
                    &self.log,
                    &model.name,
                    peak_resident_bytes,
                    model.memory_bytes,
                ) {
                    *runner = None;
                    return Err(error);
                }
                Ok(RunnerReply::Decided {
                    raw,
                    peak_resident_bytes,
                })
            }
            Ok(refused @ RunnerReply::Refused { .. }) => Ok(refused),
            Err(error) => {
                *runner = None;
                Err(ServeError::TypedRunnerFailed {
                    model: model.name.clone(),
                    reason: error.to_string(),
                })
            }
        }
    }

    /// Decides every question, calibrates the answers and records each one before returning
    /// (TSV-7 to TSV-9). The caller checked the request; `Decide` on the model's task is checked
    /// here, before the runner is asked.
    pub fn decide(
        &self,
        session: &Session,
        records: &DecisionRecords,
        model: &LoadedTypedModel,
        request: TypedRequest<'_>,
    ) -> Result<TypedDecision, ServeError> {
        let TypedRequest {
            id: request_id,
            state,
            questions: engine_questions,
            refuse_cut_state,
            caller_request_id,
        } = request;
        let task = typed_task(&model.name);
        self.access
            .authorize(session, Action::Decide, Resource::Task(&task))?;
        let questions =
            anet_typed_decision::parse_questions(engine_questions).map_err(|error| {
                ServeError::TypedRefused {
                    code: anet_typed_protocol::INVALID_REQUEST.to_string(),
                    message: error.to_string(),
                }
            })?;
        let raw = match self.ask(model, state, engine_questions)? {
            RunnerReply::Decided { raw, .. } => raw,
            RunnerReply::Refused { code, message } => {
                return Err(ServeError::TypedRefused { code, message });
            }
        };
        // Refused before anything is recorded: a state longer than the wire format allows, and
        // on the compatible routes a state the model could not read whole (TSV-8).
        if raw.state_tokens > anet_typed_api::MAX_STATE_TOKENS {
            return Err(ServeError::TypedInputTooLong(raw.state_tokens));
        }
        if refuse_cut_state && raw.state_truncated {
            return Err(ServeError::TypedStateTruncated(model.name.clone()));
        }
        let answers = answers_from_raw(&questions, &model.calibration, &raw).map_err(|error| {
            ServeError::TypedRunnerFailed {
                model: model.name.clone(),
                reason: error.to_string(),
            }
        })?;
        let now = self.access.clock().now();
        let mut decisions = Vec::with_capacity(answers.len());
        for ((question_id, question), answer) in questions.iter().zip(&answers) {
            let (label, confidence) = recorded_answer(question, answer)?;
            let input =
                serde_json::json!({ "state": state, "question": engine_questions[question_id] });
            decisions.push(records.record_decision(DecisionInput {
                time: now,
                input: InputReference {
                    task: task.clone(),
                    reference: format!("{request_id}/{question_id}"),
                    digest: Sha256Digest::of_bytes(&canonical_json(&input)),
                },
                model_digest: model.digest,
                model_version: model.version,
                further_models: Vec::new(),
                runtime_digest: model.runtime_digest,
                answer: Answer::labelled(label),
                confidence: Some(confidence),
                threshold: None,
                sent_to_person: false,
                caller_request_id: caller_request_id.map(str::to_string),
            })?);
        }
        Ok(TypedDecision {
            model: model.name.clone(),
            questions,
            answers,
            input_tokens: raw.input_tokens,
            state_truncated: raw.state_truncated,
            decisions,
        })
    }

    pub fn stop(&self) {
        lock(&self.loaded).clear();
    }
}

/// Holds a runner to its model's reservation (specs/0048, TRF-6): a peak over it is recorded and
/// refused, and the caller drops the runner.
fn check_peak(
    log: &SecurityLog,
    model: &str,
    peak_bytes: u64,
    reserved_bytes: u64,
) -> Result<(), ServeError> {
    if peak_bytes <= reserved_bytes {
        return Ok(());
    }
    log.record(
        SecurityEvent::new(SecurityEventKind::TypedRunnerOverBudget, SOURCE)
            .field("model", model)
            .field("peak_bytes", peak_bytes)
            .field("reserved_bytes", reserved_bytes),
    )?;
    Err(ServeError::TypedRunnerOverBudget {
        model: model.to_string(),
        peak_bytes,
        reserved_bytes,
    })
}

/// The label and confidence a typed answer is recorded with (TSV-9): the chosen option, the most
/// probable level or `true`/`false`, with the wire confidence or, for yes or no, the larger of
/// the two probabilities.
fn recorded_answer(
    question: &Question,
    answer: &anet_typed_decision::Answer,
) -> Result<(String, f64), ServeError> {
    let most_probable = answer
        .probabilities
        .iter()
        .enumerate()
        .fold(
            None::<(usize, f64)>,
            |best, (index, probability)| match best {
                Some((_, best_probability)) if *probability <= best_probability => best,
                _ => Some((index, *probability)),
            },
        )
        .map(|(index, _)| index)
        .ok_or_else(|| ServeError::Engine("an answer holds no probability".to_string()))?;
    match &question.criteria {
        Criteria::Choice(options) => {
            let (label, _) = options.get_index(most_probable).ok_or_else(|| {
                ServeError::Engine("an answer's option is not among its question's".to_string())
            })?;
            Ok((label.clone(), answer.confidence()))
        }
        Criteria::Score(_) => Ok((most_probable.to_string(), answer.confidence())),
        Criteria::Noul { .. } => {
            let truth = answer.probabilities.get(1).copied().ok_or_else(|| {
                ServeError::Engine("a yes-or-no answer holds no probability of yes".to_string())
            })?;
            let label = if truth >= 0.5 { "true" } else { "false" };
            Ok((label.to_string(), truth.max(1.0 - truth)))
        }
    }
}

/// JSON with every object's keys sorted, so the same input gives the same digest whatever order
/// its keys arrived in.
pub fn canonical_json(value: &Value) -> Vec<u8> {
    fn write(value: &Value, out: &mut Vec<u8>) {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push(b'{');
                for (index, key) in keys.into_iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    out.extend_from_slice(Value::String(key.clone()).to_string().as_bytes());
                    out.push(b':');
                    write(&map[key], out);
                }
                out.push(b'}');
            }
            Value::Array(items) => {
                out.push(b'[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(b',');
                    }
                    write(item, out);
                }
                out.push(b']');
            }
            scalar => out.extend_from_slice(scalar.to_string().as_bytes()),
        }
    }
    let mut out = Vec::new();
    write(value, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_ignores_key_order() {
        let a = json!({"b": 1, "a": {"y": [1, {"d": 2, "c": 3}], "x": "s"}});
        let b = json!({"a": {"x": "s", "y": [1, {"c": 3, "d": 2}]}, "b": 1});
        assert_eq!(canonical_json(&a), canonical_json(&b));
        assert_eq!(
            String::from_utf8(canonical_json(&a)).unwrap(),
            r#"{"a":{"x":"s","y":[1,{"c":3,"d":2}]},"b":1}"#
        );
    }

    fn answer_for(question: &Question, probabilities: Vec<f64>) -> anet_typed_decision::Answer {
        anet_typed_decision::Answer {
            qtype: question.qtype,
            probabilities,
            act_probability: None,
        }
    }

    #[test]
    fn answers_are_recorded_as_labels() {
        let questions = anet_typed_decision::parse_questions(&json!({
            "intent": {"type": "choice", "instructions": "?", "criteria": {"refund": null, "invoice": null}},
            "level": {"type": "score", "instructions": "?", "criteria": ["low", "mid", "high"]},
            "urgent": {"type": "noul", "instructions": "?"},
        }))
        .unwrap();
        let choice = &questions["intent"];
        let (label, confidence) =
            recorded_answer(choice, &answer_for(choice, vec![0.2, 0.8])).unwrap();
        assert_eq!(label, "invoice");
        assert!((confidence - 0.6).abs() < 1e-9);
        let score = &questions["level"];
        let (label, _) = recorded_answer(score, &answer_for(score, vec![0.1, 0.3, 0.6])).unwrap();
        assert_eq!(label, "2");
        let noul = &questions["urgent"];
        let (label, confidence) = recorded_answer(noul, &answer_for(noul, vec![0.7, 0.3])).unwrap();
        assert_eq!(label, "false");
        assert!((confidence - 0.7).abs() < 1e-9);
        let (label, _) = recorded_answer(noul, &answer_for(noul, vec![0.5, 0.5])).unwrap();
        assert_eq!(label, "true");
    }

    #[test]
    fn a_runner_over_its_reservation_is_recorded_and_refused() {
        let directory = anet_test_support::private_temp_dir();
        let log_directory = directory.path().join("log");
        anet_test_support::private_directory(&log_directory);
        let (log, _) =
            SecurityLog::create(anet_trust::SecurityLogConfig::new(&log_directory)).unwrap();
        let before = log.head().unwrap().seq;
        check_peak(&log, "largha:v1", 100, 100).unwrap();
        assert_eq!(log.head().unwrap().seq, before);
        let error = check_peak(&log, "largha:v1", 101, 100).unwrap_err();
        assert_eq!(error.status(), 503);
        assert_eq!(error.code(), "typed_runner_over_budget");
        assert_eq!(log.head().unwrap().seq, before + 1);
    }
}
