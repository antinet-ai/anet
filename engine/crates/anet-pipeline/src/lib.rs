//! The decision loop (specs/0011 and 0012): an application's task turns a
//! case into a model's input and reads the verdict from the model's
//! outputs, the pipeline runs the model and records the decision, an unsure
//! case goes to a person at once and its explanation follows from the
//! explainer on a worker of its own, and every decision, explanation and
//! operator action is recorded. The pipeline advises; it has no call that
//! acts on equipment.

pub mod explainer;

pub use explainer::{
    EXPLANATION_GRAMMAR, ExplainerConfig, ExplainerSetupError, ModelExplainer,
    explanation_system_prompt, explanation_user_message,
};

use anet_decide::{DecisionModel, ElementKind, InputShape, NamedTensor, TensorValue};
use anet_records::{
    ActionInput, Answer, DecisionId, DecisionInput, DecisionRecords, ExplanationOutcome,
    ExplanationRecord, InputReference, OperatorAction, RecordsError,
};

pub use anet_records::GenerationFacts;
use anet_trust::{AccessControl, Action, Resource, Session, Sha256Digest};
use chrono::{DateTime, Utc};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

/// What a task built for the model: a reference the application can find
/// the case by again, and the tensors in the model's input order.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskInput {
    pub reference: String,
    pub tensors: Vec<NamedTensor>,
}

/// What the task read from the model: the answer and a confidence between
/// zero and one. Until calibration arrives from training, the task
/// documents how it derives the confidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub answer: Answer,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TaskError {
    #[error("The task could not build the model's input: {0}")]
    Input(String),
    #[error("The task could not read the model's outputs: {0}")]
    Outputs(String),
    #[error("The task's configuration is not valid: {0}")]
    Config(String),
    #[error("The case is not valid: {0}")]
    Case(String),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("The explainer failed: {0}")]
pub struct ExplainError(pub String);

/// An application's task: how to go from a case to tensors and from
/// outputs to a verdict. `name` is the role the model must carry.
pub trait Task: Send + Sync {
    type Case;

    fn name(&self) -> &str;
    fn build_input(&self, case: &Self::Case) -> Result<TaskInput, TaskError>;
    /// Reads the model's outputs for `case`, the case `build_input` was
    /// given.
    fn interpret(&self, case: &Self::Case, outputs: &[NamedTensor]) -> Result<Verdict, TaskError>;
    /// What the explainer is told about the case.
    fn summarise(&self, case: &Self::Case) -> String;
    /// The static shapes the task's model is fixed to before it compiles
    /// (specs/0024, FMT-12); none by default, for a model whose ports are
    /// static already.
    fn input_shapes(&self) -> Vec<InputShape> {
        Vec::new()
    }
}

/// A task a product configures and drives over the local service
/// (specs/0023, VEN-1): built from the site's settings for it, with cases
/// that arrive as JSON. Each task documents the shape of both.
pub trait JsonTask: Task + Sized {
    /// The task's name, without an instance: the role of the model it
    /// needs and the key of its settings.
    const NAME: &'static str;

    fn from_config(config: &serde_json::Value) -> Result<Self, TaskError>;
    fn parse_case(&self, case: &serde_json::Value) -> Result<Self::Case, TaskError>;
}

/// What the explainer is given for one unsure case: the task's summary of
/// it, the verdict and the threshold the site set (specs/0012).
#[derive(Debug, Clone, PartialEq)]
pub struct ExplanationRequest {
    pub summary: String,
    pub verdict: Verdict,
    pub threshold: f64,
}

/// The bundle digest and version of what writes the explanations, which
/// every explanation record names (EXP-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExplainerIdentity {
    pub digest: Sha256Digest,
    pub version: u64,
}

/// Writes the explanation a person sees for an unsure case. The model
/// explainer runs it on the explanation runtime; the service runs it
/// through its engine; tests use a stand-in. `session` is the session
/// that decided the case (specs/0023, VEN-8), for an explainer that
/// reaches the model through a guarded path; it may have ended by the time
/// the explanation runs, since the decision was already authorised.
pub trait Explainer: Send + Sync {
    fn identity(&self) -> ExplainerIdentity;
    /// How every explanation of this explainer is generated: its seed,
    /// and that it reads from no cached prefix unless it says otherwise
    /// (specs/0063, REP-2). An explainer makes these hold; it does not
    /// report them after the fact.
    fn generation(&self) -> GenerationFacts;
    fn explain(
        &self,
        session: &Session,
        request: &ExplanationRequest,
    ) -> Result<WrittenExplanation, ExplainError>;
}

/// An explanation, with what is known only once its text was computed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenExplanation {
    pub text: String,
    /// `None` where the model's device keeps a cache of its own
    /// (specs/0173, KVC-12).
    pub cache_precision: Option<anet_trust::CachePrecision>,
}

/// The explanation of a decision sent to a person, written after `decide`
/// returned (EXP-1). `wait` blocks until it is recorded.
pub struct PendingExplanation {
    decision: DecisionId,
    task: String,
    access: Arc<AccessControl>,
    outcome: mpsc::Receiver<Result<String, PipelineError>>,
}

impl PendingExplanation {
    pub fn decision(&self) -> DecisionId {
        self.decision
    }

    /// The explanation once its record is written, or the error that was
    /// recorded in its place (EXP-3), for a caller permitted
    /// `ReadExplanation` on the task (specs/0014, ACC-23).
    pub fn wait(self, session: &Session) -> Result<String, PipelineError> {
        match self.try_wait(session) {
            Ok(outcome) => outcome,
            Err(refused) => Err(refused.error),
        }
    }

    /// As `wait`, for a caller that keeps the handle for other readers: a
    /// session that may not read the explanation gets the handle back with
    /// its refusal, so the refusal does not use the explanation up
    /// (specs/0120, LCS-9).
    pub fn try_wait(
        self,
        session: &Session,
    ) -> Result<Result<String, PipelineError>, Box<RefusedWait>> {
        if let Err(error) =
            self.access
                .authorize(session, Action::ReadExplanation, Resource::Task(&self.task))
        {
            return Err(Box::new(RefusedWait {
                error: error.into(),
                pending: self,
            }));
        }
        Ok(match self.outcome.recv() {
            Ok(outcome) => outcome,
            Err(mpsc::RecvError) => Err(PipelineError::ExplanationLost {
                decision: self.decision,
            }),
        })
    }
}

/// A wait that was refused before it began, with the handle it did not use.
#[derive(Debug)]
pub struct RefusedWait {
    pub error: PipelineError,
    pub pending: PendingExplanation,
}

impl std::fmt::Debug for PendingExplanation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingExplanation")
            .field("decision", &self.decision)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub enum Route {
    /// The confidence reached the threshold: the product may show the
    /// answer as the system's advice.
    Advice,
    /// Below the threshold: a person looks first, and the explanation
    /// follows through the handle.
    ToPerson(PendingExplanation),
}

#[derive(Debug)]
pub struct Decision {
    pub id: DecisionId,
    pub verdict: Verdict,
    pub route: Route,
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("The task {task} needs a model of that role, but the model's role is {model}")]
    RoleMismatch { task: String, model: String },
    #[error("The threshold {0} is not between 0 and 1")]
    ThresholdOutOfRange(f64),
    #[error("The explanation worker could not be started: {0}")]
    ExplanationWorker(#[source] std::io::Error),
    #[error(transparent)]
    Task(#[from] TaskError),
    #[error("The model could not run: {0}")]
    Infer(#[from] anet_decide::errors::InferError),
    #[error("The task reported a confidence of {0}, which is not between 0 and 1")]
    ConfidenceOutOfRange(f64),
    #[error(transparent)]
    Records(#[from] RecordsError),
    #[error(transparent)]
    Access(#[from] anet_trust::errors::AccessError),
    #[error(
        "Decision {decision} was recorded as sent to a person, but no explanation could be written: {source}"
    )]
    Explanation {
        decision: DecisionId,
        #[source]
        source: ExplainError,
    },
    #[error(
        "Decision {decision} was recorded as sent to a person, but the explanation worker is gone and nothing was written for it"
    )]
    ExplanationLost { decision: DecisionId },
    #[error(
        "The case needs a person, but the explanation worker has ended, so the decision was not recorded"
    )]
    ExplanationWorkerGone,
    #[error("The explanation limit must be at least 1")]
    ExplanationLimitZero,
    #[error(
        "Decision {decision} was recorded as sent to a person, but its explanation was refused: {limit} explanations were already waiting"
    )]
    ExplanationQueueFull { decision: DecisionId, limit: usize },
}

/// How many explanations a pipeline holds waiting to be written, besides the one being written
/// (specs/0090 EQB-1): a couple of minutes of backlog on the floor machine.
pub const DEFAULT_EXPLANATION_LIMIT: usize = 32;

/// One explanation the worker writes and records: the decision it is for,
/// the decision's time, and where the outcome goes.
struct ExplanationJob {
    decision: DecisionId,
    time: DateTime<Utc>,
    session: Session,
    request: ExplanationRequest,
    reply: mpsc::Sender<Result<String, PipelineError>>,
}

pub struct Pipeline<T: Task> {
    task: T,
    model: Arc<DecisionModel>,
    records: Arc<DecisionRecords>,
    threshold: f64,
    /// One decision at a time, so the records hold them in the order they
    /// ran and explanations are queued in that order (PIP-6, EXP-2).
    run: Mutex<()>,
    /// `None` only while dropping, so the worker sees the queue close. Bounded by
    /// `explanation_limit` (specs/0090).
    explanation_queue: Option<mpsc::SyncSender<ExplanationJob>>,
    explanation_limit: usize,
    explainer_identity: ExplainerIdentity,
    explainer_generation: GenerationFacts,
    explanation_worker: Option<JoinHandle<()>>,
}

impl<T: Task> std::fmt::Debug for Pipeline<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Pipeline")
            .field("task", &self.task.name())
            .field("model", &self.model.digest())
            .field("threshold", &self.threshold)
            .finish_non_exhaustive()
    }
}

impl<T: Task> Pipeline<T> {
    pub fn new(
        task: T,
        model: Arc<DecisionModel>,
        explainer: Arc<dyn Explainer>,
        records: Arc<DecisionRecords>,
        threshold: f64,
    ) -> Result<Self, PipelineError> {
        Self::with_explanation_limit(
            task,
            model,
            explainer,
            records,
            threshold,
            DEFAULT_EXPLANATION_LIMIT,
        )
    }

    /// `new` with at most `explanation_limit` explanations waiting (specs/0090 EQB-1).
    pub fn with_explanation_limit(
        task: T,
        model: Arc<DecisionModel>,
        explainer: Arc<dyn Explainer>,
        records: Arc<DecisionRecords>,
        threshold: f64,
        explanation_limit: usize,
    ) -> Result<Self, PipelineError> {
        if explanation_limit == 0 {
            return Err(PipelineError::ExplanationLimitZero);
        }
        if model.role().as_str() != task.name() {
            return Err(PipelineError::RoleMismatch {
                task: task.name().to_string(),
                model: model.role().to_string(),
            });
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(PipelineError::ThresholdOutOfRange(threshold));
        }
        let (explanation_queue, jobs) = mpsc::sync_channel(explanation_limit);
        let explainer_identity = explainer.identity();
        let explainer_generation = explainer.generation();
        let worker_records = Arc::clone(&records);
        let explanation_worker = std::thread::Builder::new()
            .name(format!("anet-pipeline explanations for {}", task.name()))
            .spawn(move || write_explanations(jobs, explainer, worker_records))
            .map_err(PipelineError::ExplanationWorker)?;
        Ok(Self {
            task,
            model,
            records,
            threshold,
            run: Mutex::new(()),
            explanation_queue: Some(explanation_queue),
            explanation_limit,
            explainer_identity,
            explainer_generation,
            explanation_worker: Some(explanation_worker),
        })
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn task(&self) -> &T {
        &self.task
    }

    /// Decides one case at `now`, records the decision before returning,
    /// and queues the explanation of an unsure case for the worker (PIP-2,
    /// EXP-1). The caller must be permitted `Decide` on the task
    /// (specs/0014, ACC-23).
    pub fn decide(
        &self,
        session: &Session,
        case: &T::Case,
        now: DateTime<Utc>,
    ) -> Result<Decision, PipelineError> {
        self.decide_for_request(session, case, now, None)
    }

    /// `decide`, with the request ID a bound program sent recorded beside
    /// the decision (specs/0118, PCC-10).
    pub fn decide_for_request(
        &self,
        session: &Session,
        case: &T::Case,
        now: DateTime<Utc>,
        caller_request_id: Option<String>,
    ) -> Result<Decision, PipelineError> {
        self.records.access().authorize(
            session,
            Action::Decide,
            Resource::Task(self.task.name()),
        )?;
        // Only this pipeline's own decisions are serialised; the guard
        // holds no data, so a panic in another decision leaves it usable.
        let _one_at_a_time = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        let input = self.task.build_input(case)?;
        let outputs = self.model.infer(&input.tensors)?;
        let verdict = self.task.interpret(case, &outputs)?;
        if !(0.0..=1.0).contains(&verdict.confidence) {
            return Err(PipelineError::ConfidenceOutOfRange(verdict.confidence));
        }
        let to_person = verdict.confidence < self.threshold;
        if to_person && !self.explanation_worker_is_running() {
            return Err(PipelineError::ExplanationWorkerGone);
        }
        let id = self.records.record_decision(DecisionInput {
            time: now,
            input: InputReference {
                task: self.task.name().to_string(),
                reference: input.reference,
                digest: input_digest(&input.tensors),
            },
            model_digest: self.model.digest(),
            model_version: self.model.version(),
            further_models: Vec::new(),
            runtime_digest: self.model.runtime_digest(),
            answer: verdict.answer.clone(),
            confidence: Some(verdict.confidence),
            threshold: Some(self.threshold),
            sent_to_person: to_person,
            caller_request_id,
        })?;
        let route = if to_person {
            let request = ExplanationRequest {
                summary: self.task.summarise(case),
                verdict: verdict.clone(),
                threshold: self.threshold,
            };
            Route::ToPerson(self.queue_explanation(id, now, session.clone(), request))
        } else {
            Route::Advice
        };
        Ok(Decision { id, verdict, route })
    }

    /// Whether the explanation thread still takes jobs; a decision is not
    /// recorded as sent to a person once it is gone (specs/0144, LCF-28).
    fn explanation_worker_is_running(&self) -> bool {
        self.explanation_worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
    }

    /// Hands the job to the worker while the run lock is held, so the
    /// queue order is the record order (EXP-2). A worker that ended after
    /// the decision was recorded has its loss recorded as the explanation's
    /// outcome. A full queue refuses the explanation and records the
    /// refusal now (specs/0090 EQB-2).
    fn queue_explanation(
        &self,
        decision: DecisionId,
        time: DateTime<Utc>,
        session: Session,
        request: ExplanationRequest,
    ) -> PendingExplanation {
        let (reply, outcome) = mpsc::channel();
        let job = ExplanationJob {
            decision,
            time,
            session,
            request,
            reply,
        };
        if let Some(queue) = &self.explanation_queue {
            match queue.try_send(job) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(job)) => {
                    let refusal = PipelineError::ExplanationQueueFull {
                        decision: job.decision,
                        limit: self.explanation_limit,
                    };
                    self.record_unwritten_explanation(job, refusal);
                }
                Err(mpsc::TrySendError::Disconnected(job)) => {
                    let loss = PipelineError::ExplanationLost {
                        decision: job.decision,
                    };
                    self.record_unwritten_explanation(job, loss);
                }
            }
        }
        PendingExplanation {
            decision,
            task: self.task.name().to_string(),
            access: Arc::clone(self.records.access()),
            outcome,
        }
    }

    /// EQB-2 and EQB-3: the record of an explanation that will not be
    /// written, written now, and the handle's answer.
    fn record_unwritten_explanation(&self, job: ExplanationJob, refusal: PipelineError) {
        let record = ExplanationRecord {
            decision: job.decision,
            time: job.time,
            explainer_digest: self.explainer_identity.digest,
            explainer_version: self.explainer_identity.version,
            generation: Some(self.explainer_generation),
            outcome: ExplanationOutcome::Failed {
                error: refusal.to_string(),
            },
        };
        let outcome = match self.records.record_explanation(record) {
            Err(error) => Err(PipelineError::Records(error)),
            Ok(()) => Err(refusal),
        };
        // The product may have dropped the handle; the record is what matters.
        let _ = job.reply.send(outcome);
    }

    /// Records what a person did with a decision (PIP-5). The operator is
    /// the session's principal, pseudonymised by the records before it is
    /// written; the session must be permitted `ActOnDecision` on the task,
    /// which no program ever is (specs/0014, ACC-17, ACC-23).
    pub fn act(
        &self,
        session: &Session,
        decision: DecisionId,
        action: OperatorAction,
        comment: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<(), PipelineError> {
        self.records.access().authorize(
            session,
            Action::ActOnDecision,
            Resource::Task(self.task.name()),
        )?;
        self.records.record_action(ActionInput {
            decision,
            time: now,
            operator: session.principal().to_string(),
            action,
            comment,
        })?;
        Ok(())
    }
}

impl<T: Task> Drop for Pipeline<T> {
    /// Closes the queue and waits for the worker, so every explanation
    /// already queued is written and recorded before the pipeline is gone
    /// (EXP-2).
    fn drop(&mut self) {
        drop(self.explanation_queue.take());
        if let Some(worker) = self.explanation_worker.take() {
            // A panic in the worker has already ended it; there is nothing
            // left to wait for.
            let _ = worker.join();
        }
    }
}

/// The explanation worker: one job at a time in queue order, each written,
/// recorded and then answered (EXP-2, EXP-3).
fn write_explanations(
    jobs: mpsc::Receiver<ExplanationJob>,
    explainer: Arc<dyn Explainer>,
    records: Arc<DecisionRecords>,
) {
    let identity = explainer.identity();
    let generation = explainer.generation();
    for job in jobs {
        let written = explainer.explain(&job.session, &job.request);
        let record = ExplanationRecord {
            decision: job.decision,
            time: job.time,
            explainer_digest: identity.digest,
            explainer_version: identity.version,
            generation: Some(GenerationFacts {
                cache_precision: written
                    .as_ref()
                    .ok()
                    .and_then(|explanation| explanation.cache_precision),
                ..generation
            }),
            outcome: match &written {
                Ok(explanation) => ExplanationOutcome::Written {
                    text_digest: Sha256Digest::of_bytes(explanation.text.as_bytes()),
                },
                Err(error) => ExplanationOutcome::Failed {
                    error: error.0.clone(),
                },
            },
        };
        let outcome = match records.record_explanation(record) {
            Err(error) => Err(PipelineError::Records(error)),
            Ok(()) => written
                .map(|explanation| explanation.text)
                .map_err(|source| PipelineError::Explanation {
                    decision: job.decision,
                    source,
                }),
        };
        // The product may have dropped the handle; the record is what matters.
        let _ = job.reply.send(outcome);
    }
}

/// The SHA-256 over every tensor's name, element kind, shape and
/// native-endian values in order, so the record binds the exact input.
pub fn input_digest(tensors: &[NamedTensor]) -> Sha256Digest {
    let mut bytes = Vec::new();
    for tensor in tensors {
        bytes.extend_from_slice(tensor.name.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(kind_name(tensor.value.kind()).as_bytes());
        bytes.push(0);
        for dimension in &tensor.shape {
            bytes.extend_from_slice(&(*dimension as u64).to_le_bytes());
        }
        bytes.push(0);
        match &tensor.value {
            TensorValue::F32(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
            TensorValue::F64(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
            TensorValue::I32(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
            TensorValue::I64(values) => {
                for value in values {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
        }
        bytes.push(0);
    }
    Sha256Digest::of_bytes(&bytes)
}

fn kind_name(kind: ElementKind) -> &'static str {
    match kind {
        ElementKind::F32 => "f32",
        ElementKind::F64 => "f64",
        ElementKind::I32 => "i32",
        ElementKind::I64 => "i64",
    }
}
