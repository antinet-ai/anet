//! The decision loop (specs/0011): an application's task turns a case into
//! a model's input and reads the verdict from the model's outputs, the
//! pipeline runs the model, routes an unsure case to a person with an
//! explanation, and records every decision and every operator action. The
//! pipeline advises; it has no call that acts on equipment.

use anet_decide::{DecisionModel, ElementKind, NamedTensor, TensorValue};
use anet_records::{
    ActionInput, Answer, DecisionId, DecisionInput, DecisionRecords, InputReference,
    OperatorAction, RecordsError,
};
use anet_trust::Sha256Digest;
use chrono::{DateTime, Utc};
use std::sync::{Arc, Mutex, PoisonError};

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
    fn interpret(&self, outputs: &[NamedTensor]) -> Result<Verdict, TaskError>;
    /// What the explainer is told about the case.
    fn summarise(&self, case: &Self::Case) -> String;
}

/// Writes the explanation a person sees for an unsure case. The
/// explanation runtime implements this in a later spec; tests use a stand-in.
pub trait Explainer: Send + Sync {
    fn explain(&self, summary: &str, verdict: &Verdict) -> Result<String, ExplainError>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum Route {
    /// The confidence reached the threshold: the product may show the
    /// answer as the system's advice.
    Advice,
    /// Below the threshold: a person looks first, with this explanation.
    ToPerson { explanation: String },
}

#[derive(Debug, Clone, PartialEq)]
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
    #[error(transparent)]
    Task(#[from] TaskError),
    #[error("The model could not run: {0}")]
    Infer(#[from] anet_decide::errors::InferError),
    #[error("The task reported a confidence of {0}, which is not between 0 and 1")]
    ConfidenceOutOfRange(f64),
    #[error(transparent)]
    Records(#[from] RecordsError),
    #[error(
        "Decision {decision} was recorded as sent to a person, but no explanation could be written: {source}"
    )]
    Explanation {
        decision: DecisionId,
        #[source]
        source: ExplainError,
    },
}

pub struct Pipeline<T: Task> {
    task: T,
    model: Arc<DecisionModel>,
    explainer: Arc<dyn Explainer>,
    records: Arc<DecisionRecords>,
    threshold: f64,
    /// One decision at a time, so the records hold them in the order they
    /// ran (PIP-6).
    run: Mutex<()>,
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
        if model.role().as_str() != task.name() {
            return Err(PipelineError::RoleMismatch {
                task: task.name().to_string(),
                model: model.role().to_string(),
            });
        }
        if !(0.0..=1.0).contains(&threshold) {
            return Err(PipelineError::ThresholdOutOfRange(threshold));
        }
        Ok(Self {
            task,
            model,
            explainer,
            records,
            threshold,
            run: Mutex::new(()),
        })
    }

    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn task(&self) -> &T {
        &self.task
    }

    /// Decides one case at `now` and records it before returning (PIP-2 to
    /// PIP-4).
    pub fn decide(&self, case: &T::Case, now: DateTime<Utc>) -> Result<Decision, PipelineError> {
        // Only this pipeline's own decisions are serialised; the guard
        // holds no data, so a panic in another decision leaves it usable.
        let _one_at_a_time = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        let input = self.task.build_input(case)?;
        let outputs = self.model.infer(&input.tensors)?;
        let verdict = self.task.interpret(&outputs)?;
        if !(0.0..=1.0).contains(&verdict.confidence) {
            return Err(PipelineError::ConfidenceOutOfRange(verdict.confidence));
        }
        let to_person = verdict.confidence < self.threshold;
        let explanation = if to_person {
            Some(self.explainer.explain(&self.task.summarise(case), &verdict))
        } else {
            None
        };
        let explanation_digest = explanation
            .as_ref()
            .and_then(|result| result.as_ref().ok())
            .map(|text| Sha256Digest::of_bytes(text.as_bytes()));
        let id = self.records.record_decision(DecisionInput {
            time: now,
            input: InputReference {
                task: self.task.name().to_string(),
                reference: input.reference,
                digest: input_digest(&input.tensors),
            },
            model_digest: self.model.digest(),
            model_version: self.model.version(),
            runtime_digest: self.model.runtime_digest(),
            answer: verdict.answer.clone(),
            confidence: verdict.confidence,
            threshold: self.threshold,
            sent_to_person: to_person,
            explanation_digest,
        })?;
        let route = match explanation {
            None => Route::Advice,
            Some(Ok(explanation)) => Route::ToPerson { explanation },
            Some(Err(source)) => {
                return Err(PipelineError::Explanation {
                    decision: id,
                    source,
                });
            }
        };
        Ok(Decision { id, verdict, route })
    }

    /// Records what a person did with a decision (PIP-5). The operator's
    /// identifier is pseudonymised by the records before it is written.
    pub fn act(
        &self,
        decision: DecisionId,
        operator: &str,
        action: OperatorAction,
        comment: Option<String>,
        now: DateTime<Utc>,
    ) -> Result<(), PipelineError> {
        self.records.record_action(ActionInput {
            decision,
            time: now,
            operator: operator.to_string(),
            action,
            comment,
        })?;
        Ok(())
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
        ElementKind::I32 => "i32",
        ElementKind::I64 => "i64",
    }
}
