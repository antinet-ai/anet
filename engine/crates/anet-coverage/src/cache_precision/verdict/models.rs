//! What the records say of each model: how far it came with each task, and
//! whether its tests were asked as its plan says.

use super::first_answers;
use crate::CoverageError;
use crate::cache_precision::items::Task;
use crate::cache_precision::limits::{self, LimitCheck};
use crate::cache_precision::plan::{self, Plan, Step};
use crate::cache_precision::record::{Measured, Record};
use crate::cache_precision::tasks::{DocumentResult, TaskResult};
use anet_explain::memory::precision::ModelKind;

/// A record and the digest of the file it is in.
pub(super) struct StoredRecord {
    pub(super) record: Record,
    pub(super) sha256: String,
}

/// One model file with every record of it: it can be measured on two
/// devices and still counts once.
pub(super) struct Model<'records> {
    /// The file's name, with its digest where two files share it.
    pub(super) file: String,
    pub(super) sha256: &'records str,
    pub(super) kind: ModelKind,
    pub(super) parameters: Option<u64>,
    pub(super) records: Vec<&'records StoredRecord>,
}

/// How far one model came with one task.
#[derive(Clone, Copy)]
pub(super) enum TaskState<'records> {
    Unfinished,
    /// Full precision alone answered too few or too many items right at
    /// every difficulty of the plan.
    DoesNotCount,
    /// The first items are finished; these are all that were begun.
    Valid(&'records [DocumentResult]),
}

pub(super) fn models_of(records: &[StoredRecord]) -> Vec<Model<'_>> {
    let mut models: Vec<Model<'_>> = Vec::new();
    for stored in records {
        let record = &stored.record;
        match models
            .iter_mut()
            .find(|model| model.sha256 == record.model_sha256)
        {
            Some(model) => {
                model.parameters = model.parameters.or(record.parameters);
                model.records.push(stored);
            }
            None => models.push(Model {
                file: record.model_file.clone(),
                sha256: &record.model_sha256,
                kind: record.kind,
                parameters: record.parameters,
                records: vec![stored],
            }),
        }
    }
    let names: Vec<String> = models.iter().map(|model| model.file.clone()).collect();
    for model in &mut models {
        if names.iter().filter(|name| **name == model.file).count() > 1 {
            let digest: String = model.sha256.chars().take(12).collect();
            model.file = format!("{} ({digest})", model.file);
        }
    }
    models
}

impl<'records> Model<'records> {
    pub(super) fn has_begun(&self, task: Task) -> bool {
        self.records
            .iter()
            .flat_map(|stored| &stored.record.tasks)
            .any(|test| test.figures.task == task)
    }

    /// The task's answers, with what is still to be done for them added to
    /// `missing`. A test that was begun is never left out: its answers may
    /// be the ones that show a loss.
    pub(super) fn task_state(
        &self,
        task: Task,
        missing: &mut Vec<String>,
    ) -> Result<TaskState<'records>, CoverageError> {
        let name = format!("{} on {}", task.name(), self.file);
        let missing_before = missing.len();
        let mut valid = None;
        let mut has_no_difficulty_left = false;
        for stored in &self.records {
            let record = &stored.record;
            let tests: Vec<&'records Measured<TaskResult>> = record
                .tasks
                .iter()
                .filter(|test| test.figures.task == task)
                .collect();
            let plan = match plan::step(record)? {
                Step::Done(plan) => Some(plan),
                Step::Trial(..) => None,
            };
            for test in &tests {
                ensure_as_planned(plan.as_ref(), test, &name)?;
                if !test.with.is_of_a_commit() {
                    missing.push(format!("{name}, by a program built from a commit"));
                }
                let result = &test.figures;
                match result.is_valid {
                    Some(true) => {
                        if !result.is_complete() {
                            missing.push(format!("the rest of {name}"));
                        }
                        if first_answers(task, &result.documents).is_some()
                            && valid.replace(result.documents.as_slice()).is_some()
                        {
                            return Err(CoverageError::Usage(format!(
                                "there are two finished tests of {name}, and a model counts once"
                            )));
                        }
                    }
                    Some(false) => {}
                    None => missing.push(format!("the rest of {name}")),
                }
            }
            has_no_difficulty_left |= plan
                .as_ref()
                .and_then(|plan| plan.of_task(task))
                .is_some_and(|of_task| {
                    of_task.settings().all(|settings| {
                        tests.iter().any(|test| {
                            test.figures.settings == settings
                                && test.figures.is_valid == Some(false)
                        })
                    })
                });
            if !tests.is_empty()
                && tests
                    .iter()
                    .all(|test| test.figures.is_valid == Some(false))
                && !has_no_difficulty_left
            {
                missing.push(format!("{name} at the next difficulty of its plan"));
            }
        }
        Ok(match valid {
            Some(documents) => TaskState::Valid(documents),
            None if has_no_difficulty_left && missing.len() == missing_before => {
                TaskState::DoesNotCount
            }
            None => TaskState::Unfinished,
        })
    }

    /// The limits of the divergence, taken from its figures anew.
    pub(super) fn divergence_limits(
        &self,
        missing: &mut Vec<String>,
    ) -> Result<Vec<LimitCheck>, CoverageError> {
        let mut checks = Vec::new();
        for measured in self
            .records
            .iter()
            .filter_map(|stored| stored.record.divergence.as_ref())
        {
            if !measured.with.is_of_a_commit() {
                missing.push(format!(
                    "the divergence of {}, by a program built from a commit",
                    self.file
                ));
            }
            if !limits::reach_full_depth(&measured.figures) {
                missing.push(format!(
                    "the divergence of {} down to {} tokens",
                    self.file,
                    limits::DEEP_UNTIL
                ));
            }
            checks.extend(limits::of_divergence(&measured.figures)?);
        }
        if checks.is_empty() {
            missing.push(format!("the divergence of {}", self.file));
        }
        Ok(checks)
    }
}

/// A test counts only with the settings its record's trials lead to.
fn ensure_as_planned(
    plan: Option<&Plan>,
    test: &Measured<TaskResult>,
    name: &str,
) -> Result<(), CoverageError> {
    let is_as_planned = match plan {
        Some(plan) => {
            let figures = &test.figures;
            figures.plan_sha256.as_deref() == Some(plan.sha256()?.as_str())
                && test.with.prompt_time == plan.prompt_time
                && plan.of_task(figures.task).is_some_and(|of_task| {
                    of_task
                        .settings()
                        .any(|settings| settings == figures.settings)
                })
        }
        None => false,
    };
    if is_as_planned {
        return Ok(());
    }
    Err(CoverageError::Usage(format!(
        "{name} was not asked as the trials in its record say"
    )))
}
