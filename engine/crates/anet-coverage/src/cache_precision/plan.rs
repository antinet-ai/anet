//! The settings of a model's tasks as a file (specs/0173, Measurement B,
//! "Settings"). The tool writes it from the trials in the model's record,
//! and derives it from them again wherever it is used, so no value in it
//! can be anyone's choice.

use super::items::Task;
use super::prompt_time::PromptTime;
use super::record::{Measured, Record};
use super::settings::{Next, TaskPlan, TaskSettings, Thinking, next};
use super::tasks::TaskResult;
use crate::{CoverageError, io_error};
use anet_explain::memory::precision::{AttentionKind, ModelKind};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Plan {
    pub(super) model_sha256: String,
    pub(super) texts_sha256: String,
    pub(super) tasks: Vec<TaskPlan>,
    /// Of the trials the plan follows from.
    pub(super) trials_sha256: String,
    /// At which the prompts of the trials were written. It is in neither
    /// digest and is compared by itself: a model that was begun before there
    /// was a fixed time is measured to its end by the program it was begun
    /// with, and that one derives the plans of the other models too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) prompt_time: Option<PromptTime>,
}

/// The tasks a model is measured on: only the two large ones with experts
/// reason before they answer.
pub(super) fn tasks_of(kind: ModelKind) -> &'static [Task] {
    if kind.has_experts && kind.attention != AttentionKind::Dense {
        &Task::ALL
    } else {
        &[Task::Retrieval, Task::Code]
    }
}

/// The next trial the record asks for, or the plan its trials lead to.
pub(super) enum Step {
    Trial(Task, TaskSettings),
    Done(Plan),
}

pub(super) fn step(record: &Record) -> Result<Step, CoverageError> {
    let trials: Vec<&TaskResult> = record.trials.iter().map(|trial| &trial.figures).collect();
    let mut tasks = Vec::new();
    for task in tasks_of(record.kind) {
        match next(*task, record.ways_of_thinking(*task), &trials) {
            Next::Trial(settings) => return Ok(Step::Trial(*task, settings)),
            Next::Settled(plan) => tasks.push(plan),
        }
    }
    Ok(Step::Done(Plan {
        model_sha256: record.model_sha256.clone(),
        texts_sha256: record.texts_sha256.clone(),
        tasks,
        trials_sha256: sha256_of(&trials_without_a_time(record))?,
        prompt_time: prompt_time_of_the_trials(record)?,
    }))
}

fn sha256_of(value: &impl Serialize) -> Result<String, CoverageError> {
    Ok(anet_trust::Sha256Digest::of_bytes(&serde_json::to_vec(value)?).to_string())
}

fn trials_without_a_time(record: &Record) -> Vec<Measured<TaskResult>> {
    let mut trials = record.trials.clone();
    for trial in &mut trials {
        trial.with.prompt_time = None;
    }
    trials
}

fn prompt_time_of_the_trials(record: &Record) -> Result<Option<PromptTime>, CoverageError> {
    let mut times = record.trials.iter().map(|trial| &trial.with.prompt_time);
    let first = times.next().cloned().flatten();
    if times.any(|time| *time != first) {
        return Err(CoverageError::Usage(
            "the record holds trials whose prompts were written at different times".to_string(),
        ));
    }
    Ok(first)
}

impl Plan {
    fn bytes(&self) -> Result<Vec<u8>, CoverageError> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    pub(super) fn sha256(&self) -> Result<String, CoverageError> {
        let without_a_time = Self {
            prompt_time: None,
            ..self.clone()
        };
        Ok(anet_trust::Sha256Digest::of_bytes(&without_a_time.bytes()?).to_string())
    }

    pub(super) fn write(&self, path: &Path) -> Result<(), CoverageError> {
        std::fs::write(path, self.bytes()?).map_err(io_error("write", path))
    }

    pub(super) fn of_task(&self, task: Task) -> Option<&TaskPlan> {
        self.tasks.iter().find(|plan| plan.task == task)
    }
}

/// Beside the record, under its name.
pub(super) fn plan_path(record: &Path) -> PathBuf {
    record.with_extension("plan.json")
}

/// The plan the record's trials lead to, which has to be the one in the
/// file.
pub(super) fn settled_plan(record: &Record, path: &Path) -> Result<Plan, CoverageError> {
    let Step::Done(plan) = step(record)? else {
        return Err(CoverageError::Usage(
            "the trials that settle this model's tasks are not finished; run --part settings"
                .to_string(),
        ));
    };
    let file = plan_path(path);
    let written = std::fs::read(&file).map_err(io_error("read", &file))?;
    if written != plan.bytes()? {
        return Err(CoverageError::Usage(format!(
            "{} is not the plan the trials lead to",
            file.display()
        )));
    }
    Ok(plan)
}

/// The settings a whole test of `task` has to have now: the first planned
/// ones at which no whole test has shown that full precision answers too
/// few or too many right; none where the model does not count for it.
pub(super) fn settings_now(
    record: &Record,
    plan: &Plan,
    task: Task,
) -> Result<Option<TaskSettings>, CoverageError> {
    let of_task = plan
        .of_task(task)
        .ok_or_else(|| CoverageError::Usage(format!("{} is not in the plan", task.name())))?;
    Ok(of_task.settings().find(|settings| {
        !record.tasks.iter().any(|test| {
            test.figures.task == task
                && test.figures.settings == *settings
                && test.figures.is_valid == Some(false)
        })
    }))
}

impl Record {
    pub(super) fn ways_of_thinking(&self, task: Task) -> &[Thinking] {
        if task == Task::Reasoning {
            &[Thinking::Template]
        } else {
            &self.ways_of_thinking
        }
    }
}
