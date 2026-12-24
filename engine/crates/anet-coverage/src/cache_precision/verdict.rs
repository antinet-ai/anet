//! What all records together say (specs/0173, KVC-14 and KVC-15). Until a
//! task is finished on all its models the verdict tells only how many
//! answers changed, and not which way, so that no item is added or left out
//! for what it showed. Whatever was begun and not finished keeps the
//! verdict from passing.

mod figures;
mod models;
mod needed;
mod page;
#[cfg(test)]
pub(super) mod tests;

use super::items::Task;
use super::limits::LimitCheck;
use super::record::{RECORD_SUFFIX, Record};
use super::tasks::DocumentResult;
use crate::{CoverageError, io_error};
use anet_explain::memory::precision::ModelKind;
use figures::{ChangedAnswers, TaskFigure, difference_of, figure_of, first_answers};
use models::{Model, StoredRecord, TaskState, models_of};
use serde::Serialize;
use std::path::Path;

const FEWEST_MODELS_WITH_DOCUMENTS: usize = 3;
const FEWEST_MODELS_THAT_REASON: usize = 2;
const ONE_MODEL_DEFAULT_POINTS: f64 = -5.0;
const ONE_MODEL_CHOICE_POINTS: f64 = -10.0;
const DOCUMENT_TASKS: [Task; 2] = [Task::Retrieval, Task::Code];

/// The points the lower end of the interval has to stay above, for the
/// default and for the choice.
fn pooled_limits(task: Task) -> (f64, f64) {
    match task {
        Task::Retrieval | Task::Code => (-2.0, -5.0),
        Task::Reasoning => (-5.0, -10.0),
    }
}

/// A limit of one model for itself, or of all models together.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct ScopedLimit {
    model: Option<String>,
    #[serde(flatten)]
    check: LimitCheck,
}

/// What the measurement says for one model's kind.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct KindFigure {
    kind: ModelKind,
    model: String,
    parameters: Option<u64>,
    records_sha256: Vec<String>,
    /// KVC-14: the kind may be named in the constant of the source.
    may_be_automatic: bool,
    /// KVC-15: the model fails the choice limit for itself, so its kind is
    /// to be excluded.
    is_to_be_excluded: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Passes,
    Fails,
    /// Work is left that could still make it fail.
    NotJudged,
}

impl Outcome {
    fn of(has_failed: bool, is_work_left: bool) -> Self {
        match (has_failed, is_work_left) {
            (true, _) => Self::Fails,
            (false, true) => Self::NotJudged,
            (false, false) => Self::Passes,
        }
    }
}

#[derive(Debug, Serialize)]
struct Verdict {
    default: Outcome,
    /// KVC-15, for all models together.
    choice: Outcome,
    /// What has to be measured before either can pass.
    missing: Vec<String>,
    /// The tasks on which a model is below its own default limit over the
    /// first items; items added later do not undo that.
    failed_on_first_items: Vec<String>,
    kinds: Vec<KindFigure>,
    limits: Vec<ScopedLimit>,
    changed: Vec<ChangedAnswers>,
    tasks: Vec<TaskFigure>,
}

/// Whether the spec names the file of this digest.
pub(super) fn is_needed(sha256: &str) -> bool {
    needed::NEEDED_MODELS
        .iter()
        .any(|model| model.sha256 == sha256)
}

pub(super) fn run(directory: &Path) -> Result<bool, CoverageError> {
    let records = read_records(directory)?;
    let verdict = verdict_of(&records)?;
    let json = directory.join("verdict.json");
    std::fs::write(&json, serde_json::to_vec_pretty(&verdict)?)
        .map_err(io_error("write", &json))?;
    let page = directory.join("verdict.md");
    std::fs::write(&page, page::page_of(&verdict)).map_err(io_error("write", &page))?;
    eprintln!("anet-coverage: {}", page.display());
    Ok(verdict.default == Outcome::Passes)
}

/// How many documents or problems a test of `task` has with the ones added
/// for the rate at which answers changed over all its models.
pub(super) fn documents_with_added(directory: &Path, task: Task) -> Result<usize, CoverageError> {
    let records = read_records(directory)?;
    let progress = TaskProgress::of(task, &models_of(&records))?;
    let changed = progress.changed.ok_or_else(|| {
        CoverageError::Usage(format!(
            "the items to add are known once these are finished: {}",
            progress.unfinished.join("; ")
        ))
    })?;
    Ok(changed.documents_needed)
}

fn read_records(directory: &Path) -> Result<Vec<StoredRecord>, CoverageError> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(io_error("read", directory))? {
        let path = entry.map_err(io_error("read", directory))?.path();
        if path.to_string_lossy().ends_with(RECORD_SUFFIX) {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(CoverageError::Usage(format!(
            "{} holds no record",
            directory.display()
        )));
    }
    paths
        .iter()
        .map(|path| {
            let bytes = std::fs::read(path).map_err(io_error("read", path))?;
            Ok(StoredRecord {
                record: Record::from_bytes(&bytes, path)?,
                sha256: anet_trust::Sha256Digest::of_bytes(&bytes).to_string(),
            })
        })
        .collect()
}

/// How far all models together came with one task.
struct TaskProgress<'records> {
    task: Task,
    /// In the order of the models.
    states: Vec<TaskState<'records>>,
    /// What is left before the task may speak, the added items included.
    unfinished: Vec<String>,
    /// Told once the first items are finished on all models.
    changed: Option<ChangedAnswers>,
}

impl<'records> TaskProgress<'records> {
    fn of(task: Task, models: &[Model<'records>]) -> Result<Self, CoverageError> {
        let mut unfinished = Vec::new();
        let mut states = Vec::new();
        for model in models {
            states.push(model.task_state(task, &mut unfinished)?);
        }
        let mut progress = Self {
            task,
            states,
            unfinished,
            changed: None,
        };
        let not_finished = needed::not_finished(task, models, &progress.states);
        let is_begun_and_unfinished = models
            .iter()
            .zip(&progress.states)
            .any(|(model, state)| matches!(state, TaskState::Unfinished) && model.has_begun(task));
        if !not_finished.is_empty() || is_begun_and_unfinished {
            progress.unfinished.extend(not_finished);
            return Ok(progress);
        }
        let documents: Vec<&[DocumentResult]> = progress
            .valid(models)
            .map(|(_, documents)| documents)
            .collect();
        let changed = ChangedAnswers::of(task, &documents);
        let owed: Vec<String> = progress
            .valid(models)
            .filter(|(_, documents)| documents.len() < changed.documents_needed)
            .map(|(file, documents)| {
                format!(
                    "{} more {} of {} on {file}",
                    changed.documents_needed - documents.len(),
                    if task == Task::Reasoning {
                        "problems"
                    } else {
                        "documents"
                    },
                    task.name()
                )
            })
            .collect();
        progress.unfinished.extend(owed);
        progress.changed = Some(changed);
        Ok(progress)
    }

    fn valid<'models>(
        &'models self,
        models: &'models [Model<'records>],
    ) -> impl Iterator<Item = (&'models str, &'records [DocumentResult])> {
        models
            .iter()
            .zip(&self.states)
            .filter_map(|(model, state)| match state {
                TaskState::Valid(documents) => Some((model.file.as_str(), *documents)),
                TaskState::Unfinished | TaskState::DoesNotCount => None,
            })
    }
}

fn is_valid_for_documents(progress: &[TaskProgress<'_>], models: &[Model<'_>], file: &str) -> bool {
    progress
        .iter()
        .filter(|of_task| DOCUMENT_TASKS.contains(&of_task.task))
        .all(|of_task| {
            of_task
                .states
                .iter()
                .zip(models)
                .any(|(state, model)| model.file == file && matches!(state, TaskState::Valid(_)))
        })
}

fn too_few_valid_models(progress: &[TaskProgress<'_>], models: &[Model<'_>]) -> Vec<String> {
    let with_documents = models
        .iter()
        .filter(|model| is_valid_for_documents(progress, models, &model.file))
        .count();
    let that_reason = progress
        .iter()
        .filter(|of_task| of_task.task == Task::Reasoning)
        .flat_map(|of_task| &of_task.states)
        .filter(|state| matches!(state, TaskState::Valid(_)))
        .count();
    [
        (
            "retrieval and code",
            with_documents,
            FEWEST_MODELS_WITH_DOCUMENTS,
        ),
        ("reasoning", that_reason, FEWEST_MODELS_THAT_REASON),
    ]
    .into_iter()
    .filter(|(_, count, fewest)| count < fewest)
    .map(|(names, count, fewest)| format!("{names} on {fewest} models, of which {count} are valid"))
    .collect()
}

fn one_model_limit(figure: &TaskFigure) -> ScopedLimit {
    ScopedLimit {
        model: figure.model.clone(),
        check: points_check(
            figure.task.name().to_string(),
            figure.difference,
            (ONE_MODEL_DEFAULT_POINTS, ONE_MODEL_CHOICE_POINTS),
            |figure, limit| figure >= limit,
        ),
    }
}

fn verdict_of(records: &[StoredRecord]) -> Result<Verdict, CoverageError> {
    let models = models_of(records);
    let mut missing = Vec::new();
    let mut limits = Vec::new();
    for model in &models {
        limits.extend(
            model
                .divergence_limits(&mut missing)?
                .into_iter()
                .map(|check| ScopedLimit {
                    model: Some(model.file.clone()),
                    check,
                }),
        );
    }
    let mut progress = Vec::new();
    for task in Task::ALL {
        progress.push(TaskProgress::of(task, &models)?);
    }
    let mut failed_on_first_items = Vec::new();
    let mut tasks = Vec::new();
    for of_task in &progress {
        let task = of_task.task;
        missing.extend(of_task.unfinished.iter().cloned());
        if of_task.changed.is_some() {
            missing.extend(needed::not_valid(task, &models, &of_task.states));
        }
        for (file, documents) in of_task.valid(&models) {
            if first_answers(task, documents)
                .is_some_and(|first| difference_of(first) < ONE_MODEL_DEFAULT_POINTS)
            {
                failed_on_first_items.push(format!("{} on {file}", task.name()));
            }
        }
        let answers: Vec<_> = of_task.valid(&models).collect();
        if !of_task.unfinished.is_empty() || answers.is_empty() {
            continue;
        }
        for (file, documents) in &answers {
            let figure = figure_of(task, Some((*file).to_string()), &[*documents]);
            limits.push(one_model_limit(&figure));
            tasks.push(figure);
        }
        let all: Vec<&[DocumentResult]> = answers.iter().map(|(_, documents)| *documents).collect();
        let figure = figure_of(task, None, &all);
        limits.push(ScopedLimit {
            model: None,
            check: points_check(
                format!("{}, lower end of the interval", task.name()),
                figure.lowest,
                pooled_limits(task),
                |figure, limit| figure > limit,
            ),
        });
        tasks.push(figure);
    }
    missing.extend(too_few_valid_models(&progress, &models));
    let has_default_failed =
        !failed_on_first_items.is_empty() || limits.iter().any(|limit| !limit.check.default_holds);
    if has_default_failed {
        // Nothing is left to decide for the default, and a model that
        // finished a task still excludes its kind (KVC-15).
        for of_task in progress
            .iter()
            .filter(|of_task| !of_task.unfinished.is_empty())
        {
            for (file, documents) in of_task.valid(&models) {
                // Added items that are not all answered tell nothing yet.
                let Some(first) = first_answers(of_task.task, documents) else {
                    continue;
                };
                let figure = figure_of(of_task.task, Some(file.to_string()), &[first]);
                limits.push(one_model_limit(&figure));
                tasks.push(figure);
            }
        }
    }
    let has_choice_failed = limits
        .iter()
        .any(|limit| limit.model.is_none() && !limit.check.choice_holds);
    let default = Outcome::of(has_default_failed, !missing.is_empty());
    let kinds = models
        .iter()
        .map(|model| KindFigure {
            kind: model.kind,
            model: model.file.clone(),
            parameters: model.parameters,
            records_sha256: model
                .records
                .iter()
                .map(|stored| stored.sha256.clone())
                .collect(),
            may_be_automatic: default == Outcome::Passes
                && is_valid_for_documents(&progress, &models, &model.file),
            is_to_be_excluded: limits.iter().any(|limit| {
                limit.model.as_deref() == Some(model.file.as_str()) && !limit.check.choice_holds
            }),
        })
        .collect();
    Ok(Verdict {
        default,
        choice: Outcome::of(has_choice_failed, !missing.is_empty()),
        missing,
        failed_on_first_items,
        kinds,
        limits,
        changed: progress
            .iter()
            .filter_map(|of_task| of_task.changed)
            .collect(),
        tasks,
    })
}

fn points_check(
    name: String,
    figure: f64,
    (default_limit, choice_limit): (f64, f64),
    holds: impl Fn(f64, f64) -> bool,
) -> LimitCheck {
    LimitCheck {
        name,
        figure,
        default_limit,
        default_holds: holds(figure, default_limit),
        choice_limit: Some(choice_limit),
        choice_holds: holds(figure, choice_limit),
    }
}
