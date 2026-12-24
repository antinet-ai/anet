//! What all records together say (specs/0173, KVC-14 and KVC-15): the
//! tasks of every model pooled, with an interval from a bootstrap that
//! draws whole documents within each model. Whatever was begun and not
//! finished keeps the verdict from passing.

mod needed;
mod page;
#[cfg(test)]
mod tests;

use super::items::Task;
use super::limits::{self, LimitCheck};
use super::record::{RECORD_SUFFIX, Record, Setting};
use super::seeded::SeededNumbers;
use super::tasks::{DocumentResult, TaskResult};
use crate::{CoverageError, io_error};
use anet_explain::memory::precision::{AttentionKind, ModelKind};
use serde::Serialize;
use std::path::Path;

const DRAWS: usize = 10_000;
const BOOTSTRAP_SEED: u64 = 0x0173_0003;
const FEWEST_MODELS_WITH_DOCUMENTS: usize = 3;
const FEWEST_MODELS_THAT_REASON: usize = 2;
const ONE_MODEL_DEFAULT_POINTS: f64 = -5.0;
const ONE_MODEL_CHOICE_POINTS: f64 = -10.0;
const DOCUMENT_TASKS: [Task; 2] = [Task::Retrieval, Task::Code];

/// A record and the digest of the file it is in.
struct StoredRecord {
    record: Record,
    sha256: String,
}

/// One model file with every record of it: it can be measured on two
/// devices and still counts once.
struct Model<'records> {
    /// The file's name, with its digest where two files share it.
    file: String,
    sha256: &'records str,
    kind: ModelKind,
    parameters: Option<u64>,
    records: Vec<&'records StoredRecord>,
}

/// The points the lower end of the interval has to stay above, for the
/// default and for the choice.
fn pooled_limits(task: Task) -> (f64, f64) {
    match task {
        Task::Retrieval | Task::Code => (-2.0, -5.0),
        Task::Reasoning => (-5.0, -10.0),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct TaskFigure {
    task: Task,
    /// One model, or all of them together.
    model: Option<String>,
    items: usize,
    full_right: f64,
    eight_bit_right: f64,
    /// Eight-bit minus full precision, in points.
    difference: f64,
    lowest: f64,
    highest: f64,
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

#[derive(Debug, Serialize)]
struct Verdict {
    default_passes: bool,
    /// KVC-15, for all models together.
    choice_passes: bool,
    /// What has to be measured before either can pass.
    missing: Vec<String>,
    kinds: Vec<KindFigure>,
    limits: Vec<ScopedLimit>,
    tasks: Vec<TaskFigure>,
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
    Ok(verdict.default_passes)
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
                record: serde_json::from_slice(&bytes)?,
                sha256: anet_trust::Sha256Digest::of_bytes(&bytes).to_string(),
            })
        })
        .collect()
}

fn models_of(records: &[StoredRecord]) -> Vec<Model<'_>> {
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

/// How far one model came with one task.
enum TaskState<'records> {
    NotBegun,
    /// Full precision alone answered too few or too many items right.
    ShowsNoLoss,
    Valid(&'records [DocumentResult]),
}

impl<'records> Model<'records> {
    fn is_of(&self, attention: AttentionKind, has_experts: bool) -> bool {
        self.kind
            == ModelKind {
                attention,
                has_experts,
            }
    }

    fn whole_tests(
        &self,
        task: Task,
    ) -> impl Iterator<Item = (&'records Setting, &'records TaskResult)> {
        self.records
            .iter()
            .flat_map(|stored| &stored.record.tasks)
            .filter(move |measured| {
                measured.figures.task == task && measured.figures.settings.is_whole_test()
            })
            .map(|measured| (&measured.with, &measured.figures))
    }

    /// The task's answers, with what is still to be done for them added to
    /// `missing`. A test that was begun is never left out: its answers may
    /// be the ones that show a loss.
    fn task_state(
        &self,
        task: Task,
        missing: &mut Vec<String>,
    ) -> Result<TaskState<'records>, CoverageError> {
        let mut state = TaskState::NotBegun;
        for (with, result) in self.whole_tests(task) {
            let name = format!("{} on {}", task.name(), self.file);
            if !with.is_of_a_commit() {
                missing.push(format!("{name}, by a program built from a commit"));
            }
            match (result.is_valid, result.is_complete()) {
                (Some(true), true) => {
                    if matches!(state, TaskState::Valid(_)) {
                        return Err(CoverageError::Usage(format!(
                            "there are two finished tests of {name}, and a model counts once"
                        )));
                    }
                    state = TaskState::Valid(&result.documents);
                }
                (Some(false), _) => {
                    if matches!(state, TaskState::NotBegun) {
                        state = TaskState::ShowsNoLoss;
                    }
                }
                _ => missing.push(format!(
                    "the rest of {name} at difficulty {}",
                    result.settings.difficulty
                )),
            }
        }
        Ok(state)
    }

    /// The limits of the divergence, taken from its figures anew.
    fn divergence_limits(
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

/// The answers of the models a task is valid for.
struct ValidTask<'models> {
    task: Task,
    models: Vec<(&'models str, &'models [DocumentResult])>,
}

fn is_valid_for(valid: &[ValidTask<'_>], file: &str, tasks: &[Task]) -> bool {
    tasks.iter().all(|task| {
        valid
            .iter()
            .filter(|of_task| of_task.task == *task)
            .flat_map(|of_task| &of_task.models)
            .any(|(name, _)| *name == file)
    })
}

fn verdict_of(records: &[StoredRecord]) -> Result<Verdict, CoverageError> {
    let models = models_of(records);
    let mut missing = Vec::new();
    let mut limits = Vec::new();
    let mut valid = Task::ALL.map(|task| ValidTask {
        task,
        models: Vec::new(),
    });
    for model in &models {
        limits.extend(
            model
                .divergence_limits(&mut missing)?
                .into_iter()
                .map(|check| ScopedLimit {
                    model: Some(model.file.to_string()),
                    check,
                }),
        );
        for of_task in &mut valid {
            match model.task_state(of_task.task, &mut missing)? {
                TaskState::Valid(documents) => of_task.models.push((&model.file, documents)),
                TaskState::ShowsNoLoss | TaskState::NotBegun => {}
            }
        }
    }
    for (tasks, names, fewest) in [
        (
            DOCUMENT_TASKS.as_slice(),
            "retrieval and code",
            FEWEST_MODELS_WITH_DOCUMENTS,
        ),
        (
            [Task::Reasoning].as_slice(),
            "reasoning",
            FEWEST_MODELS_THAT_REASON,
        ),
    ] {
        let count = models
            .iter()
            .filter(|model| is_valid_for(&valid, &model.file, tasks))
            .count();
        if count < fewest {
            missing.push(format!(
                "{names} on {fewest} models, of which {count} are valid"
            ));
        }
    }
    missing.extend(needed::not_measured(&models, &valid));
    let mut tasks = Vec::new();
    for ValidTask { task, models } in &valid {
        if models.is_empty() {
            continue;
        }
        for (name, documents) in models {
            let figure = figure_of(*task, Some((*name).to_string()), &[*documents]);
            limits.push(ScopedLimit {
                model: figure.model.clone(),
                check: points_check(
                    task.name().to_string(),
                    figure.difference,
                    (ONE_MODEL_DEFAULT_POINTS, ONE_MODEL_CHOICE_POINTS),
                    |figure, limit| figure >= limit,
                ),
            });
            tasks.push(figure);
        }
        let all: Vec<&[DocumentResult]> = models.iter().map(|(_, documents)| *documents).collect();
        let figure = figure_of(*task, None, &all);
        limits.push(ScopedLimit {
            model: None,
            check: points_check(
                format!("{}, lower end of the interval", task.name()),
                figure.lowest,
                pooled_limits(*task),
                |figure, limit| figure > limit,
            ),
        });
        tasks.push(figure);
    }
    let default_passes = missing.is_empty() && limits.iter().all(|limit| limit.check.default_holds);
    let choice_passes = missing.is_empty()
        && limits
            .iter()
            .filter(|limit| limit.model.is_none())
            .all(|limit| limit.check.choice_holds);
    let kinds = models
        .iter()
        .map(|model| KindFigure {
            kind: model.kind,
            model: model.file.to_string(),
            parameters: model.parameters,
            records_sha256: model
                .records
                .iter()
                .map(|stored| stored.sha256.clone())
                .collect(),
            may_be_automatic: default_passes && is_valid_for(&valid, &model.file, &DOCUMENT_TASKS),
            is_to_be_excluded: limits.iter().any(|limit| {
                limit.model.as_deref() == Some(model.file.as_str()) && !limit.check.choice_holds
            }),
        })
        .collect();
    Ok(Verdict {
        default_passes,
        choice_passes,
        missing,
        kinds,
        limits,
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

/// How many items of a document full precision and eight bits answered
/// right.
#[derive(Clone, Copy, Default)]
struct Counts {
    items: usize,
    full: usize,
    eight_bit: usize,
}

impl Counts {
    fn of(document: &DocumentResult) -> Self {
        let right = |answers: &[bool]| answers.iter().filter(|answer| **answer).count();
        Self {
            items: document.full.len(),
            full: right(&document.full),
            eight_bit: document.eight_bit.as_deref().map_or(0, right),
        }
    }

    fn add(&mut self, other: Self) {
        self.items += other.items;
        self.full += other.full;
        self.eight_bit += other.eight_bit;
    }

    fn difference(self) -> f64 {
        (self.eight_bit as f64 - self.full as f64) * 100.0 / self.items as f64
    }
}

fn figure_of(task: Task, model: Option<String>, models: &[&[DocumentResult]]) -> TaskFigure {
    let counts: Vec<Vec<Counts>> = models
        .iter()
        .map(|documents| documents.iter().map(Counts::of).collect())
        .collect();
    let mut all = Counts::default();
    for document in counts.iter().flatten() {
        all.add(*document);
    }
    let mut numbers = SeededNumbers::new(BOOTSTRAP_SEED);
    let mut drawn: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let mut draw = Counts::default();
            for documents in &counts {
                for _ in 0..documents.len() {
                    draw.add(documents[numbers.below(documents.len())]);
                }
            }
            draw.difference()
        })
        .collect();
    drawn.sort_by(f64::total_cmp);
    TaskFigure {
        task,
        model,
        items: all.items,
        full_right: all.full as f64 / all.items as f64,
        eight_bit_right: all.eight_bit as f64 / all.items as f64,
        difference: all.difference(),
        lowest: drawn[DRAWS / 40],
        highest: drawn[DRAWS - 1 - DRAWS / 40],
    }
}
