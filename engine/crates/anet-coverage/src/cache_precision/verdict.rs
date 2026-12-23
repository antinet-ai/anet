//! What all records together say (specs/0173, KVC-14 and KVC-15): the
//! tasks of every model pooled, with an interval from a bootstrap that
//! draws whole documents within each model.

use super::items::Task;
use super::limits::LimitCheck;
use super::seeded::SeededNumbers;
use super::tasks::DocumentResult;
use super::{RECORD_SUFFIX, Record};
use crate::{CoverageError, io_error};
use serde::Serialize;
use std::fmt::Write as _;
use std::path::Path;

const DRAWS: usize = 10_000;
const BOOTSTRAP_SEED: u64 = 0x0173_0003;
const FEWEST_MODELS_WITH_DOCUMENTS: usize = 3;
const FEWEST_MODELS_THAT_REASON: usize = 2;
const ONE_MODEL_DEFAULT_POINTS: f64 = -5.0;
const ONE_MODEL_CHOICE_POINTS: f64 = -10.0;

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

#[derive(Debug, Serialize)]
struct Verdict {
    default_passes: bool,
    choice_passes: bool,
    /// What has to be measured before either can pass.
    missing: Vec<String>,
    limits: Vec<LimitCheck>,
    tasks: Vec<TaskFigure>,
}

pub(super) fn run(directory: &Path) -> Result<bool, CoverageError> {
    let records = read_records(directory)?;
    let verdict = verdict_of(&records);
    let json = directory.join("verdict.json");
    std::fs::write(&json, serde_json::to_vec_pretty(&verdict)?)
        .map_err(io_error("write", &json))?;
    let page = directory.join("verdict.md");
    std::fs::write(&page, page_of(&verdict)).map_err(io_error("write", &page))?;
    eprintln!("anet-coverage: {}", page.display());
    Ok(verdict.default_passes)
}

fn read_records(directory: &Path) -> Result<Vec<Record>, CoverageError> {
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
            Ok(serde_json::from_slice(&bytes)?)
        })
        .collect()
}

/// The answers of one model to one task, where full precision allows a
/// verdict and both precisions answered every item of the whole test.
fn valid_documents(record: &Record, task: Task) -> Option<&[DocumentResult]> {
    record
        .tasks
        .iter()
        .map(|measured| &measured.figures)
        .find(|result| {
            result.task == task
                && result.settings.documents.is_none()
                && result.is_valid == Some(true)
                && result.is_complete()
        })
        .map(|result| result.documents.as_slice())
}

fn verdict_of(records: &[Record]) -> Verdict {
    let mut limits = Vec::new();
    let mut missing = Vec::new();
    for record in records {
        if record.divergence.is_none() {
            missing.push(format!("the divergence of {}", record.model_file));
        }
        limits.extend(record.limits.iter().map(|limit| LimitCheck {
            name: format!("{}: {}", record.model_file, limit.name),
            ..limit.clone()
        }));
    }
    let both_document_tasks = records
        .iter()
        .filter(|record| {
            [Task::Retrieval, Task::Code]
                .iter()
                .all(|task| valid_documents(record, *task).is_some())
        })
        .count();
    if both_document_tasks < FEWEST_MODELS_WITH_DOCUMENTS {
        missing.push(format!(
            "retrieval and code on {FEWEST_MODELS_WITH_DOCUMENTS} models, of which {both_document_tasks} are valid"
        ));
    }
    let reasoning = records
        .iter()
        .filter(|record| valid_documents(record, Task::Reasoning).is_some())
        .count();
    if reasoning < FEWEST_MODELS_THAT_REASON {
        missing.push(format!(
            "reasoning on {FEWEST_MODELS_THAT_REASON} models, of which {reasoning} are valid"
        ));
    }
    let mut tasks = Vec::new();
    for task in Task::ALL {
        let models: Vec<(&str, &[DocumentResult])> = records
            .iter()
            .filter_map(|record| Some((record.model_file.as_str(), valid_documents(record, task)?)))
            .collect();
        if models.is_empty() {
            continue;
        }
        for (name, documents) in &models {
            let figure = figure_of(task, Some((*name).to_string()), &[*documents]);
            limits.push(points_check(
                format!("{name}: {}", task.name()),
                figure.difference,
                (ONE_MODEL_DEFAULT_POINTS, ONE_MODEL_CHOICE_POINTS),
                |figure, limit| figure >= limit,
            ));
            tasks.push(figure);
        }
        let all: Vec<&[DocumentResult]> = models.iter().map(|(_, documents)| *documents).collect();
        let figure = figure_of(task, None, &all);
        limits.push(points_check(
            format!("all models: {}, lower end of the interval", task.name()),
            figure.lowest,
            pooled_limits(task),
            |figure, limit| figure > limit,
        ));
        tasks.push(figure);
    }
    Verdict {
        default_passes: missing.is_empty() && limits.iter().all(|limit| limit.default_holds),
        choice_passes: missing.is_empty() && limits.iter().all(|limit| limit.choice_holds),
        missing,
        limits,
        tasks,
    }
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

fn page_of(verdict: &Verdict) -> String {
    let passes = |passes: bool| if passes { "passes" } else { "does not pass" };
    let holds = |holds: bool| if holds { "yes" } else { "no" };
    let mut page = String::from("# Eight-bit cache cells: the verdict\n\n");
    let _ = writeln!(
        page,
        "The default limit {}. The choice limit {}.\n",
        passes(verdict.default_passes),
        passes(verdict.choice_passes)
    );
    for missing in &verdict.missing {
        let _ = writeln!(page, "- Still to measure: {missing}.");
    }
    page.push_str("\n| Figure | Measured | Default limit | Holds | Choice limit | Holds |\n|---|---|---|---|---|---|\n");
    for limit in &verdict.limits {
        let choice = limit
            .choice_limit
            .map_or_else(|| "recorded".to_string(), |choice| choice.to_string());
        let _ = writeln!(
            page,
            "| {} | {:.4} | {:.4} | {} | {choice} | {} |",
            limit.name,
            limit.figure,
            limit.default_limit,
            holds(limit.default_holds),
            holds(limit.choice_holds)
        );
    }
    page.push_str("\n| Task | Model | Items | Full precision right | Eight bits right | Difference in points | 95% interval |\n|---|---|---|---|---|---|---|\n");
    for figure in &verdict.tasks {
        let _ = writeln!(
            page,
            "| {} | {} | {} | {:.1}% | {:.1}% | {:+.2} | {:+.2} to {:+.2} |",
            figure.task.name(),
            figure.model.as_deref().unwrap_or("all together"),
            figure.items,
            figure.full_right * 100.0,
            figure.eight_bit_right * 100.0,
            figure.difference,
            figure.lowest,
            figure.highest
        );
    }
    page
}

#[cfg(test)]
mod tests {
    use super::*;

    fn documents(wrong_in_eight_bits: usize) -> Vec<DocumentResult> {
        (0..40)
            .map(|number| DocumentResult {
                tokens: 8_192,
                full: (0..15).map(|item| item < 9).collect(),
                eight_bit: Some(
                    (0..15)
                        .map(|item| item < 9 && !(item == 0 && number < wrong_in_eight_bits))
                        .collect(),
                ),
            })
            .collect()
    }

    #[test]
    fn the_interval_holds_the_difference_and_widens_with_it() {
        let same = documents(0);
        let figure = figure_of(Task::Code, None, &[&same]);
        assert_eq!(
            (figure.lowest, figure.difference, figure.highest),
            (0.0, 0.0, 0.0)
        );
        assert!((figure.full_right - 0.6).abs() < 1e-12);
        // Six of 600 items are lost, one in each of six documents.
        let worse = documents(6);
        let figure = figure_of(Task::Code, None, &[&worse]);
        assert!((figure.difference + 1.0).abs() < 1e-12);
        assert!(figure.lowest < -1.0 && figure.lowest > -2.2, "{figure:?}");
        assert!(figure.highest > -1.0 && figure.highest < 0.0, "{figure:?}");
        assert_eq!(figure, figure_of(Task::Code, None, &[&worse]));
    }

    #[test]
    fn nothing_passes_before_enough_models_were_measured() {
        let verdict = verdict_of(&[]);
        assert!(!verdict.default_passes && !verdict.choice_passes);
        assert_eq!(verdict.missing.len(), 2);
        assert!(page_of(&verdict).contains("The default limit does not pass."));
    }
}
