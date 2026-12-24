//! The figures of a task: how many items each precision answered right, and
//! the interval of the difference from a bootstrap that draws whole
//! documents within each model.

use crate::cache_precision::documents::first_documents;
use crate::cache_precision::items::Task;
use crate::cache_precision::seeded::SeededNumbers;
use crate::cache_precision::tasks::DocumentResult;
use serde::Serialize;

const DRAWS: usize = 10_000;
const BOOTSTRAP_SEED: u64 = 0x0173_0003;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(super) struct TaskFigure {
    pub(super) task: Task,
    /// One model, or all of them together.
    pub(super) model: Option<String>,
    pub(super) items: usize,
    pub(super) full_right: f64,
    pub(super) eight_bit_right: f64,
    /// Answers that broke the model's own format, which count as wrong.
    pub(super) full_unreadable: usize,
    pub(super) eight_bit_unreadable: usize,
    /// Eight-bit minus full precision, in points.
    pub(super) difference: f64,
    pub(super) lowest: f64,
    pub(super) highest: f64,
}

/// How many answers to the first items changed between right and wrong, and
/// not which way, with the size the task has to have for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(super) struct ChangedAnswers {
    pub(super) task: Task,
    pub(super) changed: usize,
    pub(super) answers: usize,
    /// Documents or problems of each model.
    pub(super) documents_needed: usize,
}

/// The documents every test has, once both precisions have answered them.
pub(super) fn first_answers(task: Task, documents: &[DocumentResult]) -> Option<&[DocumentResult]> {
    documents
        .get(..first_documents(task))
        .filter(|first| first.iter().all(|document| document.eight_bit.is_some()))
}

/// The answers in a hundred that may change before items are added.
fn expected_changes(task: Task) -> usize {
    match task {
        Task::Retrieval | Task::Code => 5,
        Task::Reasoning => 15,
    }
}

impl ChangedAnswers {
    pub(super) fn of(task: Task, models: &[&[DocumentResult]]) -> Self {
        let (mut changed, mut answers) = (0, 0);
        for document in models
            .iter()
            .filter_map(|documents| first_answers(task, documents))
            .flatten()
        {
            answers += document.full.len();
            changed += document
                .full
                .iter()
                .zip(document.eight_bit.iter().flatten())
                .filter(|(full, eight_bit)| full != eight_bit)
                .count();
        }
        let first = first_documents(task);
        let documents_needed = if answers == 0 {
            first
        } else {
            (first * changed * 100)
                .div_ceil(expected_changes(task) * answers)
                .max(first)
        };
        Self {
            task,
            changed,
            answers,
            documents_needed,
        }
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

fn total(documents: &[DocumentResult]) -> Counts {
    let mut all = Counts::default();
    for document in documents {
        all.add(Counts::of(document));
    }
    all
}

/// Eight-bit minus full precision, in points.
pub(super) fn difference_of(documents: &[DocumentResult]) -> f64 {
    total(documents).difference()
}

pub(super) fn figure_of(
    task: Task,
    model: Option<String>,
    models: &[&[DocumentResult]],
) -> TaskFigure {
    let counts: Vec<Vec<Counts>> = models
        .iter()
        .map(|documents| documents.iter().map(Counts::of).collect())
        .collect();
    let mut all = Counts::default();
    for documents in models {
        all.add(total(documents));
    }
    let documents = || models.iter().flat_map(|documents| documents.iter());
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
        full_unreadable: documents().map(|document| document.full_unreadable).sum(),
        eight_bit_unreadable: documents()
            .map(|document| document.eight_bit_unreadable)
            .sum(),
        difference: all.difference(),
        lowest: drawn[DRAWS / 40],
        highest: drawn[DRAWS - 1 - DRAWS / 40],
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::answered;
    use super::*;

    #[test]
    fn the_interval_holds_the_difference_and_widens_with_it() {
        let same = answered(40, 15, 0);
        let figure = figure_of(Task::Code, None, &[&same]);
        assert_eq!(
            (figure.lowest, figure.difference, figure.highest),
            (0.0, 0.0, 0.0)
        );
        assert!((figure.full_right - 0.6).abs() < 1e-12);
        // Six of 600 items are lost, one in each of six documents.
        let worse = answered(40, 15, 6);
        let figure = figure_of(Task::Code, None, &[&worse]);
        assert!((figure.difference + 1.0).abs() < 1e-12);
        assert!(figure.lowest < -1.0 && figure.lowest > -2.2, "{figure:?}");
        assert!(figure.highest > -1.0 && figure.highest < 0.0, "{figure:?}");
        assert_eq!(figure, figure_of(Task::Code, None, &[&worse]));
    }
}
