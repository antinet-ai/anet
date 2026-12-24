//! The documents and the questions about them (specs/0173, Measurement B),
//! made from the texts and a seed, the same for the same model, texts and
//! settings.

use super::items::{Document, Task};
use super::seeded::SeededNumbers;
use super::settings::TaskSettings;
use super::texts::{TextFile, Texts, askable, share_of, shuffled};
use super::{code, reasoning, retrieval};
use crate::CoverageError;
use crate::speed::site_error;
use anet_explain::shared_steps::SharedStepContext;

/// Chosen after the trials of before 2026-12-24 had asked the documents of
/// an earlier seed.
pub(super) const TEST_SEED: u64 = 0x0173_0005;
/// A trial asks about documents of its own, since the settings of the test
/// are chosen from it.
const TRIAL_SEED: u64 = 0x0173_0004;
pub(super) const QUESTIONS_OF_A_DOCUMENT: usize = 24;
const TEST_LENGTHS: [(usize, u32); 3] = [(8, 8_192), (4, 16_384), (3, 32_768)];
pub(super) const TEST_DOCUMENTS: usize = TEST_LENGTHS[0].0 + TEST_LENGTHS[1].0 + TEST_LENGTHS[2].0;
/// The lengths of the documents added to the test, over and over.
const ADDED_LENGTHS: [u32; 4] = [8_192, 16_384, 8_192, 32_768];
const TRIAL_LENGTHS: [u32; 3] = [8_192, 16_384, 32_768];
pub(super) const TEST_PROBLEMS: usize = 300;
const TRIAL_PROBLEMS: usize = 40;
const TRIES_FOR_A_SOURCE: u64 = 200;
/// The part of a document that stays prose however many facts it holds.
const LEAST_PROSE: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Run {
    /// At full precision alone, to choose the settings.
    Trial,
    /// Over so many documents or problems.
    Test { documents: usize },
}

impl Run {
    fn seed(self) -> u64 {
        match self {
            Self::Trial => TRIAL_SEED,
            Self::Test { .. } => TEST_SEED,
        }
    }
}

/// How many documents or problems the test has before any are added.
pub(super) fn first_documents(task: Task) -> usize {
    match task {
        Task::Retrieval | Task::Code => TEST_DOCUMENTS,
        Task::Reasoning => TEST_PROBLEMS,
    }
}

/// The documents of a task with their lengths in tokens, the same for the
/// same model, texts and settings.
pub(super) fn documents_of(
    reader: &SharedStepContext<'_>,
    texts: &Texts,
    task: Task,
    settings: TaskSettings,
    run: Run,
) -> Result<Vec<(u32, Document)>, CoverageError> {
    let seed_of = |number| seed_of(run.seed(), task, number);
    if task == Task::Reasoning {
        let count = match run {
            Run::Trial => TRIAL_PROBLEMS,
            Run::Test { documents } => documents,
        };
        return Ok((0..count)
            .map(|number| {
                let mut numbers = SeededNumbers::new(seed_of(number));
                (
                    0,
                    reasoning::problem(number, settings.difficulty, &mut numbers),
                )
            })
            .collect());
    }
    let lengths = lengths_of(run);
    let mut documents = Vec::with_capacity(lengths.len());
    let prose = askable(texts.prose.iter());
    let mut code = askable(share_of(&texts.code, run == Run::Trial));
    for (number, tokens) in lengths.into_iter().enumerate() {
        let first_item = number * QUESTIONS_OF_A_DOCUMENT;
        let document = match task {
            Task::Retrieval => {
                let mut numbers = SeededNumbers::new(seed_of(number));
                let facts = retrieval::write_facts(
                    first_item,
                    QUESTIONS_OF_A_DOCUMENT,
                    settings.difficulty,
                    &mut numbers,
                );
                let around = prose_tokens(tokens, token_count(reader, &facts.text())?);
                let (prose, _) = text_of(reader, &prose, around, seed_of(number))?;
                if prose.trim().is_empty() {
                    return Err(site_error("documents", "no prose is left to hide facts in"));
                }
                facts.hidden_in(&prose, &mut numbers)
            }
            Task::Code => code_document(reader, &mut code, tokens, first_item, seed_of(number))?,
            Task::Reasoning => return Err(site_error("documents", "a problem has no document")),
        };
        let tokens = token_count(reader, &document.text)?;
        documents.push((tokens, document));
    }
    Ok(documents)
}

fn seed_of(seed: u64, task: Task, number: usize) -> u64 {
    seed ^ ((number as u64 + 1) << 32) ^ ((task as u64) << 24)
}

/// The prose of a document of `tokens` tokens that holds facts of
/// `fact_tokens`.
fn prose_tokens(tokens: u32, fact_tokens: u32) -> u32 {
    tokens.saturating_sub(fact_tokens).max(tokens / LEAST_PROSE)
}

/// The lengths of a run's documents in tokens, in order.
fn lengths_of(run: Run) -> Vec<u32> {
    match run {
        Run::Trial => TRIAL_LENGTHS.into(),
        Run::Test { documents } => TEST_LENGTHS
            .iter()
            .flat_map(|(count, tokens)| std::iter::repeat_n(*tokens, *count))
            .chain(ADDED_LENGTHS.into_iter().cycle())
            .take(documents)
            .collect(),
    }
}

/// The seed of a further choice of files, in bits that tell neither a trial
/// from the test nor one document from another.
fn seed_of_attempt(seed: u64, attempt: u64) -> u64 {
    seed ^ (attempt << 16)
}

/// A bundle of source files that holds enough of every kind of question;
/// where the first choice of files does not, the next is tried. Its files
/// are taken out of `files`, so no other bundle can ask the same questions.
fn code_document(
    reader: &SharedStepContext<'_>,
    files: &mut Vec<&TextFile>,
    tokens: u32,
    first_item: usize,
    seed: u64,
) -> Result<Document, CoverageError> {
    for attempt in 0..TRIES_FOR_A_SOURCE {
        let seed = seed_of_attempt(seed, attempt);
        let (source, read) = text_of(reader, files, tokens, seed)?;
        let mut numbers = SeededNumbers::new(seed);
        if let Some(document) =
            code::ask_about(&source, first_item, QUESTIONS_OF_A_DOCUMENT, &mut numbers)
        {
            files.retain(|file| !read.contains(&file.name.as_str()));
            return Ok(document);
        }
    }
    Err(site_error(
        "documents",
        "no choice of source files held enough questions",
    ))
}

fn token_count(reader: &SharedStepContext<'_>, text: &str) -> Result<u32, CoverageError> {
    let tokens = reader
        .tokens_of_text(text)
        .map_err(|error| site_error("read a text", error))?;
    u32::try_from(tokens.len()).map_err(|error| site_error("read a text", error))
}

/// Whole lines of files in a seeded order, up to `tokens` tokens, and the
/// names of these files.
fn text_of<'texts>(
    reader: &SharedStepContext<'_>,
    files: &[&'texts TextFile],
    tokens: u32,
    seed: u64,
) -> Result<(String, Vec<&'texts str>), CoverageError> {
    let mut text = String::new();
    let mut read = 0;
    let mut names = Vec::new();
    for file in shuffled(files.iter().copied(), seed) {
        names.push(file.name.as_str());
        for part in file.text.split_inclusive("\n\n") {
            let part_tokens = token_count(reader, part)?;
            if read + part_tokens > tokens {
                return Ok((text, names));
            }
            text.push_str(part);
            read += part_tokens;
        }
        text.push_str("\n\n");
    }
    Err(CoverageError::Usage(format!(
        "the texts hold less than {tokens} tokens"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn no_two_documents_are_made_from_one_seed() {
        let mut seeds = HashSet::new();
        for run_seed in [TEST_SEED, TRIAL_SEED] {
            for task in Task::ALL {
                for number in 0..2 * TEST_PROBLEMS {
                    for attempt in 0..TRIES_FOR_A_SOURCE {
                        let seed = seed_of_attempt(seed_of(run_seed, task, number), attempt);
                        assert!(seeds.insert(seed), "{run_seed} {task:?} {number} {attempt}");
                    }
                }
            }
        }
    }

    #[test]
    fn added_documents_leave_the_first_ones_as_they_are() {
        let first = lengths_of(Run::Test {
            documents: TEST_DOCUMENTS,
        });
        let more = lengths_of(Run::Test {
            documents: TEST_DOCUMENTS + 5,
        });
        assert_eq!(first.len(), 15);
        assert_eq!(first.iter().filter(|tokens| **tokens == 32_768).count(), 3);
        assert_eq!(more[..TEST_DOCUMENTS], first);
        assert_eq!(
            more[TEST_DOCUMENTS..],
            [8_192, 16_384, 8_192, 32_768, 8_192]
        );
        assert_eq!(lengths_of(Run::Trial), [8_192, 16_384, 32_768]);
    }

    #[test]
    fn facts_take_the_place_of_prose_until_a_quarter_is_left() {
        assert_eq!(prose_tokens(32_768, 5_100), 27_668);
        assert_eq!(prose_tokens(8_192, 5_100), 3_092);
        assert_eq!(prose_tokens(8_192, 15_300), 2_048);
    }
}
