//! What the engine computes for one text when it is driven in different
//! ways, compared score by score (specs/0192, FAM-7 and FAM-8).

use anet_explain::errors::{InitWorkerError, SharedStepError};
use anet_explain::llm::Model;
use anet_explain::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use std::num::NonZeroU32;

/// The largest normalised squared error between two ways of computing the
/// same scores, as the runtime's own test has it (FAM-8).
pub const BOUND: f64 = 1.0e-4;

/// The tokens of the text every comparison reads.
pub const TEXT_TOKENS: u32 = 96;
pub const CONTEXT_CELLS: u32 = 512;
/// Step sizes that are neither one micro-batch nor a divisor of the text.
const STEP_SIZES: [u32; 2] = [1, 7];
/// Tokens read past a place and taken back again.
pub const CUT_TOKENS: u32 = 3;
const FIRST_TEXT_TOKEN: u32 = 260;
const TEXT_TOKEN_KINDS: u32 = 90;

#[derive(Debug, thiserror::Error)]
pub enum CompareError {
    #[error("no context was made: {0}")]
    Context(#[from] InitWorkerError),
    #[error("a step failed: {0}")]
    Step(#[from] SharedStepError),
}

/// Token `position` of the text of `sequence`: a letter, another for each
/// sequence.
fn token_at(sequence: u32, position: u32) -> i32 {
    let mixed = (sequence * 7919 + position + 1).wrapping_mul(2_654_435_761) >> 8;
    (FIRST_TEXT_TOKEN + mixed % TEXT_TOKEN_KINDS) as i32
}

fn text(sequence: u32, first_position: u32, count: u32) -> Vec<i32> {
    (first_position..first_position + count)
        .map(|position| token_at(sequence, position))
        .collect()
}

/// The sum of the squared differences over the sum of the squares of what
/// was expected.
pub fn normalised_squared_error(expected: &[Vec<f32>], found: &[Vec<f32>]) -> f64 {
    assert_eq!(expected.len(), found.len(), "as many rows of scores");
    let (mut difference, mut size) = (0.0f64, 0.0f64);
    for (expected, found) in expected.iter().zip(found) {
        assert_eq!(expected.len(), found.len(), "as many scores in a row");
        for (expected, found) in expected.iter().zip(found) {
            let (expected, found) = (f64::from(*expected), f64::from(*found));
            difference += (expected - found) * (expected - found);
            size += expected * expected;
        }
    }
    difference / size
}

fn context(model: &Model, sequences: u32) -> Result<SharedStepContext<'_>, CompareError> {
    let sequences = NonZeroU32::new(sequences).expect("at least one sequence");
    Ok(SharedStepContext::new(model, CONTEXT_CELLS, sequences)?)
}

/// Reads the text of `sequence` from `first_position` for `count` tokens in
/// steps of `step_tokens`, and returns the scores after every token.
fn read(
    context: &mut SharedStepContext<'_>,
    sequence: u32,
    first_position: u32,
    count: u32,
    step_tokens: u32,
) -> Result<Vec<Vec<f32>>, CompareError> {
    let mut rows = Vec::with_capacity(count as usize);
    let mut position = first_position;
    let end = first_position + count;
    while position < end {
        let tokens = text(sequence, position, step_tokens.min(end - position));
        let step = context.run_step(&[StepEntry {
            sequence,
            first_position: position,
            tokens: &tokens,
            logits: LogitsWanted::AfterEveryToken,
        }])?;
        rows.extend(step[0].iter().map(|row| context.logits(*row).to_vec()));
        position += tokens.len() as u32;
    }
    Ok(rows)
}

/// The scores after every token of the text, read in one step.
pub fn read_at_once(model: &Model) -> Result<Vec<Vec<f32>>, CompareError> {
    read(&mut context(model, 1)?, 0, 0, TEXT_TOKENS, TEXT_TOKENS)
}

/// One way of driving the engine and how far its scores are from those of
/// the text read at once.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub way: String,
    pub error: f64,
}

/// The text read in steps, continued from a saved state, and beside another
/// request, each against `at_once`.
pub fn ways_of_reading(
    model: &Model,
    at_once: &[Vec<f32>],
) -> Result<Vec<Comparison>, CompareError> {
    let mut comparisons = Vec::new();
    for step_tokens in STEP_SIZES {
        let rows = read(&mut context(model, 1)?, 0, 0, TEXT_TOKENS, step_tokens)?;
        comparisons.push(Comparison {
            way: format!("in steps of {step_tokens}"),
            error: normalised_squared_error(at_once, &rows),
        });
    }

    // A conversation continued: its first half is read by one context,
    // saved, and put into another that reads the rest.
    let half = TEXT_TOKENS / 2;
    let mut first = context(model, 1)?;
    read(&mut first, 0, 0, half, half)?;
    let saved = first.save_sequence(0)?;
    drop(first);
    let mut second = context(model, 1)?;
    second.restore_sequence(&saved, 0)?;
    let rest = read(&mut second, 0, half, TEXT_TOKENS - half, TEXT_TOKENS - half)?;
    comparisons.push(Comparison {
        way: "continued from a saved state".to_string(),
        error: normalised_squared_error(&at_once[half as usize..], &rest),
    });

    // A request beside another: both texts advance in the same steps, while
    // a third sequence that came first holds a text of its own, so that the
    // step does not begin with the first sequence.
    let mut shared = context(model, 3)?;
    read(&mut shared, 0, 0, TEXT_TOKENS / 4, TEXT_TOKENS / 4)?;
    let mut beside = Vec::with_capacity(TEXT_TOKENS as usize);
    let step_tokens = STEP_SIZES[1];
    let mut position = 0;
    while position < TEXT_TOKENS {
        let count = step_tokens.min(TEXT_TOKENS - position);
        let (own, other) = (text(0, position, count), text(1, position, count));
        let entry = |sequence, tokens| StepEntry {
            sequence,
            first_position: position,
            tokens,
            logits: LogitsWanted::AfterEveryToken,
        };
        let step = shared.run_step(&[entry(1, &own), entry(2, &other)])?;
        beside.extend(step[0].iter().map(|row| shared.logits(*row).to_vec()));
        position += count;
    }
    comparisons.push(Comparison {
        way: "beside another request".to_string(),
        error: normalised_squared_error(at_once, &beside),
    });
    Ok(comparisons)
}

/// What a cut of the last tokens did.
#[derive(Debug, Clone, PartialEq)]
pub enum Cut {
    /// The runtime took the tokens out, and the text read on from there is
    /// this far from the text read without them.
    Made(f64),
    /// The runtime refused to take the tokens out.
    Refused,
}

/// Reads half the text and [`CUT_TOKENS`] tokens of another text after it,
/// takes those out again, and reads the rest of the text. A context that
/// keeps `kept_states` earlier states is asked, where the model has such a
/// state.
pub fn read_after_a_cut(
    model: &Model,
    at_once: &[Vec<f32>],
    kept_states: u32,
) -> Result<Cut, CompareError> {
    let half = TEXT_TOKENS / 2;
    let mut cut = SharedStepContext::for_cut_comparison(model, CONTEXT_CELLS, kept_states)?;
    // The last token of the half is read with the tokens that are taken
    // back, as a drafted answer is.
    read(&mut cut, 0, 0, half - 1, half - 1)?;
    let mut tokens = text(0, half - 1, 1);
    tokens.extend(text(1, half, CUT_TOKENS));
    cut.run_step(&[StepEntry {
        sequence: 0,
        first_position: half - 1,
        tokens: &tokens,
        logits: LogitsWanted::AfterEveryToken,
    }])?;
    match cut.remove_from(0, half) {
        Ok(()) => {}
        Err(SharedStepError::CannotCutSequence { .. }) => return Ok(Cut::Refused),
        Err(error) => return Err(error.into()),
    }
    let rest = read(&mut cut, 0, half, TEXT_TOKENS - half, 1)?;
    Ok(Cut::Made(normalised_squared_error(
        &at_once[half as usize..],
        &rest,
    )))
}
