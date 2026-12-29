//! Weights multiplied in tiles, as eight rows or more are, add up to the same
//! bits as the few rows of a cached prefix's continuation (specs/0063, REP-3).
//! Answers show a difference only where two tokens lie close, so this
//! compares the scores themselves.
//!
//! The divisions stay where no other kernel changes: repacked weights take
//! rows in groups of four and a group rounds unlike a single row, so every
//! step but the last is a multiple of four or ends in the text's own last
//! rows, and other kernels start at 48 and 64 rows.

use std::num::NonZeroU32;

use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::test_utils;

const TEXT_TOKENS: u32 = 47;

fn scores_after_steps(model: &Model, steps: &[u32]) -> Vec<f32> {
    assert_eq!(steps.iter().sum::<u32>(), TEXT_TOKENS);
    let sequences = NonZeroU32::new(1).expect("a sequence");
    let mut context = SharedStepContext::new(model, 512, sequences).expect("the context");
    let mut scores = Vec::new();
    let mut read = 0;
    for step in steps {
        let tokens: Vec<i32> = (read..read + step)
            .map(|at| 1_000 + at as i32 * 37)
            .collect();
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: read,
                tokens: &tokens,
                logits: LogitsWanted::AfterLastToken,
            }])
            .expect("the tokens are read");
        scores = context.logits(rows[0][0]).to_vec();
        read += step;
    }
    scores
}

#[test]
fn rows_multiplied_in_tiles_score_as_a_few_rows_do() {
    let model = test_utils::load_test_model();
    let whole = scores_after_steps(&model, &[TEXT_TOKENS]);
    for steps in [
        &[TEXT_TOKENS - 1, 1][..],
        &[20, 27],
        &[40, 7],
        &[4, 8, 32, 3],
    ] {
        let divided = scores_after_steps(&model, steps);
        let different = whole
            .iter()
            .zip(&divided)
            .filter(|(one, other)| one.to_bits() != other.to_bits())
            .count();
        assert_eq!(different, 0, "read in steps of {steps:?}");
    }
}
