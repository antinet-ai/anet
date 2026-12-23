//! What a sequence of a model with sliding-window layers still holds after
//! steps that write over other cells (specs/0173, KVC-3 to KVC-5).

use std::num::NonZeroU32;

use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::window_model;

/// Token `position` of sequence `sequence`: any text token, different for
/// each sequence.
fn token_at(sequence: u32, position: u32) -> i32 {
    let mixed = (sequence * 7919 + position + 1).wrapping_mul(2_654_435_761) >> 8;
    260 + (mixed % 90) as i32
}

fn tokens(sequence: u32, first_position: u32, count: u32) -> Vec<i32> {
    (first_position..first_position + count)
        .map(|position| token_at(sequence, position))
        .collect()
}

fn context(model: &Model, cells: u32, sequences: u32) -> SharedStepContext<'_> {
    SharedStepContext::new(
        model,
        cells,
        NonZeroU32::new(sequences).expect("at least one sequence"),
    )
    .expect("the context is made")
}

fn largest_difference(one: &[f32], other: &[f32]) -> f32 {
    one.iter()
        .zip(other)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0, f32::max)
}

const CONVERSATION_TOKENS: u32 = 1600;

/// The logits after every token of `sequence`'s conversation, read alone in
/// steps of `step_tokens`.
fn expected_logits(model: &Model, sequence: u32, step_tokens: u32) -> Vec<Vec<f32>> {
    let mut alone = context(model, CONVERSATION_TOKENS, 1);
    let mut expected = Vec::new();
    let mut position = 0;
    while position < CONVERSATION_TOKENS {
        let count = step_tokens.min(CONVERSATION_TOKENS - position);
        let read = tokens(sequence, position, count);
        let rows = alone
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: position,
                tokens: &read,
                logits: LogitsWanted::AfterEveryToken,
            }])
            .expect("the tokens are read");
        expected.extend(rows[0].iter().map(|row| alone.logits(*row).to_vec()));
        position += count;
    }
    expected
}

/// Small steps of a fixed generator, so a failure can be run again.
struct Choices(u64);

impl Choices {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(bound)) as u32
    }
}

/// How the steps of [`largest_error_beside_others`] are cut.
struct Steps {
    sequences: u32,
    drafts: u32,
    most_tokens: u32,
    count: u32,
}

#[derive(Default, Debug)]
struct Outcome {
    largest_difference: f32,
    denied_cuts: u32,
    cuts: u32,
}

/// Runs conversations beside each other: those that answer decode a token
/// and drafts of which a random number is cut again, the others read their
/// prompts in what the step has left. Every logit is compared with the
/// conversation read alone.
fn largest_error_beside_others(
    model: &Model,
    steps: &Steps,
    expected: &[Vec<Vec<f32>>],
) -> Outcome {
    let mut shared = context(
        model,
        steps.sequences * CONVERSATION_TOKENS,
        steps.sequences,
    );
    let mut choices = Choices(0x0173);
    let mut positions = vec![0u32; steps.sequences as usize];
    let mut prompt_ends: Vec<u32> = (0..steps.sequences)
        .map(|_| 100 + choices.below(1000))
        .collect();
    let mut outcome = Outcome::default();
    for _ in 0..steps.count {
        let mut planned: Vec<(u32, u32, u32, bool)> = Vec::new();
        let mut tokens_left = steps.most_tokens;
        for sequence in 0..steps.sequences {
            let position = positions[sequence as usize];
            if position >= prompt_ends[sequence as usize] {
                planned.push((sequence, position, 1 + steps.drafts, true));
                tokens_left -= 1 + steps.drafts;
            }
        }
        for sequence in 0..steps.sequences {
            let position = positions[sequence as usize];
            let prompt_end = prompt_ends[sequence as usize];
            if position < prompt_end && tokens_left > 0 {
                let count = tokens_left.min(prompt_end - position);
                planned.push((sequence, position, count, false));
                tokens_left -= count;
            }
        }
        let read: Vec<Vec<i32>> = planned
            .iter()
            .map(|(sequence, position, count, _)| tokens(*sequence, *position, *count))
            .collect();
        let entries: Vec<StepEntry<'_>> = planned
            .iter()
            .zip(&read)
            .map(|((sequence, position, _, _), tokens)| StepEntry {
                sequence: *sequence,
                first_position: *position,
                tokens,
                logits: LogitsWanted::AfterEveryToken,
            })
            .collect();
        let rows = shared.run_step(&entries).expect("the step runs");
        for ((sequence, position, _, _), rows) in planned.iter().zip(&rows) {
            for (row, expected) in rows
                .iter()
                .zip(&expected[*sequence as usize][*position as usize..])
            {
                let difference = largest_difference(shared.logits(*row), expected);
                outcome.largest_difference = outcome.largest_difference.max(difference);
            }
        }
        for (sequence, position, count, answers) in planned {
            let mut next = position + count;
            if answers {
                let kept = 1 + choices.below(steps.drafts + 1);
                if kept < count {
                    next = position + kept;
                    shared
                        .remove_from(sequence, next)
                        .expect("the drafts are cut");
                    outcome.cuts += 1;
                    if !shared.can_continue_at(sequence, next).expect("asked") {
                        outcome.denied_cuts += 1;
                        next = 0;
                    }
                }
            }
            if next == 0 || next + 1 + steps.drafts > CONVERSATION_TOKENS {
                shared
                    .remove_from(sequence, 0)
                    .expect("the sequence is emptied");
                next = 0;
                prompt_ends[sequence as usize] = 100 + choices.below(1000);
            }
            positions[sequence as usize] = next;
        }
    }
    outcome
}

/// The activation of these models is looked up in a half-precision table,
/// which turns a last-bit difference between step sizes into one of up to
/// 0.03 in the logits. A lost cell shows as ten times that and more.
const ROUNDING: f32 = 0.1;

fn expected_for_each(model: &Model, sequences: u32) -> Vec<Vec<Vec<f32>>> {
    (0..sequences)
        .map(|sequence| expected_logits(model, sequence, 512))
        .collect()
}

#[test]
fn a_step_of_several_micro_batches_keeps_every_cell_in_the_window() {
    let model = window_model();
    let expected = expected_for_each(&model, 4);
    for sequences in [2, 4] {
        let steps = Steps {
            sequences,
            drafts: 8,
            most_tokens: 700,
            count: 400,
        };
        let outcome = largest_error_beside_others(&model, &steps, &expected);
        println!("PROBE {sequences} {outcome:?}");
        assert!(outcome.cuts > 100, "{outcome:?}");
        assert!(outcome.largest_difference < ROUNDING, "{outcome:?}");
    }
}
