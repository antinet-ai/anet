//! What a sequence of a model with sliding-window layers still holds after
//! steps that write over other cells (specs/0173, KVC-3 to KVC-5).

use std::num::NonZeroU32;

use crate::errors::SharedStepError;
use crate::llm::{FlashAttention, Model};
use crate::memory::{ContextLayout, WindowCells};
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::{window_and_recurrent_model, window_model};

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

/// A context that can take back `DRAFTS` tokens where the model has a
/// recurrent state.
fn context(model: &Model, cells: u32, sequences: u32) -> SharedStepContext<'_> {
    SharedStepContext::with_rollback(
        model,
        cells,
        NonZeroU32::new(sequences).expect("at least one sequence"),
        DRAFTS,
    )
    .expect("the context is made")
}

fn largest_difference(one: &[f32], other: &[f32]) -> f32 {
    one.iter()
        .zip(other)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0, f32::max)
}

const DRAFTS: u32 = 8;
const MICRO_BATCH: u32 = 512;
const CONVERSATION_TOKENS: u32 = 1600;

/// The logits after every token of `sequence`'s conversation, read alone in
/// steps of `step_tokens`, by a context that keeps every cell of the window
/// layers.
fn expected_logits(model: &Model, sequence: u32, step_tokens: u32) -> Vec<Vec<f32>> {
    let layout = ContextLayout {
        window_cells: WindowCells::WholeContext,
        ..ContextLayout::chat(CONVERSATION_TOKENS, NonZeroU32::MIN, FlashAttention::On)
    };
    let alone = SharedStepContext::with_layout(model, &layout, 0, FlashAttention::On)
        .expect("the context is made");
    logits_of_conversation(alone, sequence, step_tokens)
}

fn logits_of_conversation(
    mut alone: SharedStepContext<'_>,
    sequence: u32,
    step_tokens: u32,
) -> Vec<Vec<f32>> {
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
    most_tokens: u32,
    count: u32,
    /// Only a sequence alone in its step drafts, as beside recurrent
    /// layers (KVC-4), and every other step holds one sequence.
    drafts_alone: bool,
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
    for step in 0..steps.count {
        let mut planned: Vec<(u32, u32, u32, bool)> = Vec::new();
        let mut tokens_left = steps.most_tokens;
        let in_this_step = if steps.drafts_alone && step % 2 == 1 {
            let one = choices.below(steps.sequences);
            one..one + 1
        } else {
            0..steps.sequences
        };
        let drafts = if steps.drafts_alone && in_this_step.len() > 1 {
            0
        } else {
            DRAFTS
        };
        for sequence in in_this_step.clone() {
            let position = positions[sequence as usize];
            if position >= prompt_ends[sequence as usize] {
                planned.push((sequence, position, 1 + drafts, true));
                tokens_left -= 1 + drafts;
            }
        }
        for sequence in in_this_step {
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
                let kept = 1 + choices.below(drafts + 1);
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
            if next == 0 || next + 1 + DRAFTS > CONVERSATION_TOKENS {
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
            most_tokens: 700,
            count: 400,
            drafts_alone: false,
        };
        let outcome = largest_error_beside_others(&model, &steps, &expected);
        assert!(outcome.cuts > 100, "{outcome:?}");
        assert!(outcome.largest_difference < ROUNDING, "{outcome:?}");
    }
}

/// KVC-4: in steps of one micro-batch no cut loses a cell, although the
/// conversations are together many times longer than what the window layers
/// hold.
#[test]
fn steps_of_one_micro_batch_can_always_be_cut() {
    let model = window_model();
    let expected = expected_for_each(&model, 4);
    for sequences in [2, 4] {
        let steps = Steps {
            sequences,
            most_tokens: MICRO_BATCH,
            count: 600,
            drafts_alone: false,
        };
        let outcome = largest_error_beside_others(&model, &steps, &expected);
        println!("{sequences} sequences: {outcome:?}");
        assert!(outcome.cuts > 100, "{outcome:?}");
        assert_eq!(outcome.denied_cuts, 0, "{outcome:?}");
        assert!(outcome.largest_difference < ROUNDING, "{outcome:?}");
    }
}

#[test]
fn a_model_with_recurrent_layers_too_is_cut_where_one_sequence_is_alone() {
    let model = window_and_recurrent_model();
    let expected = expected_for_each(&model, 2);
    let steps = Steps {
        sequences: 2,
        most_tokens: MICRO_BATCH,
        count: 1200,
        drafts_alone: true,
    };
    let outcome = largest_error_beside_others(&model, &steps, &expected);
    println!("{outcome:?}");
    assert!(outcome.cuts > 100, "{outcome:?}");
    assert_eq!(outcome.denied_cuts, 0, "{outcome:?}");
    assert!(outcome.largest_difference < ROUNDING, "{outcome:?}");
}

/// KVC-3: over a text twelve windows long, the window alone gives the
/// logits of the whole context within what the size of an answer's step,
/// against a prompt's, changes.
#[test]
fn the_window_alone_gives_the_logits_of_the_whole_context() {
    let largest = |one: &[Vec<f32>], other: &[Vec<f32>]| {
        one.iter()
            .zip(other)
            .map(|(one, other)| largest_difference(one, other))
            .fold(0.0f32, f32::max)
    };
    for model in [window_model(), window_and_recurrent_model()] {
        let whole_context = expected_logits(&model, 0, 512);
        let whole_context_in_small_steps = expected_logits(&model, 0, 1 + DRAFTS);
        let window_only =
            logits_of_conversation(context(&model, CONVERSATION_TOKENS, 1), 0, MICRO_BATCH);
        assert_eq!(window_only.len(), CONVERSATION_TOKENS as usize);
        let from_the_window = largest(&window_only, &whole_context);
        let from_the_step_size = largest(&whole_context_in_small_steps, &whole_context);
        println!(
            "{}: {from_the_window} from the window, {from_the_step_size} from the step size",
            model.shape().architecture
        );
        assert!(from_the_window <= from_the_step_size);
        assert!(from_the_step_size < ROUNDING);
    }
}

/// A step the runtime cannot place leaves every cell as it was, those of
/// its first micro-batch included.
#[test]
fn a_step_that_finds_no_room_changes_no_cell() {
    const CELLS: u32 = 2048;
    const HELD: u32 = 1400;
    let model = window_model();
    let mut context = context(&model, CELLS, 1);
    let read = |context: &mut SharedStepContext<'_>, first_position, count| {
        context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position,
                tokens: &tokens(0, first_position, count),
                logits: LogitsWanted::AfterLastToken,
            }])
            .map(|rows| context.logits(rows[0][0]).to_vec())
    };
    read(&mut context, 0, HELD).expect("the conversation fits");
    let before = context.save_sequence(0).expect("the state is saved");
    let refused = read(&mut context, HELD, CELLS - HELD + 1);
    assert!(
        matches!(refused, Err(SharedStepError::Decode(_))),
        "{refused:?}"
    );
    let after = context.save_sequence(0).expect("the state is saved");
    assert!(before == after, "a cell changed");
    read(&mut context, HELD, 1).expect("the conversation goes on");
}

/// A stored state holds the window before its end, and goes on from there
/// in a context whose cells other sequences have used since.
#[test]
fn a_restored_sequence_goes_on_from_its_end() {
    const STORED: u32 = 900;
    for model in [window_model(), window_and_recurrent_model()] {
        let expected = expected_for_each(&model, 2);
        let mut context = context(&model, 4096, 2);
        let read = |context: &mut SharedStepContext<'_>, sequence, first_position, count| {
            let rows = context
                .run_step(&[StepEntry {
                    sequence,
                    first_position,
                    tokens: &tokens(sequence, first_position, count),
                    logits: LogitsWanted::AfterEveryToken,
                }])
                .expect("the tokens are read");
            rows[0]
                .iter()
                .zip(&expected[sequence as usize][first_position as usize..])
                .map(|(row, expected)| largest_difference(context.logits(*row), expected))
                .fold(0.0f32, f32::max)
        };
        read(&mut context, 0, 0, STORED);
        let stored = context.save_sequence(0).expect("the state is saved");
        context.remove_from(0, 0).expect("the sequence is emptied");
        read(&mut context, 1, 0, 700);
        context
            .restore_sequence(&stored, 0)
            .expect("the state is restored");
        assert!(context.can_continue_at(0, STORED).expect("asked"));
        assert!(!context.can_continue_at(0, STORED - 2).expect("asked"));
        let after_the_restore = read(&mut context, 0, STORED, 400);
        let beside_it = read(&mut context, 1, 700, 400);
        println!(
            "{}: {after_the_restore} after the restore, {beside_it} beside it",
            model.shape().architecture
        );
        assert!(after_the_restore < ROUNDING);
        assert!(beside_it < ROUNDING);
    }
}
