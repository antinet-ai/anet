//! What a model with sliding-window layers holds after a state was saved
//! and restored (specs/0176, RDO-1): the same cells, the same scores with
//! one thread, and with several no more than rounding apart.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use anet_lm::context::session::SeqState;

use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::{
    window_and_expert_model, window_and_recurrent_model, window_model, SMALL_WINDOW,
};
use crate::stored_state_layout::{hold_the_same, layout_of, u32_at, CellTable};
use crate::test_utils::test_thread_count;

const SEQUENCE: u32 = 0;
const NEIGHBOUR: u32 = 1;
const NEIGHBOUR_TOKENS: u32 = 300;
const CONTEXT_CELLS: u32 = 4096;

/// Neither this text nor the tokens read after it write over a cell of the
/// window layers, which hold 768.
const FITTING_TEXT: u32 = 640;
const LONGER_TEXT: u32 = 900;
const TOKENS_AFTER_THE_TEXT: u32 = 16;
const TOKENS_AFTER_THE_SAVE_POINT: u32 = 41;

/// Straight reads of a text that lie further apart say nothing about a
/// restore; experts can be chosen differently by rounding alone.
const WIDEST_ROUNDING: f32 = 0.1;
const TEXTS_TRIED: u32 = 6;

type Scores = Vec<Vec<f32>>;

fn small_models() -> [std::sync::Arc<Model>; 3] {
    [
        window_model(),
        window_and_recurrent_model(),
        window_and_expert_model(),
    ]
}

fn tokens(text: u32, from: u32, to: u32) -> Vec<i32> {
    (from..to)
        .map(|position| {
            let mixed = (text * 7919 + position + 1).wrapping_mul(2_654_435_761) >> 8;
            260 + (mixed % 90) as i32
        })
        .collect()
}

fn context(model: &Model, threads: i32) -> SharedStepContext<'_> {
    let sequences = NonZeroU32::new(2).expect("two sequences");
    let context = SharedStepContext::new(model, CONTEXT_CELLS, sequences).expect("the context");
    // SAFETY: the context is alive and no step runs.
    unsafe { anet_lm_sys::lm_set_n_threads(context.raw(), threads, threads) };
    context
}

fn read(
    context: &mut SharedStepContext<'_>,
    sequence: u32,
    text: u32,
    from: u32,
    to: u32,
) -> Vec<f32> {
    let rows = context
        .run_step(&[StepEntry {
            sequence,
            first_position: from,
            tokens: &tokens(text, from, to),
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the tokens are read");
    let scores = context.logits(rows[0][0]).to_vec();
    assert!(scores.iter().all(|score| score.is_finite()));
    scores
}

/// The scores after each of the tokens that follow the text.
fn go_on(context: &mut SharedStepContext<'_>, text: u32, end: u32) -> Scores {
    (end..end + TOKENS_AFTER_THE_TEXT)
        .map(|position| read(context, SEQUENCE, text, position, position + 1))
        .collect()
}

fn largest_difference(one: &Scores, other: &Scores) -> f32 {
    one.iter()
        .zip(other)
        .flat_map(|(one, other)| one.iter().zip(other))
        .map(|(one, other)| (one - other).abs())
        .fold(0.0, f32::max)
}

fn state_of(context: &SharedStepContext<'_>, sequence: u32) -> Vec<u8> {
    let sequence = sequence as i32;
    // SAFETY: the buffer is as large as the runtime says the state is.
    unsafe {
        let size = anet_lm_sys::lm_state_seq_get_size_ext(context.raw(), sequence, 0);
        let mut bytes = vec![0; size];
        let written = anet_lm_sys::lm_state_seq_get_data_ext(
            context.raw(),
            bytes.as_mut_ptr(),
            size,
            sequence,
            0,
        );
        assert_eq!(written, size);
        bytes
    }
}

fn put_state(context: &mut SharedStepContext<'_>, bytes: &[u8]) {
    // SAFETY: the runtime reads no more than the bytes it is given.
    let read = unsafe {
        anet_lm_sys::lm_state_seq_set_data_ext(
            context.raw(),
            bytes.as_ptr(),
            bytes.len(),
            SEQUENCE as i32,
            0,
        )
    };
    assert_eq!(read, bytes.len(), "the runtime takes the state");
}

/// Whether a state of `end` positions holds each of them once in the
/// layers that attend to the whole context, and each that the next token
/// attends to once in the window layers.
fn holds_every_position_once(state: &[u8], window_tokens: u32, end: u32) -> bool {
    let layout = layout_of(state);
    let positions = |table: &CellTable| -> Vec<u32> {
        table
            .positions
            .iter()
            .map(|offset| u32_at(state, *offset))
            .collect()
    };
    let whole = positions(&layout.whole);
    let window = positions(&layout.window);
    let in_window: BTreeSet<u32> = window.iter().copied().collect();
    let first_attended = end - (window_tokens - 1);
    whole.len() == end as usize
        && whole.iter().copied().collect::<BTreeSet<u32>>() == (0..end).collect()
        && window.len() == in_window.len()
        && in_window.iter().all(|position| *position < end)
        && (first_attended..end).all(|position| in_window.contains(&position))
}

/// The state of `text` read up to `end`, and one that read on, with the
/// save point taken at `end`.
struct Saved {
    state: Vec<u8>,
    past_the_end: SeqState,
    save_point: SeqState,
}

fn saved(model: &Model, threads: i32, text: u32, end: u32) -> Saved {
    let mut context = context(model, threads);
    read(&mut context, SEQUENCE, text, 0, end);
    let state = state_of(&context, SEQUENCE);
    let mut save_point = SeqState::empty();
    context
        .save_rewind_point_into(SEQUENCE, &mut save_point)
        .expect("the save point is taken");
    read(
        &mut context,
        SEQUENCE,
        text,
        end,
        end + TOKENS_AFTER_THE_SAVE_POINT,
    );
    Saved {
        state,
        past_the_end: context.save_sequence(SEQUENCE).expect("the state is saved"),
        save_point,
    }
}

fn put_back_and_cut(context: &mut SharedStepContext<'_>, saved: &Saved, end: u32) {
    context
        .restore_sequence(&saved.past_the_end, SEQUENCE)
        .expect("the state is restored");
    context
        .restore_sequence(&saved.save_point, SEQUENCE)
        .expect("the save point is put over it");
    context
        .remove_from(SEQUENCE, end)
        .expect("the positions after the save point are removed");
    assert!(context.can_continue_at(SEQUENCE, end).expect("asked"));
}

#[test]
fn a_restored_state_and_a_save_point_hold_the_saved_cells() {
    for model in small_models() {
        for end in [FITTING_TEXT, LONGER_TEXT] {
            assert_the_saved_cells_come_back(&model, end);
        }
    }
}

pub(crate) fn assert_the_saved_cells_come_back(model: &Model, end: u32) {
    let saved = saved(model, 1, 0, end);
    assert!(holds_every_position_once(
        &saved.state,
        model.shape().window_tokens(),
        end
    ));
    for beside_a_neighbour in [false, true] {
        let restored = |put_back: &dyn Fn(&mut SharedStepContext<'_>)| {
            let mut context = context(model, 1);
            if beside_a_neighbour {
                read(&mut context, NEIGHBOUR, 1, 0, NEIGHBOUR_TOKENS);
            }
            let neighbour = state_of(&context, NEIGHBOUR);
            put_back(&mut context);
            assert!(
                neighbour == state_of(&context, NEIGHBOUR),
                "a cell of the other sequence changed"
            );
            state_of(&context, SEQUENCE)
        };
        let whole = restored(&|context| put_state(context, &saved.state));
        assert!(hold_the_same(&saved.state, &whole));
        let cut = restored(&|context| put_back_and_cut(context, &saved, end));
        assert!(
            hold_the_same(&saved.state, &cut),
            "{}: the save point at {end}",
            model.shape().architecture
        );
    }
}

/// The scores after `text` was read straight, in one step or token by
/// token.
fn straight(model: &Model, threads: i32, text: u32, end: u32, one_by_one: bool) -> Scores {
    let mut context = context(model, threads);
    if one_by_one {
        for position in 0..end {
            read(&mut context, SEQUENCE, text, position, position + 1);
        }
    } else {
        read(&mut context, SEQUENCE, text, 0, end);
    }
    go_on(&mut context, text, end)
}

/// The furthest that two of five straight reads of a text lie apart.
struct Rounding {
    text: u32,
    bound: f32,
    /// The scores of the reads in one step, by their thread count.
    in_one_step: BTreeMap<i32, Scores>,
}

/// The most threads these tests compute with. More threads than cores wait
/// for each other so long that a test takes hours.
fn most_threads() -> i32 {
    i32::try_from(test_thread_count().get()).expect("a small number of threads")
}

fn rounding_of(model: &Model, text: u32, end: u32) -> Rounding {
    let in_one_step: BTreeMap<i32, Scores> =
        BTreeSet::from([1, most_threads().min(2), most_threads()])
            .into_iter()
            .map(|threads| (threads, straight(model, threads, text, end, false)))
            .collect();
    let one_by_one = [1, most_threads()].map(|threads| straight(model, threads, text, end, true));
    let reads: Vec<&Scores> = in_one_step.values().chain(&one_by_one).collect();
    let bound = reads
        .iter()
        .enumerate()
        .flat_map(|(index, one)| {
            reads[index + 1..]
                .iter()
                .map(move |other| largest_difference(one, other))
        })
        .fold(0.0, f32::max);
    Rounding {
        text,
        bound,
        in_one_step,
    }
}

/// The first text whose straight reads agree closely enough to judge a
/// restore by, less than `widest` apart.
fn text_that_tells(model: &Model, end: u32, widest: f32) -> Rounding {
    (0..TEXTS_TRIED)
        .map(|text| rounding_of(model, text, end))
        .find(|rounding| rounding.bound < widest)
        .unwrap_or_else(|| {
            panic!(
                "{}: no text of {end} tokens whose straight reads agree",
                model.shape().architecture
            )
        })
}

#[test]
fn a_restored_state_and_a_save_point_give_the_scores_of_a_straight_read() {
    for model in small_models() {
        assert_the_scores_come_back(&model, FITTING_TEXT, true, WIDEST_ROUNDING);
        assert_the_scores_come_back(&model, LONGER_TEXT, false, WIDEST_ROUNDING);
    }
}

/// `fits_its_cells` tells that no cell of the window layers is written over
/// while the text and the tokens after it are read, so one thread adds the
/// same numbers in the same order.
pub(crate) fn assert_the_scores_come_back(
    model: &Model,
    end: u32,
    fits_its_cells: bool,
    widest_rounding: f32,
) {
    let rounding = text_that_tells(model, end, widest_rounding);
    for (threads, expected) in &rounding.in_one_step {
        let saved = saved(model, *threads, rounding.text, end);
        let mut restored = context(model, *threads);
        put_state(&mut restored, &saved.state);
        let mut cut = context(model, *threads);
        put_back_and_cut(&mut cut, &saved, end);
        for (what, context) in [("state", &mut restored), ("save point", &mut cut)] {
            let scores = go_on(context, rounding.text, end);
            let difference = largest_difference(expected, &scores);
            println!(
                "{} at {end}, {threads} threads, {what}: {difference} of {}",
                model.shape().architecture,
                rounding.bound
            );
            if *threads == 1 && fits_its_cells {
                assert!(*expected == scores, "with one thread nothing may differ");
            }
            assert!(difference <= rounding.bound);
        }
    }
}

/// Changes made on purpose to one cell of the first window layer.
#[derive(Clone, Copy)]
enum Fault {
    LowestBitOfOneNumber,
    PositionMovedBy(i32),
    CellCleared,
}

fn with_fault(state: &[u8], fault: Fault) -> Vec<u8> {
    let window = layout_of(state).window;
    let cell = window.positions.len() / 2;
    let values_of_the_first_layer = window.rows.len() / 2;
    let mut state = state.to_vec();
    match fault {
        Fault::LowestBitOfOneNumber => {
            let (first, row_bytes) = window.rows[0];
            state[first + cell * row_bytes] ^= 1;
        }
        Fault::PositionMovedBy(distance) => {
            let offset = window.positions[cell];
            let position = u32_at(&state, offset)
                .checked_add_signed(distance)
                .expect("a position");
            state[offset..offset + 4].copy_from_slice(&position.to_le_bytes());
        }
        Fault::CellCleared => {
            for row in [0, values_of_the_first_layer] {
                let (first, row_bytes) = window.rows[row];
                state[first + cell * row_bytes..first + (cell + 1) * row_bytes].fill(0);
            }
        }
    }
    state
}

fn scores_from(model: &Model, threads: i32, state: &[u8], text: u32, end: u32) -> Scores {
    let mut context = context(model, threads);
    put_state(&mut context, state);
    go_on(&mut context, text, end)
}

/// Each condition, asked alone, notices what it is there for.
#[test]
fn each_condition_notices_a_fault_made_on_purpose() {
    for model in small_models() {
        let name = &model.shape().architecture;
        let end = FITTING_TEXT;
        let rounding = text_that_tells(&model, end, WIDEST_ROUNDING);
        let state = saved(&model, 1, rounding.text, end).state;
        let after = |fault: Fault, threads: i32| {
            scores_from(
                &model,
                threads,
                &with_fault(&state, fault),
                rounding.text,
                end,
            )
        };

        let restored_with = |fault: Fault| {
            let mut context = context(&model, 1);
            put_state(&mut context, &with_fault(&state, fault));
            state_of(&context, SEQUENCE)
        };
        for fault in [
            Fault::LowestBitOfOneNumber,
            Fault::PositionMovedBy(1),
            Fault::PositionMovedBy(-1),
            Fault::CellCleared,
        ] {
            assert!(!hold_the_same(&state, &restored_with(fault)), "{name}");
        }

        // Made before the state counts as saved, the cells agree with each
        // other, and the positions or the scores give the fault away.
        for distance in [1, -1] {
            let moved = with_fault(&state, Fault::PositionMovedBy(distance));
            assert!(
                !holds_every_position_once(&moved, SMALL_WINDOW, end),
                "{name}"
            );
        }
        assert!(
            after(Fault::LowestBitOfOneNumber, 1) != rounding.in_one_step[&1],
            "{name}: one bit changes no score"
        );

        let cleared = largest_difference(
            &after(Fault::CellCleared, most_threads()),
            &rounding.in_one_step[&most_threads()],
        );
        assert!(
            cleared > rounding.bound,
            "{name}: a cleared cell moves the scores by {cleared} only, within {}",
            rounding.bound
        );
    }
}
