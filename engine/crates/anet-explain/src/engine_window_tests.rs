//! Stored prefixes on a model with sliding-window attention layers
//! (specs/0063, PCH-5; specs/0065, HPS-5 and HPS-11; specs/0173, KVC-3 and
//! KVC-5). Those layers hold little more than the window, so a sequence
//! continues exactly at its end and from a cut its last step left the
//! window before.

use super::*;
use crate::errors::SharedStepError;
use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::{window_and_recurrent_model, window_model};

const FIRST_QUESTION: &str = "Which dock takes the morning freight? Answer in one sentence.";
const SECOND_QUESTION: &str = "Name the dock that is closed on Sunday, in one sentence.";
const THIRD_QUESTION: &str = "What is dock four for? Answer in one sentence.";

fn long_system_prompt() -> String {
    let rules = "Dock one takes the morning freight and dock two takes the evening freight. \
        Dock three is closed on Sunday and dock four is for cold goods only. ";
    format!(
        "You are the assistant of the shipping office. {}",
        rules.repeat(24)
    )
}

fn window_engine(model: Arc<Model>) -> ModelEngine {
    ModelEngine::start(model, settings(8192, 1)).expect("the engine starts")
}

fn ask(engine: &ModelEngine, question: &str) -> Answer {
    let request = CompletionRequest {
        max_response_tokens: NonZeroU32::new(24),
        ..request_with_system(&long_system_prompt(), question)
    };
    answered(engine, request, OWNER)
}

#[test]
fn a_sliding_window_model_starts_from_a_cached_prefix_longer_than_its_window() {
    starts_from_a_cached_prefix_longer_than_its_window(window_model());
}

/// The recurrent state stands at one position, which says nothing about
/// the window cells, so it must not keep a stored prefix from being used.
#[test]
fn a_model_with_recurrent_layers_too_starts_from_a_cached_prefix() {
    starts_from_a_cached_prefix_longer_than_its_window(window_and_recurrent_model());
}

fn starts_from_a_cached_prefix_longer_than_its_window(model: Arc<Model>) {
    let shape = model.shape();
    let window = shape.window_tokens();
    assert!(window > 0 && shape.has_window_layers());

    // The state the runtime gives for a finished sequence holds, for the
    // window layers, only the window before its end, so the engine also
    // stores the first request's state where its conversation's head ends
    // (specs/0077, EFM-11), and the second request with the same system
    // prompt starts there.
    let engine = window_engine(Arc::clone(&model));
    let first = ask(&engine, FIRST_QUESTION);
    assert_eq!(first.start.cached_tokens, 0);
    let second = ask(&engine, SECOND_QUESTION);
    assert!(
        second.start.cached_tokens > window,
        "the second request started from {} cached tokens, not past the window of {window}",
        second.start.cached_tokens
    );
    let from_cached_prefix = ask(&engine, THIRD_QUESTION);

    assert!(
        from_cached_prefix.start.cached_tokens > window,
        "the cached prefix of {} tokens does not reach past the window of {window}",
        from_cached_prefix.start.cached_tokens
    );
    assert!(
        from_cached_prefix.start.cached_tokens < from_cached_prefix.start.prompt_tokens,
        "the two prompts part before their ends"
    );
    assert!(!from_cached_prefix.text.trim().is_empty());
}

const CUT_POSITION: usize = 640;
const TOKENS_AFTER_THE_CUT: usize = 24;
const OTHER_TOKENS_AFTER_THE_CUT: usize = 60;

fn window_context(model: &Model) -> SharedStepContext<'_> {
    SharedStepContext::new(model, 1024, NonZeroU32::new(2).expect("non-zero"))
        .expect("the context is made")
}

/// Reads `tokens` into `sequence` from `first_position` and returns the
/// logits after the last of them.
fn logits_after_reading(
    context: &mut SharedStepContext<'_>,
    sequence: u32,
    first_position: usize,
    tokens: &[i32],
) -> Vec<f32> {
    let rows = context
        .run_step(&[StepEntry {
            sequence,
            first_position: u32::try_from(first_position).expect("a position"),
            tokens,
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the tokens are read");
    context.logits(rows[0][0]).to_vec()
}

/// PCH-5 at the level where every step's shape can be held the same: the
/// logits after a prompt read in two steps are compared, bit for bit, with
/// the logits after the same second step where the first step's cells were
/// reached by a cut. The cut lies past the window, so the second step
/// attends to cells on both sides of the window's edge.
#[test]
fn a_sliding_window_model_continues_exactly_from_a_cut() {
    const READER: u32 = 0;
    let model = window_model();
    assert!(CUT_POSITION > model.shape().window_tokens() as usize);
    let tokens = window_context(&model)
        .tokens_of_text(&long_system_prompt())
        .expect("the text is tokenized");
    let prefix = &tokens[..CUT_POSITION];
    let rest = &tokens[CUT_POSITION..CUT_POSITION + TOKENS_AFTER_THE_CUT];
    let other_rest = &tokens[700..700 + OTHER_TOKENS_AFTER_THE_CUT];
    assert_ne!(rest[0], other_rest[0]);

    let mut read_at_once = window_context(&model);
    logits_after_reading(&mut read_at_once, READER, 0, prefix);
    let expected = logits_after_reading(&mut read_at_once, READER, CUT_POSITION, rest);
    drop(read_at_once);

    let mut cut = window_context(&model);
    logits_after_reading(&mut cut, READER, 0, prefix);
    logits_after_reading(&mut cut, READER, CUT_POSITION, other_rest);
    cut.remove_from(READER, CUT_POSITION as u32)
        .expect("the sequence is cut");
    assert!(cut
        .can_continue_at(READER, CUT_POSITION as u32)
        .expect("asked"));
    let after_a_cut = logits_after_reading(&mut cut, READER, CUT_POSITION, rest);
    assert!(after_a_cut == expected, "the logits after a cut differ");
}

/// KVC-5: the runtime frees no window cell that two sequences hold.
#[test]
fn sequences_of_a_sliding_window_model_share_no_cells() {
    let model = window_model();
    let mut context = window_context(&model);
    let refused = context.share_prefix(0, 1, 100);
    assert!(
        matches!(refused, Err(SharedStepError::WindowCellsNotShared)),
        "{refused:?}"
    );
}

/// The hazard `can_continue_at` guards against, made to happen: a sequence
/// loses its early cells in the sliding-window layers when another
/// sequence's tokens are written over them.
#[test]
fn a_sequence_that_lost_cells_inside_a_window_is_not_continued_from_a_cut() {
    const READER: u32 = 0;
    const PARKED: u32 = 1;
    let model = window_model();
    let mut context = window_context(&model);
    let tokens = context
        .tokens_of_text(&long_system_prompt())
        .expect("the text is tokenized");

    logits_after_reading(&mut context, READER, 0, &tokens[..100]);
    logits_after_reading(&mut context, PARKED, 0, &tokens[..500]);
    assert!(context.can_continue_at(PARKED, 300).expect("asked"));

    // The window layers hold 768 cells: two windows of 128 and one
    // micro-batch of 512. The reader's 100 cells are freed and it reads a
    // micro-batch, which takes them and every cell of the parked sequence
    // that lies outside its window.
    context
        .remove_from(READER, 0)
        .expect("the reader is emptied");
    logits_after_reading(&mut context, READER, 0, &tokens[..512]);

    assert!(
        !context.can_continue_at(PARKED, 300).expect("asked"),
        "a cut at position 300 attends to cells the parked sequence no longer holds"
    );
    assert!(
        context.can_continue_at(PARKED, 500).expect("asked"),
        "the window before the parked sequence's end is intact"
    );
    let rest = &tokens[500..508];
    let from_the_last_window = logits_after_reading(&mut context, PARKED, 500, rest);
    drop(context);
    let mut undisturbed = window_context(&model);
    logits_after_reading(&mut undisturbed, PARKED, 0, &tokens[..500]);
    let expected = logits_after_reading(&mut undisturbed, PARKED, 500, rest);
    let largest_difference = from_the_last_window
        .iter()
        .zip(&expected)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0f32, f32::max);
    println!("largest logit difference from the last window: {largest_difference}");
    assert!(largest_difference < 0.01);
}
