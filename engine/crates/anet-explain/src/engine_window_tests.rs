//! Stored prefixes on a model with sliding-window attention layers
//! (specs/0063, PCH-5; specs/0065, HPS-5 and HPS-11). Inside the context
//! the engine keeps such a model's full window, so a cut at any position
//! continues exactly; a state stored outside it continues only at its end.

use super::*;
use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};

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

fn window_engine() -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_sliding_window_model(),
        settings(4096, 1),
    )
    .expect("the engine starts")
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
    let model = test_utils::load_test_sliding_window_model();
    let shape = model.shape();
    let window = shape.n_swa;
    assert!(
        window > 0 && (0..shape.n_layer).any(|layer| shape.is_swa(layer)),
        "the model has no sliding-window layer"
    );

    // The state the runtime gives for a finished sequence holds, for the
    // window layers, only the window before its end, so the engine also
    // stores the first request's state where its conversation's head ends
    // (specs/0077, EFM-11), and the second request with the same system
    // prompt starts there.
    let engine = window_engine();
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
/// reached by a cut, and where they were reached by sharing a parked
/// prefix. The cut lies past the window, so the second step attends to
/// cells on both sides of the window's edge.
#[test]
fn a_sliding_window_model_continues_exactly_from_a_cut_and_from_a_shared_prefix() {
    const READER: u32 = 0;
    const PARKED: u32 = 1;
    let model = test_utils::load_test_sliding_window_model();
    assert!(CUT_POSITION > model.shape().n_swa as usize);
    let tokens = window_context(&model)
        .tokens_of_text(&long_system_prompt().repeat(2))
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
    let after_a_cut = logits_after_reading(&mut cut, READER, CUT_POSITION, rest);
    drop(cut);

    let mut shared = window_context(&model);
    logits_after_reading(&mut shared, PARKED, 0, prefix);
    logits_after_reading(&mut shared, PARKED, CUT_POSITION, other_rest);
    shared
        .share_prefix(PARKED, READER, CUT_POSITION as u32)
        .expect("the prefix is shared");
    assert!(shared
        .can_continue_at(READER, CUT_POSITION as u32)
        .expect("asked"));
    let after_a_shared_prefix = logits_after_reading(&mut shared, READER, CUT_POSITION, rest);

    let largest_difference = |logits: &[f32]| {
        logits
            .iter()
            .zip(&expected)
            .map(|(one, other)| (one - other).abs())
            .fold(0.0f32, f32::max)
    };
    println!(
        "largest logit difference: {} after a cut, {} after a shared prefix",
        largest_difference(&after_a_cut),
        largest_difference(&after_a_shared_prefix)
    );
    assert!(after_a_cut == expected, "the logits after a cut differ");
    assert!(
        after_a_shared_prefix == expected,
        "the logits after a shared prefix differ"
    );
}

/// The hazard `can_continue_at` guards against, made to happen: a sequence
/// that only a parked prefix holds loses its early cells in the
/// sliding-window layers when another sequence's tokens are written into
/// freed cells before it.
#[test]
fn a_parked_prefix_that_lost_cells_inside_its_window_is_not_continued_from_a_cut() {
    const READER: u32 = 0;
    const PARKED: u32 = 1;
    let model = test_utils::load_test_sliding_window_model();
    let window = model.shape().n_swa;
    assert_eq!(
        window, 512,
        "the positions below are chosen for this window"
    );
    let mut context = SharedStepContext::new(&model, 1024, NonZeroU32::new(2).expect("non-zero"))
        .expect("the context is made");
    let tokens = context
        .tokens_of_text(&long_system_prompt().repeat(2))
        .expect("the text is tokenized");
    assert!(tokens.len() >= 800, "{} tokens", tokens.len());
    let read = |context: &mut SharedStepContext<'_>, sequence: u32, count: usize| {
        context
            .run_step(&[StepEntry {
                sequence,
                first_position: 0,
                tokens: &tokens[..count],
                logits: LogitsWanted::AfterLastToken,
            }])
            .expect("the tokens are read");
    };

    read(&mut context, READER, 100);
    read(&mut context, PARKED, 800);
    assert!(context.can_continue_at(PARKED, 400).expect("asked"));

    // The reader's 100 cells are freed and it reads 200 tokens: the
    // window layers take the 100 free cells and then the parked
    // sequence's first cells, which lie outside its window.
    context
        .remove_from(READER, 0)
        .expect("the reader is emptied");
    read(&mut context, READER, 200);

    assert!(
        !context.can_continue_at(PARKED, 400).expect("asked"),
        "a cut at position 400 attends to cells the parked sequence no longer holds"
    );
    assert!(
        context.can_continue_at(PARKED, 800).expect("asked"),
        "the window before the parked sequence's end is intact"
    );
}
