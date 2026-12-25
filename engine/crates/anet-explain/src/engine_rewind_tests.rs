//! Stored prefixes and rewind points on a model with recurrent layers,
//! named by `ANET_TEST_RECURRENT_MODEL` (specs/0129, RPR-1 to RPR-3).

use super::*;
use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use anet_lm::context::session::SeqState;

const SEQUENCE: u32 = 0;
const REWIND_POSITION: usize = 640;
const TOKENS_AFTER_THE_REWIND_POINT: usize = 40;

fn long_system_prompt() -> String {
    let rules = "Kiln one fires the morning load and kiln two fires the evening load. \
        Kiln three is cold on Sunday and kiln four is for glazed ware only. ";
    format!(
        "You are the assistant of the pottery works. {}",
        rules.repeat(24)
    )
}

fn read(
    context: &mut SharedStepContext<'_>,
    first_position: usize,
    tokens: &[i32],
    logits: LogitsWanted,
) -> Option<Vec<f32>> {
    let rows = context
        .run_step(&[StepEntry {
            sequence: SEQUENCE,
            first_position: u32::try_from(first_position).expect("a position"),
            tokens,
            logits,
        }])
        .expect("the tokens are read");
    rows[0].first().map(|row| context.logits(*row).to_vec())
}

/// RPR-3 at the level where every step's shape is held the same: the
/// logits after the token at the rewind position are compared, bit for
/// bit, between a sequence that read straight up to it and one that read
/// past it, was stored whole, and came back through its rewind point.
fn a_stored_state_continues_exactly_from_its_rewind_point(model: &Model) {
    let context_of =
        || SharedStepContext::new(model, 1024, NonZeroU32::MIN).expect("the context is made");
    let tokens = context_of()
        .tokens_of_text(&long_system_prompt().repeat(2))
        .expect("the text is tokenized");
    let end = REWIND_POSITION + 1 + TOKENS_AFTER_THE_REWIND_POINT;
    assert!(tokens.len() >= end, "{} tokens", tokens.len());
    let before = &tokens[..REWIND_POSITION];
    let token_at_the_point = &tokens[REWIND_POSITION..=REWIND_POSITION];
    let after = &tokens[REWIND_POSITION + 1..end];

    let mut straight = context_of();
    read(&mut straight, 0, before, LogitsWanted::None);
    let expected = read(
        &mut straight,
        REWIND_POSITION,
        token_at_the_point,
        LogitsWanted::AfterLastToken,
    )
    .expect("logits");
    drop(straight);

    let mut context = context_of();
    read(&mut context, 0, before, LogitsWanted::None);
    let mut rewind_point = SeqState::empty();
    context
        .save_rewind_point_into(SEQUENCE, &mut rewind_point)
        .expect("the rewind point is saved");
    read(
        &mut context,
        REWIND_POSITION,
        token_at_the_point,
        LogitsWanted::None,
    );
    read(&mut context, REWIND_POSITION + 1, after, LogitsWanted::None);
    let whole = context.save_sequence(SEQUENCE).expect("the state is saved");
    println!(
        "a state of {end} positions takes {} bytes and its rewind point {} bytes",
        whole.byte_len(),
        rewind_point.byte_len()
    );
    assert!(rewind_point.byte_len() < whole.byte_len());
    context
        .remove_from(SEQUENCE, 0)
        .expect("the sequence is emptied");

    context
        .restore_sequence(&whole, SEQUENCE)
        .expect("the state is restored");
    context
        .restore_sequence(&rewind_point, SEQUENCE)
        .expect("the rewind point is put over it");
    context
        .remove_from(SEQUENCE, REWIND_POSITION as u32)
        .expect("the positions after the rewind point are removed");
    assert!(context
        .can_continue_at(SEQUENCE, REWIND_POSITION as u32)
        .expect("asked"));
    let after_the_rewind = read(
        &mut context,
        REWIND_POSITION,
        token_at_the_point,
        LogitsWanted::AfterLastToken,
    )
    .expect("logits");

    let largest_difference = after_the_rewind
        .iter()
        .zip(&expected)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0f32, f32::max);
    println!("largest logit difference after the rewind: {largest_difference}");
    assert!(
        after_the_rewind == expected,
        "the logits after the rewind differ"
    );
}

#[test]
fn a_recurrent_model_continues_exactly_from_a_rewind_point() {
    let model = test_utils::load_test_recurrent_model();
    let shape = model.shape();
    assert!(
        (0..shape.n_layer).any(|layer| shape.is_recurrent(layer)),
        "the model has no recurrent layer"
    );
    a_stored_state_continues_exactly_from_its_rewind_point(&model);
}

const FIRST_QUESTION: &str = "Which kiln fires the morning load? Answer in one sentence.";
const SECOND_QUESTION: &str = "Name the kiln that is cold on Sunday, in one sentence.";

fn recurrent_engine() -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_recurrent_model(),
        EngineSettings {
            stored_prefixes: 8,
            prefix_store_bytes: 256 << 20,
            ..settings(4096, 1)
        },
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

/// What the test model's template writes to open an answer without
/// reasoning.
const OPENING: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// Counted after the line that comes before it, since a tokenizer may begin
/// every text with a token of its own.
fn opening_tokens() -> u32 {
    let model = test_utils::load_test_recurrent_model();
    let tokens_of = |text: &str| {
        model
            .language_model
            .str_to_token(text, anet_lm::model::AddBos::Never)
            .expect("the text is tokenized")
            .len() as u32
    };
    tokens_of(&format!("\n{OPENING}")) - tokens_of("\n")
}

/// specs/0176, RDO-3: the prompt sent again starts at the save point and
/// reads the opening of the answer.
#[test]
fn the_same_prompt_again_reads_only_the_opening_of_its_answer() {
    let engine = recurrent_engine();
    let first = ask(&engine, FIRST_QUESTION);
    assert_eq!(first.start.cached_tokens, 0);
    assert!(
        first.start.prompt_tokens > 600,
        "the prompt has only {} tokens",
        first.start.prompt_tokens
    );

    let again = ask(&engine, FIRST_QUESTION);
    assert_eq!(again.start.prompt_tokens, first.start.prompt_tokens);
    let save_point = first.start.prompt_tokens - opening_tokens();
    assert_eq!(again.start.cached_tokens, save_point);
    assert_eq!(again.text, first.text);

    // The second request's state carries the save point on.
    let third = ask(&engine, FIRST_QUESTION);
    assert_eq!(third.start.cached_tokens, save_point);
    assert_eq!(third.text, first.text);
}

/// specs/0172, FIM-27: an answer its caller found complete keeps the
/// prompt's rewind point, also where the caller lets go of the answer at
/// once, as it does after a stop string.
#[test]
fn an_answer_ended_by_its_caller_keeps_the_rewind_point() {
    let engine = recurrent_engine();
    let running = engine.complete(
        CompletionRequest {
            max_response_tokens: NonZeroU32::new(512),
            ..request_with_system(&long_system_prompt(), FIRST_QUESTION)
        },
        RequestClass::Standard,
    );
    let mut stream = running.completion.stream;
    let start = running
        .completion
        .started
        .blocking_recv()
        .expect("the engine is up")
        .expect("the request starts");
    stream.blocking_next_token();
    engine.finish(running.request);
    drop(stream);

    let again = ask(&engine, FIRST_QUESTION);

    assert_eq!(
        again.start.cached_tokens,
        start.prompt_tokens - opening_tokens()
    );
}

/// RPR-1: the state stored where the conversation's head ends serves a
/// second question under the same system prompt (specs/0077, EFM-11).
#[test]
fn a_shared_system_prompt_is_read_once_on_a_recurrent_model() {
    let engine = recurrent_engine();
    let first = ask(&engine, FIRST_QUESTION);
    assert_eq!(first.start.cached_tokens, 0);

    let second = ask(&engine, SECOND_QUESTION);
    assert!(
        second.start.cached_tokens > 600,
        "the second request started from {} cached tokens",
        second.start.cached_tokens
    );
    assert!(second.start.cached_tokens < second.start.prompt_tokens);
    assert!(!second.text.trim().is_empty());
}

/// specs/0176, RDO-2: the test model's template writes an answered turn's
/// opening differently from an open one, and a conversation that goes on
/// starts where its first message ended all the same.
#[test]
fn a_continued_conversation_starts_from_what_is_stored() {
    let engine = recurrent_engine();
    let first = ask(&engine, FIRST_QUESTION);

    let continued = CompletionRequest {
        history: vec![
            Message::new_user(FIRST_QUESTION.to_string()),
            Message::new_assistant(first.text.clone()),
        ],
        max_response_tokens: NonZeroU32::new(24),
        ..request_with_system(&long_system_prompt(), SECOND_QUESTION)
    };
    let second = answered(&engine, continued, OWNER);
    assert_eq!(
        second.start.cached_tokens,
        first.start.prompt_tokens - opening_tokens()
    );
    assert!(!second.text.trim().is_empty());
}
