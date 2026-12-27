//! The bound that keeps room for the answer (specs/0184) on the test model,
//! which thinks before it answers.

use super::*;

const LONG_ANSWER: u32 = 1024;

fn opens_and_closes(answer: &Answer, markers: ThinkingMarkers) -> bool {
    thinking_block(answer, markers).1
}

/// RTA-4, for the likeliest token and for drawn ones.
#[test]
fn an_answer_whose_block_closes_in_time_keeps_every_token() {
    let model = test_utils::load_test_model();
    let markers = markers_of(&model);
    let mut worker = worker_for(&model, Some(true), LONG_ANSWER);
    for sampler in [
        SamplerConfig::greedy(),
        SamplerConfig::at_temperature(0.7).with_seed(7),
    ] {
        let unbounded = answer(&mut worker, PROMPTS[1], &sampler, None);
        assert!(
            opens_and_closes(&unbounded, markers),
            "{} tokens",
            unbounded.tokens.len()
        );
        let bounded = answer(
            &mut worker,
            PROMPTS[1],
            &sampler.keeping_room_to_answer(),
            None,
        );
        assert_eq!(bounded.tokens, unbounded.tokens);
    }
}

/// RTA-1: the model thinks through a whole short answer by itself.
#[test]
fn a_short_answer_holds_text_after_its_thinking() {
    const SHORT_ANSWER: u32 = 64;
    let model = test_utils::load_test_model();
    let markers = markers_of(&model);
    let mut worker = worker_for(&model, Some(true), SHORT_ANSWER);
    let unbounded = answer(&mut worker, PROMPTS[1], &SamplerConfig::greedy(), None);
    assert!(!opens_and_closes(&unbounded, markers));

    let bounded = answer(
        &mut worker,
        PROMPTS[1],
        &SamplerConfig::greedy().keeping_room_to_answer(),
        None,
    );
    let (thinking, closed) = thinking_block(&bounded, markers);
    assert!(closed);
    assert_eq!(thinking, &unbounded.tokens[1..=48]);
    let text = bounded
        .text
        .rsplit("</think>")
        .next()
        .expect("text after the block");
    assert!(!text.trim().is_empty(), "{:?}", bounded.text);
}
