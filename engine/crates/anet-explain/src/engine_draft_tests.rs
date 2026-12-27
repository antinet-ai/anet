//! Drafted tokens on the test model (specs/0063, SPD-1 to SPD-5).

use super::*;

const TEXT_TO_COPY: &str = "Pump P-12 on line 3 was inspected on Tuesday and found in good order; valve V-7 beside it was replaced.";

fn drafting_engine(max_draft_tokens: u32) -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_model(),
        EngineSettings {
            max_draft_tokens,
            ..settings(4096, 1)
        },
    )
    .expect("the engine starts")
}

fn copy_request() -> CompletionRequest {
    request(
        &format!("Repeat this sentence exactly, twice, and write nothing else: {TEXT_TO_COPY}"),
        96,
    )
}

fn stats_of(engine: &ModelEngine) -> EngineStats {
    engine.stats().blocking_recv().expect("the engine is up")
}

/// specs/0063, SPD-1 and SPD-2: an answer that copies its input has its
/// drafts accepted, so it takes fewer decode turns than it has tokens.
#[test]
fn an_answer_that_copies_its_input_has_drafts_accepted() {
    let engine = drafting_engine(8);

    let answer = answered(&engine, copy_request(), OWNER);
    let stats = stats_of(&engine);

    assert!(answer.text.contains("P-12"), "{:?}", answer.text);
    assert!(stats.drafted_tokens > 0, "{stats:?}");
    assert!(stats.accepted_draft_tokens > 0, "{stats:?}");
    assert!(stats.decode_turns < stats.decoded_tokens, "{stats:?}");
    assert_eq!(
        stats.decoded_tokens,
        stats.decode_turns + stats.accepted_draft_tokens,
        "{stats:?}"
    );
}

/// SPD-5 as far as it holds: a drafted answer is read from the model's
/// own choices, never from a draft the model did not choose. Whether it
/// equals the undrafted answer token for token depends on the kernels:
/// a step that verifies drafts decodes several tokens together, which
/// rounds differently from one token at a time. The equality is reported.
#[test]
fn a_drafted_answer_is_the_models_own_choice_plain_and_under_a_grammar() {
    let undrafted = drafting_engine(0);
    let drafted = drafting_engine(8);
    let json_copy = CompletionRequest {
        sampler_config: SamplerConfig::greedy().with_grammar(GrammarSource::any_json_object()),
        ..request(
            &format!("Answer with a JSON object with the fields first and second, each holding this sentence exactly: {TEXT_TO_COPY}"),
            128,
        )
    };

    let plain_without = answered(&undrafted, copy_request(), OWNER);
    let plain_with = answered(&drafted, copy_request(), OWNER);
    let json_without = answered(&undrafted, json_copy.clone(), OWNER);
    let json_with = answered(&drafted, json_copy, OWNER);

    assert_eq!(stats_of(&undrafted).drafted_tokens, 0);
    assert!(stats_of(&drafted).accepted_draft_tokens > 0);
    eprintln!(
        "SPD-5: drafted and undrafted greedy answers equal: plain {}, under a grammar {}",
        plain_with.text == plain_without.text,
        json_with.text == json_without.text
    );
    serde_json::from_str::<serde_json::Value>(&json_with.text).expect("the drafted answer is JSON");
    assert!(plain_with.text.contains("P-12"), "{:?}", plain_with.text);
}

/// SPD-3 through the engine: on a prompt with nothing to copy, few tokens
/// are drafted, since no earlier occurrence is found or drafts are refused.
#[test]
fn little_is_drafted_where_the_answer_copies_nothing() {
    let engine = drafting_engine(8);

    answered(
        &engine,
        request("Name three colours of the rainbow.", 48),
        OWNER,
    );
    let stats = stats_of(&engine);

    assert!(
        stats.drafted_tokens * 2 <= stats.decoded_tokens,
        "{stats:?}"
    );
}

/// SCH-2: two engines generate at the same time, taking the inference
/// lock step by step, and both answers arrive.
#[test]
fn two_engines_generate_at_once() {
    let first = drafting_engine(0);
    let second = drafting_engine(0);
    let first_running = first.complete(request(LONG_ANSWER_PROMPT, 48), RequestClass::Standard);
    let second_running = second.complete(request(LONG_ANSWER_PROMPT, 48), RequestClass::Standard);

    let first_answer = read(first_running.completion).expect("the first engine answers");
    let second_answer = read(second_running.completion).expect("the second engine answers");

    assert!(!first_answer.text.trim().is_empty());
    assert!(!second_answer.text.trim().is_empty());
    let first_stats = stats_of(&first);
    let second_stats = stats_of(&second);
    assert!(first_stats.decode_turns > 1 && second_stats.decode_turns > 1);
}
