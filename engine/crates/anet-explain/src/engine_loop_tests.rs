//! The engine thread on the test model (specs/0063, SCH-1 to SCH-12, REP-1
//! and MEA-2).

use super::*;
use crate::chat::CompletionStart;
use crate::errors::CompletionError;
use crate::sampler_config::{SampleStep, SamplerPresets};
use crate::test_utils;

const LONG_ANSWER_PROMPT: &str = "Count from 1 to 400, one number per line, without stopping.";
const PROMPTS: [&str; 4] = [
    "Name three colours of the rainbow.",
    "What is the capital of France?",
    "Give one use of a hammer.",
    "Which season comes after winter?",
];

fn settings(context_cells: u32, sequence_count: u32) -> EngineSettings {
    EngineSettings {
        context_cells,
        sequence_count: NonZeroU32::new(sequence_count).expect("non-zero"),
        max_waiting: 8,
        waiting_limit: Duration::from_secs(30),
        output_reserve_cells: 16,
        starting_prompt_chunk: 256,
    }
}

fn request(user_message: &str, max_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message: user_message.to_string(),
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: Some(std::collections::HashMap::from([(
            THINKING_TEMPLATE_VARIABLE.to_string(),
            false,
        )])),
        fresh_context: true,
    }
}

struct Answer {
    start: CompletionStart,
    text: String,
    token_outputs: u32,
    ended_at_context_limit: bool,
}

fn read(mut completion: Completion) -> Result<Answer, String> {
    let start = completion
        .started
        .blocking_recv()
        .map_err(|_| "the engine went away before the prompt was read".to_string())?
        .map_err(|error| format!("{error:?}"))?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let mut token_outputs = 0;
    let text = runtime.block_on(async {
        while completion.stream.next_token().await.is_some() {
            token_outputs += 1;
        }
        completion.stream.completed().await
    });
    let text = text.map_err(|error: CompletionError| error.to_string())?;
    Ok(Answer {
        start,
        text,
        token_outputs,
        ended_at_context_limit: completion.stream.ended_at_context_limit(),
    })
}

fn engine(context_cells: u32, sequence_count: u32) -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_model(),
        settings(context_cells, sequence_count),
    )
    .expect("the engine starts")
}

#[test]
fn four_requests_are_answered_together() {
    let engine = engine(4096, 4);
    let completions: Vec<EngineCompletion> = PROMPTS
        .iter()
        .map(|prompt| engine.complete(request(prompt, 24), RequestClass::Standard))
        .collect();

    for running in completions {
        let answer = read(running.completion).expect("the request is answered");
        assert!(answer.start.prompt_tokens > 0);
        assert!(!answer.text.trim().is_empty());
        assert!(answer.token_outputs <= 24);
    }
}

#[test]
fn an_exact_request_answers_the_same_alone_and_among_other_requests() {
    let engine = engine(4096, 4);
    let exact = || engine.complete(request(PROMPTS[0], 48), RequestClass::Exact);
    let standard = || engine.complete(request(PROMPTS[0], 48), RequestClass::Standard);

    let exact_alone = read(exact().completion).expect("answered alone");
    let standard_alone = read(standard().completion).expect("answered alone");

    let others: Vec<EngineCompletion> = PROMPTS[1..]
        .iter()
        .map(|prompt| engine.complete(request(prompt, 96), RequestClass::Standard))
        .collect();
    let exact_among_others = exact();
    let standard_among_others = standard();
    let exact_among_others = read(exact_among_others.completion).expect("answered among others");
    let standard_among_others =
        read(standard_among_others.completion).expect("answered among others");
    for other in others {
        read(other.completion).expect("the other request is answered");
    }

    assert_eq!(exact_alone.text, exact_among_others.text);
    // MEA-2: whether a standard request's greedy answer survives shared
    // steps depends on the kernels in use, so it is reported, not required.
    eprintln!(
        "MEA-2: a standard request's greedy answer alone and in shared steps is equal: {}",
        standard_alone.text == standard_among_others.text
    );
}

#[test]
fn a_cancelled_request_frees_the_only_sequence_for_the_next() {
    let engine = engine(4096, 1);
    let long = engine.complete(request(LONG_ANSWER_PROMPT, 512), RequestClass::Standard);
    let next = engine.complete(request(PROMPTS[1], 16), RequestClass::Standard);
    let long_completion = long.completion;
    long_completion
        .started
        .blocking_recv()
        .expect("the engine is up")
        .expect("the long request starts");

    engine.cancel(long.request);

    let answer = read(next.completion).expect("the next request is answered");
    assert!(!answer.text.trim().is_empty());
}

#[test]
fn a_request_beyond_the_waiting_limit_is_refused_as_queue_full() {
    let mut narrow = settings(4096, 1);
    narrow.max_waiting = 1;
    let engine =
        ModelEngine::start(test_utils::load_test_model(), narrow).expect("the engine starts");
    let first = engine.complete(request(LONG_ANSWER_PROMPT, 64), RequestClass::Standard);
    let first_completion = first.completion;
    first_completion
        .started
        .blocking_recv()
        .expect("the engine is up")
        .expect("the first request starts");
    let waiting = engine.complete(request(PROMPTS[1], 8), RequestClass::Standard);
    let refused = engine.complete(request(PROMPTS[2], 8), RequestClass::Standard);

    let refusal = refused
        .completion
        .started
        .blocking_recv()
        .expect("the engine is up");
    assert_eq!(refusal, Err(RequestError::QueueFull { waiting: 1 }));
    read(waiting.completion).expect("the waiting request is answered");
}

#[test]
fn a_conversation_longer_than_the_context_is_refused() {
    let engine = engine(256, 2);
    let long_message = "The meter reads four and a half. ".repeat(100);
    let refused = engine.complete(request(&long_message, 8), RequestClass::Standard);

    let refusal = refused
        .completion
        .started
        .blocking_recv()
        .expect("the engine is up");
    assert!(
        matches!(
            refusal,
            Err(RequestError::Refused(Refusal::ConversationTooLong {
                context: 256,
                ..
            }))
        ),
        "{refusal:?}"
    );
}

#[test]
fn a_request_suspended_for_cells_is_resumed_and_finishes() {
    let engine = engine(256, 2);
    let first = engine.complete(request(LONG_ANSWER_PROMPT, 150), RequestClass::Standard);
    let second = engine.complete(request(LONG_ANSWER_PROMPT, 150), RequestClass::Standard);

    let first = read(first.completion).expect("the first request is answered");
    let second = read(second.completion).expect("the suspended request is answered");

    // The two answers together need more cells than the context has, so
    // the second request was suspended while the first finished. Its
    // answer may differ from the first's, since it was computed in shared
    // steps until then (MEA-2).
    let cells_needed_together = first.start.prompt_tokens
        + first.token_outputs
        + second.start.prompt_tokens
        + second.token_outputs;
    assert!(cells_needed_together > 256, "{cells_needed_together}");
    assert_eq!(first.token_outputs, 150);
    assert!(second.token_outputs <= 150);
    assert!(!second.text.trim().is_empty());
    assert!(!first.ended_at_context_limit);
    assert!(!second.ended_at_context_limit);
}

#[test]
fn a_request_that_fills_the_context_alone_ends_at_the_context_limit() {
    let context_cells = 256;
    let engine = engine(context_cells, 1);
    let alone = engine.complete(
        request("Write a very long story about a lighthouse keeper.", 1024),
        RequestClass::Standard,
    );

    let answer = read(alone.completion).expect("the request is answered");

    assert!(answer.ended_at_context_limit);
    assert_eq!(
        answer.start.prompt_tokens + answer.token_outputs,
        context_cells + 1,
        "the prompt and the answer fill the context, and the last token was chosen but had no cell to be decoded into"
    );
}

#[test]
fn a_thinking_model_answers_json_after_its_thinking_block_through_the_engine() {
    let engine = engine(4096, 2);
    let mut json_request = request("Describe a cat with the fields name and age.", 1536);
    json_request.sampler_config = SamplerPresets::json().sample(SampleStep::Greedy);
    json_request.template_variables = None;

    let answer = read(
        engine
            .complete(json_request, RequestClass::Standard)
            .completion,
    )
    .expect("the request is answered");

    assert!(!answer.text.contains("<think>"), "{:?}", answer.text);
    let parsed: serde_json::Value =
        serde_json::from_str(&answer.text).expect("the content is JSON");
    assert!(
        parsed.as_object().is_some_and(|object| !object.is_empty()),
        "{parsed}"
    );
}

#[test]
fn the_engine_counts_what_it_would_read() {
    let engine = engine(4096, 1);
    let counted = engine
        .count(request(PROMPTS[0], 8))
        .blocking_recv()
        .expect("the engine is up")
        .expect("the request renders");
    let answer = read(
        engine
            .complete(request(PROMPTS[0], 8), RequestClass::Standard)
            .completion,
    )
    .expect("the request is answered");
    assert_eq!(counted as u32, answer.start.prompt_tokens);
}
