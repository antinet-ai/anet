//! The engine thread on the test model (specs/0063, SCH-1 to SCH-12, REP-1
//! and MEA-2).

use super::*;
use crate::chat::{CompletionStart, Message};
use crate::errors::{CompletionError, Refusal};

const THINKING_TEMPLATE_VARIABLE: &str = "enable_thinking";
use crate::grammar_engine::GrammarSource;
use crate::sampler_config::SamplerConfig;
use crate::test_utils;

const LONG_ANSWER_PROMPT: &str = "Count from 1 to 400, one number per line, without stopping.";
const OWNER: &str = "application-one";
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
        stored_prefixes: 2,
        prefix_store_bytes: 64 << 20,
        max_waiting: 8,
        waiting_limit: Duration::from_secs(30),
        output_reserve_cells: 16,
        prompt_chunk_beside_answers: 256,
        max_draft_tokens: 0,
        cache: crate::memory::CacheChoice::FULL,
        completion_only: false,
    }
}

fn request(user_message: &str, max_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message: user_message.to_string(),
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerConfig::greedy(),
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: Some(std::collections::HashMap::from([(
            THINKING_TEMPLATE_VARIABLE.to_string(),
            false,
        )])),
        fresh_context: false,
        refuse_without_room_for: None,
        owner: OWNER.to_string(),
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

/// specs/0120 LCS-17: a request cancelled while its grammar compiles is
/// dropped when the compile returns, and is never read or decoded. The
/// grammar is this test's own, so no other test has compiled it.
#[test]
fn a_request_cancelled_while_its_grammar_compiles_is_never_run() {
    let engine = engine(4096, 1);
    let constrained = CompletionRequest {
        sampler_config: SamplerConfig::greedy().with_grammar(GrammarSource::Lark(
            "start: \"cancelled while compiling, specs 0120\"".to_string(),
        )),
        ..request(LONG_ANSWER_PROMPT, 64)
    };

    let running = engine.complete(constrained, RequestClass::Standard);
    engine.cancel(running.request);

    assert!(read(running.completion).is_err());
    let stats = engine.stats().blocking_recv().expect("the engine is up");
    assert_eq!(stats.decoded_tokens, 0, "{stats:?}");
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

/// specs/0171 CDA-22: the refusal counts the prompt as a count
/// does and the room the answer needs, and the same conversation is
/// shortened for a caller that did not ask for the refusal.
#[test]
fn a_conversation_that_keeps_its_turns_is_refused_at_the_first_token_too_many() {
    const CONTEXT: u32 = 256;
    let engine = engine(CONTEXT, 1);
    let long = CompletionRequest {
        history: (0..4)
            .flat_map(|_| {
                [
                    Message::new_user("The meter reads four. ".repeat(5)),
                    Message::new_assistant("Noted, it reads four. ".repeat(5)),
                ]
            })
            .collect(),
        ..request("And now?", 4)
    };
    let refusal_of = |request: CompletionRequest| {
        engine
            .complete(request, RequestClass::Standard)
            .completion
            .started
            .blocking_recv()
            .expect("the engine is up")
            .err()
    };
    let count = |request: &CompletionRequest| {
        let counted = engine.count(request.clone()).blocking_recv();
        u32::try_from(counted.expect("the engine is up").expect("it counts")).expect("it fits")
    };
    let counted = count(&long);
    assert!(counted > CONTEXT);
    assert_eq!(refusal_of(long.clone()), None);
    let kept = CompletionRequest {
        refuse_without_room_for: NonZeroU32::new(1),
        ..long
    };
    assert_eq!(
        refusal_of(kept),
        Some(RequestError::Refused(Refusal::NoRoomForTheAnswer {
            tokens: u64::from(counted) + 1,
            context: CONTEXT,
        }))
    );

    let short = request("And now?", 4);
    let room = CONTEXT - count(&short);
    let with_room_for = |tokens| CompletionRequest {
        refuse_without_room_for: NonZeroU32::new(tokens),
        ..short.clone()
    };
    assert_eq!(refusal_of(with_room_for(room)), None);
    assert_eq!(
        refusal_of(with_room_for(room + 1)),
        Some(RequestError::Refused(Refusal::NoRoomForTheAnswer {
            tokens: u64::from(CONTEXT) + 1,
            context: CONTEXT,
        }))
    );
}

/// A request whose grammar never lets the answer end, so it always runs
/// to its token limit whatever the model would have written.
fn request_that_runs_to_its_limit(max_tokens: u32) -> CompletionRequest {
    let endless_words = "start: /([a-z]+ ){400,}/";
    CompletionRequest {
        sampler_config: SamplerConfig::greedy()
            .with_grammar(GrammarSource::Lark(endless_words.to_string())),
        ..request(LONG_ANSWER_PROMPT, max_tokens)
    }
}

#[test]
fn a_request_suspended_for_cells_is_resumed_and_finishes() {
    let engine = engine(256, 2);
    let first = engine.complete(request_that_runs_to_its_limit(150), RequestClass::Standard);
    let second = engine.complete(request_that_runs_to_its_limit(150), RequestClass::Standard);

    let first = read(first.completion).expect("the first request is answered");
    let second = read(second.completion).expect("the suspended request is answered");

    // The two answers together need more cells than the context has, so
    // the second request was suspended while the first finished.
    let cells_needed_together = first.start.prompt_tokens
        + first.token_outputs
        + second.start.prompt_tokens
        + second.token_outputs;
    assert!(cells_needed_together > 256, "{cells_needed_together}");
    assert_eq!(first.token_outputs, 150);
    assert_eq!(second.token_outputs, 150);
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
    json_request.sampler_config =
        SamplerConfig::greedy().with_grammar(GrammarSource::any_json_object());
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

const OTHER_OWNER: &str = "application-two";
const SYSTEM_ONE: &str =
    "You are the assistant of the maintenance desk. Answer briefly and name the part you mean.";
const SYSTEM_TWO: &str =
    "You are the assistant of the shipping office. Answer briefly and name the dock you mean.";

fn request_with_system(system_prompt: &str, user_message: &str) -> CompletionRequest {
    CompletionRequest {
        system_prompt: Some(system_prompt.to_string()),
        ..request(user_message, 12)
    }
}

fn answered(engine: &ModelEngine, request: CompletionRequest, owner: &str) -> Answer {
    let request = CompletionRequest {
        owner: owner.to_string(),
        ..request
    };
    read(engine.complete(request, RequestClass::Standard).completion)
        .expect("the request is answered")
}

#[test]
fn two_principals_taking_turns_both_keep_their_cached_prefix() {
    let engine = engine(4096, 1);

    let first_of_one = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    let first_of_two = answered(
        &engine,
        request_with_system(SYSTEM_TWO, PROMPTS[1]),
        OTHER_OWNER,
    );
    let second_of_one = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[2]), OWNER);
    let second_of_two = answered(
        &engine,
        request_with_system(SYSTEM_TWO, PROMPTS[3]),
        OTHER_OWNER,
    );

    assert_eq!(first_of_one.start.cached_tokens, 0);
    assert_eq!(first_of_two.start.cached_tokens, 0);
    assert!(
        second_of_one.start.cached_tokens >= 15,
        "the system prompt is not read again: {:?}",
        second_of_one.start
    );
    assert!(
        second_of_two.start.cached_tokens >= 15,
        "{:?}",
        second_of_two.start
    );
}

#[test]
fn the_same_prompt_from_another_principal_reuses_nothing() {
    let engine = engine(4096, 1);

    let of_one = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    let of_two = answered(
        &engine,
        request_with_system(SYSTEM_ONE, PROMPTS[0]),
        OTHER_OWNER,
    );
    let again_of_one = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);

    assert_eq!(of_one.start.cached_tokens, 0);
    assert_eq!(of_two.start.cached_tokens, 0);
    assert_eq!(
        again_of_one.start.cached_tokens,
        again_of_one.start.prompt_tokens - 1,
        "a repeated prompt is cached but for the position its logits come from"
    );
}

#[test]
fn an_exact_request_answers_the_same_from_a_cached_prefix_as_from_none() {
    let engine = engine(4096, 2);
    let exact = |user_message: &str| {
        let request = CompletionRequest {
            system_prompt: Some(SYSTEM_ONE.to_string()),
            ..request(user_message, 32)
        };
        read(engine.complete(request, RequestClass::Exact).completion)
            .expect("the request is answered")
    };

    let from_nothing = exact(PROMPTS[0]);
    let other_question = exact(PROMPTS[1]);
    let from_cache = exact(PROMPTS[0]);

    assert_eq!(from_nothing.start.cached_tokens, 0);
    assert!(other_question.start.cached_tokens > 0);
    assert!(from_cache.start.cached_tokens > 0);
    assert_eq!(from_nothing.text, from_cache.text);
}

#[test]
fn a_request_for_a_fresh_context_starts_from_no_cached_prefix() {
    let engine = engine(4096, 1);
    answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    let fresh = CompletionRequest {
        fresh_context: true,
        ..request_with_system(SYSTEM_ONE, PROMPTS[0])
    };

    let answer = answered(&engine, fresh, OWNER);

    assert_eq!(answer.start.cached_tokens, 0);
}

#[test]
fn a_grown_conversation_starts_from_the_earlier_turns() {
    let engine = engine(4096, 1);
    let first = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    let grown = CompletionRequest {
        system_prompt: Some(SYSTEM_ONE.to_string()),
        history: vec![
            Message::new_user(PROMPTS[0].to_string()),
            Message::new_assistant(first.text.clone()),
        ],
        ..request(PROMPTS[1], 12)
    };

    let second = answered(&engine, grown, OWNER);

    // The system message and the first user message are cached. What
    // follows them differs: the first prompt ended in the template's
    // opening of an answer, the grown one has the answer itself there.
    assert!(
        second.start.cached_tokens >= 30,
        "first {:?}, second {:?}",
        first.start,
        second.start
    );
}

#[test]
fn a_forgotten_principal_has_nothing_cached() {
    let engine = engine(4096, 1);
    answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);

    engine.forget_owner(OWNER);

    let after = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    assert_eq!(after.start.cached_tokens, 0);
}

#[path = "engine_draft_tests.rs"]
mod draft_tests;

#[path = "drafter_tests.rs"]
mod drafter_tests;

#[path = "engine_timing_tests.rs"]
mod timing_tests;

#[path = "engine_window_tests.rs"]
mod window_tests;

#[path = "engine_rewind_tests.rs"]
mod rewind_tests;

#[path = "engine_store_tests.rs"]
mod store_tests;

#[path = "engine_save_point_tests.rs"]
mod save_point_tests;

#[path = "engine_date_tests.rs"]
mod date_tests;

#[path = "engine_replay_tests.rs"]
mod replay_tests;

#[path = "engine_suspension_tests.rs"]
mod suspension_tests;

#[path = "engine_tight_store_tests.rs"]
mod tight_store_tests;

#[path = "engine_start_log_tests.rs"]
mod start_log_tests;

#[path = "engine_long_completion_tests.rs"]
mod long_completion_tests;

#[path = "engine_leaving_tests.rs"]
mod leaving_tests;

#[path = "engine_stopped_answer_tests.rs"]
mod stopped_answer_tests;

/// specs/0183 CCO-2: a template that leaves a loop early once stopped its
/// model from starting.
#[test]
fn a_model_whose_template_leaves_a_loop_starts_and_answers() {
    const TEMPLATE: &str = "{% for message in messages %}\n{% if message.role == 'system' %}\n{% continue %}\n{% endif %}\n{{ message.role }}: {{ message.content }}\n{% if loop.index > 8 %}\n{% break %}\n{% endif %}\n{% endfor %}\nassistant: ";
    let model = crate::small_models::model_with_tokens_and_template(&[], TEMPLATE);
    let engine = ModelEngine::start(model, test_utils::single_request_engine_settings(1024))
        .expect("the model starts");
    let mut completion = engine
        .complete(request("Hello", 4), RequestClass::Standard)
        .completion;
    completion
        .stream
        .blocking_completed()
        .expect("the model answers");
}
