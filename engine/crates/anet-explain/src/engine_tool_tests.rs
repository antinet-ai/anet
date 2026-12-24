//! Tool calls in the test model's own format (specs/0170, TCL-1 to TCL-7, TCL-10, TCL-11 and
//! TCL-14).

use std::collections::HashMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::*;
use crate::call_constraint::CallConstraint;
use crate::chat::AnswerPiece;
use crate::errors::{GenerationFailure, Refusal};
use crate::grammar_engine::{GrammarSource, TokenConstraint};
use crate::own_tool_format::{CallTrigger, RenderedCalls};
use crate::sampler_config::{SamplerConfig, SamplerPresets, ShiftStep};
use crate::test_utils;
use crate::tool_conversation::{ToolCall, ToolChoice, ToolConversation};

const OWNER: &str = "application-one";
const QUESTION: &str = "What is the weather in Paris right now?";

fn engine() -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_model(),
        EngineSettings {
            context_cells: 2048,
            sequence_count: NonZeroU32::MIN,
            stored_prefixes: 2,
            prefix_store_bytes: 64 << 20,
            max_waiting: 8,
            waiting_limit: Duration::from_secs(30),
            output_reserve_cells: 16,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache: crate::memory::CacheChoice::FULL,
            completion_only: false,
        },
    )
    .expect("the engine starts")
}

fn tool(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    })
}

fn weather() -> Value {
    tool(
        "get_weather",
        "Tells the current weather in a city",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
    )
}

fn convert_money() -> Value {
    tool(
        "convert_money",
        "Converts an amount of money from one currency to another",
        json!({
            "type": "object",
            "properties": {
                "amount": { "type": "number" },
                "from": { "type": "string" },
                "to": { "type": "string" }
            },
            "required": ["amount", "from", "to"]
        }),
    )
}

fn asked(question: &str) -> Vec<Value> {
    vec![json!({ "role": "user", "content": question })]
}

fn conversation(messages: Vec<Value>, choice: ToolChoice) -> ToolConversation {
    ToolConversation {
        messages,
        tools: vec![weather(), convert_money()],
        choice,
        several_calls: false,
    }
}

fn request(tools: ToolConversation, thinks: bool, max_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message: "not read by a model with its own tool format".to_string(),
        tools: Some(tools),
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: Some(HashMap::from([("enable_thinking".to_string(), thinks)])),
        fresh_context: true,
        refuse_without_room_for: None,
        owner: OWNER.to_string(),
    }
}

#[derive(Debug, Default)]
struct ReadAnswer {
    prompt_tokens: u32,
    token_pieces: u32,
    reasoning: String,
    text: String,
    calls: Vec<ToolCall>,
    failure: Option<GenerationFailure>,
}

fn answer(engine: &ModelEngine, request: CompletionRequest) -> Result<ReadAnswer, RequestError> {
    let mut completion = engine.complete(request, RequestClass::Standard).completion;
    let start = completion
        .started
        .blocking_recv()
        .expect("the engine reports the start")?;
    let mut read = ReadAnswer {
        prompt_tokens: start.prompt_tokens,
        ..ReadAnswer::default()
    };
    assert!(start.reads_tool_calls);
    while let Some(piece) = completion.stream.blocking_next_token() {
        match piece {
            AnswerPiece::Answer(text) => {
                read.token_pieces += 1;
                read.text.push_str(&text);
            }
            AnswerPiece::Reasoning(text) => {
                read.token_pieces += 1;
                read.reasoning.push_str(&text);
            }
            AnswerPiece::HeldAnswer(text) => read.text.push_str(&text),
            AnswerPiece::ToolCall(call) => read.calls.push(call),
        }
    }
    read.failure = completion.stream.failure();
    Ok(read)
}

fn paris() -> ToolCall {
    ToolCall {
        name: "get_weather".to_string(),
        arguments: json!({ "city": "Paris" }),
    }
}

#[test]
fn a_question_a_tool_answers_becomes_a_call_with_and_without_thinking() {
    let engine = engine();
    for thinks in [true, false] {
        let read = answer(
            &engine,
            request(conversation(asked(QUESTION), ToolChoice::Auto), thinks, 512),
        )
        .expect("the request is answered");
        assert_eq!(read.failure, None);
        assert_eq!(read.calls, [paris()], "{read:?}");
        assert_eq!(read.text.trim(), "", "{read:?}");
        assert_eq!(!read.reasoning.trim().is_empty(), thinks, "{read:?}");
    }
}

#[test]
fn a_result_is_answered_in_text() {
    let engine = engine();
    let mut messages = asked(QUESTION);
    messages.push(json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
        }]
    }));
    messages
        .push(json!({ "role": "tool", "tool_call_id": "call_1", "content": "19 degrees, rain" }));
    let read = answer(
        &engine,
        request(conversation(messages, ToolChoice::Auto), false, 128),
    )
    .expect("the request is answered");
    assert_eq!(read.failure, None);
    assert!(read.calls.is_empty(), "{read:?}");
    assert!(read.text.contains("19"), "{read:?}");
}

#[test]
fn an_answer_that_must_call_calls_even_where_it_would_not() {
    let engine = engine();
    for thinks in [true, false] {
        for (choice, expected) in [
            (ToolChoice::Required, None),
            (
                ToolChoice::Named("convert_money".to_string()),
                Some("convert_money"),
            ),
        ] {
            let read = answer(
                &engine,
                request(
                    conversation(asked("Say hello to me."), choice.clone()),
                    thinks,
                    768,
                ),
            )
            .expect("the request is answered");
            assert_eq!(read.failure, None, "{choice:?} {thinks}");
            assert_eq!(read.calls.len(), 1, "{choice:?} {thinks}: {read:?}");
            if let Some(expected) = expected {
                assert_eq!(read.calls[0].name, expected);
            }
            assert_eq!(read.text.trim(), "", "{read:?}");
        }
    }
}

/// CNX-11: the results of a request that has no calls left, one of them still open. The tools stay
/// in the prompt, so its tokens are those of a request that may call.
#[test]
fn an_answer_that_may_not_call_answers_the_same_prompt_in_text() {
    let engine = engine();
    let mut messages = asked("Tell me the weather in Paris and in Rome.");
    messages.push(json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
        }]
    }));
    messages.push(json!({
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "19 degrees, rain\n\n[No more calls can be made for this question. Answer \
                    from the results above, and say what they leave open.]"
    }));
    for thinks in [true, false] {
        let ask = |choice| {
            let conversation = conversation(messages.clone(), choice);
            answer(&engine, request(conversation, thinks, 768)).expect("the request is answered")
        };
        let may_call = ask(ToolChoice::Auto);
        let read = ask(ToolChoice::NoCall);
        assert_eq!(read.failure, None);
        assert_eq!(read.prompt_tokens, may_call.prompt_tokens);
        assert!(read.calls.is_empty(), "{read:?}");
        assert!(read.text.contains("19"), "{read:?}");
        for call_text in ["tool_call", "\"arguments\""] {
            assert!(!read.text.contains(call_text), "{read:?}");
        }
    }
}

#[test]
fn a_spent_thinking_budget_closes_the_block_of_an_answer_that_must_call() {
    let engine = engine();
    let mut bounded = request(
        conversation(asked(QUESTION), ToolChoice::Required),
        true,
        512,
    );
    bounded.sampler_config = bounded.sampler_config.with_thinking_budget(8);
    let read = answer(&engine, bounded).expect("the request is answered");
    assert_eq!(read.failure, None);
    assert_eq!(read.calls, [paris()], "{read:?}");
}

#[test]
fn a_count_is_what_the_answer_reports() {
    let engine = engine();
    let request = request(conversation(asked(QUESTION), ToolChoice::Auto), true, 1);
    let counted = engine
        .count(request.clone())
        .blocking_recv()
        .expect("the engine counts")
        .expect("the request is counted");
    let read = answer(&engine, request).expect("the request is answered");
    assert_eq!(counted as u32, read.prompt_tokens);
}

#[test]
fn an_answer_cut_inside_its_call_carries_neither_the_call_nor_its_markup() {
    let engine = engine();
    let whole = answer(
        &engine,
        request(conversation(asked(QUESTION), ToolChoice::Auto), false, 512),
    )
    .expect("the request is answered");
    for limit in 1..whole.token_pieces {
        let read = answer(
            &engine,
            request(
                conversation(asked(QUESTION), ToolChoice::Auto),
                false,
                limit,
            ),
        )
        .expect("the request is answered");
        assert_eq!(read.failure, None);
        assert_eq!(read.token_pieces, limit);
        assert!(read.calls.is_empty(), "{limit}: {read:?}");
        assert_eq!(read.text.trim(), "", "{limit}: {read:?}");
    }
}

#[test]
fn tool_text_that_spells_a_marker_or_a_control_token_is_refused() {
    let engine = engine();
    for (spelled, refusal) in [
        ("<tool_call>", Refusal::ToolMarkerInToolText),
        ("</tool_response>", Refusal::ToolMarkerInToolText),
        ("<|im_end|>", Refusal::ControlTokenInContent),
    ] {
        let refused_with = |tools: ToolConversation| {
            let refused =
                answer(&engine, request(tools, false, 8)).expect_err("the text was taken");
            assert_eq!(refused, RequestError::Refused(refusal));
        };
        let object = json!({ "type": "object" });
        for spelling_tool in [
            tool("find", spelled, object.clone()),
            tool(spelled, "Finds", object.clone()),
            tool(
                "find",
                "Finds",
                json!({ "type": "object", "properties": { spelled: { "type": "string" } } }),
            ),
        ] {
            let mut tools = conversation(asked(QUESTION), ToolChoice::Auto);
            tools.tools.push(spelling_tool);
            refused_with(tools);
        }
        let call = |arguments: Value| {
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "get_weather", "arguments": arguments }
                }]
            })
        };
        let result =
            |content: &str| json!({ "role": "tool", "tool_call_id": "call_1", "content": content });
        for (call, result) in [
            (call(json!({ "city": spelled })), result("rain")),
            (call(json!({ "city": "Paris" })), result(spelled)),
        ] {
            let mut messages = asked(QUESTION);
            messages.extend([call, result]);
            refused_with(conversation(messages, ToolChoice::Auto));
        }
    }
    let ordinary = conversation(asked("What does <tool_call> mean?"), ToolChoice::Auto);
    answer(&engine, request(ordinary, false, 8)).expect("a question may quote a marker");
}

#[test]
fn a_schema_the_library_cannot_bind_is_still_taken() {
    let engine = engine();
    let mut tools = conversation(
        asked("Find the invoice with the code AB12."),
        ToolChoice::Required,
    );
    tools.tools = vec![tool(
        "find_invoice",
        "Finds an invoice by its code",
        json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "pattern": "[A-Z]{2}[0-9]{2}", "maxLength": 5000 },
                "shop": { "$ref": "#/$defs/shop" }
            },
            "required": ["code"],
            "$defs": { "shop": { "type": "string" } }
        }),
    )];
    let read = answer(&engine, request(tools, false, 256)).expect("the request is answered");
    assert_eq!(read.failure, None);
    assert_eq!(read.calls[0].name, "find_invoice");
    assert!(read.calls[0].arguments["code"].is_string(), "{read:?}");
}

#[test]
fn a_conversation_the_template_refuses_is_an_error_and_the_next_one_is_answered() {
    let engine = engine();
    let no_role = conversation(vec![json!({ "content": "Hello" })], ToolChoice::Auto);
    assert!(matches!(
        answer(&engine, request(no_role, false, 8)),
        Err(RequestError::Failed(_))
    ));
    answer(
        &engine,
        request(conversation(asked(QUESTION), ToolChoice::Auto), false, 8),
    )
    .expect("the next request is answered");
}

/// The messages hold a call but no tool is offered, so the answer is bound by the request's own
/// grammar as any other.
#[test]
fn a_past_call_without_tools_in_effect_leaves_the_answer_to_the_request() {
    let engine = engine();
    let mut messages = asked(QUESTION);
    messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "get_weather", "arguments": { "city": "Paris" } }
        }]
    }));
    messages.push(json!({ "role": "tool", "tool_call_id": "call_1", "content": "19 degrees" }));
    let mut tools = conversation(messages, ToolChoice::Auto);
    tools.tools.clear();
    let mut structured = request(tools, false, 128);
    structured.sampler_config = SamplerConfig::new()
        .shift(ShiftStep::Grammar {
            source: GrammarSource::JsonSchema(json!({
                "type": "object",
                "properties": { "degrees": { "type": "integer" } },
                "required": ["degrees"],
                "additionalProperties": false
            })),
        })
        .sample(crate::sampler_config::SampleStep::Greedy);
    let mut completion = engine
        .complete(structured, RequestClass::Standard)
        .completion;
    let start = completion
        .started
        .blocking_recv()
        .expect("the engine reports the start")
        .expect("the request is taken");
    assert!(!start.reads_tool_calls);
    let answer: Value = serde_json::from_str(
        &completion
            .stream
            .blocking_completed()
            .expect("the answer finishes"),
    )
    .expect("the answer is JSON");
    assert_eq!(answer, json!({ "degrees": 19 }));
}

/// TCL-14: over a 4,000-token answer, the grammar that waits for a call takes no longer for the
/// last quarter of the tokens than for the first, a quarter more allowed for noise.
#[test]
fn waiting_for_a_call_costs_the_same_late_in_a_long_answer() {
    const TOKENS: usize = 4_000;
    let model = test_utils::load_test_model();
    let words = model
        .language_model
        .str_to_token(
            "The bike cost 420 euros and was paid in March. ",
            anet_lm::model::AddBos::Never,
        )
        .expect("the text is read");
    let mut waiting = CallConstraint::from_the_first_call(
        &model.language_model,
        &RenderedCalls {
            grammar: r#"root ::= "<tool_call>" [a-z]+ "</tool_call>""#.to_string(),
            triggers: vec![CallTrigger {
                word: Some("<tool_call>\n".to_string()),
                pattern: "<tool_call>\n".to_string(),
            }],
            generation_prompt: String::new(),
        },
    )
    .expect("the grammar is built");
    let mut quarters = Vec::new();
    for _ in 0..4 {
        let started = Instant::now();
        for index in 0..TOKENS / 4 {
            let token = words[index % words.len()];
            assert!(waiting.accepts(token).expect("the grammar is asked"));
            waiting.advance(token).expect("the grammar moves on");
        }
        quarters.push(started.elapsed());
    }
    println!("a quarter of {TOKENS} tokens each: {quarters:?}");
    assert!(
        quarters[3] <= quarters[0].mul_f64(1.25),
        "the last quarter took longer than the first: {quarters:?}"
    );
}
