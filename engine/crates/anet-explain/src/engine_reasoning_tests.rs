//! Reasoning apart from the answer on the test model, which thinks in
//! `<think>` blocks (specs/0139, RSN-1, RSN-3, RSN-5, RSN-8, RSN-10 and
//! RSN-11).

use super::*;
use crate::chat::{AnswerPiece, Message};
use crate::grammar_engine::GrammarSource;
use crate::reasoning_split::ReasoningFormat;
use crate::sampler_config::SamplerConfig;
use crate::test_utils;

const OWNER: &str = "application-one";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

fn engine() -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_model(),
        EngineSettings {
            context_cells: 2048,
            sequence_count: NonZeroU32::new(1).expect("non-zero"),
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

fn thinking_request(
    history: Vec<Message>,
    user_message: &str,
    sampler_config: SamplerConfig,
    max_tokens: u32,
) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history,
        user_message: user_message.to_string(),
        tools: None,
        media: Vec::new(),
        sampler_config,
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: Some(std::collections::HashMap::from([(
            "enable_thinking".to_string(),
            true,
        )])),
        fresh_context: true,
        refuse_without_room_for: None,
        owner: OWNER.to_string(),
    }
}

struct ReadAnswer {
    reasoning_pieces: u32,
    hidden_pieces: u32,
    reasoning: String,
    answer: String,
    completed: String,
    reasoning_tokens: u32,
}

fn read_pieces(mut completion: Completion) -> ReadAnswer {
    completion
        .started
        .blocking_recv()
        .expect("the engine read the prompt")
        .expect("the prompt is accepted");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let mut read = ReadAnswer {
        reasoning_pieces: 0,
        hidden_pieces: 0,
        reasoning: String::new(),
        answer: String::new(),
        completed: String::new(),
        reasoning_tokens: 0,
    };
    read.completed = runtime.block_on(async {
        while let Some(piece) = completion.stream.next_token().await {
            match piece.clone() {
                AnswerPiece::Reasoning(text) => {
                    read.reasoning_pieces += 1;
                    read.reasoning.push_str(&text);
                }
                AnswerPiece::Answer(text) if text.is_empty() => read.hidden_pieces += 1,
                AnswerPiece::Answer(text) => read.answer.push_str(&text),
                AnswerPiece::HeldAnswer(_)
                | AnswerPiece::HeldReasoning(_)
                | AnswerPiece::ToolCall(_) => {
                    panic!("a request without tools got {piece:?}")
                }
            }
        }
        completion
            .stream
            .completed()
            .await
            .expect("the answer finishes")
    });
    assert_eq!(completion.stream.reasoning(), read.reasoning);
    read.reasoning_tokens = completion.stream.reasoning_tokens();
    read
}

#[test]
fn the_test_model_is_read_in_the_think_format() {
    let model = test_utils::load_test_model();
    let template = crate::template::select_template(&model.language_model).unwrap();
    let markers = crate::token_selection::ThinkingMarkers::of(&model.language_model).unwrap();
    let format = ReasoningFormat::of(&model.language_model, template.source(), markers).unwrap();
    assert!(matches!(format, Some(ReasoningFormat::Think(_))));
}

#[test]
fn thinking_comes_back_as_reasoning_and_the_answer_without_markers() {
    let engine = engine();
    let read = read_pieces(
        engine
            .complete(
                thinking_request(
                    Vec::new(),
                    "Say hi in one word.",
                    SamplerConfig::greedy(),
                    600,
                ),
                RequestClass::Standard,
            )
            .completion,
    );
    assert!(!read.reasoning.trim().is_empty(), "the model reasoned");
    assert!(!read.answer.trim().is_empty(), "the model answered");
    for text in [&read.reasoning, &read.answer] {
        assert!(!text.contains(THINK_OPEN) && !text.contains(THINK_CLOSE));
    }
    assert_eq!(read.completed, read.answer);
    // The block's tokens and its two markers.
    assert_eq!(read.reasoning_tokens, read.reasoning_pieces + 2);
    assert!(read.hidden_pieces >= 2);
}

#[test]
fn a_thinking_block_withheld_from_a_grammar_comes_back_as_reasoning() {
    let engine = engine();
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "word": { "type": "string" } },
        "required": ["word"]
    });
    let read = read_pieces(
        engine
            .complete(
                thinking_request(
                    Vec::new(),
                    "Give one word for hello, as JSON.",
                    SamplerConfig::greedy().with_grammar(GrammarSource::JsonSchema(schema)),
                    600,
                ),
                RequestClass::Standard,
            )
            .completion,
    );
    assert!(!read.reasoning.trim().is_empty(), "the model reasoned");
    let answer: serde_json::Value = serde_json::from_str(&read.answer).expect("JSON answer");
    assert!(answer["word"].is_string());
    assert_eq!(read.reasoning_tokens, read.reasoning_pieces + 2);
}

#[test]
fn an_earlier_answer_with_its_think_block_reads_as_one_sent_apart() {
    let engine = engine();
    let tokens_of = |assistant: Message| {
        let request = thinking_request(
            vec![Message::new_user("What is 2+2?".to_string()), assistant],
            "And 3+3?",
            SamplerConfig::greedy(),
            16,
        );
        engine
            .tokens(request)
            .blocking_recv()
            .expect("the engine answers")
            .expect("the request renders")
    };
    let old_shape = tokens_of(Message::new_assistant(
        "<think>\nTwo and two.\n</think>\n\n4".to_string(),
    ));
    let apart = tokens_of(Message::new_assistant_with_reasoning(
        "4".to_string(),
        Some("Two and two.".to_string()),
    ));
    assert_eq!(old_shape, apart);
}
