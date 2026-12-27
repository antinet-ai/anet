//! Which answers the rule against calls holds for, and what an engine takes
//! for the start of one (specs/0170, TCL-16).

use super::*;
use crate::engine_loop::{Command, TextCommand};
use crate::engine_thread::text_requests::TextCompletionRequest;
use crate::grammar_engine::GrammarSource;
use crate::reasoning_split::{AnswerContent, ReasoningReader};
use crate::small_models::model_with_tokens_and_template;
use crate::text_prompt::TextPrompt;
use crate::tool_conversation::{ToolChoice, ToolConversation};
use crate::tool_templates::MARKED_TEMPLATE;

const CHANNEL_TEMPLATE: &str = "{% for message in messages %}<|start|>{{ message.role }}<|message|>{{ message.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}{# <|channel|> #}";

/// The answer to a plain text prompt, and an error where there is none.
fn text_completion(engine: &mut Stepped<'_>) -> Result<String, String> {
    let (started_tx, _started) = tokio::sync::oneshot::channel();
    let (output_tx, mut output) = tokio::sync::mpsc::unbounded_channel();
    engine
        .thread
        .handle(Command::CompleteText(Box::new(TextCommand {
            id: SECOND,
            request: TextCompletionRequest {
                prompt: TextPrompt::Raw {
                    text: "a question".to_string(),
                },
                sampler_config: SamplerConfig::greedy(),
                max_response_tokens: TOKENS,
                fresh_context: true,
                owner: OWNER.to_string(),
            },
            started_tx,
            output_tx,
        })));
    engine.step_until_idle();
    whole_answer(&mut output)
}

/// TCL-16: a request whose tools the model may call is not under the rule.
#[test]
fn a_request_that_offers_tools_has_no_refused_calls() {
    let model = thinking_model();
    let engine = thinking_engine(&model);
    let rule_of = |request: &CompletionRequest| {
        let reasoning = ReasoningReader::for_prompt(
            &model.language_model,
            engine.thread.reasoning_format,
            AnswerContent::Text,
            &[],
        );
        engine.thread.refused_calls(request, &reasoning).is_some()
    };
    let with = |tools, choice| CompletionRequest {
        tools: Some(ToolConversation {
            messages: Vec::new(),
            tools,
            choice,
            several_calls: false,
        }),
        ..request("a question")
    };
    let tool = serde_json::json!({ "type": "function", "function": { "name": "read" } });
    assert!(rule_of(&request("a question")));
    assert!(rule_of(&with(Vec::new(), ToolChoice::Auto)));
    assert!(!rule_of(&with(vec![tool.clone()], ToolChoice::Auto)));
    assert!(!rule_of(&with(vec![tool], ToolChoice::NoCall)));
}

/// TCL-16: an answer in a response format and a completion of plain text
/// hold what they held before, whatever starts a call.
#[test]
fn a_response_format_and_a_text_completion_are_not_under_the_rule() {
    let model = model_with_tokens(&[]);
    let language_model = &model.language_model;
    let every_token: Vec<LmToken> = (0..language_model.n_vocab()).map(LmToken).collect();
    let answers = |starts: Option<CallStarts>| {
        let mut engine = without_drafts(&model);
        let (as_json, _) = run(
            &mut engine,
            long_request(SamplerConfig::default().with_grammar(GrammarSource::any_json_object())),
            starts,
        );
        (as_json, text_completion(&mut engine))
    };
    let unruled = answers(None);
    let ruled = answers(Some(CallStarts::Tokens {
        starts: every_token,
        thinking: None,
    }));
    assert_eq!(ruled, unruled);
    assert!(unruled.1.is_ok_and(|text| !text.is_empty()));
}

/// TCL-19: a thinking block the prompt opened is one for the rule too.
#[test]
fn an_end_in_the_block_the_prompt_opened_closes_it() {
    let template = "{% for message in messages %}{{ message.content }}{% endfor %}\
        {% if add_generation_prompt %}<think>{% endif %}";
    let model = model_with_tokens_and_template(&THINKING_TOKENS, template);
    let mut engine = thinking_engine(&model);
    let answer = scripted_answer(
        &mut engine,
        &model.language_model,
        long_request(SamplerConfig::greedy()),
        &[&["X"], &["<tool_call>", "</s>"], &["Q"], &["</s>"]],
    );
    assert_eq!(answer, Ok("Q".to_string()));
}

/// TCL-16: what starts a call is found when the engine of a model starts.
#[test]
fn a_new_engine_knows_what_starts_a_call_in_its_models_format() {
    let marked = model_with_tokens_and_template(&THINKING_TOKENS, MARKED_TEMPLATE);
    let engine = without_drafts(&marked);
    let expected = CallStarts::Tokens {
        starts: vec![token_of(&marked.language_model, "<tool_call>")],
        thinking: ThinkingMarkers::of(&marked.language_model).expect("a vocabulary"),
    };
    assert_eq!(engine.thread.call_starts.as_deref(), Some(&expected));

    let in_channels = model_with_tokens_and_template(&CHANNEL_TOKENS, CHANNEL_TEMPLATE);
    let engine = without_drafts(&in_channels);
    assert!(matches!(
        engine.thread.call_starts.as_deref(),
        Some(CallStarts::Channel(_))
    ));

    let without_a_format = model_with_tokens(&[]);
    assert!(without_drafts(&without_a_format)
        .thread
        .call_starts
        .is_none());
}
