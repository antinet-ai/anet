//! Reasoning in a request's history and the effort a template reads
//! (specs/0139, RSN-7 to RSN-9). The channel-format template is read from
//! the model file `ANET_TEST_CHANNEL_MODEL` names, so no model's own text is
//! copied into the repository.

use super::{split_earlier_answer, ChannelMarkers, ReasoningFormat};
use crate::chat::Message;
use crate::sampler_config::ReasoningEffort;
use crate::template::{ChatTemplate, TemplateSettings};
use crate::token_selection::ThinkingMarkers;
use anet_lm::token::LmToken;

/// The answer GPT-OSS 20B gave on the GTX laptop on 2026-12-06, as a
/// client sent it back in the next request's history.
const MEASURED_OLD_ANSWER: &str = "<|channel|>analysis<|message|>User wants a greeting.<|end|><|start|>assistant<|channel|>final<|message|>Hi!";

/// Marker ids are not read by the history split, which works on text.
fn channel_format() -> Option<ReasoningFormat> {
    Some(ReasoningFormat::Channel(ChannelMarkers {
        start: LmToken::new(1),
        message: LmToken::new(2),
        end: LmToken::new(3),
    }))
}

fn think_format() -> Option<ReasoningFormat> {
    Some(ReasoningFormat::Think(ThinkingMarkers::from_tokens(
        LmToken::new(1),
        LmToken::new(2),
    )))
}

fn channel_template() -> ChatTemplate {
    let path = std::env::var_os("ANET_TEST_CHANNEL_MODEL")
        .expect("Set ANET_TEST_CHANNEL_MODEL to a channel-format model's GGUF file");
    let header = anet_gguf::read(std::path::Path::new(&path)).expect("the model's header");
    let text = header
        .string("tokenizer.chat_template")
        .expect("a string template")
        .expect("the model has a chat template");
    ChatTemplate::new(text, "", "").expect("the template compiles")
}

fn context(effort: Option<ReasoningEffort>) -> TemplateSettings<'static> {
    TemplateSettings {
        reasoning_effort: effort.map(ReasoningEffort::word),
        ..TemplateSettings::none()
    }
}

#[test]
fn an_old_channel_answer_in_history_is_split_into_reasoning_and_content() {
    let (reasoning, content) = split_earlier_answer(channel_format(), MEASURED_OLD_ANSWER)
        .expect("readable")
        .expect("it holds markup");
    assert_eq!(reasoning, "User wants a greeting.");
    assert_eq!(content, "Hi!");
}

#[test]
fn an_answer_without_markup_is_left_as_it_is() {
    assert_eq!(split_earlier_answer(channel_format(), "Hi!").unwrap(), None);
    assert_eq!(split_earlier_answer(think_format(), "Hi!").unwrap(), None);
    assert_eq!(
        split_earlier_answer(None, MEASURED_OLD_ANSWER).unwrap(),
        None
    );
}

#[test]
fn an_old_channel_answer_that_cannot_be_read_is_an_error() {
    for content in [
        "<|channel|>notes<|message|>x<|end|>",
        "<|channel|>commentary to=functions.read<|message|>{}",
        " to=functions.read<|channel|>commentary<|message|>{}",
    ] {
        assert!(
            split_earlier_answer(channel_format(), content).is_err(),
            "{content}"
        );
    }
}

#[test]
fn an_old_think_answer_is_split_whether_the_model_or_the_prompt_opened_the_block() {
    for (content, expected_reasoning) in [
        ("<think>\nTwo and two.\n</think>\n\n4", "Two and two."),
        ("Two and two.\n</think>\n\n4", "Two and two."),
    ] {
        let (reasoning, answer) = split_earlier_answer(think_format(), content)
            .unwrap()
            .expect("it holds markup");
        assert_eq!(
            (reasoning.as_str(), answer.as_str()),
            (expected_reasoning, "4")
        );
    }
}

#[test]
fn the_measured_failing_history_renders_once_split() {
    let template = channel_template();
    let old_shape = [
        Message::new_user("Say hi.".to_string()),
        Message::new_assistant(MEASURED_OLD_ANSWER.to_string()),
        Message::new_user("Again.".to_string()),
    ];
    let refused = template
        .render(&old_shape, &context(None))
        .expect_err("the template refuses markup in content");
    assert!(refused.to_string().contains("<|channel|>"));

    let (reasoning, content) = split_earlier_answer(channel_format(), MEASURED_OLD_ANSWER)
        .unwrap()
        .unwrap();
    let split = [
        Message::new_user("Say hi.".to_string()),
        Message::new_assistant_with_reasoning(content, Some(reasoning)),
        Message::new_user("Again.".to_string()),
    ];
    let rendered = template.render(&split, &context(None)).expect("renders");
    assert!(rendered.contains("<|start|>assistant<|channel|>final<|message|>Hi!<|end|>"));
    // Earlier reasoning is dropped by the template for inference.
    assert!(!rendered.contains("User wants a greeting."));
}

#[test]
fn the_effort_reaches_a_template_that_reads_it() {
    let template = channel_template();
    let messages = [Message::new_user("Hi".to_string())];
    let render = |effort| template.render(&messages, &context(effort)).unwrap();
    assert!(render(Some(ReasoningEffort::Low)).contains("Reasoning: low"));
    assert!(render(Some(ReasoningEffort::Medium)).contains("Reasoning: medium"));
    assert!(render(Some(ReasoningEffort::High)).contains("Reasoning: high"));
    // No effort leaves the template's own default.
    assert!(render(None).contains("Reasoning: medium"));
}

#[test]
fn a_template_that_does_not_read_the_effort_is_given_none() {
    let plain = ChatTemplate::new(
        "{% for message in messages %}{{ message.content }}{% endfor %}",
        "",
        "",
    )
    .unwrap();
    let messages = [Message::new_user("Hi".to_string())];
    assert_eq!(
        plain
            .render(&messages, &context(Some(ReasoningEffort::High)))
            .unwrap(),
        plain.render(&messages, &context(None)).unwrap()
    );

    let reading = ChatTemplate::new(
        "{% if reasoning_effort is defined %}{{ reasoning_effort }}{% else %}unset{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}",
        "",
        "",
    )
    .unwrap();
    assert_eq!(
        reading
            .render(&messages, &context(Some(ReasoningEffort::Low)))
            .unwrap(),
        "lowHi"
    );
    assert_eq!(
        reading.render(&messages, &context(None)).unwrap(),
        "unsetHi"
    );
}

#[test]
fn history_reasoning_reaches_the_template_under_both_names() {
    let template = ChatTemplate::new(
        "{% for message in messages %}[{{ message.reasoning_content }}|{{ message.thinking }}]{{ message.content }}{% endfor %}",
        "",
        "",
    )
    .unwrap();
    let messages = [
        Message::new_user("Q".to_string()),
        Message::new_assistant_with_reasoning("A".to_string(), Some("R".to_string())),
        Message::new_user("Q2".to_string()),
    ];
    let rendered = template.render(&messages, &context(None)).unwrap();
    assert_eq!(rendered, "[|]Q[R|R]A[|]Q2");
}
