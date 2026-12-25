//! One time for every rendering, in both template engines (specs/0176,
//! RDO-6).

use std::collections::HashMap;

use serde_json::json;

use super::*;
use crate::chat::Message;
use crate::own_tool_format::{OwnToolFormat, TemplateSettings};
use crate::template::{ChatTemplate, ChatTemplateContext};

const A_DAY: i64 = 86_400;
const NOON: RenderingTime = RenderingTime::from_seconds(1_766_577_600);

const TO_THE_SECOND: &str = "%Y-%m-%d %H:%M:%S";
const TEMPLATE: &str = "{{ strftime_now('%Y-%m-%d %H:%M:%S') }}{% if tools %}<tools>{% for tool in tools %}{{ tool | tojson }}{% endfor %}</tools>{% endif %}{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content or '' }}{% for call in message.tool_calls or [] %}<tool_call>\n{\"name\": \"{{ call.function.name }}\", \"arguments\": {{ call.function.arguments | tojson }}}\n</tool_call>{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn settings(clock: &TemplateClock) -> TemplateSettings<'static> {
    TemplateSettings {
        variables: None,
        reasoning_effort: None,
        clock: clock.clone(),
    }
}

fn weather() -> serde_json::Value {
    json!({
        "type": "function",
        "function": { "name": "weather", "parameters": { "type": "object" } }
    })
}

#[test]
fn both_template_engines_write_the_time_they_are_given() {
    let clock = TemplateClock::at(NOON);
    let expected = NOON.written_as(TO_THE_SECOND).expect("the time is written");

    let plain = ChatTemplate::new(TEMPLATE, "", "<|im_end|>").expect("the template is read");
    let context = ChatTemplateContext::new(HashMap::new()).at(clock.clone());
    let without_tools = plain
        .render(&[Message::new_user("hello".to_string())], &context)
        .expect("the conversation is rendered");
    assert!(without_tools.starts_with(&expected), "{without_tools}");
    assert!(clock.was_read());

    let clock = TemplateClock::at(NOON);
    let own = OwnToolFormat::of(TEMPLATE, "", "<|im_end|>").expect("a tool format");
    let with_tools = own
        .prompt(
            &[json!({ "role": "user", "content": "hello" })],
            &[weather()],
            &settings(&clock),
        )
        .expect("the conversation is rendered")
        .text;
    assert!(with_tools.starts_with(&expected), "{with_tools}");
    assert!(clock.was_read());
    assert!(!clock.reads_the_same(NOON, RenderingTime::from_seconds(NOON.seconds() + 1)));
}

#[test]
fn a_template_given_the_date_as_a_variable_reads_the_time() {
    let given = TEMPLATE.replace("strftime_now('%Y-%m-%d %H:%M:%S')", "date_string");
    let own = OwnToolFormat::of(&given, "", "<|im_end|>").expect("a tool format");
    let clock = TemplateClock::at(NOON);
    let prompt = own
        .prompt(
            &[json!({ "role": "user", "content": "hello" })],
            &[weather()],
            &settings(&clock),
        )
        .expect("the conversation is rendered")
        .text;

    let expected = NOON.written_as("%d %b %Y").expect("the date is written");
    assert!(prompt.starts_with(&expected), "{prompt}");
    assert!(clock.was_read());
    let a_second_later = RenderingTime::from_seconds(NOON.seconds() + 1);
    let a_day_later = RenderingTime::from_seconds(NOON.seconds() + A_DAY);
    assert!(clock.reads_the_same(NOON, a_second_later));
    assert!(!clock.reads_the_same(NOON, a_day_later));
}

#[test]
fn a_template_without_a_date_reads_no_time() {
    let undated = TEMPLATE.replace("{{ strftime_now('%Y-%m-%d %H:%M:%S') }}", "");
    let clock = TemplateClock::at(NOON);
    let plain = ChatTemplate::new(&undated, "", "<|im_end|>").expect("the template is read");
    plain
        .render(
            &[Message::new_user("hello".to_string())],
            &ChatTemplateContext::new(HashMap::new()).at(clock.clone()),
        )
        .expect("the conversation is rendered");
    let own = OwnToolFormat::of(&undated, "", "<|im_end|>").expect("a tool format");
    own.prompt(
        &[json!({ "role": "user", "content": "hello" })],
        &[weather()],
        &settings(&clock),
    )
    .expect("the conversation is rendered");

    assert!(!clock.was_read());
}

#[test]
fn a_format_that_cannot_be_written_fails_the_rendering() {
    let plain = ChatTemplate::new(
        "{% for message in messages %}{{ message.content }}{% endfor %}{% if messages | length > 1 %}{{ strftime_now('%') }}{% endif %}",
        "",
        "",
    )
    .expect("the template is read");
    let messages = ["one", "two"].map(|text| Message::new_user(text.to_string()));

    assert!(plain
        .render(&messages, &ChatTemplateContext::new(HashMap::new()))
        .is_err());
}
