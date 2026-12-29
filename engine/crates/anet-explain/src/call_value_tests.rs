//! Which values and names a call's grammar accepts (specs/0170, TCL-3 and TCL-4).

use anet_lm::token::LmToken;
use serde_json::{json, Value};

use super::call_grammar_tests::{byte_tokens, is_read, rendered_with, tool};
use super::CallConstraint;
use crate::grammar_engine::TokenConstraint;
use crate::own_tool_format::OwnToolFormat;
use crate::template::TemplateSettings;
use crate::tool_conversation::{ToolChoice, ToolConversation};
use crate::tool_templates::{MARKED_TEMPLATE, PYTHON_STYLE_TEMPLATE};

/// Whether the grammar for `tool` takes the whole of `answer`, which its reader then reads.
fn is_accepted(tool: &Value, template: &str, answer: &str) -> bool {
    let model = crate::small_models::model_with_tokens(&[]);
    let model = &model.language_model;
    let bytes = byte_tokens(model);
    let rendering =
        rendered_with(&json!([tool]), template, "auto", false, None).expect("a rendering");
    let grammar = rendering.values["grammar"].as_str().expect("a text");
    let mut constraint = CallConstraint::from_grammar_text(model, grammar).expect("a constraint");
    let tokens: Vec<LmToken> = answer
        .bytes()
        .map(|byte| bytes[usize::from(byte)])
        .collect();
    let accepted = constraint.accepted_run(&tokens).expect("an answer") == tokens.len();
    if accepted {
        assert!(
            is_read(&rendering, &[(None, answer.to_string())]),
            "{answer}"
        );
    }
    accepted
}

fn python_style(arguments: &str) -> String {
    format!("<|tool_call_start|>[note({arguments})]<|tool_call_end|>")
}

fn marked(arguments: &str) -> String {
    format!("<tool_call>\n{{\"name\": \"note\", \"arguments\": {{{arguments}}}}}\n</tool_call>")
}

#[test]
fn a_number_is_accepted_where_it_has_a_value() {
    let note = tool("note", json!({ "share": { "type": "number" } }));
    let many_digits = "9".repeat(250);
    let many_digits_and_exponent = format!("{many_digits}e99");
    for (number, expected) in [
        ("0", true),
        ("-12.5", true),
        ("1e-300", true),
        ("1e-999", true),
        ("9999999999999999e279", true),
        ("2.5E+120", true),
        ("1e280", false),
        ("1e999", false),
        (many_digits.as_str(), false),
        (many_digits_and_exponent.as_str(), false),
    ] {
        for (template, answer) in [
            (
                PYTHON_STYLE_TEMPLATE,
                python_style(&format!("share={number}")),
            ),
            (MARKED_TEMPLATE, marked(&format!("\"share\": {number}"))),
        ] {
            assert_eq!(is_accepted(&note, template, &answer), expected, "{answer}");
        }
    }
}

#[test]
fn an_integer_is_accepted_while_it_fits_into_64_bits() {
    let note = tool("note", json!({ "line": { "type": "integer" } }));
    for (number, expected) in [
        ("18439999999999999999", true),
        ("9999999999999999999", true),
        ("-8999999999999999999", true),
        ("18450000000000000000", false),
        ("-9999999999999999999", false),
        ("100000000000000000000", false),
    ] {
        for (template, answer) in [
            (
                PYTHON_STYLE_TEMPLATE,
                python_style(&format!("line={number}")),
            ),
            (MARKED_TEMPLATE, marked(&format!("\"line\": {number}"))),
        ] {
            assert_eq!(is_accepted(&note, template, &answer), expected, "{answer}");
        }
    }
}

/// Half of a character that takes two `\u` escapes is no text, and a JSON reader refuses it. The
/// marked call is bound by the string rule of the tool's schema, the Python one by its format's.
#[test]
fn an_escape_is_accepted_where_it_stands_for_a_character() {
    let note = tool("note", json!({ "text": { "type": "string" } }));
    for (text, expected) in [
        (r#"\"oat\" \\ milk"#, true),
        (r"\b\f\n\r\t", true),
        (r"caf\u00e9", true),
        (r"\ud7ff\uE000", true),
        (r"\ud83d\ude42", true),
        (r"\uD83D\uDE42 oat", true),
        (r"\ud83d", false),
        (r"\ud83d oat", false),
        (r"\ud83d\n", false),
        (r"\ud83d\u0041", false),
        (r"\ud83d\ud83d", false),
        (r"\ude42", false),
        (r"\u00g9", false),
        (r"\q", false),
    ] {
        for (template, answer) in [
            (
                PYTHON_STYLE_TEMPLATE,
                python_style(&format!("text=\"{text}\"")),
            ),
            (MARKED_TEMPLATE, marked(&format!("\"text\": \"{text}\""))),
        ] {
            assert_eq!(is_accepted(&note, template, &answer), expected, "{answer}");
        }
    }
}

/// A raw backslash or control character at the place where a name leaves the tool's own ones.
#[test]
fn a_name_the_tool_does_not_have_is_written_as_json() {
    let mut note = tool("note", json!({ "text": { "type": "string" } }));
    note["function"]["parameters"]["additionalProperties"] = json!(true);
    for (name, expected) in [
        ("other", true),
        ("tent", true),
        ("\\q", false),
        ("te\\q", false),
        ("te\n", false),
    ] {
        let answer = marked(&format!("\"{name}\": \"1\""));
        assert_eq!(
            is_accepted(&note, MARKED_TEMPLATE, &answer),
            expected,
            "{answer:?}"
        );
    }
}

/// Whether an answer of the engine with `tool` in effect may be `answer`.
fn may_be_answered(tool: Value, answer: &str) -> bool {
    let model = crate::small_models::model_with_tokens(&[]);
    let model = &model.language_model;
    let bytes = byte_tokens(model);
    let conversation = ToolConversation {
        messages: vec![json!({ "role": "user", "content": "Tidy my notes." })],
        tools: vec![tool],
        choice: ToolChoice::Auto,
        several_calls: false,
    };
    let mut constraint = OwnToolFormat::of(MARKED_TEMPLATE, "<s>", "</s>", None)
        .expect("a tool format")
        .call_reading(model, &conversation, &TemplateSettings::none())
        .expect("a grammar")
        .constraint
        .expect("a constraint");
    let tokens: Vec<LmToken> = answer
        .bytes()
        .map(|byte| bytes[usize::from(byte)])
        .collect();
    constraint.accepted_run(&tokens).expect("an answer") == tokens.len()
}

/// A pattern may allow what cannot stand in a JSON text, such as a raw quote.
#[test]
fn a_pattern_binds_a_text_and_does_not_widen_it() {
    for (pattern, text, expected) in [
        ("^.+$", "oat milk", true),
        ("^.+$", "\\\"oat\\\" milk", true),
        ("^.+$", "oat\" milk", false),
        ("^[A-Z]{3}$", "OAT", true),
        ("^[A-Z]{3}$", "oat", false),
        ("^[A-Z]{3}$", "OATS", false),
    ] {
        for schema in [
            json!({ "type": "string", "pattern": pattern }),
            json!({ "pattern": pattern }),
        ] {
            let note = tool("note", json!({ "text": schema }));
            let answer = marked(&format!("\"text\": \"{text}\""));
            assert_eq!(
                may_be_answered(note, &answer),
                expected,
                "{pattern} {answer}"
            );
        }
    }
}
