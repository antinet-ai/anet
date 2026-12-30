//! Reading calls out of answers in the formats models use, one character at a time
//! (specs/0170, TCL-4 and TCL-5).

use anet_lm::tool_format::{RenderedTools, ToolFormat};
use serde_json::json;

use super::*;
use crate::engine_request::{read_with_calls, WrittenToken};
use crate::reasoning_split::TokenPlace;
use crate::tool_templates::{MARKED_TEMPLATE, PYTHON_STYLE_TEMPLATE, UNMARKED_TEMPLATE};

fn reader_of(template: &str) -> CallReader {
    let format = ToolFormat::new(template, "", "<|end|>", None).expect("the template is read");
    let RenderedTools { json, reader } = format
        .render(
            &json!({
                "messages": [{ "role": "user", "content": "What did I pay for the bike?" }],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "find_invoice",
                        "description": "Finds an invoice",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "item": { "type": "string" },
                                "line": { "type": "integer" }
                            },
                            "required": ["item"]
                        }
                    }
                }],
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "enable_thinking": true,
                "template_variables": {},
                "time": 1_766_577_600
            })
            .to_string(),
        )
        .expect("the conversation is rendered");
    let rendered: Value = serde_json::from_str(&json).expect("the library returns JSON");
    let triggers: Vec<CallTrigger> =
        serde_json::from_value(rendered["triggers"].clone()).expect("the triggers");
    CallReader::new(reader, CallStart::of(&triggers, false))
}

/// A reader of the marked format after the model wrote `answer`.
pub(crate) fn marked_reader_after(answer: &str) -> CallReader {
    let mut reader = reader_of(MARKED_TEMPLATE);
    reader.push_written(answer, None);
    reader.push_answer_text(answer, answer);
    reader
}

struct Read {
    sent_before_the_end: String,
    calls_before_the_end: Vec<ToolCall>,
    text: String,
    calls: Vec<ToolCall>,
}

fn read(template: &str, answer: &str, was_cut: bool) -> Read {
    let mut reader = reader_of(template);
    let mut text = String::new();
    let mut calls = Vec::new();
    for character in answer.chars() {
        let written = character.to_string();
        reader.push_written(&written, None);
        text.push_str(&reader.push_answer_text(&written, &written));
        let newly = reader.newly_read().expect("the answer so far is read");
        text.push_str(&newly.text);
        calls.extend(newly.calls);
    }
    let sent_before_the_end = text.clone();
    let calls_before_the_end = calls.clone();
    let rest = reader.finish(was_cut).expect("the answer is read");
    text.push_str(&rest.text);
    calls.extend(rest.calls);
    Read {
        sent_before_the_end,
        calls_before_the_end,
        text,
        calls,
    }
}

fn call(item: &str) -> ToolCall {
    ToolCall {
        name: "find_invoice".to_string(),
        arguments: json!({ "item": item }),
    }
}

const TWO_CALLS: &str = "Let me look.\n<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bike\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"helmet\"}}\n</tool_call>";

#[test]
fn text_goes_out_at_once_and_each_call_whole() {
    let read = read(MARKED_TEMPLATE, TWO_CALLS, false);
    assert_eq!(read.sent_before_the_end, "Let me look.");
    assert_eq!(read.calls_before_the_end, [call("bike")]);
    assert_eq!(read.text, "Let me look.");
    assert_eq!(read.calls, [call("bike"), call("helmet")]);
}

#[test]
fn text_that_only_looks_like_a_call_is_text() {
    for answer in [
        "Use <tool as a prefix, and a < b.",
        "It ends in <tool_ca",
        "Trailing space  ",
        "Prices in € and ₺ <",
    ] {
        let read = read(MARKED_TEMPLATE, answer, false);
        assert_eq!(read.text, answer);
        assert!(read.calls.is_empty());
    }
}

#[test]
fn an_answer_cut_inside_a_call_keeps_the_text_before_it_and_no_markup() {
    let first_call_ends = TWO_CALLS
        .find("</tool_call>")
        .expect("the first call's end");
    for cut_at in TWO_CALLS.find("<tool_call>").expect("the first call")..first_call_ends {
        let read = read(MARKED_TEMPLATE, &TWO_CALLS[..cut_at + 11], true);
        assert_eq!(read.text, "Let me look.", "cut at {cut_at}");
        assert!(read.calls.is_empty(), "cut at {cut_at}");
    }
    let cut_in_the_second = read(MARKED_TEMPLATE, &TWO_CALLS[..TWO_CALLS.len() - 20], true);
    assert_eq!(cut_in_the_second.text, "Let me look.");
    assert_eq!(cut_in_the_second.calls, [call("bike")]);
}

#[test]
fn a_format_without_a_marker_shows_no_part_of_a_call() {
    let answer = "{\"name\": \"find_invoice\", \"parameters\": {\"item\": \"bike\"}}";
    let as_call = read(UNMARKED_TEMPLATE, answer, false);
    assert_eq!(as_call.sent_before_the_end, "");
    assert_eq!(as_call.text, "");
    assert_eq!(as_call.calls, [call("bike")]);

    let prose = "The bike cost 420 euros, paid in March.";
    let as_text = read(UNMARKED_TEMPLATE, prose, false);
    assert_eq!(as_text.text, prose);
    assert!(as_text.sent_before_the_end.len() > prose.len() / 2);
    assert!(as_text.calls.is_empty());
}

/// The answer as a model writes it whose vocabulary has the format's markers as control tokens.
fn read_with_control_markers(answer: &str, was_cut: bool) -> (String, Vec<ToolCall>) {
    const MARKERS: [&str; 2] = ["<tool_call>", "</tool_call>"];
    let mut reader = reader_of(MARKED_TEMPLATE);
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut rest = answer;
    while let Some(character) = rest.chars().next() {
        let marker = MARKERS.into_iter().find(|marker| rest.starts_with(marker));
        let (written, after) = rest.split_at(marker.map_or(character.len_utf8(), str::len));
        rest = after;
        // As the engine gives it a token, a marker being no text of the answer.
        let as_text = if marker.is_some() { "" } else { written };
        let newly = read_with_calls(
            &mut reader,
            TokenPlace::Answer,
            WrittenToken {
                token: anet_lm::token::LmToken(0),
                written,
                is_special: marker.is_some(),
            },
            as_text.to_string(),
        )
        .expect("the answer so far is read");
        text.push_str(&newly.text);
        calls.extend(newly.calls);
    }
    let end = reader.finish(was_cut).expect("the answer is read");
    text.push_str(&end.text);
    calls.extend(end.calls);
    (text, calls)
}

#[test]
fn a_call_marked_with_control_tokens_is_a_call_and_its_markers_are_no_text() {
    let whole = read_with_control_markers(TWO_CALLS, false);
    assert_eq!(whole.0, "Let me look.");
    assert_eq!(whole.1, [call("bike"), call("helmet")]);

    let cut_at = TWO_CALLS.find("bike").expect("the first argument");
    let cut = read_with_control_markers(&TWO_CALLS[..cut_at], true);
    assert_eq!(cut, ("Let me look.".to_string(), Vec::new()));

    let stray = read_with_control_markers("Nothing </tool_call>to look up.", false);
    assert_eq!(stray, ("Nothing to look up.".to_string(), Vec::new()));
}

#[test]
fn a_call_the_format_does_not_allow_fails_the_answer() {
    let mut reader = reader_of(MARKED_TEMPLATE);
    let broken = "<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bi";
    reader.push_written(broken, None);
    assert_eq!(reader.push_answer_text(broken, broken), "");
    assert_eq!(
        reader.finish(false).map(|_| ()),
        Err(GenerationFailure::UnreadableToolCall)
    );
}

/// specs/0170, TCL-14.
#[test]
fn text_is_not_read_again_while_no_call_has_begun() {
    let mut reader = reader_of(MARKED_TEMPLATE);
    for _ in 0..10_000 {
        reader.push_written("word ", None);
        reader.push_answer_text("word ", "word ");
        reader.newly_read().expect("the answer so far is read");
        assert!(reader.held.written.len() <= 1);
    }
    assert_eq!(reader.read_bytes, 0);
}

/// Calls in the formats of published models, read with the templates in the folder
/// `ANET_TEST_TOOL_TEMPLATES` names, so that no model's own text is copied into the repository.
#[test]
#[ignore = "needs a folder of chat templates"]
fn calls_in_published_formats_are_read() {
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    let answers = [
        (
            "openai-gpt-oss-120b",
            "<|channel|>analysis<|message|>Look it up.<|end|><|start|>assistant<|channel|>commentary to=functions.find_invoice <|constrain|>json<|message|>{\"item\":\"bike\"}",
        ),
        (
            "openai-gpt-oss-120b",
            "<|channel|>analysis<|message|>Look it up.<|end|><|start|>assistant to=functions.find_invoice<|channel|>commentary json<|message|>{\"item\":\"bike\"}",
        ),
        (
            "LFM2.5-8B-A1B",
            "<|tool_call_start|>[find_invoice(item=\"bike\")]<|tool_call_end|>",
        ),
        (
            "Qwen-Qwen3-0.6B",
            "<think>\nLook it up.\n</think>\n\n<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bike\"}}\n</tool_call>",
        ),
        (
            "Qwen3-Coder",
            "<tool_call>\n<function=find_invoice>\n<parameter=item>\nbike\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "unsloth-mistral-Devstral-Small-2507",
            "[TOOL_CALLS]find_invoice[ARGS]{\"item\": \"bike\"}",
        ),
        (
            "meta-llama-Llama-3.1-8B-Instruct",
            "{\"name\": \"find_invoice\", \"parameters\": {\"item\": \"bike\"}}",
        ),
    ];
    for (model, answer) in answers {
        let path = std::path::Path::new(&folder).join(format!("{model}.jinja"));
        let template = std::fs::read_to_string(path).expect("the template");
        assert_eq!(
            read(&template, answer, false).calls,
            [call("bike")],
            "{model}"
        );
    }
}

/// The one argument of the call that `answer` holds.
fn item_of(template: &str, answer: &str) -> Value {
    let calls = read(template, answer, false).calls;
    assert_eq!(calls.len(), 1, "{answer:?}");
    calls[0].arguments["item"].clone()
}

/// specs/0170, TCL-4: models write a text of several lines with real line
/// breaks as well as with escaped ones, and both mean the same text.
#[test]
fn a_line_break_in_an_argument_is_one_line_break_however_it_is_written() {
    let python =
        |text: &str| format!("<|tool_call_start|>[find_invoice(item={text})]<|tool_call_end|>");
    let marked = |text: &str| {
        format!("<tool_call>\n{{\"name\": \"find_invoice\", \"arguments\": {{\"item\": {text}}}}}\n</tool_call>")
    };
    for (written, meant) in [
        ("\"eggs\nmilk\"", "eggs\nmilk"),
        (r#""eggs\nmilk""#, "eggs\nmilk"),
        ("\"eggs\r\n\tmilk\"", "eggs\r\n\tmilk"),
        (r#""eggs\r\n\tmilk""#, "eggs\r\n\tmilk"),
        (r#""eggs\\nmilk""#, r"eggs\nmilk"),
        ("\"eggs\\\\\nmilk\"", "eggs\\\nmilk"),
        ("\"\u{1}\u{1f}\"", "\u{1}\u{1f}"),
        (r#""\ud83d\ude42""#, "🙂"),
    ] {
        assert_eq!(
            item_of(PYTHON_STYLE_TEMPLATE, &python(written)),
            meant,
            "{written:?}"
        );
        assert_eq!(
            item_of(MARKED_TEMPLATE, &marked(written)),
            meant,
            "{written:?}"
        );
    }
    for (written, meant) in [
        ("'eggs\nmilk'", "eggs\nmilk"),
        (r"'eggs\nmilk'", "eggs\nmilk"),
        ("'a \"rye\" loaf\n'", "a \"rye\" loaf\n"),
        (r"'the baker\'s'", "the baker's"),
    ] {
        assert_eq!(
            item_of(PYTHON_STYLE_TEMPLATE, &python(written)),
            meant,
            "{written:?}"
        );
    }
}

/// specs/0170, TCL-4: a longer integer would reach the tool rounded.
#[test]
fn an_integer_is_read_whole_or_not_at_all() {
    for (integer, is_whole) in [
        ("18446744073709551615", true),
        ("-9223372036854775808", true),
        ("18446744073709551617", false),
        ("-9223372036854775809", false),
    ] {
        for (template, answer) in [
            (
                PYTHON_STYLE_TEMPLATE,
                format!("<|tool_call_start|>[find_invoice(line={integer})]<|tool_call_end|>"),
            ),
            (
                MARKED_TEMPLATE,
                format!(
                    "<tool_call>\n{{\"name\": \"find_invoice\", \"arguments\": {{\"line\": {integer}}}}}\n</tool_call>"
                ),
            ),
        ] {
            let mut reader = reader_of(template);
            reader.push_written(&answer, None);
            reader.note_call_message();
            let read = reader.finish(false).map(|rest| rest.calls);
            if is_whole {
                assert_eq!(read.unwrap_or_else(|failure| panic!("{answer}: {failure}"))[0].arguments["line"].to_string(), integer);
            } else {
                assert_eq!(read.err(), Some(GenerationFailure::UnreadableToolCall), "{answer}");
            }
        }
    }
    assert!(!has_an_integer_beyond_64_bits(
        r#"{"text": "99999999999999999999 \" 99999999999999999999", "share": 99999999999999999999.5}"#
    ));
}

/// specs/0190, THK-6.
#[test]
fn text_the_reader_takes_back_fails_the_answer() {
    let mut sent = String::new();
    assert_eq!(super::take_new("It", &mut sent).unwrap(), "It");
    assert_eq!(super::take_new("It is", &mut sent).unwrap(), " is");
    assert_eq!(super::take_new("It is", &mut sent).unwrap(), "");
    assert_eq!(
        super::take_new("It was", &mut sent),
        Err(GenerationFailure::UnreadableAnswer)
    );
    assert_eq!(sent, "It is");
}
