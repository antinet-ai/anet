//! Reading calls out of answers in the formats models use, one character at a time
//! (specs/0170, TCL-4 and TCL-5).

use anet_lm::tool_format::ToolFormat;
use serde_json::json;

use super::*;
use crate::engine_request::read_with_calls;
use crate::reasoning_split::TokenPlace;

const MARKED_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n<tools>' }}
{%- for tool in tools %}{{- '\n' + (tool | tojson) }}{%- endfor %}
{{- '\n</tools><|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + (message.content or '') }}
{%- for tool_call in message.tool_calls or [] %}
{{- '\n<tool_call>\n{"name": "' + tool_call.function.name + '", "arguments": ' + (tool_call.function.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

/// Calls are bare JSON objects, as some widely used models write them.
const UNMARKED_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|system|>\n' }}
{%- for tool in tools %}{{- (tool | tojson) + '\n' }}{%- endfor %}
{%- endif %}
{%- for message in messages %}
{{- '<|' + message.role + '|>\n' + (message.content or '') }}
{%- for tool_call in message.tool_calls or [] %}
{{- '{"name": "' + tool_call.function.name + '", "parameters": ' + (tool_call.function.arguments | tojson) + '}' }}
{%- endfor %}
{{- '<|end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|assistant|>\n' }}{%- endif %}"#;

fn reader_of(template: &str) -> CallReader {
    let format = ToolFormat::new(template, "", "<|end|>").expect("the template is read");
    let rendered: Value = serde_json::from_str(
        &format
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
                                "properties": { "item": { "type": "string" } },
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
            .expect("the conversation is rendered"),
    )
    .expect("the library returns JSON");
    let triggers: Vec<CallTrigger> =
        serde_json::from_value(rendered["triggers"].clone()).expect("the triggers");
    let reader = ToolAnswerReader::new(
        rendered["format_id"].as_i64().expect("a number") as i32,
        rendered["generation_prompt"].as_str().expect("a text"),
        rendered["parser"].as_str().expect("a text"),
    )
    .expect("the reader is built");
    CallReader::new(reader, CallStart::of(&triggers, false))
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
        reader.push_written(&written);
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
            written,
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
    reader.push_written(broken);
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
        reader.push_written("word ");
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
