//! The tool format boundary: rendering, reading, and every failure as an error
//! (specs/0170, TCL-1, TCL-10, TCL-13).

use anet_lm::tool_format::{ToolAnswerReader, ToolFormat, ToolFormatError};
use serde_json::{json, Value};

const TEMPLATE_WITH_TOOLS: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n<tools>' }}
{%- for tool in tools %}{{- '\n' + (tool | tojson) }}{%- endfor %}
{{- '\n</tools><|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'tool' %}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + (message.content or '') }}
{%- if message.tool_calls %}
{%- for tool_call in message.tool_calls %}
{%- set call = tool_call.function %}
{{- '\n<tool_call>\n{"name": "' + call.name + '", "arguments": ' + (call.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

fn request(parameters: Value, tool_choice: &str) -> String {
    json!({
        "messages": [{ "role": "user", "content": "What did I pay for the bike?" }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "find_invoice",
                "description": "Finds an invoice",
                "parameters": parameters
            }
        }],
        "tool_choice": tool_choice,
        "parallel_tool_calls": false,
        "enable_thinking": true,
        "template_variables": {},
        "time": 1_766_577_600
    })
    .to_string()
}

fn any_arguments() -> Value {
    json!({ "type": "object" })
}

fn format() -> ToolFormat {
    ToolFormat::new(TEMPLATE_WITH_TOOLS, "", "<|im_end|>").expect("the template is read")
}

fn rendered(parameters: Value, tool_choice: &str) -> Value {
    let text = format()
        .render(&request(parameters, tool_choice))
        .expect("the conversation is rendered");
    serde_json::from_str(&text).expect("the library returns JSON")
}

fn reader(rendered: &Value) -> ToolAnswerReader {
    ToolAnswerReader::new(
        rendered["format_id"].as_i64().expect("a number") as i32,
        rendered["generation_prompt"].as_str().expect("a text"),
        rendered["parser"].as_str().expect("a text"),
    )
    .expect("the reader is built")
}

#[test]
fn a_conversation_with_tools_is_rendered_with_the_grammar_of_its_calls() {
    let auto = rendered(any_arguments(), "auto");
    assert!(auto["prompt"].as_str().unwrap().contains("find_invoice"));
    assert!(auto["grammar"].as_str().unwrap().contains("find_invoice"));
    assert_eq!(auto["grammar_lazy"], true);
    let marker = auto["triggers"][0]["word"].as_str().unwrap();
    assert_eq!(marker.trim_end(), "<tool_call>");

    let required = rendered(any_arguments(), "required");
    assert_eq!(required["grammar_lazy"], false);
    assert_eq!(required["prompt"], auto["prompt"]);
}

#[test]
fn an_answer_is_read_whole_and_in_part() {
    let reader = reader(&rendered(any_arguments(), "auto"));
    let answer = "Let me look.\n<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bike\"}}\n</tool_call>";
    let whole: Value = serde_json::from_str(&reader.read(answer, false).unwrap()).unwrap();
    assert_eq!(whole["content"].as_str().unwrap().trim(), "Let me look.");
    assert_eq!(whole["tool_calls"][0]["name"], "find_invoice");
    assert_eq!(whole["tool_calls"][0]["arguments"], r#"{"item": "bike"}"#);

    for end in 1..answer.len() {
        let part: Value =
            serde_json::from_str(&reader.read(&answer[..end], true).unwrap()).unwrap();
        assert!(
            !part["content"].as_str().unwrap().contains('<'),
            "markup reached the text after {end} bytes: {part}"
        );
    }
}

/// The reader runs on the engine's thread, which has Rust's default stack of 2 MiB.
#[test]
fn an_answer_nested_too_deeply_is_an_error_and_the_next_one_is_read() {
    let reader = reader(&rendered(any_arguments(), "auto"));
    let deep = |levels: usize| {
        format!(
            "<tool_call>\n{{\"name\": \"find_invoice\", \"arguments\": {{\"item\": {}{}}}}}\n</tool_call>",
            "[".repeat(levels),
            "]".repeat(levels)
        )
    };
    let outcome = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            (
                reader.read(&deep(32), false).map(|_| ()),
                reader.read(&deep(100_000), false).map(|_| ()),
                reader.read(&deep(100_000)[..50_000], true).map(|_| ()),
                reader.read("Good.", false).map(|_| ()),
            )
        })
        .expect("the thread starts")
        .join()
        .expect("the thread ends without a panic");
    assert_eq!(
        outcome,
        (
            Ok(()),
            Err(ToolFormatError::Answer),
            Err(ToolFormatError::Answer),
            Ok(())
        )
    );
}

#[test]
fn what_the_library_refuses_is_an_error_that_names_the_step_and_quotes_nothing() {
    assert!(matches!(
        ToolFormat::new("{% if %}", "", ""),
        Err(ToolFormatError::Template)
    ));
    assert!(matches!(
        ToolFormat::new("", "", ""),
        Err(ToolFormatError::Template)
    ));
    let format = format();
    assert_eq!(format.render("not JSON"), Err(ToolFormatError::Render));
    assert_eq!(format.render("a\0b"), Err(ToolFormatError::NulByte));
    let unanchored = json!({
        "type": "object",
        "properties": { "item": { "type": "string", "pattern": "secret-pattern" } }
    });
    let refused = format
        .render(&request(unanchored, "auto"))
        .expect_err("the converter takes only anchored patterns");
    assert_eq!(refused, ToolFormatError::Render);
    assert!(!refused.to_string().contains("secret-pattern"));
    assert!(ToolAnswerReader::new(99, "", "{}").is_err());
    assert!(ToolAnswerReader::new(2, "", "not a parser").is_err());
    format
        .render(&request(any_arguments(), "auto"))
        .expect("the next conversation is rendered");
}

/// The library reads leniently, so a call that ends early comes back with arguments that are not
/// JSON. Whoever takes the call checks them (TCL-4).
#[test]
fn half_a_call_comes_back_with_arguments_that_are_not_json() {
    let reader = reader(&rendered(any_arguments(), "auto"));
    let half = "<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bi";
    for is_partial in [true, false] {
        let message: Value = serde_json::from_str(&reader.read(half, is_partial).unwrap()).unwrap();
        let arguments = message["tool_calls"][0]["arguments"].as_str().unwrap();
        assert!(
            serde_json::from_str::<Value>(arguments).is_err(),
            "{arguments}"
        );
    }
}
