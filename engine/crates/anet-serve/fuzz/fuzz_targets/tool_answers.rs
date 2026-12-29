#![no_main]

mod fuzzer_entry;

use std::sync::OnceLock;

use anet_lm::token::LmToken;
use anet_lm::tool_format::{ToolAnswerReader, ToolFormat};
use libfuzzer_sys::fuzz_target;
use serde_json::{Value, json};

const TOOL_CALL_TEMPLATE: &str = r#"{%- for tool in tools or [] %}{{- (tool | tojson) + '\n' }}{%- endfor %}
{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + (message.content or '') }}
{%- for tool_call in message.tool_calls or [] %}
{{- '\n<tool_call>\n{"name": "' + tool_call.function.name + '", "arguments": ' + (tool_call.function.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

struct Reader(ToolAnswerReader);

// SAFETY: a run reads with it from the fuzzer's one thread.
unsafe impl Sync for Reader {}

static READER: OnceLock<Reader> = OnceLock::new();

fn reader() -> Reader {
    let format = ToolFormat::new(TOOL_CALL_TEMPLATE, "", "<|im_end|>", None).expect("the template");
    let request = json!({
        "messages": [{ "role": "user", "content": "What did I pay for the bike?" }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "find_invoice",
                "parameters": { "type": "object", "properties": { "item": { "type": "string" } } }
            }
        }],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "enable_thinking": true,
        "template_variables": {},
        "time": 1_766_577_600
    });
    let rendered = format.render(&request.to_string()).expect("a prompt");
    Reader(rendered.reader)
}

// A model's answer reaches the chat library's parser token by token
// (specs/0170, TCL-10): whatever a model writes must come back as a message
// or a refusal, and what comes back must be JSON.
fuzz_target!(|data: &[u8]| {
    let answer = String::from_utf8_lossy(data);
    let reader = &READER.get_or_init(reader).0;
    // Where tokens end is the engine's count and may fall inside a character.
    let token_ends: Vec<usize> = data
        .iter()
        .scan(0, |end, byte| {
            *end += usize::from(*byte % 9);
            Some(*end)
        })
        .collect();
    let tokens: Vec<LmToken> = data.iter().map(|byte| LmToken(i32::from(*byte))).collect();
    for is_partial in [true, false] {
        if let Ok(message) = reader.read(&answer, &tokens, &token_ends, is_partial) {
            serde_json::from_str::<Value>(&message).expect("the library returns JSON");
        }
    }
});
