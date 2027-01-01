//! What the chat templates of published files make of a conversation with a
//! tool, a call and its result, one JSON line each, to compare with the
//! template engine their makers use (specs/0192, FAM-10).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

use super::*;
use crate::template::ChatTemplate;
use crate::template_clock::{RenderingTime, TemplateClock};
use crate::template_thinking::leaves_thinking_off;

/// The time every template is given, by both renderers.
const TIME: RenderingTime = RenderingTime::from_seconds(1_798_000_000);

fn tools() -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {
            "name": "find_invoice",
            "description": "Finds an invoice by what was bought.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item": { "type": "string", "description": "What was bought" },
                    "year": { "type": "integer" }
                },
                "required": ["item"]
            }
        }
    })]
}

fn conversations() -> Vec<(&'static str, Vec<Value>)> {
    let asked = json!({ "role": "user", "content": "What did I pay for the bike in 2026?" });
    let call = json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call00001",
            "type": "function",
            "function": {
                "name": "find_invoice",
                "arguments": { "item": "bike", "year": 2026 }
            }
        }]
    });
    let result = json!({
        "role": "tool",
        "tool_call_id": "call00001",
        "name": "find_invoice",
        "content": "{\"total\": 480, \"currency\": \"EUR\"}"
    });
    let answer = json!({ "role": "assistant", "content": "You paid 480 euros." });
    let next = json!({ "role": "user", "content": "And the helmet?" });
    let system = json!({ "role": "system", "content": "You are terse." });
    vec![
        ("tool_offered", vec![asked.clone()]),
        ("tool_offered_system", vec![system, asked.clone()]),
        (
            "tool_result",
            vec![asked.clone(), call.clone(), result.clone()],
        ),
        ("tool_then_turn", vec![asked, call, result, answer, next]),
    ]
}

/// Reads the `.jinja` files of the folder `ANET_TEST_TEMPLATES` and writes
/// to the file `ANET_TEST_TOOL_PROMPTS`.
#[test]
#[ignore = "needs a folder of templates and the other renderer's answers"]
fn writes_what_templates_make_of_a_tool_call_and_its_result() {
    let place = |name: &str| {
        PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} names a place")))
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(place("ANET_TEST_TEMPLATES"))
        .expect("the folder is read")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|ending| ending == "jinja"))
        .collect();
    files.sort();
    let mut out = std::fs::File::create(place("ANET_TEST_TOOL_PROMPTS")).expect("the file is made");
    for file in files {
        let text = std::fs::read_to_string(&file).expect("the template is read");
        let name = file.file_stem().unwrap_or_default().to_string_lossy();
        let format = OwnToolFormat::of(&text, "<BOS>", "<EOS>", None);
        let own_choice = ChatTemplate::new(&text, "<BOS>", "<EOS>")
            .is_ok_and(|template| leaves_thinking_off(&template))
            .then_some(false);
        for (conversation, messages) in conversations() {
            for (flag, thinks) in [
                ("plain", own_choice),
                ("off", Some(false)),
                ("on", Some(true)),
            ] {
                let variables: HashMap<String, bool> = thinks
                    .map(|thinks| (THINKING_VARIABLE.to_string(), thinks))
                    .into_iter()
                    .collect();
                let settings = TemplateSettings {
                    variables: Some(&variables),
                    reasoning_effort: None,
                    clock: TemplateClock::at(TIME),
                };
                let ours = match &format {
                    None => json!({ "error": "no tool format" }),
                    Some(format) => match format.prompt(&messages, &tools(), &settings) {
                        Ok(prompt) => json!({ "text": prompt.text }),
                        Err(error) => json!({ "error": error.to_string() }),
                    },
                };
                let line = json!({
                    "template": name,
                    "conversation": conversation,
                    "flag": flag,
                    "ours": ours,
                });
                writeln!(out, "{line}").expect("the line is written");
            }
        }
    }
}
