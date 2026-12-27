//! Writes what the chat templates of a folder make of a few conversations,
//! one JSON line each, to compare with another renderer (specs/0183).
//!
//! Usage: `cargo run --release -p anet-explain --example render_templates
//! <folder of .jinja files>`

use std::collections::HashMap;
use std::error::Error;
use std::path::PathBuf;

use anet_explain::chat::Message;
use anet_explain::template::{ChatTemplate, TemplateSettings};
use anet_explain::template_clock::{RenderingTime, TemplateClock};
use serde_json::json;

const BOS: &str = "<BOS>";
const EOS: &str = "<EOS>";
/// Every template is given the same time.
const TIME: RenderingTime = RenderingTime::from_seconds(1_798_000_000);

fn conversations() -> Vec<(&'static str, Vec<Message>)> {
    let user = |t: &str| Message::new_user(t.to_string());
    let assistant = |t: &str| Message::new_assistant(t.to_string());
    let system = |t: &str| Message::new_system(t.to_string());
    vec![
        ("one", vec![user("Hello, what is 2+2?")]),
        ("system", vec![system("You are terse."), user("Hello")]),
        (
            "turns",
            vec![user("What is 2+2?"), assistant("4"), user("And 3+3?")],
        ),
        (
            "system_turns",
            vec![
                system("You are terse."),
                user("What is 2+2?"),
                assistant("4"),
                user("And 3+3?"),
                assistant("6"),
                user("Thanks"),
            ],
        ),
        (
            "thought",
            vec![
                user("What is 2+2?"),
                assistant("<think>\nTwo and two.\n</think>\n\n4"),
                user("And 3+3?"),
            ],
        ),
        (
            "code",
            vec![user(
                "  if a < b && c > \"d\" {\n    x = 'y';\n  }\n\nWhat does <b>this</b> do?\n",
            )],
        ),
        (
            "ends_with_answer",
            vec![user("What is 2+2?"), assistant("4")],
        ),
    ]
}

fn main() -> Result<(), Box<dyn Error>> {
    let folder = std::env::args().nth(1).ok_or("a folder of templates")?;
    let mut files = std::fs::read_dir(folder)?
        .map(|entry| Ok(entry?.path()))
        .collect::<Result<Vec<PathBuf>, std::io::Error>>()?;
    files.retain(|path| {
        path.extension()
            .is_some_and(|extension| extension == "jinja")
    });
    files.sort();
    for file in files {
        let text = std::fs::read_to_string(&file)?;
        let name = file.file_stem().unwrap_or_default().to_string_lossy();
        let loaded = ChatTemplate::new(&text, BOS, EOS);
        for (conversation, messages) in conversations() {
            for (flag, thinks) in [("plain", None), ("off", Some(false)), ("on", Some(true))] {
                let variables: HashMap<String, bool> = thinks
                    .map(|thinks| ("enable_thinking".to_string(), thinks))
                    .into_iter()
                    .collect();
                let settings = TemplateSettings {
                    variables: Some(&variables),
                    reasoning_effort: None,
                    clock: TemplateClock::at(TIME),
                };
                let ours = match &loaded {
                    Ok(template) => match template.render(&messages, &settings) {
                        Ok(text) => json!({ "text": text }),
                        Err(error) => json!({ "error": format!("{error:#}") }),
                    },
                    Err(error) => json!({ "load_error": format!("{error:#}") }),
                };
                println!(
                    "{}",
                    json!({
                        "template": name,
                        "conversation": conversation,
                        "flag": flag,
                        "ours": ours,
                    })
                );
            }
        }
    }
    Ok(())
}
