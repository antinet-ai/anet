//! Which templates have a tool format, and what their prompts hold (specs/0170, TCL-1, TCL-2 and
//! TCL-8).

use super::*;
use crate::template_clock::{RenderingTime, TemplateClock};
use crate::tool_conversation::ToolChoice;

const WITH_TOOLS: &str = r#"{%- if tools %}
{{- '<tools>' }}{%- for tool in tools %}{{- '\n' + (tool | tojson) }}{%- endfor %}{{- '\n</tools>\n' }}
{%- endif %}
{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' }}
{%- if message.reasoning_content %}{{- '<think>\n' + message.reasoning_content + '\n</think>\n' }}{%- endif %}
{%- if message.role == 'tool' %}{{- '<tool_response>\n' + message.content + '\n</tool_response>' }}
{%- else %}{{- message.content or '' }}{%- endif %}
{%- for tool_call in message.tool_calls or [] %}
{{- '\n<tool_call>\n{"name": "' + tool_call.function.name + '", "arguments": ' + (tool_call.function.arguments | tojson) + '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

const WITHOUT_TOOLS: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n";

/// It speaks of tools and never writes them.
const TOOLS_NEVER_WRITTEN: &str = "{% if tools %}You may use tools.\n{% endif %}{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n";

fn has_own_format(template: &str) -> bool {
    OwnToolFormat::of(template, "", "<|im_end|>").is_some()
}

#[test]
fn a_model_has_a_tool_format_when_its_template_writes_tools_and_their_calls_can_be_bound() {
    assert!(has_own_format(WITH_TOOLS));
    assert!(!has_own_format(WITHOUT_TOOLS));
    assert!(!has_own_format(TOOLS_NEVER_WRITTEN));
    assert!(!has_own_format("{% if tools %}{{ tools"));
}

fn invoice_conversation(failed: bool) -> ToolConversation {
    let mut result =
        json!({ "role": "tool", "tool_call_id": "call_1", "content": "no such invoice" });
    if failed {
        result["is_error"] = json!(true);
    }
    ToolConversation {
        messages: vec![
            json!({ "role": "user", "content": "What did I pay for the bike?" }),
            json!({
                "role": "assistant",
                "content": "Let me look.",
                "reasoning_content": "They want the invoice.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "find_invoice", "arguments": { "item": "bike" } }
                }]
            }),
            result,
        ],
        tools: vec![json!({
            "type": "function",
            "function": { "name": "find_invoice", "parameters": { "type": "object" } }
        })],
        choice: ToolChoice::Auto,
        several_calls: false,
    }
}

#[test]
fn the_prompt_is_the_templates_own_with_reasoning_calls_and_failed_results() {
    let format = OwnToolFormat::of(WITH_TOOLS, "", "<|im_end|>").expect("a tool format");
    for offers_tools in [true, false] {
        let mut conversation = invoice_conversation(true);
        if !offers_tools {
            conversation.tools.clear();
        }
        let prompt = format
            .prompt(
                &conversation.messages,
                &conversation.tools,
                &TemplateSettings::none(),
            )
            .expect("the conversation is rendered")
            .text;
        assert_eq!(prompt.contains("<tools>"), offers_tools, "{prompt}");
        assert!(prompt.contains("<think>\nThey want the invoice.\n</think>"));
        assert!(prompt.contains("Let me look."));
        assert!(
            prompt.contains("{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bike\"}}")
        );
        assert!(
            prompt.contains(r#"{"error":"no such invoice"}"#),
            "{prompt}"
        );
        assert!(!prompt.contains("is_error"), "{prompt}");
        assert!(prompt.ends_with("<|im_start|>assistant\n"), "{prompt}");
        assert!(!prompt.contains("exactly one JSON object"), "{prompt}");
    }
    let succeeded = invoice_conversation(false);
    let prompt = format
        .prompt(
            &succeeded.messages,
            &succeeded.tools,
            &TemplateSettings::none(),
        )
        .expect("the conversation is rendered")
        .text;
    assert!(
        prompt.contains("<tool_response>\nno such invoice\n"),
        "{prompt}"
    );
}

/// Reads every `.jinja` file of the folder `ANET_TEST_TOOL_TEMPLATES` names and prints which have
/// a tool format; a template that ends the process ends the test.
#[test]
#[ignore = "needs a folder of chat templates"]
fn a_folder_of_templates_is_read_without_ending_the_process() {
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    let mut names: Vec<_> = std::fs::read_dir(folder)
        .expect("the folder is read")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "jinja"))
        .collect();
    names.sort();
    for path in &names {
        let template = std::fs::read_to_string(path).expect("a template");
        let format = OwnToolFormat::of(&template, "<s>", "</s>");
        let marker = format.map(|format| {
            format
                .rendered(
                    &trial_messages(),
                    &trial_tools(),
                    Choice::Free,
                    false,
                    &TemplateSettings::none(),
                )
                .map(|rendered| rendered.triggers)
        });
        println!("{}: {marker:?}", path.display());
    }
    println!("{} templates", names.len());
}

/// [`WITH_TOOLS`] with the time to the second in front of the conversation
/// and in the marker of every call.
fn with_the_time() -> String {
    let marker = "'\\n<tool_call>\\n{\"name\"";
    assert_eq!(WITH_TOOLS.matches(marker).count(), 1);
    let dated = WITH_TOOLS.replace(
        marker,
        "'\\n<tool_call at=' + strftime_now('%H%M%S') + '>\\n{\"name\"",
    );
    format!("{{{{- strftime_now('%H:%M:%S') }}}}\n{dated}")
}

fn required_calls_at(format: &OwnToolFormat, time: RenderingTime) -> RenderedConversation {
    let settings = TemplateSettings {
        clock: TemplateClock::at(time),
        ..TemplateSettings::none()
    };
    format
        .rendered(
            &trial_messages(),
            &trial_tools(),
            Choice::Required,
            false,
            &settings,
        )
        .expect("the conversation is rendered")
}

/// specs/0176, RDO-6: the library learns how a call is written from trial
/// renderings of its own. They take the request's time too, so what binds
/// a call is what the template writes in this conversation. With a time of
/// its own each, two of them differed where the second changed between
/// them, and a model then lost its tool format or did not start.
#[test]
fn the_librarys_own_renderings_take_the_time_of_the_request() {
    let format = OwnToolFormat::of(&with_the_time(), "", "<|im_end|>").expect("a tool format");
    for seconds in [1_000_000_000, 1_000_003_723] {
        let time = RenderingTime::from_seconds(seconds);
        let written = time.written_as("%H%M%S").expect("a time");
        let grammar = required_calls_at(&format, time).grammar;
        assert!(
            grammar.contains(&written),
            "the grammar does not hold {written}: {grammar}"
        );
    }
}
