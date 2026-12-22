//! A Responses request's `instructions` and `input` items as the
//! chat-completions messages they stand for (specs/0050, RSP-2, RSP-3;
//! specs/0171, CDA-28 to CDA-31).

use super::request::bound;
use super::tool_names::given_name;
use crate::api::left_out;
use crate::api::turns::Turns;
use crate::api::types::ApiMessage;
use crate::errors::ServeError;
use serde_json::{Value, json};

/// The text of an `input_text` or `output_text` part.
fn part_text(part: &Value, item: usize) -> Result<&str, ServeError> {
    part.get("text").and_then(Value::as_str).ok_or_else(|| {
        bound(
            "input",
            format!("item {item}: a text part needs a text string"),
        )
    })
}

/// An `input_image` part as the chat-completions image part the bounds
/// read; `None` for one whose source or format the service does not take,
/// since nothing is fetched, kept or converted.
fn image_part(part: &Value, item: usize) -> Result<Option<Value>, ServeError> {
    // The model reads every image at its own resolution.
    match part.get("detail") {
        None | Some(Value::Null) => {}
        Some(Value::String(detail)) if matches!(detail.as_str(), "auto" | "low" | "high") => {}
        Some(other) => {
            return Err(bound(
                "input",
                format!("item {item}: image detail {other} is not supported; send auto"),
            ));
        }
    }
    let url = part.get("image_url").and_then(Value::as_str);
    if url.is_none() && part.get("file_id").is_none_or(Value::is_null) {
        return Err(bound(
            "input",
            format!("item {item}: an input_image needs image_url"),
        ));
    }
    let taken = url.filter(|url| {
        url.starts_with("data:image/png;base64,") || url.starts_with("data:image/jpeg;base64,")
    });
    Ok(taken.map(|url| json!({ "type": "image_url", "image_url": { "url": url } })))
}

/// A message's content: a string, or parts in order. Text alone stays one
/// string; with an image the parts stay parts.
fn message_content(content: &Value, item: usize, role: &str) -> Result<Value, ServeError> {
    let parts = match content {
        Value::String(text) => return Ok(Value::String(text.clone())),
        Value::Array(parts) => parts,
        _ => {
            return Err(bound(
                "input",
                format!("item {item}: content is a string or an array of parts"),
            ));
        }
    };
    let mut translated = Vec::with_capacity(parts.len());
    let mut saw_image = false;
    for part in parts {
        match (part.get("type").and_then(Value::as_str), role) {
            (Some("input_text"), _) | (Some("output_text"), "assistant") => {
                translated.push(json!({ "type": "text", "text": part_text(part, item)? }));
            }
            (Some("input_image"), "user") => match image_part(part, item)? {
                Some(image) => {
                    translated.push(image);
                    saw_image = true;
                }
                None => translated.push(left_out::text_part(left_out::image_notice())),
            },
            (Some("input_file"), "user") => {
                translated.push(left_out::text_part(left_out::document_notice()));
            }
            (Some("input_audio"), _) => {
                return Err(bound(
                    "input",
                    format!(
                        "item {item}: the Responses API has no audio input; send audio on /v1/chat/completions or /v1/messages"
                    ),
                ));
            }
            (Some("input_file"), _) => {
                return Err(bound(
                    "input",
                    format!(
                        "item {item}: file inputs are not supported; the service keeps no files"
                    ),
                ));
            }
            (kind, _) => {
                return Err(bound(
                    "input",
                    format!("item {item}: a {kind:?} part is not supported in a {role} message"),
                ));
            }
        }
    }
    if saw_image {
        return Ok(Value::Array(translated));
    }
    let text: String = translated
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect();
    Ok(Value::String(text))
}

/// The text of a system or developer message, which takes text only.
fn system_text(content: &Value, item: usize) -> Result<String, ServeError> {
    match message_content(content, item, "system")? {
        Value::String(text) => Ok(text),
        _ => Err(bound(
            "input",
            format!("item {item}: a system or developer message takes text only"),
        )),
    }
}

/// The output of a `function_call_output` item: a string, or parts of
/// which the text is read.
fn call_output_text(output: Option<&Value>, item: usize) -> Result<String, ServeError> {
    let parts = match output {
        Some(Value::String(text)) => return Ok(text.clone()),
        Some(Value::Array(parts)) => parts,
        _ => {
            return Err(bound(
                "input",
                format!("item {item}: a function_call_output needs an output"),
            ));
        }
    };
    let mut text = String::new();
    for part in parts {
        match part.get("type").and_then(Value::as_str) {
            Some("input_text") => text.push_str(part_text(part, item)?),
            Some("input_image") => {
                left_out::append_notice(&mut text, &left_out::image_notice());
            }
            Some("input_file") => {
                left_out::append_notice(&mut text, &left_out::document_notice());
            }
            _ => {
                return Err(bound(
                    "input",
                    format!(
                        "item {item}: a function_call_output takes a string or input_text, input_image and input_file parts"
                    ),
                ));
            }
        }
    }
    Ok(text)
}

fn required_str<'a>(
    item_value: &'a Value,
    field: &str,
    item: usize,
    kind: &str,
) -> Result<&'a str, ServeError> {
    item_value
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| bound("input", format!("item {item}: a {kind} item needs {field}")))
}

fn is_leading_system(item: &Value) -> bool {
    matches!(
        item.get("role").and_then(Value::as_str),
        Some("system" | "developer")
    ) && matches!(
        item.get("type").and_then(Value::as_str),
        None | Some("message")
    )
}

fn content_of(item: &Value, index: usize) -> Result<&Value, ServeError> {
    item.get("content")
        .ok_or_else(|| bound("input", format!("item {index}: a message needs content")))
}

/// The model's side of a conversation comes as items of its own, and the
/// template wants each stretch of them as one message.
#[derive(Default)]
struct Conversation {
    turns: Turns,
    assistant: Option<ApiMessage>,
    /// Reasoning that waits for the message or call it led to.
    reasoning: String,
    /// Late system text that came between an assistant's items.
    late_system: Vec<String>,
}

impl Conversation {
    fn assistant_message(&mut self, content: Value) {
        match &mut self.assistant {
            // Text after calls: a message between them and their results
            // would part the two, which some templates refuse.
            Some(message) if message.tool_calls.is_some() && message.content.is_null() => {
                message.content = content;
            }
            _ => {
                self.end_assistant();
                self.assistant = Some(ApiMessage {
                    content,
                    ..ApiMessage::text("assistant", String::new())
                });
            }
        }
        self.give_reasoning();
    }

    fn call(&mut self, call: Value) {
        let message = self.assistant.get_or_insert_with(|| ApiMessage {
            content: Value::Null,
            ..ApiMessage::text("assistant", String::new())
        });
        match &mut message.tool_calls {
            Some(Value::Array(calls)) => calls.push(call),
            _ => message.tool_calls = Some(Value::Array(vec![call])),
        }
        self.give_reasoning();
    }

    fn user_side(&mut self, message: ApiMessage) {
        self.end_assistant();
        // It led to nothing that is still in the conversation.
        self.reasoning.clear();
        self.turns.user(vec![message]);
    }

    fn system(&mut self, text: String) {
        match self.assistant {
            Some(_) => self.late_system.push(text),
            None => self.turns.late_system(text),
        }
    }

    fn give_reasoning(&mut self) {
        if let Some(message) = &mut self.assistant
            && !self.reasoning.is_empty()
        {
            message
                .reasoning_content
                .get_or_insert_with(String::new)
                .push_str(&std::mem::take(&mut self.reasoning));
        }
    }

    fn end_assistant(&mut self) {
        if let Some(message) = self.assistant.take() {
            self.turns.assistant(message);
        }
        for text in self.late_system.drain(..) {
            self.turns.late_system(text);
        }
    }

    fn into_messages(mut self) -> Vec<ApiMessage> {
        self.end_assistant();
        self.turns.into_messages()
    }
}

fn earlier_call(item: &Value, index: usize) -> Result<Value, ServeError> {
    let name = required_str(item, "name", index, "function_call")?;
    let name = match item.get("namespace") {
        None | Some(Value::Null) => name.to_string(),
        Some(Value::String(namespace)) => given_name("input", namespace, name)?,
        Some(_) => {
            return Err(bound(
                "input",
                format!("item {index}: a function_call's namespace is a string"),
            ));
        }
    };
    Ok(json!({
        "id": required_str(item, "call_id", index, "function_call")?,
        "type": "function",
        "function": {
            "name": name,
            "arguments": required_str(item, "arguments", index, "function_call")?,
        }
    }))
}

/// The text of a `reasoning` item, as an answer of this service gave it;
/// empty for one that holds only a summary or another service's encrypted
/// reasoning.
fn reasoning_text(item: &Value, index: usize) -> Result<String, ServeError> {
    let parts = match item.get("content") {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::Array(parts)) => parts,
        Some(_) => {
            return Err(bound(
                "input",
                format!("item {index}: a reasoning item's content is an array of parts"),
            ));
        }
    };
    parts
        .iter()
        .filter(|part| part["type"] == "reasoning_text")
        .map(|part| part_text(part, index))
        .collect()
}

/// The conversation of a request: the system text (instructions, then the
/// system and developer messages that open the input) and the messages
/// after it (RSP-2).
pub(super) fn translate_input(
    instructions: Option<&Value>,
    input: Option<Value>,
) -> Result<Vec<ApiMessage>, ServeError> {
    let mut system_parts: Vec<String> = Vec::new();
    match instructions {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => system_parts.push(text.clone()),
        Some(_) => return Err(bound("instructions", "instructions is a string")),
    }
    let items = match input {
        None | Some(Value::Null) => return Err(bound("input", "input is required")),
        Some(Value::String(text)) => vec![json!({ "role": "user", "content": text })],
        Some(Value::Array(items)) => items,
        Some(_) => return Err(bound("input", "input is a string or an array of items")),
    };
    let leading = items
        .iter()
        .take_while(|item| is_leading_system(item))
        .count();
    for (index, item) in items[..leading].iter().enumerate() {
        system_parts.push(system_text(content_of(item, index)?, index)?);
    }
    let mut conversation = Conversation {
        turns: Turns::starting_with((!system_parts.is_empty()).then(|| system_parts.join("\n\n"))),
        ..Conversation::default()
    };
    for (index, item) in items.iter().enumerate().skip(leading) {
        add_item(&mut conversation, item, index)?;
    }
    Ok(conversation.into_messages())
}

fn add_item(conversation: &mut Conversation, item: &Value, index: usize) -> Result<(), ServeError> {
    let kind = match item.get("type").and_then(Value::as_str) {
        Some(kind) => kind,
        None if item.get("role").is_some() => "message",
        None => return Err(bound("input", format!("item {index} has no type"))),
    };
    match kind {
        "message" => {
            let role = required_str(item, "role", index, "message")?;
            let content = content_of(item, index)?;
            match role {
                "system" | "developer" => conversation.system(system_text(content, index)?),
                "user" => conversation.user_side(ApiMessage {
                    content: message_content(content, index, "user")?,
                    ..ApiMessage::text("user", String::new())
                }),
                "assistant" => {
                    conversation.assistant_message(message_content(content, index, "assistant")?);
                }
                other => {
                    return Err(bound(
                        "input",
                        format!(
                            "item {index} has role {other:?}; user, assistant, system and developer are allowed"
                        ),
                    ));
                }
            }
        }
        "function_call" => conversation.call(earlier_call(item, index)?),
        "function_call_output" => {
            let call_id = required_str(item, "call_id", index, "function_call_output")?;
            let output = call_output_text(item.get("output"), index)?;
            conversation.user_side(ApiMessage {
                tool_call_id: Some(call_id.to_string()),
                ..ApiMessage::text("tool", output)
            });
        }
        "reasoning" => conversation
            .reasoning
            .push_str(&reasoning_text(item, index)?),
        "item_reference" => {
            return Err(bound(
                "input",
                format!(
                    "item {index}: item references are not supported; the service keeps no items"
                ),
            ));
        }
        other => {
            return Err(bound(
                "input",
                format!(
                    "item {index} has type {other:?}; message, function_call, function_call_output and reasoning are supported"
                ),
            ));
        }
    }
    Ok(())
}
