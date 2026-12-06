//! A Responses request's `instructions` and `input` items as the
//! chat-completions messages they stand for (specs/0050, RSP-2, RSP-3).

use super::request::bound;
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
/// read: a base64 data URL with `detail` `auto` (RSP-2, RSP-3).
fn image_part(part: &Value, item: usize) -> Result<Value, ServeError> {
    if part.get("file_id").is_some_and(|id| !id.is_null()) {
        return Err(bound(
            "input",
            format!(
                "item {item}: an image by file_id is not supported; the service keeps no files"
            ),
        ));
    }
    match part.get("detail") {
        None | Some(Value::Null) => {}
        Some(Value::String(detail)) if detail == "auto" => {}
        Some(other) => {
            return Err(bound(
                "input",
                format!(
                    "item {item}: image detail {other} is not supported; the model reads every image at its own resolution, so send auto"
                ),
            ));
        }
    }
    let url = part
        .get("image_url")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            bound(
                "input",
                format!("item {item}: an input_image needs image_url"),
            )
        })?;
    if !url.starts_with("data:") {
        return Err(bound(
            "input",
            format!("item {item}: an image must be a base64 data URL; nothing is fetched"),
        ));
    }
    Ok(json!({ "type": "image_url", "image_url": { "url": url } }))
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
            (Some("input_image"), "user") => {
                translated.push(image_part(part, item)?);
                saw_image = true;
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

/// The output of a `function_call_output` item: a string or text parts.
fn call_output_text(output: Option<&Value>, item: usize) -> Result<String, ServeError> {
    match output {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("input_text") {
                    return Err(bound(
                        "input",
                        format!(
                            "item {item}: a function_call_output takes a string or input_text parts"
                        ),
                    ));
                }
                text.push_str(part_text(part, item)?);
            }
            Ok(text)
        }
        _ => Err(bound(
            "input",
            format!("item {item}: a function_call_output needs an output"),
        )),
    }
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
    let mut messages: Vec<ApiMessage> = Vec::with_capacity(items.len() + 1);
    // Whether the last message pushed came from an assistant message or a
    // function call, so the calls that follow join it.
    let mut assistant_open = false;
    for (index, item) in items.iter().enumerate() {
        let kind = match item.get("type").and_then(Value::as_str) {
            Some(kind) => kind,
            None if item.get("role").is_some() => "message",
            None => return Err(bound("input", format!("item {index} has no type"))),
        };
        match kind {
            "message" => {
                let role = required_str(item, "role", index, "message")?;
                let content = item.get("content").ok_or_else(|| {
                    bound("input", format!("item {index}: a message needs content"))
                })?;
                match role {
                    "system" | "developer" if messages.is_empty() => {
                        system_parts.push(system_text(content, index)?);
                    }
                    "system" | "developer" => {
                        return Err(bound(
                            "input",
                            format!(
                                "item {index}: a {role} message is allowed only before the conversation's first user, assistant or tool item"
                            ),
                        ));
                    }
                    "user" => {
                        messages.push(ApiMessage {
                            role: "user".to_string(),
                            content: message_content(content, index, "user")?,
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                            is_error: false,
                        });
                        assistant_open = false;
                    }
                    "assistant" => {
                        messages.push(ApiMessage {
                            role: "assistant".to_string(),
                            content: message_content(content, index, "assistant")?,
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                            is_error: false,
                        });
                        assistant_open = true;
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
            "function_call" => {
                let call = json!({
                    "id": required_str(item, "call_id", index, "function_call")?,
                    "type": "function",
                    "function": {
                        "name": required_str(item, "name", index, "function_call")?,
                        "arguments": required_str(item, "arguments", index, "function_call")?,
                    }
                });
                let joined = match messages.last_mut() {
                    Some(last) if assistant_open => {
                        match &mut last.tool_calls {
                            Some(Value::Array(calls)) => calls.push(call.clone()),
                            _ => last.tool_calls = Some(Value::Array(vec![call.clone()])),
                        }
                        true
                    }
                    _ => false,
                };
                if !joined {
                    messages.push(ApiMessage {
                        role: "assistant".to_string(),
                        content: Value::Null,
                        tool_calls: Some(Value::Array(vec![call])),
                        tool_call_id: None,
                        reasoning_content: None,
                        is_error: false,
                    });
                }
                assistant_open = true;
            }
            "function_call_output" => {
                let call_id = required_str(item, "call_id", index, "function_call_output")?;
                messages.push(ApiMessage {
                    role: "tool".to_string(),
                    content: Value::String(call_output_text(item.get("output"), index)?),
                    tool_calls: None,
                    tool_call_id: Some(call_id.to_string()),
                    reasoning_content: None,
                    is_error: false,
                });
                assistant_open = false;
            }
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
                        "item {index} has type {other:?}; message, function_call and function_call_output are supported"
                    ),
                ));
            }
        }
    }
    if !system_parts.is_empty() {
        messages.insert(0, ApiMessage::text("system", system_parts.join("\n\n")));
    }
    Ok(messages)
}
