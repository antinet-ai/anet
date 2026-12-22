//! The rest of a Responses request: tools, tool choice, text format and
//! metadata, and the whole chat-completions request it stands for
//! (specs/0050, RSP-1 to RSP-3).

use super::input::translate_input;
use super::request::{
    Echo, MAX_METADATA_KEY_CHARS, MAX_METADATA_PAIRS, MAX_METADATA_VALUE_CHARS, ResponsesRequest,
    bound, refuse_unsupported,
};
use crate::api::types::{ChatCompletionRequest, JsonSchemaSpec, ResponseFormat};
use crate::errors::ServeError;
use serde_json::{Map, Value, json};

/// The flat Responses function tools as chat-completions tools, and their
/// echo with every field the `FunctionTool` schema requires (RSP-2, RSP-4).
pub(super) fn translate_tools(tools: Option<&Value>) -> Result<(Option<Value>, Value), ServeError> {
    let Some(tools) = tools.filter(|tools| !tools.is_null()) else {
        return Ok((None, json!([])));
    };
    let definitions = tools
        .as_array()
        .ok_or_else(|| bound("tools", "tools is an array"))?;
    let mut functions = Vec::with_capacity(definitions.len());
    let mut echoed = Vec::with_capacity(definitions.len());
    for (index, tool) in definitions.iter().enumerate() {
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {}
            other => {
                return Err(bound(
                    "tools",
                    format!("tool {index} is of type {other:?}; only function tools are supported"),
                ));
            }
        }
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bound("tools", format!("tool {index} has no name")))?;
        let parameters = tool.get("parameters").cloned().unwrap_or(Value::Null);
        let mut function = json!({ "name": name });
        let mut echo = json!({
            "type": "function",
            "name": name,
            "parameters": parameters,
            "strict": tool.get("strict").cloned().unwrap_or(Value::Null),
        });
        if let Some(description) = tool.get("description").filter(|value| !value.is_null()) {
            function["description"] = description.clone();
            echo["description"] = description.clone();
        }
        if !parameters.is_null() {
            function["parameters"] = parameters;
        }
        functions.push(json!({ "type": "function", "function": function }));
        echoed.push(echo);
    }
    Ok((Some(Value::Array(functions)), Value::Array(echoed)))
}

/// The Responses `tool_choice` as the chat-completions one.
pub(super) fn translate_tool_choice(choice: Option<&Value>) -> Result<Option<Value>, ServeError> {
    match choice {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(mode)) if matches!(mode.as_str(), "auto" | "none" | "required") => {
            Ok(Some(Value::String(mode.clone())))
        }
        Some(Value::Object(object))
            if object.get("type").and_then(Value::as_str) == Some("function") =>
        {
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bound("tool_choice", "a function tool choice needs a name"))?;
            Ok(Some(
                json!({ "type": "function", "function": { "name": name } }),
            ))
        }
        Some(_) => Err(bound(
            "tool_choice",
            "auto, none, required or {\"type\":\"function\",\"name\":...} are supported",
        )),
    }
}

/// `text.format` as the chat-completions `response_format` (RSP-2).
pub(super) fn translate_text(
    text: Option<&Value>,
) -> Result<(Option<ResponseFormat>, Value), ServeError> {
    let plain = json!({ "format": { "type": "text" } });
    let Some(format) = text
        .filter(|text| !text.is_null())
        .and_then(|text| text.get("format"))
        .filter(|format| !format.is_null())
    else {
        return Ok((None, plain));
    };
    let echoed = json!({ "format": format });
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok((None, echoed)),
        Some("json_object") => Ok((
            Some(ResponseFormat {
                kind: "json_object".to_string(),
                json_schema: None,
            }),
            echoed,
        )),
        Some("json_schema") => {
            let schema = format
                .get("schema")
                .cloned()
                .ok_or_else(|| bound("text", "a json_schema format needs a schema"))?;
            let name = format
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string);
            Ok((
                Some(ResponseFormat {
                    kind: "json_schema".to_string(),
                    json_schema: Some(JsonSchemaSpec {
                        name,
                        schema: Some(schema),
                    }),
                }),
                echoed,
            ))
        }
        other => Err(bound(
            "text",
            format!(
                "format type {other:?} is not supported; text, json_object and json_schema are"
            ),
        )),
    }
}

/// At most 16 pairs, keys of at most 64 characters and string values of at
/// most 512, as the OpenAPI `Metadata` schema states.
fn checked_metadata(metadata: Option<&Value>) -> Result<Value, ServeError> {
    let Some(metadata) = metadata.filter(|metadata| !metadata.is_null()) else {
        return Ok(Value::Object(Map::new()));
    };
    let pairs = metadata
        .as_object()
        .ok_or_else(|| bound("metadata", "metadata is an object of strings"))?;
    if pairs.len() > MAX_METADATA_PAIRS {
        return Err(bound(
            "metadata",
            format!("at most {MAX_METADATA_PAIRS} pairs"),
        ));
    }
    for (key, value) in pairs {
        let Some(value) = value.as_str() else {
            return Err(bound(
                "metadata",
                format!("the value of {key:?} is not a string"),
            ));
        };
        if key.chars().count() > MAX_METADATA_KEY_CHARS
            || value.chars().count() > MAX_METADATA_VALUE_CHARS
        {
            return Err(bound(
                "metadata",
                format!(
                    "keys are at most {MAX_METADATA_KEY_CHARS} characters and values at most {MAX_METADATA_VALUE_CHARS}"
                ),
            ));
        }
    }
    Ok(metadata.clone())
}

/// The chat-completions request a Responses request stands for, and the
/// values its answer echoes (RSP-1, RSP-2, RSP-3).
pub(super) fn translate(
    request: ResponsesRequest,
) -> Result<(ChatCompletionRequest, Echo), ServeError> {
    refuse_unsupported(&request)?;
    let (tools, echoed_tools) = translate_tools(request.tools.as_ref())?;
    let tool_choice = translate_tool_choice(request.tool_choice.as_ref())?;
    let (response_format, echoed_text) = translate_text(request.text.as_ref())?;
    let metadata = checked_metadata(request.metadata.as_ref())?;
    let messages = translate_input(request.instructions.as_ref(), request.input)?;
    let echo = Echo {
        instructions: request.instructions.clone().unwrap_or(Value::Null),
        max_output_tokens: request.max_output_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        tools: echoed_tools,
        tool_choice: request
            .tool_choice
            .clone()
            .filter(|choice| !choice.is_null())
            .unwrap_or_else(|| json!("auto")),
        // The chat path makes one call at a time unless asked (specs/0023).
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(false),
        text: echoed_text,
        metadata,
    };
    let chat = ChatCompletionRequest {
        model: request.model,
        messages,
        max_tokens: request.max_output_tokens,
        max_completion_tokens: None,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: None,
        stream: request.stream,
        stop: None,
        seed: None,
        response_format,
        chat_template_kwargs: request.chat_template_kwargs,
        keep_alive: request.keep_alive,
        tools,
        tool_choice,
        parallel_tool_calls: request.parallel_tool_calls,
        thinking_budget_tokens: None,
        reasoning_effort: None,
        messages_thinking: None,
        refuse_without_room_for: None,
    };
    Ok((chat, echo))
}
