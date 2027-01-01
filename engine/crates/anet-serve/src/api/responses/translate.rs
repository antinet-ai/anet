//! The rest of a Responses request: tools, tool choice, text format and
//! metadata, and the whole chat-completions request it stands for
//! (specs/0050, RSP-1 to RSP-3).

use super::input::translate_input;
use super::request::{
    Echo, MAX_METADATA_KEY_CHARS, MAX_METADATA_PAIRS, MAX_METADATA_VALUE_CHARS, ResponsesRequest,
    bound, refuse_unsupported,
};
use super::tool_names::ToolNames;
use crate::api::types::{ChatCompletionRequest, JsonSchemaSpec, ResponseFormat};
use crate::errors::ServeError;
use serde_json::{Map, Value, json};
use std::sync::Arc;

/// The request's tools as the chat path takes them, as the answer repeats
/// them, and what the names given to the model stand for.
#[derive(Default)]
pub(super) struct TranslatedTools {
    functions: Option<Value>,
    echo: Vec<Value>,
    names: ToolNames,
}

/// The Responses function tools, alone or in namespaces, as
/// chat-completions tools, and their echo with every field the
/// `FunctionTool` schema requires (RSP-2, RSP-4; specs/0171, CDA-30).
fn translate_tools(tools: Option<&Value>) -> Result<TranslatedTools, ServeError> {
    let Some(tools) = tools.filter(|tools| !tools.is_null()) else {
        return Ok(TranslatedTools::default());
    };
    let definitions = tools
        .as_array()
        .ok_or_else(|| bound("tools", "tools is an array"))?;
    let mut functions = Vec::with_capacity(definitions.len());
    let mut echo = Vec::with_capacity(definitions.len());
    let mut names = ToolNames::default();
    for (index, tool) in definitions.iter().enumerate() {
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {
                let name = tool_name(tool, index)?;
                functions.push(function(tool, name));
                echo.push(function_echo(tool, name));
            }
            Some("namespace") => {
                let namespace = tool_name(tool, index)?;
                let members = tool.get("tools").and_then(Value::as_array).ok_or_else(|| {
                    bound(
                        "tools",
                        format!("namespace {namespace:?} needs tools, an array"),
                    )
                })?;
                let shared_namespace = Arc::from(namespace);
                for member in members {
                    only_functions(member, index)?;
                    let name = names.give(&shared_namespace, tool_name(member, index)?)?;
                    functions.push(function(member, &name));
                }
                echo.push(tool.clone());
            }
            _ => only_functions(tool, index)?,
        }
    }
    Ok(TranslatedTools {
        functions: Some(Value::Array(functions)),
        echo,
        names,
    })
}

fn only_functions(tool: &Value, index: usize) -> Result<(), ServeError> {
    match tool.get("type").and_then(Value::as_str) {
        Some("function") => Ok(()),
        other => Err(bound(
            "tools",
            format!(
                "tool {index} is or holds one of type {other:?}; only functions, alone or in a namespace, are supported"
            ),
        )),
    }
}

fn tool_name(tool: &Value, index: usize) -> Result<&str, ServeError> {
    tool.get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| bound("tools", format!("tool {index} has no name")))
}

fn function(tool: &Value, name: &str) -> Value {
    let mut function = json!({ "name": name });
    for field in ["description", "parameters"] {
        if let Some(value) = tool.get(field).filter(|value| !value.is_null()) {
            function[field] = value.clone();
        }
    }
    json!({ "type": "function", "function": function })
}

fn function_echo(tool: &Value, name: &str) -> Value {
    let mut echo = json!({
        "type": "function",
        "name": name,
        "parameters": tool.get("parameters"),
        "strict": tool.get("strict"),
    });
    if let Some(description) = tool.get("description").filter(|value| !value.is_null()) {
        echo["description"] = description.clone();
    }
    echo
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
    let tools = translate_tools(request.tools.as_ref())?;
    let reasoning = request.reasoning.filter(|reasoning| !reasoning.is_null());
    let reasoning_effort = reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.get("effort"))
        .filter(|effort| !effort.is_null())
        .cloned();
    let tool_choice = translate_tool_choice(request.tool_choice.as_ref())?;
    let (response_format, echoed_text) = translate_text(request.text.as_ref())?;
    let metadata = checked_metadata(request.metadata.as_ref())?;
    let messages = translate_input(request.instructions.as_ref(), request.input)?;
    let echo = Echo {
        instructions: request.instructions.clone().unwrap_or(Value::Null),
        max_output_tokens: request.max_output_tokens,
        temperature: None,
        top_p: None,
        tools: Value::Array(tools.echo),
        tool_choice: request
            .tool_choice
            .clone()
            .filter(|choice| !choice.is_null())
            .unwrap_or_else(|| json!("auto")),
        // The default of this API, whatever kind the model is (specs/0180, CAR-8).
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
        text: echoed_text,
        metadata,
        reasoning,
        tool_names: tools.names,
    };
    let chat = ChatCompletionRequest {
        model: request.model,
        messages,
        max_tokens: request.max_output_tokens,
        max_completion_tokens: None,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        repetition_penalty: None,
        repeat_last_n: None,
        presence_penalty: None,
        frequency_penalty: None,
        stream: request.stream,
        stop: None,
        seed: None,
        response_format,
        chat_template_kwargs: request.chat_template_kwargs,
        keep_alive: request.keep_alive,
        tools: tools.functions,
        tool_choice,
        parallel_tool_calls: request.parallel_tool_calls,
        thinking_budget_tokens: None,
        reasoning_effort,
        messages_thinking: None,
        refuse_without_room_for: None,
    };
    Ok((chat, echo))
}
