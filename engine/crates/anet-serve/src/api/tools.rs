//! Tool calling as one model-agnostic format under a grammar (specs/0023,
//! VEN-13 to VEN-16): the tools are bounded, described to the model in the
//! service's own text, the answer is one JSON object the grammar allows
//! (`response` or `tool_calls`), and that object is parsed back into the
//! OpenAI shapes. A model with a tool format of its own reads the tools
//! through its chat template instead (specs/0170), and its calls are checked
//! here.

use crate::api::tool_references::with_references_from;
use crate::errors::ServeError;
use anet_explain::tool_conversation::ToolChoice;
use anet_trust::ServeSettings;
use serde_json::{Value, json};
use std::borrow::Cow;

pub const MAX_TOOL_NAME_BYTES: usize = 64;
pub const MAX_TOOL_DESCRIPTION_BYTES: usize = 16_384;

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolMode {
    /// The model answers with text or calls tools.
    Auto,
    /// The model must call at least one tool.
    Required,
    /// The model must call this tool, once.
    Named(String),
}

/// Everything a request with tools in effect carries to the generation and
/// back: the tools, the mode and the schema the answer must follow.
#[derive(Clone, Debug)]
pub struct ToolPlan {
    pub tools: Vec<Tool>,
    pub mode: ToolMode,
    /// The most calls a model that answers in the engine's JSON is asked
    /// for, by its prompt and its grammar.
    pub max_calls: u32,
    /// The most calls taken from a model that writes them in a format of
    /// its own. It is above `max_calls` where the caller did not say how
    /// many it allows (specs/0180, CAR-8).
    pub max_own_format_calls: u32,
    pub schema: Value,
}

/// A tool definition as the chat-completions request carries it.
fn read_tool(index: usize, value: &Value) -> Result<Tool, ServeError> {
    let object = value
        .as_object()
        .ok_or_else(|| bound("tools", format!("tool {index} is not an object")))?;
    if object.get("type").and_then(Value::as_str) != Some("function") {
        return Err(bound(
            "tools",
            format!("tool {index} must have type \"function\""),
        ));
    }
    let function = object
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| bound("tools", format!("tool {index} has no function object")))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| bound("tools", format!("tool {index} has no name")))?;
    let well_formed = !name.is_empty()
        && name.len() <= MAX_TOOL_NAME_BYTES
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'));
    if !well_formed {
        return Err(bound(
            "tools",
            format!(
                "tool {index} has name {name:?}; a name is 1 to {MAX_TOOL_NAME_BYTES} characters from letters, digits, '_' and '-'"
            ),
        ));
    }
    let description = match function.get("description") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if text.len() <= MAX_TOOL_DESCRIPTION_BYTES => Some(text.clone()),
        Some(Value::String(_)) => {
            return Err(bound(
                "tools",
                format!("tool {name}'s description is at most {MAX_TOOL_DESCRIPTION_BYTES} bytes"),
            ));
        }
        Some(_) => {
            return Err(bound(
                "tools",
                format!("tool {name}'s description is not a string"),
            ));
        }
    };
    let parameters = match function.get("parameters") {
        None | Some(Value::Null) => json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
        Some(Value::Object(schema)) => {
            if schema.get("type").is_some_and(|kind| kind != "object") {
                return Err(bound(
                    "tools",
                    format!("tool {name}'s parameters must describe an object"),
                ));
            }
            Value::Object(schema.clone())
        }
        Some(_) => {
            return Err(bound(
                "tools",
                format!("tool {name}'s parameters is not a schema object"),
            ));
        }
    };
    Ok(Tool {
        name: name.to_string(),
        description,
        parameters,
    })
}

fn read_tool_choice(value: Option<&Value>, tools: &[Tool]) -> Result<ToolMode, ServeError> {
    let Some(value) = value else {
        return Ok(ToolMode::Auto);
    };
    match value {
        Value::String(mode) => match mode.as_str() {
            "auto" => Ok(ToolMode::Auto),
            "required" => Ok(ToolMode::Required),
            "none" => Err(bound("tool_choice", "handled by the caller")),
            other => Err(bound(
                "tool_choice",
                format!(
                    "unknown mode {other:?}; auto, none, required or a named function are allowed"
                ),
            )),
        },
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) != Some("function") {
                return Err(bound(
                    "tool_choice",
                    "an object tool choice must have type \"function\"",
                ));
            }
            let name = object
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| bound("tool_choice", "a named tool choice needs function.name"))?;
            if !tools.iter().any(|tool| tool.name == name) {
                return Err(bound(
                    "tool_choice",
                    format!("names {name:?}, which is not among the tools"),
                ));
            }
            Ok(ToolMode::Named(name.to_string()))
        }
        _ => Err(bound(
            "tool_choice",
            "a string or an object naming a function",
        )),
    }
}

/// Whether the request's `tool_choice` is `none`, which leaves the tools
/// unused (VEN-14).
pub fn tool_choice_is_none(tool_choice: Option<&Value>) -> bool {
    tool_choice.and_then(Value::as_str) == Some("none")
}

/// The plan for a request's tools, or none when no tool is in effect
/// (VEN-13, VEN-15).
pub fn bound_tools(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    settings: &ServeSettings,
) -> Result<Option<ToolPlan>, ServeError> {
    let Some(tools) = tools else {
        if tool_choice.is_some() && !tool_choice_is_none(tool_choice) {
            return Err(bound("tool_choice", "needs tools"));
        }
        return Ok(None);
    };
    let definitions = tools
        .as_array()
        .ok_or_else(|| bound("tools", "tools is an array"))?;
    if definitions.is_empty() || tool_choice_is_none(tool_choice) {
        return Ok(None);
    }
    if definitions.len() > settings.max_tools as usize {
        return Err(bound(
            "tools",
            format!("at most {} tools are allowed", settings.max_tools),
        ));
    }
    let mut parsed = Vec::with_capacity(definitions.len());
    for (index, definition) in definitions.iter().enumerate() {
        let tool = read_tool(index, definition)?;
        if parsed.iter().any(|other: &Tool| other.name == tool.name) {
            return Err(bound(
                "tools",
                format!("tool {:?} is defined twice", tool.name),
            ));
        }
        parsed.push(tool);
    }
    let mode = read_tool_choice(tool_choice, &parsed)?;
    let several = settings.max_tool_calls;
    let (max_calls, max_own_format_calls) = match (&mode, parallel_tool_calls) {
        (ToolMode::Named(_), _) | (_, Some(false)) => (1, 1),
        (_, Some(true)) => (several, several),
        (_, None) => (1, several),
    };
    let schema = answer_schema(&parsed, &mode, max_calls);
    let bytes = serde_json::to_vec(&schema).map_err(|error| bound("tools", error.to_string()))?;
    if bytes.len() as u64 > settings.max_schema_bytes {
        return Err(bound(
            "tools",
            format!(
                "the tools' schemas are at most {} bytes together",
                settings.max_schema_bytes
            ),
        ));
    }
    // The answer object wraps a tool's parameters in three levels, which
    // the depth bound of SRV-11 is for the parameters alone.
    let depth = json_depth(&schema).saturating_sub(3);
    if depth > settings.max_schema_depth as usize {
        return Err(bound(
            "tools",
            format!(
                "a tool's parameters are at most {} levels deep",
                settings.max_schema_depth
            ),
        ));
    }
    anet_explain::grammar_engine::check_json_schema(&schema).map_err(|error| {
        bound(
            "tools",
            format!("the tools' schemas cannot be enforced: {error}"),
        )
    })?;
    Ok(Some(ToolPlan {
        tools: parsed,
        mode,
        max_calls,
        max_own_format_calls,
        schema,
    }))
}

/// Why a tool of a connected program cannot be offered to a model, or `None`
/// where it keeps every bound a caller's own tool has to keep (specs/0170,
/// CNX-7).
pub(crate) fn problem_with_tool(
    name: &str,
    description: &str,
    parameters: &Value,
    settings: &ServeSettings,
) -> Option<String> {
    let definition = json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    });
    match bound_tools(Some(&json!([definition])), None, None, settings) {
        Ok(_) => None,
        Err(ServeError::Bound { reason, .. }) => Some(reason),
        Err(error) => Some(error.to_string()),
    }
}

fn json_depth(value: &Value) -> usize {
    match value {
        Value::Array(items) => 1 + items.iter().map(json_depth).max().unwrap_or(0),
        Value::Object(fields) => 1 + fields.values().map(json_depth).max().unwrap_or(0),
        _ => 1,
    }
}

/// The schema of a tool answer (VEN-15): `{"response": text}` or
/// `{"tool_calls": [{"name", "arguments"}, ...]}` with the calls bounded.
fn answer_schema(tools: &[Tool], mode: &ToolMode, max_calls: u32) -> Value {
    let allowed: Vec<&Tool> = tools
        .iter()
        .filter(|tool| match mode {
            ToolMode::Named(name) => &tool.name == name,
            _ => true,
        })
        .collect();
    let calls_place = match mode {
        ToolMode::Auto => "#/anyOf/1",
        ToolMode::Required | ToolMode::Named(_) => "#",
    };
    let call_schemas: Vec<Value> = allowed
        .iter()
        .enumerate()
        .map(|(index, tool)| {
            let one_of_several = if allowed.len() == 1 {
                String::new()
            } else {
                format!("/anyOf/{index}")
            };
            let place = format!(
                "{calls_place}/properties/tool_calls/items{one_of_several}/properties/arguments"
            );
            json!({
                "type": "object",
                "properties": {
                    "name": { "const": tool.name },
                    "arguments": with_references_from(&tool.parameters, &place)
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            })
        })
        .collect();
    let item = if call_schemas.len() == 1 {
        call_schemas[0].clone()
    } else {
        json!({ "anyOf": call_schemas })
    };
    let calls = json!({
        "type": "object",
        "properties": {
            "tool_calls": {
                "type": "array",
                "items": item,
                "minItems": 1,
                "maxItems": max_calls
            }
        },
        "required": ["tool_calls"],
        "additionalProperties": false
    });
    match mode {
        ToolMode::Auto => json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": { "response": { "type": "string" } },
                    "required": ["response"],
                    "additionalProperties": false
                },
                calls
            ]
        }),
        ToolMode::Required | ToolMode::Named(_) => calls,
    }
}

/// What the model is told about the tools and the answer shape (VEN-14).
/// Fixed English: it addresses the model, not a person.
pub fn tool_system_text(plan: &ToolPlan) -> String {
    let listing: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            })
        })
        .collect();
    let listing = serde_json::to_string(&listing).unwrap_or_default();
    let instruction = match &plan.mode {
        ToolMode::Auto => format!(
            "Answer with exactly one JSON object and nothing else: {{\"response\": \"<your reply to the user>\"}} to reply, or {{\"tool_calls\": [{{\"name\": \"<tool name>\", \"arguments\": {{...}}}}]}} to call up to {} tool(s); arguments must match the tool's parameters.",
            plan.max_calls
        ),
        ToolMode::Required => format!(
            "You must call a tool. Answer with exactly one JSON object and nothing else: {{\"tool_calls\": [{{\"name\": \"<tool name>\", \"arguments\": {{...}}}}]}} with one to {} call(s); arguments must match the tool's parameters.",
            plan.max_calls
        ),
        ToolMode::Named(name) => format!(
            "You must call the tool {name}. Answer with exactly one JSON object and nothing else: {{\"tool_calls\": [{{\"name\": \"{name}\", \"arguments\": {{...}}}}]}}; arguments must match the tool's parameters."
        ),
    };
    format!(
        "You can call these tools, given as JSON (name, description, parameters as a JSON Schema):\n{listing}\n{instruction} A tool's result arrives as a user message {{\"tool_responses\": [{{\"tool_call_id\": \"...\", \"content\": \"...\"}}]}}."
    )
}

/// One call of an assistant message's `tool_calls`, read and checked.
struct HistoryCall {
    id: String,
    name: String,
    arguments: Value,
}

fn read_history_calls(index: usize, tool_calls: &Value) -> Result<Vec<HistoryCall>, ServeError> {
    let calls = tool_calls.as_array().ok_or_else(|| {
        bound(
            "messages",
            format!("message {index}: tool_calls is an array"),
        )
    })?;
    let mut read = Vec::with_capacity(calls.len());
    for (position, call) in calls.iter().enumerate() {
        let id = call.get("id").and_then(Value::as_str).ok_or_else(|| {
            bound(
                "messages",
                format!("message {index}: tool call {position} has no id"),
            )
        })?;
        let function = call.get("function").ok_or_else(|| {
            bound(
                "messages",
                format!("message {index}: tool call {position} has no function"),
            )
        })?;
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                bound(
                    "messages",
                    format!("message {index}: tool call {position} has no function.name"),
                )
            })?;
        let arguments_text = function
            .get("arguments")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                bound(
                    "messages",
                    format!(
                        "message {index}: tool call {position} has no function.arguments string"
                    ),
                )
            })?;
        let arguments: Value = serde_json::from_str(arguments_text).map_err(|error| {
            bound(
                "messages",
                format!(
                    "message {index}: tool call {position} has arguments that are not JSON: {error}"
                ),
            )
        })?;
        read.push(HistoryCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments,
        });
    }
    Ok(read)
}

/// The tool each call of an assistant message names, by the call's id.
pub fn called_tools(
    index: usize,
    tool_calls: &Value,
) -> Result<impl Iterator<Item = (String, String)>, ServeError> {
    Ok(read_history_calls(index, tool_calls)?
        .into_iter()
        .map(|call| (call.id, call.name)))
}

/// The content an assistant message with `tool_calls` is rendered as
/// (VEN-14): the same JSON the model writes, so the history reads as its
/// own earlier answers.
pub fn render_tool_calls(
    index: usize,
    content: &Value,
    tool_calls: &Value,
) -> Result<String, ServeError> {
    let rendered: Vec<Value> = read_history_calls(index, tool_calls)?
        .into_iter()
        .map(|call| json!({ "id": call.id, "name": call.name, "arguments": call.arguments }))
        .collect();
    let mut object = serde_json::Map::new();
    match content {
        Value::Null => {}
        Value::String(text) => {
            object.insert("response".to_string(), Value::String(text.clone()));
        }
        _ => {
            return Err(bound(
                "messages",
                format!("message {index} has content that is not a string"),
            ));
        }
    }
    object.insert("tool_calls".to_string(), Value::Array(rendered));
    serde_json::to_string(&Value::Object(object))
        .map_err(|error| bound("messages", error.to_string()))
}

/// An assistant message with `tool_calls` as a chat template reads it
/// (specs/0095, CTC-1): the arguments as an object, not a string.
pub fn template_assistant_calls(
    index: usize,
    content: Option<&str>,
    tool_calls: &Value,
) -> Result<Value, ServeError> {
    let calls: Vec<Value> = read_history_calls(index, tool_calls)?
        .into_iter()
        .map(|call| {
            json!({
                "id": call.id,
                "type": "function",
                "function": { "name": call.name, "arguments": call.arguments }
            })
        })
        .collect();
    Ok(json!({ "role": "assistant", "content": content, "tool_calls": calls }))
}

/// Which tools the answer may call, as the engine takes it (specs/0170,
/// TCL-3).
pub fn tool_choice_of(plan: &ToolPlan) -> ToolChoice {
    match &plan.mode {
        ToolMode::Auto => ToolChoice::Auto,
        ToolMode::Required => ToolChoice::Required,
        ToolMode::Named(name) => ToolChoice::Named(name.clone()),
    }
}

/// The tools as a chat template reads them (specs/0095, CTC-1).
pub fn template_tool_definitions(plan: &ToolPlan) -> Vec<Value> {
    plan.tools
        .iter()
        .map(|tool| {
            let mut function = json!({ "name": tool.name, "parameters": tool.parameters });
            if let Some(description) = &tool.description {
                function["description"] = Value::String(description.clone());
            }
            json!({ "type": "function", "function": function })
        })
        .collect()
}

/// One `tool` message's content, as the user message it is rendered in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolResponse {
    pub tool_call_id: String,
    pub content: String,
    pub is_error: bool,
}

/// Consecutive tool messages become one user message (VEN-14).
pub fn render_tool_responses(responses: &[ToolResponse]) -> Result<String, ServeError> {
    let rendered: Vec<Value> = responses
        .iter()
        .map(|response| {
            let mut object = json!({
                "tool_call_id": response.tool_call_id,
                "content": response.content
            });
            if response.is_error {
                object["is_error"] = Value::Bool(true);
            }
            object
        })
        .collect();
    serde_json::to_string(&json!({ "tool_responses": rendered }))
        .map_err(|error| bound("messages", error.to_string()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolAnswer {
    Response(String),
    Calls(Vec<ParsedCall>),
}

/// The JSON the grammar produced, checked against the schema it was built
/// from (VEN-16); a mismatch is the engine's fault, never the client's.
/// A model on a card writes its calls without a grammar, so it can exceed
/// the limit, and the calls beyond it are left out (specs/0180, CAR-9).
pub fn parse_tool_answer(text: &str, plan: &ToolPlan) -> Result<ToolAnswer, ServeError> {
    let engine = |reason: String| ServeError::Engine(format!("the tool answer {reason}"));
    let mut value: Value =
        serde_json::from_str(text).map_err(|error| engine(format!("is not JSON: {error}")))?;
    let calls_kept = keep_allowed_calls(&mut value, plan.max_own_format_calls as usize);
    let schema = if calls_kept > plan.max_calls as usize {
        Cow::Owned(answer_schema(
            &plan.tools,
            &plan.mode,
            plan.max_own_format_calls,
        ))
    } else {
        Cow::Borrowed(&plan.schema)
    };
    let validator = jsonschema::validator_for(&schema)
        .map_err(|error| engine(format!("schema does not compile: {error}")))?;
    // Masked, since the error is logged and the value is the model's answer.
    if let Err(error) = validator.validate(&value) {
        return Err(engine(format!(
            "does not match its schema: {}",
            error.masked()
        )));
    }
    let object = value
        .as_object()
        .ok_or_else(|| engine("is not an object".to_string()))?;
    if let Some(response) = object.get("response") {
        let text = response
            .as_str()
            .ok_or_else(|| engine("has a response that is not a string".to_string()))?;
        return Ok(ToolAnswer::Response(text.to_string()));
    }
    let calls = object
        .get("tool_calls")
        .and_then(Value::as_array)
        .ok_or_else(|| engine("has neither response nor tool_calls".to_string()))?;
    let mut parsed = Vec::with_capacity(calls.len());
    for call in calls {
        let name = call
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| engine("has a call without a name".to_string()))?;
        let arguments = call
            .get("arguments")
            .cloned()
            .ok_or_else(|| engine("has a call without arguments".to_string()))?;
        parsed.push(ParsedCall {
            name: name.to_string(),
            arguments,
        });
    }
    Ok(ToolAnswer::Calls(parsed))
}

/// Leaves out the calls beyond `most` and returns how many the answer has.
fn keep_allowed_calls(answer: &mut Value, most: usize) -> usize {
    let Some(calls) = answer.get_mut("tool_calls").and_then(Value::as_array_mut) else {
        return 0;
    };
    let left_out = calls.len().saturating_sub(most);
    if left_out > 0 {
        tracing::warn!(left_out, "left out tool calls beyond the request's limit");
        calls.truncate(most);
    }
    calls.len()
}

/// Whether a call the model wrote in its own format may reach the caller:
/// to an allowed tool, with the arguments that
/// tool's schema asks for (specs/0170, TCL-4). The error is the engine's
/// and quotes nothing of the call.
pub fn check_call(plan: &ToolPlan, name: &str, arguments: &Value) -> Result<(), ServeError> {
    let engine = |reason: &str| ServeError::Engine(format!("the model's tool call {reason}"));
    let tool = plan
        .tools
        .iter()
        .find(|tool| tool.name == name)
        .filter(|tool| match &plan.mode {
            ToolMode::Named(only) => &tool.name == only,
            ToolMode::Auto | ToolMode::Required => true,
        })
        .ok_or_else(|| engine("names a tool the request does not allow"))?;
    if !arguments.is_object() {
        return Err(engine("has arguments that are not an object"));
    }
    let validator = jsonschema::validator_for(&tool.parameters)
        .map_err(|_| engine("is to a tool whose parameters cannot be checked"))?;
    if !validator.is_valid(arguments) {
        return Err(engine("has arguments its tool's parameters do not allow"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The weather in a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }])
    }

    fn two_tools() -> Value {
        let mut tools = weather();
        tools.as_array_mut().unwrap().push(json!({
            "type": "function",
            "function": { "name": "get_time" }
        }));
        tools
    }

    fn plan(tools: Value, choice: Option<Value>, parallel: Option<bool>) -> ToolPlan {
        bound_tools(
            Some(&tools),
            choice.as_ref(),
            parallel,
            &ServeSettings::default(),
        )
        .unwrap()
        .unwrap()
    }

    fn refused(tools: Value, choice: Option<Value>) -> String {
        match bound_tools(
            Some(&tools),
            choice.as_ref(),
            None,
            &ServeSettings::default(),
        ) {
            Err(ServeError::Bound { field, reason }) => format!("{field}: {reason}"),
            other => panic!("expected a bound, got {other:?}"),
        }
    }

    /// VEN-15: the answer schema for one tool, two tools, parallel calls,
    /// required and a named tool.
    #[test]
    fn answer_schemas_follow_the_mode_and_the_call_bound() {
        let text_of = |plan: &ToolPlan| serde_json::to_string(&plan.schema).unwrap();
        let most = ServeSettings::default().max_tool_calls;
        let one = plan(weather(), None, None);
        assert_eq!(one.mode, ToolMode::Auto);
        assert_eq!((one.max_calls, one.max_own_format_calls), (1, most));
        let refused = plan(weather(), None, Some(false));
        assert_eq!((refused.max_calls, refused.max_own_format_calls), (1, 1));
        let one_schema = text_of(&one);
        assert!(one_schema.contains("\"response\""), "{one_schema}");
        assert!(one_schema.contains("\"tool_calls\""), "{one_schema}");
        assert!(one_schema.contains("\"get_weather\""), "{one_schema}");
        assert!(one_schema.contains("\"maxItems\":1"), "{one_schema}");

        let two = plan(two_tools(), None, Some(true));
        assert_eq!((two.max_calls, two.max_own_format_calls), (most, most));
        let two_schema = text_of(&two);
        assert!(two_schema.contains("\"get_time\""), "{two_schema}");
        assert!(
            two_schema.contains(&format!("\"maxItems\":{most}")),
            "{two_schema}"
        );

        let required = plan(weather(), Some(json!("required")), None);
        assert_eq!(required.mode, ToolMode::Required);
        let required_schema = text_of(&required);
        assert!(
            !required_schema.contains("\"response\""),
            "{required_schema}"
        );

        let named = plan(
            two_tools(),
            Some(json!({ "type": "function", "function": { "name": "get_time" } })),
            Some(true),
        );
        assert_eq!(named.mode, ToolMode::Named("get_time".to_string()));
        assert_eq!((named.max_calls, named.max_own_format_calls), (1, 1));
        let named_schema = text_of(&named);
        assert!(!named_schema.contains("\"get_weather\""), "{named_schema}");
        assert!(!named_schema.contains("\"response\""), "{named_schema}");

        assert!(
            bound_tools(
                Some(&weather()),
                Some(&json!("none")),
                None,
                &ServeSettings::default()
            )
            .unwrap()
            .is_none()
        );
        assert!(
            bound_tools(None, None, None, &ServeSettings::default())
                .unwrap()
                .is_none()
        );
    }

    /// VEN-13: every bound names its field.
    #[test]
    fn tool_bounds_name_their_field() {
        let most = ServeSettings::default().max_tools;
        let mut many = Vec::new();
        for index in 0..=most {
            many.push(json!({ "type": "function", "function": { "name": format!("t{index}") } }));
        }
        assert!(refused(Value::Array(many), None).starts_with(&format!("tools: at most {most}")));
        assert!(
            refused(
                json!([{ "type": "function", "function": { "name": "bad name" } }]),
                None
            )
            .starts_with("tools: tool 0 has name")
        );
        let mut twice = weather();
        twice
            .as_array_mut()
            .unwrap()
            .push(weather().as_array().unwrap()[0].clone());
        assert!(refused(twice, None).contains("defined twice"));
        let mut deep_schema = json!({ "type": "string" });
        for _ in 0..ServeSettings::default().max_schema_depth + 1 {
            deep_schema = json!({ "type": "object", "properties": { "a": deep_schema } });
        }
        let deep = json!([{ "type": "function", "function": { "name": "deep", "parameters": deep_schema } }]);
        assert!(refused(deep, None).contains("levels deep"));
        assert!(
            refused(
                weather(),
                Some(json!({ "type": "function", "function": { "name": "other" } }))
            )
            .starts_with("tool_choice:")
        );
        assert!(
            refused(
                json!([{ "type": "retrieval", "function": { "name": "x" } }]),
                None
            )
            .contains("type \"function\"")
        );
        match bound_tools(
            None,
            Some(&json!("required")),
            None,
            &ServeSettings::default(),
        ) {
            Err(ServeError::Bound { field, .. }) => assert_eq!(field, "tool_choice"),
            other => panic!("{other:?}"),
        }
    }

    /// VEN-14: the history renders as the model's own JSON.
    #[test]
    fn history_renders_as_the_generic_json() {
        let rendered = render_tool_calls(
            3,
            &Value::Null,
            &json!([{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" } }]),
        )
        .unwrap();
        assert_eq!(
            rendered,
            r#"{"tool_calls":[{"id":"call_1","name":"get_weather","arguments":{"city":"Paris"}}]}"#
        );
        let with_text = render_tool_calls(
            3,
            &json!("Checking."),
            &json!([{ "id": "call_1", "function": { "name": "get_time", "arguments": "{}" } }]),
        )
        .unwrap();
        assert!(
            with_text.starts_with(r#"{"response":"Checking.","tool_calls""#),
            "{with_text}"
        );
        let responses = render_tool_responses(&[
            ToolResponse {
                tool_call_id: "call_1".to_string(),
                content: "21 C".to_string(),
                is_error: false,
            },
            ToolResponse {
                tool_call_id: "call_2".to_string(),
                content: "unavailable".to_string(),
                is_error: true,
            },
        ])
        .unwrap();
        assert_eq!(
            responses,
            r#"{"tool_responses":[{"tool_call_id":"call_1","content":"21 C"},{"tool_call_id":"call_2","content":"unavailable","is_error":true}]}"#
        );
        let missing = render_tool_calls(
            0,
            &Value::Null,
            &json!([{ "function": { "name": "x", "arguments": "{}" } }]),
        );
        assert!(matches!(
            missing,
            Err(ServeError::Bound {
                field: "messages",
                ..
            })
        ));
        let not_json = render_tool_calls(
            0,
            &Value::Null,
            &json!([{ "id": "c", "function": { "name": "x", "arguments": "{" } }]),
        );
        assert!(matches!(
            not_json,
            Err(ServeError::Bound {
                field: "messages",
                ..
            })
        ));
    }

    /// VEN-16: the answer parses into a response or calls, and a call
    /// outside the schema is the engine's error.
    #[test]
    fn answers_parse_and_are_checked_against_the_schema() {
        let plan = plan(two_tools(), None, Some(true));
        assert_eq!(
            parse_tool_answer(r#"{"response": "Hello"}"#, &plan).unwrap(),
            ToolAnswer::Response("Hello".to_string())
        );
        let calls = parse_tool_answer(
            r#"{"tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "get_time", "arguments": {}}]}"#,
            &plan,
        )
        .unwrap();
        match calls {
            ToolAnswer::Calls(calls) => {
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0].name, "get_weather");
                assert_eq!(calls[0].arguments, json!({ "city": "Paris" }));
            }
            other => panic!("{other:?}"),
        }
        let wrong = parse_tool_answer(
            r#"{"tool_calls": [{"name": "get_weather", "arguments": {"unit": "kelvin"}}]}"#,
            &plan,
        );
        assert!(matches!(wrong, Err(ServeError::Engine(_))), "{wrong:?}");
        let text = tool_system_text(&plan);
        assert!(text.contains("get_weather") && text.contains("tool_responses"));
    }

    /// specs/0170 TCL-4: a reference holds wherever the tool's parameters
    /// stand in the answer's schema.
    #[test]
    fn a_reference_holds_in_every_mode_and_beside_other_tools() {
        let shop = json!({
            "type": "function",
            "function": {
                "name": "find_shop",
                "parameters": {
                    "type": "object",
                    "properties": { "shop": { "$ref": "#/$defs/shop" } },
                    "required": ["shop"],
                    "$defs": { "shop": { "type": "string", "enum": ["corner"] } }
                }
            }
        });
        let alone = json!([shop]);
        let mut beside = weather();
        beside.as_array_mut().unwrap().push(shop);
        let named = json!({ "type": "function", "function": { "name": "find_shop" } });
        for tools in [alone, beside] {
            for choice in [None, Some(json!("required")), Some(named.clone())] {
                let plan = plan(tools.clone(), choice, None);
                let answer = |shop: &str| {
                    let call = json!({ "name": "find_shop", "arguments": { "shop": shop } });
                    parse_tool_answer(&json!({ "tool_calls": [call] }).to_string(), &plan)
                };
                assert!(matches!(answer("corner"), Ok(ToolAnswer::Calls(_))));
                assert!(answer("market").is_err());
            }
        }
    }

    /// specs/0170 TCL-4: what the chat library cannot bind while the model
    /// writes is taken here and checked once the call is whole.
    #[test]
    fn a_call_is_checked_against_patterns_long_texts_and_references() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "file_invoice",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "number": { "type": "string", "pattern": "[0-9]{4}" },
                        "note": { "type": "string", "maxLength": 5000 },
                        "shop": { "$ref": "#/$defs/shop" }
                    },
                    "required": ["number"],
                    "$defs": {
                        "shop": {
                            "type": "object",
                            "properties": { "town": { "type": "string" } },
                            "required": ["town"]
                        }
                    }
                }
            }
        }]);
        let plan = plan(tools, None, None);
        let check = |arguments: Value| check_call(&plan, "file_invoice", &arguments);
        check(json!({ "number": "INV-2041", "shop": { "town": "Leeds" } })).unwrap();
        check(json!({ "number": "2041", "note": "a".repeat(5000) })).unwrap();
        for (secret, arguments) in [
            ("no-digits", json!({ "number": "no-digits" })),
            (
                "aaaa",
                json!({ "number": "2041", "note": "a".repeat(5001) }),
            ),
            (
                "Leeds",
                json!({ "number": "2041", "shop": { "city": "Leeds" } }),
            ),
        ] {
            let refusal = check(arguments).unwrap_err().to_string();
            assert!(!refusal.contains(secret), "{refusal}");
        }

        check(json!({ "number": "2041" })).unwrap();
        assert!(check_call(&plan, "delete_invoice", &json!({})).is_err());
    }
}
