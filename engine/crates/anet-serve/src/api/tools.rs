//! Tool calling as one model-agnostic format under a grammar (specs/0023,
//! VEN-13 to VEN-16): the tools are bounded, described to the model in the
//! service's own text, the answer is one JSON object the grammar allows
//! (`response` or `tool_calls`), and that object is parsed back into the
//! OpenAI shapes. Tools are never passed to the chat template.

use crate::errors::ServeError;
use anet_trust::ServeSettings;
use serde_json::{Value, json};

pub const MAX_TOOL_NAME_BYTES: usize = 64;
pub const MAX_TOOL_DESCRIPTION_BYTES: usize = 1024;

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
    pub max_calls: u32,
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
    let max_calls = match (&mode, parallel_tool_calls.unwrap_or(false)) {
        (ToolMode::Named(_), _) | (_, false) => 1,
        (_, true) => settings.max_tool_calls,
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
        schema,
    }))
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
    let call_schemas: Vec<Value> = tools
        .iter()
        .filter(|tool| match mode {
            ToolMode::Named(name) => &tool.name == name,
            _ => true,
        })
        .map(|tool| {
            json!({
                "type": "object",
                "properties": {
                    "name": { "const": tool.name },
                    "arguments": tool.parameters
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
pub fn parse_tool_answer(text: &str, plan: &ToolPlan) -> Result<ToolAnswer, ServeError> {
    let engine = |reason: String| ServeError::Engine(format!("the tool answer {reason}"));
    let value: Value =
        serde_json::from_str(text).map_err(|error| engine(format!("is not JSON: {error}")))?;
    let validator = jsonschema::validator_for(&plan.schema)
        .map_err(|error| engine(format!("schema does not compile: {error}")))?;
    if let Err(error) = validator.validate(&value) {
        return Err(engine(format!("does not match its schema: {error}")));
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
        let one = plan(weather(), None, None);
        assert_eq!(one.mode, ToolMode::Auto);
        assert_eq!(one.max_calls, 1);
        let one_schema = text_of(&one);
        assert!(one_schema.contains("\"response\""), "{one_schema}");
        assert!(one_schema.contains("\"tool_calls\""), "{one_schema}");
        assert!(one_schema.contains("\"get_weather\""), "{one_schema}");
        assert!(one_schema.contains("\"maxItems\":1"), "{one_schema}");

        let two = plan(two_tools(), None, Some(true));
        assert_eq!(two.max_calls, 4);
        let two_schema = text_of(&two);
        assert!(two_schema.contains("\"get_time\""), "{two_schema}");
        assert!(two_schema.contains("\"maxItems\":4"), "{two_schema}");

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
        assert_eq!(named.max_calls, 1);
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
        let mut many = Vec::new();
        for index in 0..33 {
            many.push(json!({ "type": "function", "function": { "name": format!("t{index}") } }));
        }
        assert!(refused(Value::Array(many), None).starts_with("tools: at most 32"));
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
}
