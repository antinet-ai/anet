//! The local-model API's requests, as desktop apps send them, turned into
//! the chat-completions request the engine already bounds (specs/0147,
//! TWI-7). A field the engine cannot honour is refused by name; only the
//! resource hints listed in `SITE_DECIDES` are taken without effect,
//! because the site's budget decides them for every caller.

use crate::api::types::{
    ApiMessage, ChatCompletionRequest, JsonSchemaSpec, ResponseFormat, StopSpec,
};
use crate::errors::ServeError;
use base64::Engine;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

/// Options that ask for memory, threads or devices. A site's budget sets
/// these for every caller, so a request cannot change them, and an app
/// that sends them still gets its answer (docs/engine.md says so).
const SITE_DECIDES: [&str; 9] = [
    "num_ctx",
    "num_batch",
    "num_gpu",
    "main_gpu",
    "num_thread",
    "use_mmap",
    "use_mlock",
    "low_vram",
    "numa",
];

/// Whether an option that is not applied has the value that switches it off
/// (specs/0172, FIM-8). Editors send several of these with every request.
fn changes_nothing(name: &str, value: &Value) -> bool {
    name == "mirostat" && value.as_f64() == Some(0.0)
}

/// Refuses, for a completion without a conversation, the first of the
/// options only a chat applies, unless its value switches it off
/// (specs/0202, SMP-18).
pub(super) fn refuse_what_only_a_chat_applies(
    options: &ChatCompletionRequest,
) -> Result<(), ServeError> {
    let asks_for_nothing = options.repeat_last_n == Some(0);
    let asked = [
        ("min_p", options.min_p.is_some_and(|value| value != 0.0)),
        (
            "repeat_penalty",
            !asks_for_nothing && options.repeat_penalty.is_some_and(|value| value != 1.0),
        ),
        (
            "repeat_last_n",
            options.repeat_last_n.is_some_and(|value| value != 0),
        ),
        (
            "presence_penalty",
            !asks_for_nothing && options.presence_penalty.is_some_and(|value| value != 0.0),
        ),
        (
            "frequency_penalty",
            !asks_for_nothing && options.frequency_penalty.is_some_and(|value| value != 0.0),
        ),
    ];
    match asked.into_iter().find(|(_, is_asked)| *is_asked) {
        Some((name, _)) => Err(refused(
            "options",
            format!("{name} is applied to a conversation, and this request completes a text"),
        )),
        None => Ok(()),
    }
}

/// A field that is `null` is read as one that is absent (specs/0172,
/// FIM-8).
fn null_as_absent<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

#[derive(Debug, Deserialize)]
pub struct LocalMessage {
    pub role: String,
    #[serde(default, deserialize_with = "null_as_absent")]
    pub content: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default, deserialize_with = "null_as_absent")]
    pub images: Vec<String>,
    #[serde(default, deserialize_with = "null_as_absent")]
    pub tool_calls: Vec<LocalToolCall>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct LocalToolCall {
    #[serde(default)]
    pub id: Option<String>,
    pub function: LocalFunction,
}

#[derive(Debug, Deserialize)]
pub struct LocalFunction {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Deserialize)]
pub struct LocalChatRequest {
    pub model: String,
    #[serde(default, deserialize_with = "null_as_absent")]
    pub messages: Vec<LocalMessage>,
    pub stream: Option<bool>,
    pub format: Option<Value>,
    pub keep_alive: Option<Value>,
    pub tools: Option<Value>,
    pub options: Option<Map<String, Value>>,
    pub think: Option<Value>,
}

pub(super) fn refused(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The store's name for what an app asks for: `name:latest` is `name`,
/// `name:tag` is `name-tag`, since a stored name has no ':' (specs/0147,
/// amendment 2).
pub fn store_model_name(requested: &str) -> String {
    match requested.split_once(':') {
        Some((name, "latest")) => name.to_string(),
        Some((name, tag)) => format!("{name}-{tag}"),
        None => requested.to_string(),
    }
}

pub fn chat_request(request: LocalChatRequest) -> Result<ChatCompletionRequest, ServeError> {
    let messages = conversation(request.messages)?;
    let mut chat = base_request(&request.model, messages, request.stream);
    apply_common(
        &mut chat,
        request.options,
        request.format,
        request.keep_alive,
        request.think,
    )?;
    chat.tools = request.tools;
    Ok(chat)
}

pub(super) fn base_request(
    model: &str,
    messages: Vec<ApiMessage>,
    stream: Option<bool>,
) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some(store_model_name(model)),
        messages,
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        repeat_penalty: None,
        repetition_penalty: None,
        repeat_last_n: None,
        presence_penalty: None,
        frequency_penalty: None,
        // The local API streams unless told not to.
        stream: Some(stream.unwrap_or(true)),
        stop: None,
        seed: None,
        response_format: None,
        chat_template_kwargs: None,
        keep_alive: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        thinking_budget_tokens: None,
        reasoning_effort: None,
        messages_thinking: None,
        refuse_without_room_for: None,
    }
}

pub(super) fn apply_common(
    chat: &mut ChatCompletionRequest,
    options: Option<Map<String, Value>>,
    format: Option<Value>,
    keep_alive: Option<Value>,
    think: Option<Value>,
) -> Result<(), ServeError> {
    for (name, value) in options.unwrap_or_default() {
        apply_option(chat, &name, value)?;
    }
    chat.response_format = format.map(response_format).transpose()?.flatten();
    chat.keep_alive = keep_alive.map(keep_alive_seconds).transpose()?;
    if let Some(think) = think {
        let (enabled, effort) = thinking(think)?;
        chat.chat_template_kwargs =
            Some([("enable_thinking".to_string(), Value::Bool(enabled))].into());
        chat.reasoning_effort = effort;
    }
    Ok(())
}

fn apply_option(
    chat: &mut ChatCompletionRequest,
    name: &str,
    value: Value,
) -> Result<(), ServeError> {
    if value.is_null() || changes_nothing(name, &value) {
        return Ok(());
    }
    let number = |value: &Value| {
        value
            .as_f64()
            .ok_or_else(|| refused("options", format!("{name} must be a number")))
    };
    match name {
        "temperature" => chat.temperature = Some(number(&value)? as f32),
        "top_p" => chat.top_p = Some(number(&value)? as f32),
        "top_k" => chat.top_k = Some(non_negative(name, number(&value)?)?),
        "min_p" => chat.min_p = Some(number(&value)? as f32),
        "repeat_penalty" => chat.repeat_penalty = Some(number(&value)? as f32),
        "presence_penalty" => chat.presence_penalty = Some(number(&value)? as f32),
        "frequency_penalty" => chat.frequency_penalty = Some(number(&value)? as f32),
        "repeat_last_n" => {
            let tokens = number(&value)?;
            let is_counted = tokens.fract() == 0.0
                && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&tokens);
            if !is_counted {
                return Err(refused("options", "repeat_last_n must be a whole number"));
            }
            chat.repeat_last_n = Some(tokens as i32);
        }
        "seed" => {
            let seed = number(&value)?;
            // -1 asks for a random seed, which is what no seed gives.
            if seed != -1.0 {
                chat.seed = Some(non_negative(name, seed)?);
            }
        }
        "num_predict" => {
            let limit = number(&value)?;
            // -1 and -2 ask for no limit and for filling the context; the
            // site's output cap is the limit for both.
            if limit >= 0.0 {
                chat.max_tokens = Some(non_negative(name, limit)?);
            } else if limit != -1.0 && limit != -2.0 {
                return Err(refused(
                    "options",
                    "num_predict must be -2, -1 or a count of tokens",
                ));
            }
        }
        "stop" => {
            let stops: Vec<String> = serde_json::from_value(value)
                .map_err(|_| refused("options", "stop must be a list of strings"))?;
            chat.stop = Some(StopSpec::Many(stops));
        }
        name if SITE_DECIDES.contains(&name) => {}
        other => {
            return Err(ServeError::Bound {
                field: "options",
                reason: format!(
                    "{other} is not supported; anet applies temperature, top_p, top_k, min_p, repeat_penalty, repeat_last_n, presence_penalty, frequency_penalty, seed, num_predict and stop"
                ),
            });
        }
    }
    Ok(())
}

fn non_negative(name: &str, value: f64) -> Result<u32, ServeError> {
    if value < 0.0 || value.fract() != 0.0 || value > f64::from(u32::MAX) {
        return Err(refused(
            "options",
            format!("{name} must be a whole number from 0"),
        ));
    }
    Ok(value as u32)
}

fn response_format(format: Value) -> Result<Option<ResponseFormat>, ServeError> {
    match format {
        Value::String(text) if text.is_empty() => Ok(None),
        Value::String(text) if text == "json" => Ok(Some(ResponseFormat {
            kind: "json_object".to_string(),
            json_schema: None,
        })),
        schema @ Value::Object(_) => Ok(Some(ResponseFormat {
            kind: "json_schema".to_string(),
            json_schema: Some(JsonSchemaSpec {
                name: Some("format".to_string()),
                schema: Some(schema),
            }),
        })),
        _ => Err(refused("format", "must be \"json\" or a JSON schema")),
    }
}

/// `think`: `false` turns thinking off through the model's own template
/// and a zero budget, `true` turns it on, and a level also names a budget.
/// Returns the template switch and the effort.
fn thinking(think: Value) -> Result<(bool, Option<Value>), ServeError> {
    match think {
        Value::Bool(false) => Ok((false, Some(json!("none")))),
        Value::Bool(true) => Ok((true, None)),
        Value::String(level) if matches!(level.as_str(), "low" | "medium" | "high") => {
            Ok((true, Some(Value::String(level))))
        }
        _ => Err(refused(
            "think",
            "must be true, false, \"low\", \"medium\" or \"high\"",
        )),
    }
}

/// A keep-alive as seconds: a number of seconds, or a duration such as
/// `5m` or `1h30m`; a negative one keeps the model loaded.
fn keep_alive_seconds(value: Value) -> Result<i64, ServeError> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .map(|seconds| seconds.ceil() as i64)
            .ok_or_else(|| refused("keep_alive", "is not a number")),
        Value::String(text) => parse_duration(&text).ok_or_else(|| {
            refused(
                "keep_alive",
                format!("{text:?} is not a duration such as 5m or 1h"),
            )
        }),
        _ => Err(refused(
            "keep_alive",
            "must be seconds or a duration such as 5m",
        )),
    }
}

fn parse_duration(text: &str) -> Option<i64> {
    let (negative, mut rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    if rest.is_empty() {
        return None;
    }
    let mut milliseconds: f64 = 0.0;
    while !rest.is_empty() {
        let digits = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let amount: f64 = rest[..digits].parse().ok()?;
        rest = &rest[digits..];
        let unit_length = rest
            .find(|c: char| c.is_ascii_digit() || c == '.')
            .unwrap_or(rest.len());
        let scale = match &rest[..unit_length] {
            "ms" => 1.0,
            "s" => 1_000.0,
            "m" => 60_000.0,
            "h" => 3_600_000.0,
            _ => return None,
        };
        rest = &rest[unit_length..];
        milliseconds += amount * scale;
    }
    let seconds = (milliseconds / 1_000.0).ceil() as i64;
    Some(if negative { -seconds } else { seconds })
}

/// The conversation in chat-completions form. A tool result names its call
/// by id or by tool name; one that names neither answers the earliest call
/// of the previous assistant message not yet answered.
fn conversation(messages: Vec<LocalMessage>) -> Result<Vec<ApiMessage>, ServeError> {
    let mut translated = Vec::with_capacity(messages.len());
    let mut open_calls: Vec<(String, String)> = Vec::new();
    for (index, message) in messages.into_iter().enumerate() {
        match message.role.as_str() {
            "system" | "user" => {
                let mut api = user_message(message.content, &message.images)?;
                api.role = message.role;
                translated.push(api);
            }
            "assistant" => {
                open_calls.clear();
                let mut calls = Vec::with_capacity(message.tool_calls.len());
                for (call_index, call) in message.tool_calls.into_iter().enumerate() {
                    let id = call
                        .id
                        .unwrap_or_else(|| format!("call_{index}_{call_index}"));
                    let arguments = match call.function.arguments {
                        Value::Null => "{}".to_string(),
                        Value::String(text) => text,
                        other => other.to_string(),
                    };
                    open_calls.push((id.clone(), call.function.name.clone()));
                    calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": call.function.name, "arguments": arguments },
                    }));
                }
                translated.push(ApiMessage {
                    role: "assistant".to_string(),
                    content: Value::String(message.content),
                    tool_calls: (!calls.is_empty()).then_some(Value::Array(calls)),
                    tool_call_id: None,
                    reasoning_content: message.thinking.filter(|thinking| !thinking.is_empty()),
                    is_error: false,
                });
            }
            "tool" => {
                let position = match (&message.tool_call_id, &message.tool_name) {
                    (Some(id), _) => open_calls.iter().position(|(open, _)| open == id),
                    (None, Some(name)) => open_calls.iter().position(|(_, open)| open == name),
                    (None, None) => (!open_calls.is_empty()).then_some(0),
                };
                let id = match position {
                    Some(position) => open_calls.remove(position).0,
                    None => {
                        return Err(ServeError::Bound {
                            field: "messages",
                            reason: format!(
                                "message {index} is a tool result for no call the assistant made"
                            ),
                        });
                    }
                };
                translated.push(ApiMessage {
                    role: "tool".to_string(),
                    content: Value::String(message.content),
                    tool_calls: None,
                    tool_call_id: Some(id),
                    reasoning_content: None,
                    is_error: false,
                });
            }
            other => {
                return Err(ServeError::Bound {
                    field: "messages",
                    reason: format!(
                        "message {index} has role {other:?}; roles are system, user, assistant and tool"
                    ),
                });
            }
        }
    }
    Ok(translated)
}

/// A user message with its images as data URLs, each typed by its own
/// first bytes; the engine reads PNG and JPEG.
pub(super) fn user_message(text: String, images: &[String]) -> Result<ApiMessage, ServeError> {
    if images.is_empty() {
        return Ok(ApiMessage::text("user", text));
    }
    let mut parts = vec![json!({ "type": "text", "text": text })];
    for (index, image) in images.iter().enumerate() {
        let head = base64::engine::general_purpose::STANDARD
            .decode(image.get(..16).unwrap_or(image))
            .map_err(|_| refused("images", format!("image {index} is not base64")))?;
        let media_type = if head.starts_with(b"\x89PNG") {
            "image/png"
        } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else {
            return Err(refused(
                "images",
                format!("image {index} is neither PNG nor JPEG"),
            ));
        };
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": format!("data:{media_type};base64,{image}") },
        }));
    }
    Ok(ApiMessage {
        role: "user".to_string(),
        content: Value::Array(parts),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
        is_error: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(body: Value) -> Result<ChatCompletionRequest, ServeError> {
        chat_request(serde_json::from_value(body).unwrap())
    }

    /// specs/0184, RTA-1: these routes have no field for a number of
    /// thinking tokens.
    #[test]
    fn a_request_keeps_room_to_answer_whether_or_not_it_thinks() {
        for think in [json!(true), json!(false), json!("high"), json!(null)] {
            let request = chat(json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}], "think": think
            }))
            .unwrap();
            let bounded =
                crate::api::bounds::bound_request(request, &anet_trust::ServeSettings::default())
                    .unwrap();
            assert!(bounded.options.sampler.keeps_room_to_answer, "{think}");
        }
    }

    #[test]
    fn names_with_tags_map_to_stored_names() {
        assert_eq!(store_model_name("qwen3:4b"), "qwen3-4b");
        assert_eq!(store_model_name("qwen3:latest"), "qwen3");
        assert_eq!(store_model_name("gpt-oss-20b"), "gpt-oss-20b");
    }

    #[test]
    fn a_null_field_is_read_as_an_absent_one() {
        let with_nulls = chat(json!({
            "model": "m", "stream": null, "format": null, "tools": null, "options": null,
            "think": null, "keep_alive": null,
            "messages": [{"role": "user", "content": "hi", "images": null, "tool_calls": null,
                "thinking": null, "tool_name": null, "tool_call_id": null}]
        }))
        .unwrap();
        let without = chat(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(format!("{with_nulls:?}"), format!("{without:?}"));
        let empty = chat(json!({"model": "m", "messages": null})).unwrap();
        assert!(empty.messages.is_empty());
        let answer = json!({"model": "m", "messages": [{"role": "assistant", "content": null,
            "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}]});
        assert_eq!(chat(answer).unwrap().messages.len(), 1);
    }

    #[test]
    fn options_are_applied_or_refused_by_name() {
        let request = chat(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "options": {"temperature": 0.2, "num_predict": 64, "seed": -1, "num_ctx": 8192, "stop": ["\n"]}
        }))
        .unwrap();
        assert_eq!(request.temperature, Some(0.2));
        assert_eq!(request.max_tokens, Some(64));
        assert_eq!(request.seed, None);
        assert_eq!(request.stream, Some(true));
        let request = chat(json!({
            "model": "m", "messages": [],
            "options": {"mirostat": 0, "repeat_penalty": 1.0, "min_p": 0, "repeat_last_n": 0,
                "frequency_penalty": 0.0, "presence_penalty": 0, "top_k": null}
        }))
        .unwrap();
        assert_eq!(request.top_k, None);
        // specs/0202, SMP-18: a value that switches a step off is carried
        // on, since it stands against the model's own.
        assert_eq!(request.repeat_penalty, Some(1.0));
        assert_eq!(request.min_p, Some(0.0));
        assert_eq!(request.repeat_last_n, Some(0));
        assert_eq!(request.frequency_penalty, Some(0.0));
        assert_eq!(request.presence_penalty, Some(0.0));
        let request = chat(json!({
            "model": "m", "messages": [],
            "options": {"repeat_penalty": 1.1, "min_p": 0.05, "repeat_last_n": -1,
                "frequency_penalty": 0.5, "presence_penalty": 1.5}
        }))
        .unwrap();
        assert_eq!(request.repeat_penalty, Some(1.1));
        assert_eq!(request.min_p, Some(0.05));
        assert_eq!(request.repeat_last_n, Some(-1));
        assert_eq!(request.frequency_penalty, Some(0.5));
        assert_eq!(request.presence_penalty, Some(1.5));
        for refused in [json!({"repeat_last_n": 1.5}), json!({"min_p": "a lot"})] {
            chat(json!({"model": "m", "messages": [], "options": refused})).unwrap_err();
        }
        let error = chat(json!({
            "model": "m", "messages": [], "options": {"mirostat": 2}
        }))
        .unwrap_err()
        .to_string();
        assert!(error.contains("mirostat"), "{error}");
    }

    #[test]
    fn think_format_and_keep_alive_translate() {
        let request = chat(json!({
            "model": "m", "messages": [], "think": false, "format": "json", "keep_alive": "1h30m"
        }))
        .unwrap();
        assert_eq!(request.reasoning_effort, Some(json!("none")));
        assert_eq!(
            request.chat_template_kwargs.unwrap()["enable_thinking"],
            Value::Bool(false)
        );
        assert_eq!(request.response_format.unwrap().kind, "json_object");
        assert_eq!(request.keep_alive, Some(5400));
        assert_eq!(parse_duration("-1m"), Some(-60));
        assert_eq!(parse_duration("500ms"), Some(1));
        assert_eq!(parse_duration("5x"), None);
        assert!(chat(json!({"model": "m", "messages": [], "think": "max"})).is_err());
    }

    #[test]
    fn tool_results_find_their_calls() {
        let request = chat(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "weather", "arguments": {"city": "Ankara"}}},
                    {"function": {"name": "time", "arguments": {}}}
                ]},
                {"role": "tool", "tool_name": "time", "content": "noon"},
                {"role": "tool", "content": "sunny"}
            ]
        }))
        .unwrap();
        assert_eq!(
            request.messages[2].tool_call_id.as_deref(),
            Some("call_1_1")
        );
        assert_eq!(
            request.messages[3].tool_call_id.as_deref(),
            Some("call_1_0")
        );
        let calls = request.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Ankara\"}");
        let orphan = chat(json!({"model": "m", "messages": [{"role": "tool", "content": "x"}]}));
        assert!(orphan.is_err());
    }

    #[test]
    fn images_are_typed_by_their_bytes() {
        let png = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\n0000000000");
        let request = chat(json!({
            "model": "m", "messages": [{"role": "user", "content": "what is this", "images": [png]}]
        }))
        .unwrap();
        let url = request.messages[0].content[1]["image_url"]["url"]
            .as_str()
            .unwrap();
        assert!(url.starts_with("data:image/png;base64,"));
        let gif = base64::engine::general_purpose::STANDARD.encode(b"GIF89a0000000000");
        assert!(chat(json!({"model": "m", "messages": [{"role": "user", "content": "x", "images": [gif]}]})).is_err());
    }
}
