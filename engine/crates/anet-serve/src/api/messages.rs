//! The Anthropic Messages API (specs/0020; specs/0023 VEN-12, VEN-18): a
//! request is translated into a chat-completions request and runs through
//! the same path, and the answer, the stream and the errors take the
//! Messages shape, with tools translated both ways.

use super::connected::{Evidence, NotOffered};
use super::stream::{FinishReason, Generation, random_id};
use super::thinking_budget::MessagesThinking;
use super::tool_answer::{ToolAnswerPiece, ToolAnswerStream, arguments_of};
use super::tools::ToolPlan;
use super::turns::Turns;
use super::types::ToolCallObject;
use super::types::{ApiMessage, ChatCompletionRequest, StopSpec};
use super::{
    AppState, count_chat, failed_status, left_out, long_conversation,
    long_conversation::AnswerRoom, parse_body, start_chat, without_unread_images,
};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_explain::chat::AnswerPiece;
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::convert::Infallible;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    pub model: Option<String>,
    pub max_tokens: Option<u32>,
    pub messages: Vec<MessagesMessage>,
    pub system: Option<Value>,
    pub stop_sequences: Option<Vec<String>>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub stream: Option<bool>,
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
    pub keep_alive: Option<i64>,
    pub tools: Option<Value>,
    pub tool_choice: Option<Value>,
    /// `{"type": "adaptive"}`, `{"type": "enabled", "budget_tokens": N}` or
    /// `{"type": "disabled"}` (specs/0136, TBG-4; specs/0171, CDA-19).
    pub thinking: Option<Value>,
    /// Of its fields only `effort` is read (specs/0171, CDA-19).
    pub output_config: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct MessagesMessage {
    pub role: String,
    pub content: Value,
}

/// Anthropic's usage: `input_tokens` counts the prompt tokens read anew
/// and `cache_read_input_tokens` those kept from a cached prefix, so the
/// two add up to the prompt `count_tokens` reports (specs/0077, EFM-7).
#[derive(Debug, Serialize)]
struct MessagesUsage {
    input_tokens: u32,
    cache_read_input_tokens: u32,
    output_tokens: u32,
}

impl MessagesUsage {
    fn of(generation: &Generation) -> Self {
        let usage = generation.usage();
        let cached = usage.prompt_tokens_details.cached_tokens;
        Self {
            input_tokens: usage.prompt_tokens - cached,
            cache_read_input_tokens: cached,
            output_tokens: usage.completion_tokens,
        }
    }
}

#[derive(Debug, Serialize)]
struct MessageObject {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<Value>,
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: MessagesUsage,
    /// What the answer was read from, where it used a connection (specs/0170,
    /// CNX-6).
    #[serde(skip_serializing_if = "Option::is_none")]
    evidence: Option<Vec<Evidence>>,
    /// The connections the caller may use that the model was not offered
    /// (specs/0201, WIC-4).
    #[serde(skip_serializing_if = "Option::is_none")]
    connections_not_offered: Option<Vec<NotOffered>>,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The text of a content or system value: a string, or text blocks whose
/// texts are joined in order with nothing between them (MSG-2).
fn text_of(value: Value, field: &'static str) -> Result<String, ServeError> {
    match value {
        Value::String(text) => Ok(text),
        Value::Array(blocks) => {
            let mut text = String::new();
            for block in blocks {
                if block["type"] != "text" {
                    return Err(bound(field, "only text content blocks are supported"));
                }
                let Some(piece) = block["text"].as_str() else {
                    return Err(bound(field, "a text block needs a text string"));
                };
                text.push_str(piece);
            }
            Ok(text)
        }
        _ => Err(bound(
            field,
            "content is a string or an array of text blocks",
        )),
    }
}

/// The Messages tools as chat-completions function tools (VEN-12).
fn translate_tools(tools: Option<Value>) -> Result<Option<Value>, ServeError> {
    let Some(tools) = tools else {
        return Ok(None);
    };
    let definitions = tools
        .as_array()
        .ok_or_else(|| bound("tools", "tools is an array"))?;
    let mut functions = Vec::with_capacity(definitions.len());
    for (index, tool) in definitions.iter().enumerate() {
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bound("tools", format!("tool {index} has no name")))?;
        let mut function = json!({ "name": name });
        if let Some(description) = tool.get("description") {
            function["description"] = description.clone();
        }
        if let Some(schema) = tool.get("input_schema") {
            function["parameters"] = schema.clone();
        }
        functions.push(json!({ "type": "function", "function": function }));
    }
    Ok(Some(Value::Array(functions)))
}

/// The Messages `tool_choice` as the chat-completions one, with the
/// parallel flag it carries.
fn translate_tool_choice(
    choice: Option<Value>,
) -> Result<(Option<Value>, Option<bool>), ServeError> {
    let Some(choice) = choice else {
        return Ok((None, None));
    };
    let object = choice
        .as_object()
        .ok_or_else(|| bound("tool_choice", "is an object with a type"))?;
    let parallel = match object.get("disable_parallel_tool_use") {
        None => None,
        Some(Value::Bool(disabled)) => Some(!disabled),
        Some(_) => {
            return Err(bound(
                "tool_choice",
                "disable_parallel_tool_use is a boolean",
            ));
        }
    };
    let translated = match object.get("type").and_then(Value::as_str) {
        Some("auto") => json!("auto"),
        Some("any") => json!("required"),
        Some("none") => json!("none"),
        Some("tool") => {
            let name = object
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| bound("tool_choice", "a tool choice of type tool needs a name"))?;
            json!({ "type": "function", "function": { "name": name } })
        }
        other => {
            return Err(bound(
                "tool_choice",
                format!("unknown type {other:?}; auto, any, tool and none are allowed"),
            ));
        }
    };
    Ok((Some(translated), parallel))
}

/// A tool result's text, with a notice in the place of each image or
/// document in it (specs/0171, CDA-21).
fn tool_result_text(content: Value) -> Result<String, ServeError> {
    let Value::Array(blocks) = content else {
        return text_of(content, "messages");
    };
    let mut text = String::new();
    for block in blocks {
        match left_out::notice_for(&block) {
            Some(notice) => left_out::append_notice(&mut text, &notice),
            None => text.push_str(&text_of(Value::Array(vec![block]), "messages")?),
        }
    }
    Ok(text)
}

/// The effort `output_config` names (specs/0171, CDA-19).
fn effort_of(output_config: Option<Value>) -> Result<Option<Value>, ServeError> {
    match output_config {
        None => Ok(None),
        Some(Value::Object(mut fields)) => {
            Ok(fields.remove("effort").filter(|effort| !effort.is_null()))
        }
        Some(_) => Err(bound("output_config", "must be an object")),
    }
}

/// A user turn's blocks: tool results become tool messages and the text
/// one user message after them.
fn translate_user(index: usize, content: Value) -> Result<Vec<ApiMessage>, ServeError> {
    let mut out = Vec::new();
    let blocks = match content {
        Value::String(text) => return Ok(vec![ApiMessage::text("user", text)]),
        Value::Array(blocks) => blocks,
        _ => {
            return Err(bound(
                "messages",
                format!("message {index}: content is a string or an array of blocks"),
            ));
        }
    };
    // Text and media blocks keep their order as chat-completions parts;
    // text alone stays one string (MSG-2, specs/0026 VIS-5).
    let mut parts: Vec<Value> = Vec::new();
    let mut saw_media = false;
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let piece = block.get("text").and_then(Value::as_str).ok_or_else(|| {
                    bound(
                        "messages",
                        format!("message {index}: a text block needs a text string"),
                    )
                })?;
                parts.push(serde_json::json!({ "type": "text", "text": piece }));
            }
            Some("image") => match image_as_part(&block) {
                Some(part) => {
                    parts.push(part);
                    saw_media = true;
                }
                None => parts.extend(left_out::notice_for(&block).map(left_out::text_part)),
            },
            Some("document") => {
                parts.extend(left_out::notice_for(&block).map(left_out::text_part));
            }
            Some("audio") => {
                parts.push(audio_as_part(index, &block)?);
                saw_media = true;
            }
            Some("tool_result") => {
                let tool_use_id = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        bound(
                            "messages",
                            format!("message {index}: a tool_result block needs tool_use_id"),
                        )
                    })?;
                let result_text = match block.get("content") {
                    None | Some(Value::Null) => String::new(),
                    Some(content) => tool_result_text(content.clone())?,
                };
                let is_error = match block.get("is_error") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(flag)) => *flag,
                    Some(_) => {
                        return Err(bound(
                            "messages",
                            format!("message {index}: is_error is a boolean"),
                        ));
                    }
                };
                out.push(ApiMessage {
                    role: "tool".to_string(),
                    content: Value::String(result_text),
                    tool_calls: None,
                    tool_call_id: Some(tool_use_id.to_string()),
                    reasoning_content: None,
                    is_error,
                });
            }
            _ => {
                return Err(bound(
                    "messages",
                    format!(
                        "message {index}: only text, image, document, audio and tool_result blocks are supported"
                    ),
                ));
            }
        }
    }
    if saw_media {
        out.push(ApiMessage {
            role: "user".to_string(),
            content: Value::Array(parts),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            is_error: false,
        });
    } else if !parts.is_empty() {
        let text: String = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect();
        out.push(ApiMessage::text("user", text));
    }
    Ok(out)
}

/// A PNG or JPEG image given in base64 as the chat-completions part the
/// bounds read (specs/0026, VIS-5); `None` for any other format or source,
/// since nothing is fetched or converted.
fn image_as_part(block: &Value) -> Option<Value> {
    let source = &block["source"];
    let media_type = source["media_type"].as_str()?;
    let data = source["data"].as_str()?;
    let taken = source["type"] == "base64" && matches!(media_type, "image/png" | "image/jpeg");
    taken.then(|| {
        json!({
            "type": "image_url",
            "image_url": { "url": format!("data:{media_type};base64,{data}") }
        })
    })
}

/// A WAV clip given in base64 as the chat-completions part the bounds read
/// (specs/0026, VIS-5).
fn audio_as_part(index: usize, block: &Value) -> Result<Value, ServeError> {
    let source = &block["source"];
    let refuse = |what: &str| bound("messages", format!("message {index}: {what}"));
    if source["type"] != "base64" {
        return Err(refuse("an audio source must be base64; nothing is fetched"));
    }
    if source["media_type"] != "audio/wav" {
        return Err(refuse("an audio source needs the media_type audio/wav"));
    }
    let data = source["data"]
        .as_str()
        .ok_or_else(|| refuse("an audio source needs base64 data"))?;
    Ok(json!({
        "type": "input_audio",
        "input_audio": { "data": data, "format": "wav" }
    }))
}

/// An assistant turn's blocks: text and tool_use blocks become one
/// message with `tool_calls`.
fn translate_assistant(index: usize, content: Value) -> Result<ApiMessage, ServeError> {
    let blocks = match content {
        Value::String(text) => return Ok(ApiMessage::text("assistant", text)),
        Value::Array(blocks) => blocks,
        _ => {
            return Err(bound(
                "messages",
                format!("message {index}: content is a string or an array of blocks"),
            ));
        }
    };
    let mut text = String::new();
    let mut saw_text = false;
    let mut reasoning: Option<String> = None;
    let mut calls = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            // An earlier answer's reasoning; its signature is the hosted
            // service's own check and is not read (specs/0139, RSN-7).
            Some("thinking") => {
                let piece = block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        bound(
                            "messages",
                            format!("message {index}: a thinking block needs a thinking string"),
                        )
                    })?;
                reasoning.get_or_insert_with(String::new).push_str(piece);
            }
            Some("text") => {
                let piece = block.get("text").and_then(Value::as_str).ok_or_else(|| {
                    bound(
                        "messages",
                        format!("message {index}: a text block needs a text string"),
                    )
                })?;
                text.push_str(piece);
                saw_text = true;
            }
            Some("tool_use") => {
                let id = block.get("id").and_then(Value::as_str).ok_or_else(|| {
                    bound(
                        "messages",
                        format!("message {index}: a tool_use block needs an id"),
                    )
                })?;
                let name = block.get("name").and_then(Value::as_str).ok_or_else(|| {
                    bound(
                        "messages",
                        format!("message {index}: a tool_use block needs a name"),
                    )
                })?;
                let input = block.get("input").cloned().unwrap_or(json!({}));
                let arguments = serde_json::to_string(&input)
                    .map_err(|error| bound("messages", error.to_string()))?;
                calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                }));
            }
            _ => {
                return Err(bound(
                    "messages",
                    format!(
                        "message {index}: only thinking, text and tool_use blocks are supported"
                    ),
                ));
            }
        }
    }
    Ok(ApiMessage {
        role: "assistant".to_string(),
        content: if saw_text {
            Value::String(text)
        } else {
            Value::Null
        },
        tool_calls: (!calls.is_empty()).then_some(Value::Array(calls)),
        tool_call_id: None,
        reasoning_content: reasoning,
        is_error: false,
    })
}

/// The chat-completions request a Messages request stands for (MSG-1,
/// MSG-2, VEN-12); the chat path's bounds then apply to it unchanged.
pub fn translate(request: MessagesRequest) -> Result<ChatCompletionRequest, ServeError> {
    if request.max_tokens.is_none() {
        return Err(bound("max_tokens", "max_tokens is required"));
    }
    translate_conversation(request)
}

/// The translation of a Messages request whose `max_tokens` may be absent,
/// as on the count route, which has none (specs/0050, RSP-8).
fn translate_conversation(request: MessagesRequest) -> Result<ChatCompletionRequest, ServeError> {
    let tools = translate_tools(request.tools)?;
    let (tool_choice, parallel_tool_calls) = translate_tool_choice(request.tool_choice)?;
    let effort = effort_of(request.output_config)?;
    let instructions = request
        .system
        .map(|system| text_of(system, "system"))
        .transpose()?;
    let mut turns = Turns::starting_with(instructions);
    for (index, message) in request.messages.into_iter().enumerate() {
        match message.role.as_str() {
            "user" => turns.user(translate_user(index, message.content)?),
            "assistant" => turns.assistant(translate_assistant(index, message.content)?),
            "system" => turns.late_system(text_of(message.content, "messages")?),
            other => {
                return Err(bound(
                    "messages",
                    format!(
                        "message {index} has role {other:?}; only user, assistant and system are allowed"
                    ),
                ));
            }
        }
    }
    Ok(ChatCompletionRequest {
        model: request.model,
        messages: turns.into_messages(),
        max_tokens: request.max_tokens,
        max_completion_tokens: None,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: None,
        repeat_penalty: None,
        repetition_penalty: None,
        repeat_last_n: None,
        presence_penalty: None,
        frequency_penalty: None,
        stream: request.stream,
        stop: request.stop_sequences.map(StopSpec::Many),
        seed: None,
        response_format: None,
        chat_template_kwargs: request.chat_template_kwargs,
        keep_alive: request.keep_alive,
        tools,
        tool_choice,
        parallel_tool_calls,
        thinking_budget_tokens: None,
        reasoning_effort: None,
        messages_thinking: (request.thinking.is_some() || effort.is_some()).then_some(
            MessagesThinking {
                thinking: request.thinking,
                effort,
            },
        ),
        refuse_without_room_for: None,
    })
}

/// Why an answer ended, in the Messages vocabulary (MSG-3).
fn stop_reason(generation: &Generation) -> (&'static str, Option<String>) {
    match (generation.finish_reason(), generation.stopped_by()) {
        (FinishReason::Length, _) => ("max_tokens", None),
        (_, Some(stop)) => ("stop_sequence", Some(stop.to_string())),
        _ => ("end_turn", None),
    }
}

/// Every error on this route in the Messages shape, with the status and the
/// code the chat-completions route gives (MSG-5).
pub struct MessagesError(pub ServeError);

impl From<ServeError> for MessagesError {
    fn from(error: ServeError) -> Self {
        Self(error)
    }
}

fn error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        _ => "api_error",
    }
}

impl IntoResponse for MessagesError {
    fn into_response(self) -> Response {
        let status = failed_status(&self.0);
        let body = json!({
            "type": "error",
            "error": {
                "type": error_type(status),
                "message": self.0.to_string(),
                "code": self.0.code(),
            }
        });
        (status, Json(body)).into_response()
    }
}

pub async fn messages(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, MessagesError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: MessagesRequest = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let mut request = state.refuse_recorded(&session, translate(request))?;
    if state.refuse_recorded(&session, long_conversation::keeps_its_turns(&headers))? {
        request.refuse_without_room_for = Some(AnswerRoom::OneToken);
    }
    let request = without_unread_images(&state, &connection, &session, request).await?;
    let started = start_chat(&state, &connection, &session, request).await?;
    let id = random_id("msg_")?;
    match (started.tool_plan, started.stream) {
        (Some(plan), true) => Ok(tool_streamed(started.generation, started.model, id, plan)),
        (Some(plan), false) => {
            Ok(tool_collected(started.generation, started.model, id, plan).await?)
        }
        (None, true) => Ok(streamed(started.generation, started.model, id)),
        (None, false) => Ok(collected(started.generation, started.model, id).await?),
    }
}

/// `POST /v1/messages/count_tokens`: the tokens the model would read for a
/// Messages request, exactly as a run of it reports them (specs/0050,
/// RSP-8, RSP-12).
pub async fn count_tokens(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, MessagesError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: MessagesRequest = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let request = state.refuse_recorded(&session, translate_conversation(request))?;
    let request = without_unread_images(&state, &connection, &session, request).await?;
    let input_tokens = count_chat(&state, &connection, &session, request).await?;
    Ok(Json(json!({ "input_tokens": input_tokens })).into_response())
}

async fn collected(
    mut generation: Generation,
    model: String,
    id: String,
) -> Result<Response, ServeError> {
    let mut text = String::new();
    while let Some(piece) = generation.next_text().await {
        text.push_str(&piece);
    }
    if let Some(error) = generation.failure() {
        return Err(error);
    }
    let (reason, stop_sequence) = stop_reason(&generation);
    let mut content = thinking_block(&generation).into_iter().collect::<Vec<_>>();
    content.push(json!({ "type": "text", "text": text }));
    Ok(Json(MessageObject {
        id,
        kind: "message",
        role: "assistant",
        model,
        content,
        stop_reason: Some(reason),
        stop_sequence,
        usage: MessagesUsage::of(&generation),
        evidence: generation.evidence(),
        connections_not_offered: generation.connections_not_offered(),
    })
    .into_response())
}

/// The answer's reasoning as a `thinking` block, which carries no
/// `signature`: that is the hosted service's own check of the block, which
/// a local engine cannot make (specs/0139, RSN-6).
fn thinking_block(generation: &Generation) -> Option<Value> {
    generation
        .reasoning()
        .map(|reasoning| json!({ "type": "thinking", "thinking": reasoning }))
}

/// A `tool_use` block, with the call's input as an object (VEN-18).
fn tool_use_block(call: &ToolCallObject) -> Result<Value, ServeError> {
    Ok(json!({
        "type": "tool_use",
        "id": call.id,
        "name": call.function.name,
        "input": arguments_of(call)?
    }))
}

fn tool_stop_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length => "max_tokens",
        FinishReason::Stop => "end_turn",
    }
}

/// A tool answer's blocks (VEN-18): the reasoning's `thinking` block, a
/// text block for the reply, a `tool_use` block per call.
async fn tool_collected(
    generation: Generation,
    model: String,
    id: String,
    plan: ToolPlan,
) -> Result<Response, ServeError> {
    let mut answer = ToolAnswerStream::new(generation, plan, "toolu_");
    let outcome = answer.collect().await?;
    let mut content: Vec<Value> = thinking_block(answer.generation()).into_iter().collect();
    if let Some(text) = outcome.content {
        content.push(json!({ "type": "text", "text": text }));
    }
    for call in &outcome.tool_calls {
        content.push(tool_use_block(call)?);
    }
    Ok(Json(MessageObject {
        id,
        kind: "message",
        role: "assistant",
        model,
        content,
        stop_reason: Some(tool_stop_reason(outcome.finish_reason)),
        stop_sequence: None,
        usage: MessagesUsage::of(answer.generation()),
        evidence: None,
        connections_not_offered: answer.generation().connections_not_offered(),
    })
    .into_response())
}

type EventSender = tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>;

fn send_event(tx: &EventSender, name: &'static str, data: Value) -> bool {
    match Event::default().event(name).json_data(data) {
        Ok(event) => tx.send(Ok(event)).is_ok(),
        Err(error) => {
            tracing::error!(%error, "could not serialise an event");
            false
        }
    }
}

fn message_start(id: &str, model: &str, usage: &MessagesUsage) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {
                "input_tokens": usage.input_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens,
                "output_tokens": 0,
            },
        },
    })
}

fn message_end(
    tx: &EventSender,
    reason: &str,
    stop_sequence: Option<String>,
    generation: &Generation,
) {
    let usage = MessagesUsage::of(generation);
    let mut event = json!({
        "type": "message_delta",
        "delta": { "stop_reason": reason, "stop_sequence": stop_sequence },
        "usage": { "output_tokens": usage.output_tokens },
    });
    if let Some(evidence) = generation.evidence() {
        // `message_start` could only count the first round's prompt.
        event["usage"] = json!(usage);
        event["evidence"] = json!(evidence);
    }
    if let Some(not_offered) = generation.connections_not_offered() {
        event["connections_not_offered"] = json!(not_offered);
    }
    let ended = send_event(tx, "message_delta", event);
    if ended {
        send_event(tx, "message_stop", json!({ "type": "message_stop" }));
    }
}

/// The generation runs on its own task, so a client that stops reading
/// stops it, as on the chat-completions route (MSG-4, SRV-12).
fn streamed(mut generation: Generation, model: String, id: String) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let start_usage = MessagesUsage::of(&generation);
        if !send_event(
            &tx,
            "message_start",
            message_start(&id, &model, &start_usage),
        ) {
            return;
        }
        let mut blocks = StreamedBlocks::new(&tx);
        while let Some(piece) = generation.next_piece_for(&tx).await {
            if !blocks.deliver(piece) {
                return;
            }
        }
        if let Some(error) = generation.failure() {
            tracing::error!(%error, "the answer did not complete");
            return;
        }
        let (reason, stop_sequence) = stop_reason(&generation);
        if blocks.close_with_text_block() {
            message_end(&tx, reason, stop_sequence, &generation);
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The content blocks of a streamed answer: a `thinking` block while the
/// model reasons, a `text` block while it answers, each opened when its
/// first piece comes and closed when the other kind comes (specs/0139,
/// RSN-6).
struct StreamedBlocks<'sender> {
    tx: &'sender EventSender,
    open: Option<(usize, StreamedBlock)>,
    next_index: usize,
    saw_text: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamedBlock {
    Thinking,
    Text,
}

impl<'sender> StreamedBlocks<'sender> {
    fn new(tx: &'sender EventSender) -> Self {
        Self {
            tx,
            open: None,
            next_index: 0,
            saw_text: false,
        }
    }

    /// Sends one piece, in a block of its kind. Returns whether the client
    /// is still reading.
    fn deliver(&mut self, piece: AnswerPiece) -> bool {
        match piece {
            AnswerPiece::Answer(text) | AnswerPiece::HeldAnswer(text) => self.deliver_text(text),
            AnswerPiece::Reasoning(thinking) | AnswerPiece::HeldReasoning(thinking) => {
                self.deliver_thinking(thinking)
            }
            // Only a request with tools in effect gets calls.
            AnswerPiece::ToolCall(_) => true,
        }
    }

    fn deliver_text(&mut self, text: String) -> bool {
        self.deliver_delta(
            StreamedBlock::Text,
            json!({ "type": "text_delta", "text": text }),
        )
    }

    fn deliver_thinking(&mut self, thinking: String) -> bool {
        self.deliver_delta(
            StreamedBlock::Thinking,
            json!({ "type": "thinking_delta", "thinking": thinking }),
        )
    }

    fn deliver_delta(&mut self, kind: StreamedBlock, delta: Value) -> bool {
        match self.open_block_of(kind) {
            Some(index) => self.send_delta(index, delta),
            None => false,
        }
    }

    fn send_delta(&self, index: usize, delta: Value) -> bool {
        send_event(
            self.tx,
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": index, "delta": delta }),
        )
    }

    /// Sends one call whole, in a block of its own.
    fn deliver_call(&mut self, call: &ToolCallObject) -> bool {
        if !self.close_open_block() {
            return false;
        }
        let index = self.next_index;
        self.next_index += 1;
        send_event(
            self.tx,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.function.name,
                    "input": {}
                }
            }),
        ) && self.send_delta(
            index,
            json!({ "type": "input_json_delta", "partial_json": call.function.arguments }),
        ) && send_event(
            self.tx,
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": index }),
        )
    }

    /// The index of the open block of `kind`, opening it and closing the
    /// other kind's first; `None` once the client stopped reading.
    fn open_block_of(&mut self, kind: StreamedBlock) -> Option<usize> {
        if let Some((index, open_kind)) = self.open {
            if open_kind == kind {
                return Some(index);
            }
            if !self.close_open_block() {
                return None;
            }
        }
        let index = self.next_index;
        self.next_index += 1;
        let start = match kind {
            StreamedBlock::Text => {
                self.saw_text = true;
                json!({ "type": "text", "text": "" })
            }
            StreamedBlock::Thinking => json!({ "type": "thinking", "thinking": "" }),
        };
        let opened = send_event(
            self.tx,
            "content_block_start",
            json!({ "type": "content_block_start", "index": index, "content_block": start }),
        );
        self.open = Some((index, kind));
        opened.then_some(index)
    }

    fn close_open_block(&mut self) -> bool {
        match self.open.take() {
            Some((index, _)) => send_event(
                self.tx,
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            ),
            None => true,
        }
    }

    /// Closes the last block, after opening an empty text block where the
    /// answer had no text, as an answer always ends with one.
    fn close_with_text_block(&mut self) -> bool {
        if !self.saw_text && self.open_block_of(StreamedBlock::Text).is_none() {
            return false;
        }
        self.close_open_block()
    }
}

/// The streamed form of a tool answer (VEN-18; specs/0170, TCL-5): the
/// reasoning and the text as they come, and each call as one block that is
/// opened, delivered whole and closed.
fn tool_streamed(generation: Generation, model: String, id: String, plan: ToolPlan) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let start_usage = MessagesUsage::of(&generation);
        if !send_event(
            &tx,
            "message_start",
            message_start(&id, &model, &start_usage),
        ) {
            return;
        }
        let mut answer = ToolAnswerStream::new(generation, plan, "toolu_");
        let mut blocks = StreamedBlocks::new(&tx);
        loop {
            let piece = match answer.next_for(&tx).await {
                Some(Ok(Some(piece))) => piece,
                Some(Ok(None)) => break,
                Some(Err(error)) => {
                    tracing::error!(%error, "a tool answer did not complete");
                    return;
                }
                None => return,
            };
            let delivered = match piece {
                ToolAnswerPiece::Reasoning(thinking) => blocks.deliver_thinking(thinking),
                ToolAnswerPiece::Text(text) => blocks.deliver_text(text),
                ToolAnswerPiece::Call(call) => blocks.deliver_call(&call),
            };
            if !delivered {
                return;
            }
        }
        let reason = answer.finish_reason();
        let closed = if reason == FinishReason::ToolCalls {
            blocks.close_open_block()
        } else {
            blocks.close_with_text_block()
        };
        if closed {
            message_end(&tx, tool_stop_reason(reason), None, answer.generation());
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::bounds::bound_request;
    use anet_trust::ServeSettings;

    fn request(body: Value) -> MessagesRequest {
        serde_json::from_value(body).unwrap()
    }

    fn refused_field(body: Value) -> &'static str {
        let translated = translate(request(body))
            .and_then(|chat| bound_request(chat, &ServeSettings::default()).map(|_| ()));
        match translated {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("expected a bound, got {other:?}"),
        }
    }

    #[test]
    fn a_messages_request_becomes_the_same_chat_request() {
        let chat = translate(request(json!({
            "model": "assistant",
            "max_tokens": 64,
            "system": [{ "type": "text", "text": "Be " }, { "type": "text", "text": "brief.", "cache_control": { "type": "ephemeral" } }],
            "messages": [
                { "role": "user", "content": "Name a pump." },
                { "role": "assistant", "content": [{ "type": "text", "text": "P-3." }] },
                { "role": "user", "content": [{ "type": "text", "text": "And a valve?" }] }
            ],
            "stop_sequences": ["END"],
            "temperature": 0,
            "metadata": { "user_id": "ignored" },
            "anthropic_beta": "ignored"
        })))
        .unwrap();
        let bounded = bound_request(chat, &ServeSettings::default()).unwrap();
        assert_eq!(bounded.model, "assistant");
        assert_eq!(
            bounded.conversation.system_prompt.as_deref(),
            Some("Be brief.")
        );
        let history: Vec<(String, String)> = bounded
            .conversation
            .history
            .iter()
            .map(|message| {
                (
                    format!("{:?}", message.role()),
                    message.content().to_string(),
                )
            })
            .collect();
        assert_eq!(
            history,
            [
                ("User".to_string(), "Name a pump.".to_string()),
                ("Assistant".to_string(), "P-3.".to_string())
            ]
        );
        assert_eq!(bounded.conversation.user_message, "And a valve?");
        assert_eq!(bounded.stop, ["END"]);
        assert_eq!(bounded.options.max_tokens.get(), 64);
        assert!(!bounded.stream);
        assert!(bounded.tool_plan.is_none());
    }

    #[test]
    fn unsupported_requests_are_refused_naming_the_field() {
        let user = json!([{ "role": "user", "content": "hi" }]);
        assert_eq!(
            refused_field(json!({ "model": "a", "messages": user })),
            "max_tokens"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "developer", "content": "x" }, { "role": "user", "content": "hi" }]
            })),
            "messages"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "user", "content": [{ "type": "audio", "source": {} }] }]
            })),
            "messages"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8, "messages": user, "system": [{ "type": "document" }]
            })),
            "system"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8, "messages": user, "tools": [{ "description": "no name" }]
            })),
            "tools"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8, "messages": user, "tool_choice": { "type": "any" }
            })),
            "tool_choice"
        );
        assert_eq!(
            refused_field(json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "user", "content": "pump\u{0}P-3" }]
            })),
            "messages"
        );
    }

    /// VEN-12: tools, tool choices, tool_use and tool_result blocks become
    /// the chat request's shapes.
    #[test]
    fn messages_tools_translate_to_the_chat_request() {
        let chat = translate(request(json!({
            "model": "assistant",
            "max_tokens": 64,
            "tools": [{ "name": "get_weather", "description": "Weather", "input_schema": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } }],
            "tool_choice": { "type": "any", "disable_parallel_tool_use": false },
            "messages": [
                { "role": "user", "content": "Weather in Paris?" },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "Checking." },
                    { "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": { "city": "Paris" } }
                ] },
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_1", "content": [{ "type": "text", "text": "21 C" }], "is_error": true },
                    { "type": "text", "text": "And now?" }
                ] }
            ]
        })))
        .unwrap();
        assert_eq!(chat.tool_choice, Some(json!("required")));
        assert_eq!(chat.parallel_tool_calls, Some(true));
        assert_eq!(
            chat.tools.as_ref().unwrap()[0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[1].role, "assistant");
        assert_eq!(chat.messages[1].content, json!("Checking."));
        assert_eq!(
            chat.messages[1].tool_calls.as_ref().unwrap()[0]["function"]["arguments"],
            json!("{\"city\":\"Paris\"}")
        );
        assert_eq!(chat.messages[2].role, "tool");
        assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert!(chat.messages[2].is_error);
        assert_eq!(chat.messages[3].content, json!("And now?"));
        let bounded = bound_request(chat, &ServeSettings::default()).unwrap();
        assert!(bounded.tool_plan.is_some());
        assert_eq!(
            bounded.tool_plan.unwrap().max_calls,
            ServeSettings::default().max_tool_calls
        );

        let named = translate(request(json!({
            "model": "a", "max_tokens": 8,
            "tools": [{ "name": "t" }],
            "tool_choice": { "type": "tool", "name": "t" },
            "messages": [{ "role": "user", "content": "x" }]
        })))
        .unwrap();
        assert_eq!(
            named.tool_choice,
            Some(json!({ "type": "function", "function": { "name": "t" } }))
        );
    }

    #[test]
    fn error_types_follow_the_status() {
        for (status, kind) in [
            (400, "invalid_request_error"),
            (401, "authentication_error"),
            (403, "permission_error"),
            (404, "not_found_error"),
            (429, "rate_limit_error"),
            (503, "overloaded_error"),
            (500, "api_error"),
        ] {
            assert_eq!(error_type(StatusCode::from_u16(status).unwrap()), kind);
        }
    }
}
