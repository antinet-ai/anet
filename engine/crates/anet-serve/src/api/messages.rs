//! The Anthropic Messages API (specs/0020): a request is translated into a
//! chat-completions request and runs through the same path, and the answer,
//! the stream and the errors take the Messages shape.

use super::stream::{Generation, random_id};
use super::types::{ApiMessage, ChatCompletionRequest, StopSpec};
use super::{AppState, failed_status, parse_body, start_chat};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::convert::Infallible;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    pub model: Option<String>,
    pub max_tokens: Option<u32>,
    pub messages: Vec<MessagesMessage>,
    pub system: Option<serde_json::Value>,
    pub stop_sequences: Option<Vec<String>>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub stream: Option<bool>,
    pub chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,
    pub keep_alive: Option<i64>,
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct MessagesMessage {
    pub role: String,
    pub content: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct TextBlock {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Debug, Serialize)]
struct MessagesUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[derive(Debug, Serialize)]
struct MessageObject {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<TextBlock>,
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: MessagesUsage,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The text of a content or system value: a string, or text blocks whose
/// texts are joined in order with nothing between them (MSG-2).
fn text_of(value: serde_json::Value, field: &'static str) -> Result<String, ServeError> {
    match value {
        serde_json::Value::String(text) => Ok(text),
        serde_json::Value::Array(blocks) => {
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

/// The chat-completions request a Messages request stands for (MSG-1,
/// MSG-2); the chat path's bounds then apply to it unchanged.
pub fn translate(request: MessagesRequest) -> Result<ChatCompletionRequest, ServeError> {
    if request.tools.is_some() {
        return Err(bound("tools", "tools are not supported by this service"));
    }
    if request.tool_choice.is_some() {
        return Err(bound(
            "tool_choice",
            "tools are not supported by this service",
        ));
    }
    let max_tokens = request
        .max_tokens
        .ok_or_else(|| bound("max_tokens", "max_tokens is required"))?;
    let mut messages = Vec::with_capacity(request.messages.len() + 1);
    if let Some(system) = request.system {
        messages.push(ApiMessage {
            role: "system".to_string(),
            content: serde_json::Value::String(text_of(system, "system")?),
        });
    }
    for (index, message) in request.messages.into_iter().enumerate() {
        if message.role != "user" && message.role != "assistant" {
            return Err(bound(
                "messages",
                format!(
                    "message {index} has role {:?}; only user and assistant are allowed",
                    message.role
                ),
            ));
        }
        messages.push(ApiMessage {
            role: message.role,
            content: serde_json::Value::String(text_of(message.content, "messages")?),
        });
    }
    Ok(ChatCompletionRequest {
        model: request.model,
        messages,
        max_tokens: Some(max_tokens),
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        stream: request.stream,
        stop: request.stop_sequences.map(StopSpec::Many),
        seed: None,
        response_format: None,
        chat_template_kwargs: request.chat_template_kwargs,
        keep_alive: request.keep_alive,
    })
}

/// Why an answer ended, in the Messages vocabulary (MSG-3).
fn stop_reason(generation: &Generation) -> (&'static str, Option<String>) {
    match (generation.finish_reason(), generation.stopped_by()) {
        ("length", _) => ("max_tokens", None),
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
        let body = serde_json::json!({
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
    let request = state.refuse_recorded(&session, translate(request))?;
    let started = start_chat(&state, &connection, &session, request).await?;
    let id = random_id("msg_")?;
    if started.stream {
        Ok(streamed(started.generation, started.model, id))
    } else {
        Ok(collected(started.generation, started.model, id).await)
    }
}

async fn collected(mut generation: Generation, model: String, id: String) -> Response {
    let mut text = String::new();
    while let Some(piece) = generation.next_text().await {
        text.push_str(&piece);
    }
    let (reason, stop_sequence) = stop_reason(&generation);
    let usage = generation.usage();
    Json(MessageObject {
        id,
        kind: "message",
        role: "assistant",
        model,
        content: vec![TextBlock { kind: "text", text }],
        stop_reason: Some(reason),
        stop_sequence,
        usage: MessagesUsage {
            input_tokens: usage.prompt_tokens,
            output_tokens: usage.completion_tokens,
        },
    })
    .into_response()
}

/// The generation runs on its own task, so a client that stops reading
/// stops it, as on the chat-completions route (MSG-4, SRV-12).
fn streamed(mut generation: Generation, model: String, id: String) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send = |name: &'static str, data: serde_json::Value| -> bool {
            match Event::default().event(name).json_data(data) {
                Ok(event) => tx.send(Ok(event)).is_ok(),
                Err(error) => {
                    tracing::error!(%error, "could not serialise an event");
                    false
                }
            }
        };
        let input_tokens = generation.usage().prompt_tokens;
        let opened = send(
            "message_start",
            serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": input_tokens, "output_tokens": 0 },
                },
            }),
        ) && send(
            "content_block_start",
            serde_json::json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" },
            }),
        );
        if !opened {
            return;
        }
        while let Some(piece) = generation.next_text().await {
            if !send(
                "content_block_delta",
                serde_json::json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": { "type": "text_delta", "text": piece },
                }),
            ) {
                return;
            }
        }
        let (reason, stop_sequence) = stop_reason(&generation);
        let output_tokens = generation.usage().completion_tokens;
        let ended = send(
            "content_block_stop",
            serde_json::json!({ "type": "content_block_stop", "index": 0 }),
        ) && send(
            "message_delta",
            serde_json::json!({
                "type": "message_delta",
                "delta": { "stop_reason": reason, "stop_sequence": stop_sequence },
                "usage": { "output_tokens": output_tokens },
            }),
        );
        if ended {
            send(
                "message_stop",
                serde_json::json!({ "type": "message_stop" }),
            );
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

    fn request(body: serde_json::Value) -> MessagesRequest {
        serde_json::from_value(body).unwrap()
    }

    fn refused_field(body: serde_json::Value) -> &'static str {
        let translated = translate(request(body))
            .and_then(|chat| bound_request(chat, &ServeSettings::default()).map(|_| ()));
        match translated {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("expected a bound, got {other:?}"),
        }
    }

    #[test]
    fn a_messages_request_becomes_the_same_chat_request() {
        let chat = translate(request(serde_json::json!({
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
    }

    #[test]
    fn unsupported_requests_are_refused_naming_the_field() {
        let user = serde_json::json!([{ "role": "user", "content": "hi" }]);
        assert_eq!(
            refused_field(serde_json::json!({ "model": "a", "messages": user })),
            "max_tokens"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "system", "content": "x" }, { "role": "user", "content": "hi" }]
            })),
            "messages"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "user", "content": [{ "type": "image", "source": {} }] }]
            })),
            "messages"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8, "messages": user, "system": [{ "type": "document" }]
            })),
            "system"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8, "messages": user, "tools": []
            })),
            "tools"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8, "messages": user, "tool_choice": { "type": "auto" }
            })),
            "tool_choice"
        );
        assert_eq!(
            refused_field(serde_json::json!({
                "model": "a", "max_tokens": 8,
                "messages": [{ "role": "user", "content": "pump\u{0}P-3" }]
            })),
            "messages"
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
