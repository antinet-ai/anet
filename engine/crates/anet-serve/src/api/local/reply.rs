//! Answers in the local-model API's shapes: one JSON object, or one JSON
//! object per line while the answer streams (specs/0147, TWI-7).

use crate::api::stream::{
    FinishReason, Generation, ToolOutcome, collect_tool_answer, collect_tool_answer_for,
};
use crate::api::tools::ToolPlan;
use crate::errors::ServeError;
use anet_explain::chat::AnswerPiece;
use axum::body::Body;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::time::Instant;
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Which route answers: `/api/chat` puts text in `message`, `/api/generate`
/// in `response`.
#[derive(Clone, Copy)]
pub enum Shape {
    Chat,
    Generate,
}

pub fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

fn piece(
    shape: Shape,
    model: &str,
    answer: &str,
    thinking: Option<&str>,
    calls: Option<Vec<Value>>,
) -> Value {
    match shape {
        Shape::Chat => {
            let mut message = json!({ "role": "assistant", "content": answer });
            if let Some(thinking) = thinking {
                message["thinking"] = json!(thinking);
            }
            if let Some(calls) = calls {
                message["tool_calls"] = Value::Array(calls);
            }
            json!({ "model": model, "created_at": now(), "message": message, "done": false })
        }
        Shape::Generate => {
            let mut object =
                json!({ "model": model, "created_at": now(), "response": answer, "done": false });
            if let Some(thinking) = thinking {
                object["thinking"] = json!(thinking);
            }
            object
        }
    }
}

fn done_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::ToolCalls => "stop",
    }
}

/// Marks `object` as the last one, with the counts and times of the run.
fn finish(
    mut object: Value,
    generation: &Generation,
    reason: FinishReason,
    started: Instant,
) -> Value {
    let usage = generation.usage();
    object["done"] = json!(true);
    object["done_reason"] = json!(done_reason(reason));
    object["total_duration"] = json!(started.elapsed().as_nanos() as u64);
    object["prompt_eval_count"] = json!(usage.prompt_tokens);
    object["prompt_eval_cached_count"] = json!(usage.prompt_tokens_details.cached_tokens);
    object["eval_count"] = json!(usage.completion_tokens);
    object
}

/// The calls in the local API's shape: arguments as an object.
fn local_calls(outcome: &ToolOutcome) -> Result<Vec<Value>, ServeError> {
    outcome
        .tool_calls
        .iter()
        .enumerate()
        .map(|(index, call)| {
            let arguments: Value =
                serde_json::from_str(&call.function.arguments).map_err(|error| {
                    ServeError::Engine(format!("a call's arguments are not JSON: {error}"))
                })?;
            Ok(json!({
                "id": call.id,
                "function": { "index": index, "name": call.function.name, "arguments": arguments }
            }))
        })
        .collect()
}

pub async fn collected(
    mut generation: Generation,
    model: String,
    shape: Shape,
    plan: Option<ToolPlan>,
    started: Instant,
) -> Result<Response, ServeError> {
    let (text, calls, reason) = match plan {
        Some(plan) => {
            let outcome = collect_tool_answer(&mut generation, &plan, "call_").await?;
            let calls = local_calls(&outcome)?;
            (
                outcome.content.unwrap_or_default(),
                Some(calls).filter(|calls| !calls.is_empty()),
                outcome.finish_reason,
            )
        }
        None => {
            let mut text = String::new();
            while let Some(piece) = generation.next_text().await {
                text.push_str(&piece);
            }
            if let Some(error) = generation.failure() {
                return Err(error);
            }
            (text, None, generation.finish_reason())
        }
    };
    let reasoning = generation.reasoning();
    let object = piece(shape, &model, &text, reasoning.as_deref(), calls);
    Ok(axum::Json(finish(object, &generation, reason, started)).into_response())
}

type LineSender = tokio::sync::mpsc::UnboundedSender<Result<Bytes, Infallible>>;

fn send_line(tx: &LineSender, object: &Value) -> bool {
    let mut line = object.to_string();
    line.push('\n');
    tx.send(Ok(Bytes::from(line))).is_ok()
}

/// Streams the answer as it is written; a tool answer is sent whole once
/// it is read, since its JSON is only readable whole. An error after the
/// answer started is the stream's last line, `{"error": ...}`, as the API
/// has it. The generation runs on its own task, so a client that leaves
/// stops it.
pub fn streamed(
    mut generation: Generation,
    model: String,
    shape: Shape,
    plan: Option<ToolPlan>,
    started: Instant,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    tokio::spawn(async move {
        let reason = match plan {
            Some(plan) => {
                let outcome =
                    match collect_tool_answer_for(&tx, &mut generation, &plan, "call_").await {
                        None => return,
                        Some(Err(error)) => {
                            send_line(&tx, &json!({ "error": error.to_string() }));
                            return;
                        }
                        Some(Ok(outcome)) => outcome,
                    };
                let calls = match local_calls(&outcome) {
                    Ok(calls) => calls,
                    Err(error) => {
                        send_line(&tx, &json!({ "error": error.to_string() }));
                        return;
                    }
                };
                let text = outcome.content.clone().unwrap_or_default();
                let calls = Some(calls).filter(|calls| !calls.is_empty());
                let reasoning = generation.reasoning();
                if !send_line(
                    &tx,
                    &piece(shape, &model, &text, reasoning.as_deref(), calls),
                ) {
                    return;
                }
                outcome.finish_reason
            }
            None => {
                while let Some(next) = generation.next_piece().await {
                    let object = match next {
                        AnswerPiece::Answer(text) => piece(shape, &model, &text, None, None),
                        AnswerPiece::Reasoning(text) => piece(shape, &model, "", Some(&text), None),
                    };
                    if !send_line(&tx, &object) {
                        generation.stop();
                        return;
                    }
                }
                if let Some(error) = generation.failure() {
                    send_line(&tx, &json!({ "error": error.to_string() }));
                    return;
                }
                generation.finish_reason()
            }
        };
        let last = finish(
            piece(shape, &model, "", None, None),
            &generation,
            reason,
            started,
        );
        send_line(&tx, &last);
    });
    let mut response = Body::from_stream(UnboundedReceiverStream::new(rx)).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_take_each_route_shape() {
        let chat = piece(Shape::Chat, "m", "hi", Some("hmm"), None);
        assert_eq!(chat["message"]["content"], "hi");
        assert_eq!(chat["message"]["thinking"], "hmm");
        assert_eq!(chat["done"], false);
        let generate = piece(Shape::Generate, "m", "hi", None, None);
        assert_eq!(generate["response"], "hi");
        assert!(generate.get("thinking").is_none());
        assert_eq!(done_reason(FinishReason::Length), "length");
        assert_eq!(done_reason(FinishReason::ToolCalls), "stop");
    }
}
