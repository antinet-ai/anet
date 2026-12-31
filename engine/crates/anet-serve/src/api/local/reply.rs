//! Answers in the local-model API's shapes: one JSON object, or one JSON
//! object per line while the answer streams (specs/0147, TWI-7).

use crate::api::stream::{FinishReason, Generation};
use crate::api::tool_answer::{ToolAnswerPiece, ToolAnswerStream, arguments_of};
use crate::api::tools::ToolPlan;
use crate::api::types::ToolCallObject;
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

/// The answer to a request without a text: the model is loaded and nothing
/// is written (specs/0172, FIM-11).
pub fn loaded(model: &str, stream: bool, started: Instant) -> Response {
    let mut object = piece(Shape::Generate, model, "", None, None);
    object["done"] = json!(true);
    object["done_reason"] = json!("load");
    object["total_duration"] = json!(started.elapsed().as_nanos() as u64);
    object["prompt_eval_count"] = json!(0);
    object["eval_count"] = json!(0);
    if stream {
        lines(Body::from(format!("{object}\n")))
    } else {
        axum::Json(object).into_response()
    }
}

fn lines(body: Body) -> Response {
    let mut response = body.into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    response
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
    if let Some(evidence) = generation.evidence() {
        object["evidence"] = json!(evidence);
    }
    if let Some(not_offered) = generation.connections_not_offered() {
        object["connections_not_offered"] = json!(not_offered);
    }
    object
}

/// A call in the local API's shape: arguments as an object.
fn local_call(index: usize, call: &ToolCallObject) -> Result<Value, ServeError> {
    Ok(json!({
        "id": call.id,
        "function": {
            "index": index,
            "name": call.function.name,
            "arguments": arguments_of(call)?
        }
    }))
}

pub async fn collected(
    mut generation: Generation,
    model: String,
    shape: Shape,
    plan: Option<ToolPlan>,
    started: Instant,
) -> Result<Response, ServeError> {
    if let Some(plan) = plan {
        let mut answer = ToolAnswerStream::new(generation, plan, "call_");
        let outcome = answer.collect().await?;
        let calls = outcome
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| local_call(index, call))
            .collect::<Result<Vec<Value>, ServeError>>()?;
        let generation = answer.generation();
        let object = piece(
            shape,
            &model,
            &outcome.content.unwrap_or_default(),
            generation.reasoning().as_deref(),
            Some(calls).filter(|calls| !calls.is_empty()),
        );
        let object = finish(object, generation, outcome.finish_reason, started);
        return Ok(axum::Json(object).into_response());
    }
    let mut text = String::new();
    while let Some(piece) = generation.next_text().await {
        text.push_str(&piece);
    }
    if let Some(error) = generation.failure() {
        return Err(error);
    }
    let reasoning = generation.reasoning();
    let object = piece(shape, &model, &text, reasoning.as_deref(), None);
    let reason = generation.finish_reason();
    Ok(axum::Json(finish(object, &generation, reason, started)).into_response())
}

type LineSender = tokio::sync::mpsc::UnboundedSender<Result<Bytes, Infallible>>;

fn send_line(tx: &LineSender, object: &Value) -> bool {
    let mut line = object.to_string();
    line.push('\n');
    tx.send(Ok(Bytes::from(line))).is_ok()
}

fn send_error(tx: &LineSender, error: &ServeError) {
    send_line(tx, &json!({ "error": error.to_string() }));
}

/// Streams the answer as it is written, each tool call whole on a line of
/// its own (specs/0170, TCL-5). An error after the answer started is the
/// stream's last line, `{"error": ...}`, as the API has it. The generation
/// runs on its own task, so a client that leaves stops it.
pub fn streamed(
    generation: Generation,
    model: String,
    shape: Shape,
    plan: Option<ToolPlan>,
    started: Instant,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    tokio::spawn(async move {
        match plan {
            Some(plan) => {
                let answer = ToolAnswerStream::new(generation, plan, "call_");
                stream_tool_answer(&tx, answer, &model, shape, started).await;
            }
            None => stream_answer(&tx, generation, &model, shape, started).await,
        }
    });
    lines(Body::from_stream(UnboundedReceiverStream::new(rx)))
}

async fn stream_answer(
    tx: &LineSender,
    mut generation: Generation,
    model: &str,
    shape: Shape,
    started: Instant,
) {
    while let Some(next) = generation.next_piece_for(tx).await {
        let object = match next {
            AnswerPiece::Answer(text) | AnswerPiece::HeldAnswer(text) => {
                piece(shape, model, &text, None, None)
            }
            AnswerPiece::Reasoning(text) | AnswerPiece::HeldReasoning(text) => {
                piece(shape, model, "", Some(&text), None)
            }
            // Only a request with tools in effect gets calls.
            AnswerPiece::ToolCall(_) => continue,
        };
        if !send_line(tx, &object) {
            generation.stop();
            return;
        }
    }
    if let Some(error) = generation.failure() {
        send_error(tx, &error);
        return;
    }
    send_last_line(
        tx,
        &generation,
        generation.finish_reason(),
        model,
        shape,
        started,
    );
}

async fn stream_tool_answer(
    tx: &LineSender,
    mut answer: ToolAnswerStream,
    model: &str,
    shape: Shape,
    started: Instant,
) {
    let mut call_count = 0;
    loop {
        let next = match answer.next_for(tx).await {
            Some(Ok(Some(next))) => next,
            Some(Ok(None)) => break,
            Some(Err(error)) => {
                send_error(tx, &error);
                return;
            }
            None => return,
        };
        let object = match next {
            ToolAnswerPiece::Reasoning(text) => piece(shape, model, "", Some(&text), None),
            ToolAnswerPiece::Text(text) => piece(shape, model, &text, None, None),
            ToolAnswerPiece::Call(call) => match local_call(call_count, &call) {
                Ok(call) => {
                    call_count += 1;
                    piece(shape, model, "", None, Some(vec![call]))
                }
                Err(error) => {
                    send_error(tx, &error);
                    return;
                }
            },
        };
        if !send_line(tx, &object) {
            return;
        }
    }
    let reason = answer.finish_reason();
    send_last_line(tx, answer.generation(), reason, model, shape, started);
}

fn send_last_line(
    tx: &LineSender,
    generation: &Generation,
    reason: FinishReason,
    model: &str,
    shape: Shape,
    started: Instant,
) {
    let empty = piece(shape, model, "", None, None);
    send_line(tx, &finish(empty, generation, reason, started));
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
