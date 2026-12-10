//! A Responses answer as numbered server-sent events (specs/0050, RSP-6).

use super::answer::{
    Answer, Ending, OutputItem, function_call_item, item_status, message_item, text_part,
    tool_items, usage,
};
use crate::api::stream::{Generation, collect_tool_answer_for, random_id};
use crate::api::tools::ToolPlan;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use std::convert::Infallible;
use tokio_stream::wrappers::UnboundedReceiverStream;

type EventSender = tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>;

/// Numbers and sends the events of one stream (RSP-6).
struct Events {
    tx: EventSender,
    next_sequence: u64,
}

impl Events {
    /// Sends one event named by its type; false once the client has left.
    fn send(&mut self, kind: &'static str, mut data: Value) -> bool {
        data["type"] = json!(kind);
        data["sequence_number"] = json!(self.next_sequence);
        self.next_sequence += 1;
        match Event::default().event(kind).json_data(data) {
            Ok(event) => self.tx.send(Ok(event)).is_ok(),
            Err(error) => {
                tracing::error!(%error, "could not serialise an event");
                false
            }
        }
    }

    fn opened(&mut self, answer: &Answer) -> bool {
        let object = match answer.object(
            Ending::InProgress,
            Vec::new(),
            Value::Null,
            Value::Null,
            false,
        ) {
            Ok(object) => object,
            Err(error) => {
                tracing::error!(%error, "could not shape the response");
                return false;
            }
        };
        self.send("response.created", json!({ "response": object.clone() }))
            && self.send("response.in_progress", json!({ "response": object }))
    }

    /// Ends a stream whose generation failed after it began (RSP-6).
    fn failed(&mut self, answer: &Answer, output: Vec<Value>, message: String) {
        let error = json!({ "code": "server_error", "message": message });
        match answer.object(Ending::InProgress, output, Value::Null, error, true) {
            Ok(object) => {
                self.send("response.failed", json!({ "response": object }));
            }
            Err(error) => tracing::error!(%error, "could not shape the failed response"),
        }
    }

    fn finished(&mut self, answer: &Answer, ending: Ending, output: Vec<Value>, usage: Value) {
        let kind = match ending {
            Ending::Incomplete => "response.incomplete",
            _ => "response.completed",
        };
        match answer.object(ending, output, usage, Value::Null, false) {
            Ok(object) => {
                self.send(kind, json!({ "response": object }));
            }
            Err(error) => tracing::error!(%error, "could not shape the response"),
        }
    }

    /// One message item delivered whole: added, its text, done.
    fn whole_message(&mut self, output_index: usize, id: &str, text: &str, status: &str) -> bool {
        self.send(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": message_item(id, "in_progress", Vec::new()) }),
        ) && self.send(
            "response.content_part.added",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "part": text_part("") }),
        ) && self.send(
            "response.output_text.delta",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "delta": text, "logprobs": [] }),
        ) && self.message_done(output_index, id, text, status)
    }

    fn message_done(&mut self, output_index: usize, id: &str, text: &str, status: &str) -> bool {
        self.send(
            "response.output_text.done",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "text": text, "logprobs": [] }),
        ) && self.send(
            "response.content_part.done",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "part": text_part(text) }),
        ) && self.send(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": message_item(id, status, vec![text_part(text)]) }),
        )
    }
}

fn sse(rx: tokio::sync::mpsc::UnboundedReceiver<Result<Event, Infallible>>) -> Response {
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// A text answer as events, one delta per delivered piece. The generation
/// runs on its own task, so a client that stops reading stops it (RSP-6).
pub(super) fn streamed(mut generation: Generation, answer: Answer) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let mut events = Events {
            tx,
            next_sequence: 0,
        };
        let item_id = match random_id("msg_") {
            Ok(id) => id,
            Err(error) => {
                tracing::error!(%error, "could not name the message item");
                return;
            }
        };
        let opened = events.opened(&answer)
            && events.send(
                "response.output_item.added",
                json!({ "output_index": 0, "item": message_item(&item_id, "in_progress", Vec::new()) }),
            )
            && events.send(
                "response.content_part.added",
                json!({ "item_id": item_id, "output_index": 0, "content_index": 0, "part": text_part("") }),
            );
        if !opened {
            return;
        }
        let mut text = String::new();
        while let Some(piece) = generation.next_text().await {
            text.push_str(&piece);
            if !events.send(
                "response.output_text.delta",
                json!({ "item_id": item_id, "output_index": 0, "content_index": 0, "delta": piece, "logprobs": [] }),
            ) {
                return;
            }
        }
        if let Some(error) = generation.failure() {
            tracing::error!(%error, "the answer did not complete");
            let partial = vec![message_item(&item_id, "incomplete", vec![text_part(&text)])];
            events.failed(&answer, partial, error.to_string());
            return;
        }
        let ending = Ending::of(generation.finish_reason());
        let status = item_status(ending);
        if events.message_done(0, &item_id, &text, status) {
            let output = vec![message_item(&item_id, status, vec![text_part(&text)])];
            events.finished(&answer, ending, output, usage(&generation));
        }
    });
    sse(rx)
}

/// A tool answer as events once it is parsed: each item added, its text or
/// its arguments in one delta, and done (RSP-6).
pub(super) fn tool_streamed(
    mut generation: Generation,
    answer: Answer,
    plan: ToolPlan,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let mut events = Events {
            tx,
            next_sequence: 0,
        };
        if !events.opened(&answer) {
            return;
        }
        let collected = collect_tool_answer_for(&events.tx, &mut generation, &plan, "call_").await;
        let outcome = match collected {
            Some(Ok(outcome)) => outcome,
            Some(Err(error)) => {
                tracing::error!(%error, "a tool answer could not be parsed");
                events.failed(&answer, Vec::new(), error.to_string());
                return;
            }
            None => return,
        };
        let ending = Ending::of(outcome.finish_reason);
        let items = match tool_items(&outcome, item_status(ending)) {
            Ok(items) => items,
            Err(error) => {
                tracing::error!(%error, "a tool answer could not be shaped");
                events.failed(&answer, Vec::new(), error.to_string());
                return;
            }
        };
        for (output_index, item) in items.iter().enumerate() {
            let delivered = match item {
                OutputItem::Message { id, text, status } => {
                    events.whole_message(output_index, id, text, status)
                }
                OutputItem::FunctionCall {
                    id,
                    call_id,
                    name,
                    arguments,
                } => events.send(
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": function_call_item(id, call_id, name, "", "in_progress"),
                    }),
                ) && events.send(
                    "response.function_call_arguments.delta",
                    json!({ "item_id": id, "output_index": output_index, "delta": arguments }),
                ) && events.send(
                    "response.function_call_arguments.done",
                    json!({ "item_id": id, "output_index": output_index, "arguments": arguments }),
                ) && events.send(
                    "response.output_item.done",
                    json!({ "output_index": output_index, "item": item.to_json() }),
                ),
            };
            if !delivered {
                return;
            }
        }
        let output = items.iter().map(OutputItem::to_json).collect();
        events.finished(&answer, ending, output, usage(&generation));
    });
    sse(rx)
}
