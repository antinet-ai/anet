//! A Responses answer as numbered server-sent events (specs/0050, RSP-6).

use super::answer::{
    Answer, Ending, OutputItem, call_item, function_call_item, item_status, message_item,
    text_part, usage, with_evidence,
};
use crate::api::stream::{Generation, random_id};
use crate::api::tool_answer::{ToolAnswerPiece, ToolAnswerStream};
use crate::api::tools::ToolPlan;
use crate::errors::ServeError;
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

    fn finished(
        &mut self,
        answer: &Answer,
        ending: Ending,
        output: Vec<Value>,
        generation: &Generation,
    ) {
        let kind = match ending {
            Ending::Incomplete => "response.incomplete",
            _ => "response.completed",
        };
        match answer.object(ending, output, usage(generation), Value::Null, false) {
            Ok(object) => {
                let object = with_evidence(object, generation.evidence());
                self.send(kind, json!({ "response": object }));
            }
            Err(error) => tracing::error!(%error, "could not shape the response"),
        }
    }

    fn message_opened(&mut self, output_index: usize, id: &str) -> bool {
        self.send(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": message_item(id, "in_progress", Vec::new()) }),
        ) && self.send(
            "response.content_part.added",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "part": text_part("") }),
        )
    }

    fn message_text(&mut self, output_index: usize, id: &str, text: &str) -> bool {
        self.send(
            "response.output_text.delta",
            json!({ "item_id": id, "output_index": output_index, "content_index": 0, "delta": text, "logprobs": [] }),
        )
    }

    /// One call delivered whole: added, its arguments, done.
    fn whole_call(&mut self, output_index: usize, item: &OutputItem) -> bool {
        let OutputItem::FunctionCall {
            id,
            call_id,
            name,
            arguments,
        } = item
        else {
            return true;
        };
        self.send(
            "response.output_item.added",
            json!({
                "output_index": output_index,
                "item": function_call_item(id, call_id, name, "", "in_progress"),
            }),
        ) && self.send(
            "response.function_call_arguments.delta",
            json!({ "item_id": id, "output_index": output_index, "delta": arguments }),
        ) && self.send(
            "response.function_call_arguments.done",
            json!({ "item_id": id, "output_index": output_index, "arguments": arguments }),
        ) && self.send(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": item.to_json() }),
        )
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
        let opened = events.opened(&answer) && events.message_opened(0, &item_id);
        if !opened {
            return;
        }
        let mut text = String::new();
        while let Some(piece) = generation.next_text_for(&events.tx).await {
            text.push_str(&piece);
            if !events.message_text(0, &item_id, &piece) {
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
            events.finished(&answer, ending, output, &generation);
        }
    });
    sse(rx)
}

/// The items of a streamed tool answer: those that are done, and the
/// message whose text is still coming.
struct StreamedItems {
    events: Events,
    done: Vec<Value>,
    open_message: Option<OpenMessage>,
}

struct OpenMessage {
    id: String,
    text: String,
}

impl StreamedItems {
    /// Sends one piece. Returns whether the client is still reading.
    fn deliver(&mut self, piece: ToolAnswerPiece) -> Result<bool, ServeError> {
        match piece {
            // The route carries no reasoning items (specs/0050, RSP-6).
            ToolAnswerPiece::Reasoning(_) => Ok(true),
            ToolAnswerPiece::Text(text) => {
                let output_index = self.done.len();
                if self.open_message.is_none() && !self.open_message(output_index)? {
                    return Ok(false);
                }
                let Some(message) = &mut self.open_message else {
                    return Ok(false);
                };
                message.text.push_str(&text);
                Ok(self.events.message_text(output_index, &message.id, &text))
            }
            ToolAnswerPiece::Call(call) => {
                if !self.close_message("completed") {
                    return Ok(false);
                }
                let item = call_item(&call)?;
                let delivered = self.events.whole_call(self.done.len(), &item);
                self.done.push(item.to_json());
                Ok(delivered)
            }
        }
    }

    fn open_message(&mut self, output_index: usize) -> Result<bool, ServeError> {
        let id = random_id("msg_")?;
        let opened = self.events.message_opened(output_index, &id);
        self.open_message = Some(OpenMessage {
            id,
            text: String::new(),
        });
        Ok(opened)
    }

    fn close_message(&mut self, status: &str) -> bool {
        let Some(OpenMessage { id, text }) = self.open_message.take() else {
            return true;
        };
        let closed = self
            .events
            .message_done(self.done.len(), &id, &text, status);
        self.done
            .push(message_item(&id, status, vec![text_part(&text)]));
        closed
    }

    fn failed(mut self, answer: &Answer, error: &ServeError) {
        tracing::error!(%error, "a tool answer did not complete");
        if let Some(OpenMessage { id, text }) = self.open_message.take() {
            self.done
                .push(message_item(&id, "incomplete", vec![text_part(&text)]));
        }
        self.events.failed(answer, self.done, error.to_string());
    }
}

/// A tool answer as events: its text as it comes, and each call added, its
/// arguments in one delta, and done (RSP-6; specs/0170, TCL-5).
pub(super) fn tool_streamed(generation: Generation, answer: Answer, plan: ToolPlan) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let client = tx.clone();
        let mut items = StreamedItems {
            events: Events {
                tx,
                next_sequence: 0,
            },
            done: Vec::new(),
            open_message: None,
        };
        if !items.events.opened(&answer) {
            return;
        }
        let mut tool_answer = ToolAnswerStream::new(generation, plan, "call_");
        loop {
            let piece = match tool_answer.next_for(&client).await {
                Some(Ok(Some(piece))) => piece,
                Some(Ok(None)) => break,
                Some(Err(error)) => {
                    items.failed(&answer, &error);
                    return;
                }
                None => return,
            };
            match items.deliver(piece) {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => {
                    items.failed(&answer, &error);
                    return;
                }
            }
        }
        // An answer without a call always has a message, if an empty one.
        if items.done.is_empty() && items.open_message.is_none() {
            match items.open_message(0) {
                Ok(true) => {}
                Ok(false) => return,
                Err(error) => {
                    items.failed(&answer, &error);
                    return;
                }
            }
        }
        let ending = Ending::of(tool_answer.finish_reason());
        if items.close_message(item_status(ending)) {
            let StreamedItems {
                mut events, done, ..
            } = items;
            events.finished(&answer, ending, done, tool_answer.generation());
        }
    });
    sse(rx)
}
