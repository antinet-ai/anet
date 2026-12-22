//! A Responses answer as numbered server-sent events (specs/0050, RSP-6;
//! specs/0171, CDA-29).

use super::answer::{
    Answer, CallItem, Ending, TextItem, TextKind, item_status, usage, with_evidence,
};
use super::pieces::Pieces;
use crate::api::stream::Generation;
use crate::api::tool_answer::ToolAnswerPiece;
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

    fn text_opened(&mut self, output_index: usize, item: &TextItem) -> bool {
        self.send(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": item.kind.item(&item.id, "in_progress", Vec::new()) }),
        ) && self.send(
            "response.content_part.added",
            json!({ "item_id": item.id, "output_index": output_index, "content_index": 0, "part": item.kind.part("") }),
        )
    }

    fn text_piece(&mut self, output_index: usize, item: &TextItem, piece: &str) -> bool {
        let mut data = json!({ "item_id": item.id, "output_index": output_index, "content_index": 0, "delta": piece });
        self.send(
            match item.kind {
                TextKind::Message => {
                    data["logprobs"] = json!([]);
                    "response.output_text.delta"
                }
                TextKind::Reasoning => "response.reasoning_text.delta",
            },
            data,
        )
    }

    fn text_done(&mut self, output_index: usize, item: &TextItem, status: &str) -> bool {
        let mut data = json!({ "item_id": item.id, "output_index": output_index, "content_index": 0, "text": item.text });
        self.send(
            match item.kind {
                TextKind::Message => {
                    data["logprobs"] = json!([]);
                    "response.output_text.done"
                }
                TextKind::Reasoning => "response.reasoning_text.done",
            },
            data,
        ) && self.send(
            "response.content_part.done",
            json!({ "item_id": item.id, "output_index": output_index, "content_index": 0, "part": item.kind.part(&item.text) }),
        ) && self.send(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": item.to_json(status) }),
        )
    }

    /// One call delivered whole: added, its arguments, done.
    fn whole_call(&mut self, output_index: usize, item: &CallItem) -> bool {
        self.send(
            "response.output_item.added",
            json!({ "output_index": output_index, "item": item.opened() }),
        ) && self.send(
            "response.function_call_arguments.delta",
            json!({ "item_id": item.id, "output_index": output_index, "delta": item.arguments() }),
        ) && self.send(
            "response.function_call_arguments.done",
            json!({ "item_id": item.id, "output_index": output_index, "arguments": item.arguments() }),
        ) && self.send(
            "response.output_item.done",
            json!({ "output_index": output_index, "item": item.to_json() }),
        )
    }
}

fn sse(rx: tokio::sync::mpsc::UnboundedReceiver<Result<Event, Infallible>>) -> Response {
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The items of a streamed answer: those that are done, and the one whose
/// text is still coming.
struct StreamedItems {
    events: Events,
    done: Vec<Value>,
    open: Option<TextItem>,
    /// Whether a message or a call has begun.
    answers: bool,
}

impl StreamedItems {
    /// Sends one piece. Returns whether the client is still reading.
    fn deliver(&mut self, piece: ToolAnswerPiece, answer: &Answer) -> Result<bool, ServeError> {
        match piece {
            ToolAnswerPiece::Reasoning(text) if answer.shows_reasoning() => {
                self.deliver_text(TextKind::Reasoning, &text)
            }
            ToolAnswerPiece::Reasoning(_) => Ok(true),
            ToolAnswerPiece::Text(text) => self.deliver_text(TextKind::Message, &text),
            ToolAnswerPiece::Call(call) => {
                self.answers = true;
                if !self.close("completed") {
                    return Ok(false);
                }
                let item = CallItem::new(call, answer.tool_names())?;
                let delivered = self.events.whole_call(self.done.len(), &item);
                self.done.push(item.to_json());
                Ok(delivered)
            }
        }
    }

    fn deliver_text(&mut self, kind: TextKind, piece: &str) -> Result<bool, ServeError> {
        if self.open.as_ref().is_none_or(|open| open.kind != kind)
            && !(self.close("completed") && self.open(kind)?)
        {
            return Ok(false);
        }
        let Some(item) = &mut self.open else {
            return Ok(false);
        };
        item.text.push_str(piece);
        Ok(self.events.text_piece(self.done.len(), item, piece))
    }

    fn open(&mut self, kind: TextKind) -> Result<bool, ServeError> {
        self.answers |= kind == TextKind::Message;
        let item = TextItem::new(kind)?;
        let opened = self.events.text_opened(self.done.len(), &item);
        self.open = Some(item);
        Ok(opened)
    }

    fn close(&mut self, status: &str) -> bool {
        let Some(item) = self.open.take() else {
            return true;
        };
        let closed = self.events.text_done(self.done.len(), &item, status);
        self.done.push(item.to_json(status));
        closed
    }

    fn failed(mut self, answer: &Answer, error: &ServeError) {
        tracing::error!(%error, "an answer did not complete");
        if let Some(item) = self.open.take() {
            self.done.push(item.to_json("incomplete"));
        }
        self.events.failed(answer, self.done, error.to_string());
    }

    /// Sends the pieces as they come, up to the end of the last item.
    /// Returns false once the client has left.
    async fn deliver_all(
        &mut self,
        pieces: &mut Pieces,
        answer: &Answer,
        client: &EventSender,
    ) -> Result<bool, ServeError> {
        // The reasoning would come before the message.
        let message_first = matches!(pieces, Pieces::Plain(_)) && !answer.shows_reasoning();
        if message_first && !self.open(TextKind::Message)? {
            return Ok(false);
        }
        loop {
            let Some(next) = pieces.next_for(client).await else {
                return Ok(false);
            };
            let Some(piece) = next? else {
                break;
            };
            if !self.deliver(piece, answer)? {
                return Ok(false);
            }
        }
        let status = item_status(Ending::of(pieces.finish_reason()));
        // An answer without a call always has a message, if an empty one.
        if !self.answers && !(self.close(status) && self.open(TextKind::Message)?) {
            return Ok(false);
        }
        Ok(self.close(status))
    }
}

/// An answer as events: its text as it comes, and each call added, its
/// arguments in one delta, and done (RSP-6; specs/0170, TCL-5). It is
/// generated on a task of its own, so a client that stops reading stops it.
pub(super) fn streamed(mut pieces: Pieces, answer: Answer) -> Response {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let client = tx.clone();
        let mut items = StreamedItems {
            events: Events {
                tx,
                next_sequence: 0,
            },
            done: Vec::new(),
            open: None,
            answers: false,
        };
        if !items.events.opened(&answer) {
            return;
        }
        match items.deliver_all(&mut pieces, &answer, &client).await {
            Ok(true) => {
                let ending = Ending::of(pieces.finish_reason());
                let StreamedItems {
                    mut events, done, ..
                } = items;
                events.finished(&answer, ending, done, pieces.generation());
            }
            Ok(false) => {}
            Err(error) => items.failed(&answer, &error),
        }
    });
    sse(rx)
}
