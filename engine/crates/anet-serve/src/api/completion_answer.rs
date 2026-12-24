//! The answer of `POST /v1/completions`: one object, or events of the same
//! shape (specs/0172, FIM-1, FIM-2 and FIM-5).

use super::completions::StartedCompletion;
use super::stream::{FinishReason, Generation, created_now, random_id};
use super::types::{CompletionTokensDetails, PromptTokensDetails, Usage};
use crate::errors::ServeError;
use axum::Json;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::convert::Infallible;
use tokio_stream::wrappers::UnboundedReceiverStream;

#[derive(Debug, Serialize)]
struct TextAnswer<'answer> {
    id: &'answer str,
    object: &'static str,
    created: i64,
    model: &'answer str,
    choices: Vec<TextChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
struct TextChoice {
    text: String,
    index: u32,
    finish_reason: Option<FinishReason>,
}

fn choice(text: String, finish_reason: Option<FinishReason>) -> Vec<TextChoice> {
    vec![TextChoice {
        text,
        index: 0,
        finish_reason,
    }]
}

/// The parts every event of one answer has.
struct AnswerHead {
    id: String,
    created: i64,
    model: String,
}

impl AnswerHead {
    fn new(model: String) -> Result<Self, ServeError> {
        Ok(Self {
            id: random_id("cmpl-")?,
            created: created_now(),
            model,
        })
    }

    fn with(&self, choices: Vec<TextChoice>, usage: Option<Usage>) -> TextAnswer<'_> {
        TextAnswer {
            id: &self.id,
            object: "text_completion",
            created: self.created,
            model: &self.model,
            choices,
            usage,
        }
    }
}

/// What a request without a text used (FIM-11).
fn nothing_used() -> Usage {
    Usage {
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        completion_tokens_details: CompletionTokensDetails {
            reasoning_tokens: 0,
        },
    }
}

pub(super) async fn collected(
    started: StartedCompletion,
    model: String,
) -> Result<Response, ServeError> {
    let head = AnswerHead::new(model)?;
    let (text, finish_reason, usage) = match started {
        StartedCompletion::ModelLoaded => (String::new(), FinishReason::Stop, nothing_used()),
        StartedCompletion::Answering(mut generation) => {
            let mut text = String::new();
            while let Some(piece) = generation.next_text().await {
                text.push_str(&piece);
            }
            if let Some(error) = generation.failure() {
                return Err(error);
            }
            (text, generation.finish_reason(), generation.usage())
        }
    };
    Ok(Json(head.with(choice(text, Some(finish_reason)), Some(usage))).into_response())
}

type EventSender = tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>;

/// Whether the client still reads. An answer that does not serialise ends
/// the stream without `[DONE]`, as one that failed does.
fn send(client: &EventSender, answer: &TextAnswer<'_>) -> bool {
    match Event::default().json_data(answer) {
        Ok(event) => client.send(Ok(event)).is_ok(),
        Err(error) => {
            tracing::error!(%error, "could not serialise a completion event");
            false
        }
    }
}

pub(super) fn streamed(
    started: StartedCompletion,
    model: String,
    include_usage: bool,
) -> Result<Response, ServeError> {
    let head = AnswerHead::new(model)?;
    let (client, events) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        let (finish_reason, usage) = match started {
            StartedCompletion::ModelLoaded => (FinishReason::Stop, nothing_used()),
            StartedCompletion::Answering(mut generation) => {
                if !send_text(&client, &mut generation, &head).await {
                    return;
                }
                (generation.finish_reason(), generation.usage())
            }
        };
        if !send(
            &client,
            &head.with(choice(String::new(), Some(finish_reason)), None),
        ) {
            return;
        }
        if include_usage && !send(&client, &head.with(Vec::new(), Some(usage))) {
            return;
        }
        // The client may have left after the last event.
        let _ = client.send(Ok(Event::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(events))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Whether the answer ended in order and its client is still there.
async fn send_text(client: &EventSender, generation: &mut Generation, head: &AnswerHead) -> bool {
    while let Some(text) = generation.next_text_for(client).await {
        if !send(client, &head.with(choice(text, None), None)) {
            return false;
        }
    }
    if let Some(error) = generation.failure() {
        tracing::error!(%error, "a completion ended before it was whole");
        return false;
    }
    !client.is_closed()
}
