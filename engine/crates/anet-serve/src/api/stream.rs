//! One generation delivered either as server-sent events or as one object
//! (specs/0015, SRV-12): stop strings are matched across token boundaries,
//! the finish reason is `length` when the cap stopped it, and the usage
//! counts come from the runtime.

use super::types::{
    ChatCompletion, ChatCompletionChunk, Choice, ChunkChoice, Delta, ResponseMessage, Usage,
};
use crate::engine::CompletionHandle;
use crate::errors::ServeError;
use crate::scheduler::Turn;
use anet_explain::errors::RequestError;
use aws_lc_rs::rand::SecureRandom;
use axum::Json;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use std::convert::Infallible;
use std::num::NonZeroU32;
use tokio_stream::wrappers::UnboundedReceiverStream;

pub struct Generation {
    handle: CompletionHandle,
    _turn: Turn,
    stops: StopMatcher,
    max_tokens: NonZeroU32,
    prompt_tokens: u32,
    completion_tokens: u32,
    finished: Option<&'static str>,
    stopped_by: Option<String>,
}

impl Generation {
    /// Waits until the prompt is in the context, so an error of the
    /// runtime arrives as an error and not as an empty answer.
    pub async fn start(
        mut handle: CompletionHandle,
        turn: Turn,
        stops: Vec<String>,
        max_tokens: NonZeroU32,
    ) -> Result<Self, ServeError> {
        let started = (&mut handle.completion.started)
            .await
            .map_err(|_| ServeError::Engine("the model's worker is gone".to_string()))?
            .map_err(|error| match error {
                RequestError::Refused(refusal) => ServeError::Refused(refusal),
                RequestError::Failed(text) => ServeError::Engine(text),
            })?;
        Ok(Self {
            handle,
            _turn: turn,
            stops: StopMatcher::new(stops),
            max_tokens,
            prompt_tokens: started.prompt_tokens,
            completion_tokens: 0,
            finished: None,
            stopped_by: None,
        })
    }

    /// The next text to deliver, or `None` once the answer has ended.
    pub async fn next_text(&mut self) -> Option<String> {
        while self.finished.is_none() {
            match self.handle.completion.stream.next_token().await {
                Some(token) => {
                    self.completion_tokens += 1;
                    match self.stops.push(&token) {
                        StopOutcome::Emit(text) => {
                            if !text.is_empty() {
                                return Some(text);
                            }
                        }
                        StopOutcome::Stopped { text, stop } => {
                            self.handle.stop();
                            self.finished = Some("stop");
                            self.stopped_by = Some(stop);
                            if !text.is_empty() {
                                return Some(text);
                            }
                        }
                    }
                }
                None => {
                    self.finished = Some(if self.completion_tokens >= self.max_tokens.get() {
                        "length"
                    } else {
                        "stop"
                    });
                    let rest = self.stops.flush();
                    if !rest.is_empty() {
                        return Some(rest);
                    }
                }
            }
        }
        None
    }

    pub fn finish_reason(&self) -> &'static str {
        self.finished.unwrap_or("stop")
    }

    /// The stop string that ended the answer, if one did (specs/0020).
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped_by.as_deref()
    }

    pub fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.prompt_tokens + self.completion_tokens,
        }
    }
}

enum StopOutcome {
    Emit(String),
    Stopped { text: String, stop: String },
}

/// Holds back as many bytes as the longest stop string minus one, so a stop
/// string split across tokens is still caught before it is sent.
struct StopMatcher {
    stops: Vec<String>,
    hold_back: usize,
    pending: String,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        let hold_back = stops
            .iter()
            .map(|stop| stop.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            stops,
            hold_back,
            pending: String::new(),
        }
    }

    fn push(&mut self, token: &str) -> StopOutcome {
        if self.stops.is_empty() {
            return StopOutcome::Emit(token.to_string());
        }
        self.pending.push_str(token);
        if let Some((index, stop)) = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop.as_str()).map(|index| (index, stop)))
            .min_by_key(|(index, _)| *index)
        {
            let stop = stop.clone();
            let text = self.pending[..index].to_string();
            self.pending.clear();
            return StopOutcome::Stopped { text, stop };
        }
        if self.pending.len() <= self.hold_back {
            return StopOutcome::Emit(String::new());
        }
        let mut cut = self.pending.len() - self.hold_back;
        while !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        let text = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        StopOutcome::Emit(text)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// `prefix` and twelve bytes from the system random source in hexadecimal.
/// A failed source is an error, never a fixed identifier (specs/0020 MSG-7).
pub fn random_id(prefix: &str) -> Result<String, ServeError> {
    let mut bytes = [0u8; 12];
    aws_lc_rs::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| ServeError::Engine("the random source failed".to_string()))?;
    Ok(format!(
        "{prefix}{}",
        anet_trust::digest::encode_hex(&bytes)
    ))
}

fn completion_id() -> Result<String, ServeError> {
    random_id("chatcmpl-")
}

fn created_now() -> i64 {
    chrono::Utc::now().timestamp()
}

pub async fn collected_response(
    mut generation: Generation,
    model: String,
) -> Result<Response, ServeError> {
    let id = completion_id()?;
    let created = created_now();
    let mut content = String::new();
    while let Some(text) = generation.next_text().await {
        content.push_str(&text);
    }
    Ok(Json(ChatCompletion {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![Choice {
            index: 0,
            message: ResponseMessage {
                role: "assistant",
                content,
            },
            finish_reason: generation.finish_reason(),
        }],
        usage: generation.usage(),
    })
    .into_response())
}

/// The generation runs on its own task so a client that stops reading
/// stops it (the channel closes, the worker's send fails, generation ends).
pub fn sse_response(mut generation: Generation, model: String) -> Result<Response, ServeError> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let id = completion_id()?;
    let created = created_now();
    tokio::spawn(async move {
        let chunk = |choices: Vec<ChunkChoice>, usage: Option<Usage>| ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices,
            usage,
        };
        let send = |event: ChatCompletionChunk| -> bool {
            match Event::default().json_data(event) {
                Ok(event) => tx.send(Ok(event)).is_ok(),
                Err(error) => {
                    tracing::error!(%error, "could not serialise a chunk");
                    false
                }
            }
        };
        if !send(chunk(
            vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant"),
                    content: None,
                },
                finish_reason: None,
            }],
            None,
        )) {
            return;
        }
        while let Some(text) = generation.next_text().await {
            if !send(chunk(
                vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        role: None,
                        content: Some(text),
                    },
                    finish_reason: None,
                }],
                None,
            )) {
                return;
            }
        }
        if !send(chunk(
            vec![ChunkChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(generation.finish_reason()),
            }],
            Some(generation.usage()),
        )) {
            return;
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_are_caught_across_tokens_and_held_back_text_is_flushed() {
        let mut matcher = StopMatcher::new(vec!["END".to_string()]);
        assert!(matches!(matcher.push("hello E"), StopOutcome::Emit(text) if text == "hello"));
        assert!(matches!(matcher.push("N"), StopOutcome::Emit(text) if text == " "));
        assert!(
            matches!(matcher.push("D more"), StopOutcome::Stopped { text, stop } if text.is_empty() && stop == "END")
        );
        let mut two = StopMatcher::new(vec!["zz".to_string(), "b".to_string()]);
        assert!(
            matches!(two.push("abzz"), StopOutcome::Stopped { text, stop } if text == "a" && stop == "b")
        );
        let mut plain = StopMatcher::new(vec!["\n\n".to_string()]);
        assert!(matches!(plain.push("a"), StopOutcome::Emit(text) if text.is_empty()));
        assert!(matches!(plain.push("b"), StopOutcome::Emit(text) if text == "a"));
        assert_eq!(plain.flush(), "b");
        let mut none = StopMatcher::new(vec![]);
        assert!(matches!(none.push("x"), StopOutcome::Emit(text) if text == "x"));
    }
}
