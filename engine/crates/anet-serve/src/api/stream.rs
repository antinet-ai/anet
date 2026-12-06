//! One generation delivered either as server-sent events or as one object
//! (specs/0015, SRV-12): stop strings are matched across token boundaries,
//! the finish reason is `length` when the cap stopped it, and the usage
//! counts come from the runtime.

use super::tools::{ToolAnswer, ToolPlan, parse_tool_answer};
use super::types::{
    ChatCompletion, ChatCompletionChunk, Choice, ChunkChoice, CompletionTokensDetails, Delta,
    FunctionCallObject, PromptTokensDetails, ResponseMessage, ToolCallDelta, ToolCallObject, Usage,
};
use crate::engine::CompletionHandle;
use crate::errors::ServeError;
use anet_explain::chat::AnswerPiece;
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
    stops: StopMatcher,
    max_tokens: NonZeroU32,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    finished: Option<&'static str>,
    stopped_by: Option<String>,
    /// The request's place among its session's requests in flight, where
    /// the request came over the API. A streamed answer is still being
    /// written after its handler has returned, so the place is given up
    /// with the generation and not with the handler (specs/0120, LCS-34).
    in_flight: Option<super::InFlightSlot>,
}

impl Generation {
    /// Waits until the prompt is in the context, so an error of the
    /// runtime arrives as an error and not as an empty answer.
    pub async fn start(
        mut handle: CompletionHandle,
        model_name: &str,
        stops: Vec<String>,
        max_tokens: NonZeroU32,
    ) -> Result<Self, ServeError> {
        let started = (&mut handle.completion.started)
            .await
            .map_err(|_| {
                handle
                    .failure()
                    .unwrap_or_else(|| ServeError::Engine("the model's worker is gone".to_string()))
            })?
            .map_err(|error| match error {
                RequestError::Refused(refusal) => ServeError::Refused(refusal),
                RequestError::Failed(text) => ServeError::Engine(text),
                RequestError::QueueFull { .. } => ServeError::QueueFull(model_name.to_string()),
            })?;
        Ok(Self {
            handle,
            stops: StopMatcher::new(stops),
            max_tokens,
            prompt_tokens: started.prompt_tokens,
            cached_tokens: started.cached_tokens,
            completion_tokens: 0,
            finished: None,
            stopped_by: None,
            in_flight: None,
        })
    }

    pub(super) fn holding(mut self, in_flight: super::InFlightSlot) -> Self {
        self.in_flight = Some(in_flight);
        self
    }

    /// The next piece to deliver, reasoning or answer text, or `None` once
    /// the answer has ended. Stop strings apply to the answer text only
    /// (specs/0139, RSN-5).
    pub async fn next_piece(&mut self) -> Option<AnswerPiece> {
        while self.finished.is_none() {
            match self.handle.completion.stream.next_token().await {
                Some(AnswerPiece::Reasoning(text)) => {
                    self.completion_tokens += 1;
                    if !text.is_empty() {
                        return Some(AnswerPiece::Reasoning(text));
                    }
                }
                Some(AnswerPiece::Answer(token)) => {
                    self.completion_tokens += 1;
                    match self.stops.push(&token) {
                        StopOutcome::Emit(text) => {
                            if !text.is_empty() {
                                return Some(AnswerPiece::Answer(text));
                            }
                        }
                        StopOutcome::Stopped { text, stop } => {
                            self.handle.stop();
                            self.finished = Some("stop");
                            self.stopped_by = Some(stop);
                            if !text.is_empty() {
                                return Some(AnswerPiece::Answer(text));
                            }
                        }
                    }
                }
                None => {
                    let out_of_room = self.completion_tokens >= self.max_tokens.get()
                        || self.handle.completion.stream.ended_at_context_limit();
                    self.finished = Some(if out_of_room { "length" } else { "stop" });
                    let rest = self.stops.flush();
                    if !rest.is_empty() {
                        return Some(AnswerPiece::Answer(rest));
                    }
                }
            }
        }
        None
    }

    /// The next answer text to deliver, or `None` once the answer has
    /// ended; reasoning is passed over and kept for [`Self::reasoning`].
    pub async fn next_text(&mut self) -> Option<String> {
        while let Some(piece) = self.next_piece().await {
            if let AnswerPiece::Answer(text) = piece {
                return Some(text);
            }
        }
        None
    }

    /// The reasoning read so far, or `None` when the answer had none
    /// (specs/0139, RSN-5).
    pub fn reasoning(&self) -> Option<String> {
        let reasoning = self.handle.completion.stream.reasoning();
        (!reasoning.is_empty()).then(|| reasoning.to_string())
    }

    pub fn finish_reason(&self) -> &'static str {
        self.finished.unwrap_or("stop")
    }

    /// Why the answer ended before it finished, where the engine can tell
    /// (specs/0028, WRK-10); read once the text has ended.
    pub fn failure(&self) -> Option<ServeError> {
        self.handle.failure().or_else(|| {
            self.handle
                .completion
                .stream
                .failure()
                .map(|failure| ServeError::Engine(failure.to_string()))
        })
    }

    /// Ends the generation before its answer is read, as a stop string
    /// would (specs/0023, VEN-7).
    pub fn stop(&mut self) {
        if self.finished.is_none() {
            self.handle.stop();
            self.finished = Some("stop");
        }
    }

    /// The stop string that ended the answer, if one did (specs/0020).
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped_by.as_deref()
    }

    /// The prompt's tokens the runtime kept from its context rather than
    /// read anew (specs/0050, RSP-5); at most `prompt_tokens`.
    pub fn cached_tokens(&self) -> u32 {
        self.cached_tokens
    }

    pub fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.prompt_tokens + self.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: self.cached_tokens.min(self.prompt_tokens),
            },
            completion_tokens_details: CompletionTokensDetails {
                reasoning_tokens: self
                    .handle
                    .completion
                    .stream
                    .reasoning_tokens()
                    .min(self.completion_tokens),
            },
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

    /// Takes the stop strings out, so everything pushed from here on is
    /// emitted as it comes.
    fn take_stops(&mut self) -> Vec<String> {
        self.hold_back = 0;
        std::mem::take(&mut self.stops)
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
    if let Some(error) = generation.failure() {
        return Err(error);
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
                content: Some(content),
                reasoning_content: generation.reasoning(),
                tool_calls: None,
            },
            finish_reason: generation.finish_reason(),
        }],
        usage: generation.usage(),
    })
    .into_response())
}

/// A tool answer once it is parsed (VEN-16): the reply text, or the
/// calls with their identifiers, or the raw text of an answer the cap cut.
pub struct ToolOutcome {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallObject>,
    pub finish_reason: &'static str,
}

/// Collects the whole answer, since the JSON is only parseable whole, and
/// turns it into the OpenAI shapes; `id_prefix` names the calls
/// (`call_` on the chat route, `toolu_` on the Messages route).
pub async fn collect_tool_answer(
    generation: &mut Generation,
    plan: &ToolPlan,
    id_prefix: &str,
) -> Result<ToolOutcome, ServeError> {
    // A stop string applies to the reply, and the reply is a string inside
    // the answer's JSON: matched against the JSON as it is generated, a stop
    // string such as `}` cuts the JSON itself and the answer cannot be read
    // (specs/0120, LCS-37). The answer is collected whole and the stop
    // strings are applied to the reply once it is parsed.
    let stops = generation.stops.take_stops();
    let mut text = String::new();
    while let Some(piece) = generation.next_text().await {
        text.push_str(&piece);
    }
    if let Some(error) = generation.failure() {
        return Err(error);
    }
    if generation.finish_reason() == "length" {
        return Ok(ToolOutcome {
            content: Some(text),
            tool_calls: Vec::new(),
            finish_reason: "length",
        });
    }
    match parse_tool_answer(&text, plan)? {
        ToolAnswer::Response(content) => {
            let (content, stopped_by) = cut_at_first_stop(content, &stops);
            if stopped_by.is_some() {
                generation.stopped_by = stopped_by;
            }
            Ok(ToolOutcome {
                content: Some(content),
                tool_calls: Vec::new(),
                finish_reason: "stop",
            })
        }
        ToolAnswer::Calls(calls) => {
            let mut tool_calls = Vec::with_capacity(calls.len());
            for call in calls {
                tool_calls.push(ToolCallObject {
                    id: random_id(id_prefix)?,
                    kind: "function",
                    function: FunctionCallObject {
                        name: call.name,
                        arguments: serde_json::to_string(&call.arguments)
                            .map_err(|error| ServeError::Engine(error.to_string()))?,
                    },
                });
            }
            Ok(ToolOutcome {
                content: None,
                tool_calls,
                finish_reason: "tool_calls",
            })
        }
    }
}

/// `text` up to the stop string that comes first in it, and that stop
/// string; the whole text where none occurs.
fn cut_at_first_stop(mut text: String, stops: &[String]) -> (String, Option<String>) {
    let first = stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()).map(|index| (index, stop)))
        .min_by_key(|(index, _)| *index);
    match first {
        Some((index, stop)) => {
            text.truncate(index);
            (text, Some(stop.clone()))
        }
        None => (text, None),
    }
}

pub async fn tool_collected_response(
    mut generation: Generation,
    model: String,
    plan: ToolPlan,
) -> Result<Response, ServeError> {
    let id = completion_id()?;
    let created = created_now();
    let outcome = collect_tool_answer(&mut generation, &plan, "call_").await?;
    Ok(Json(ChatCompletion {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![Choice {
            index: 0,
            message: ResponseMessage {
                role: "assistant",
                content: outcome.content,
                reasoning_content: generation.reasoning(),
                tool_calls: (!outcome.tool_calls.is_empty()).then_some(outcome.tool_calls),
            },
            finish_reason: outcome.finish_reason,
        }],
        usage: generation.usage(),
    })
    .into_response())
}

/// The streamed form of a tool answer (VEN-17): the role chunk at once,
/// then one chunk with the content or one chunk per call, then the
/// finish chunk. The generation runs on its own task, so a client that
/// stops reading stops it.
pub fn tool_sse_response(
    mut generation: Generation,
    model: String,
    plan: ToolPlan,
) -> Result<Response, ServeError> {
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
                    ..Delta::default()
                },
                finish_reason: None,
            }],
            None,
        )) {
            return;
        }
        let outcome = match collect_tool_answer(&mut generation, &plan, "call_").await {
            Ok(outcome) => outcome,
            Err(error) => {
                // The stream ends without `[DONE]`, which tells the client
                // the answer did not complete; the cause is logged once.
                tracing::error!(%error, "a tool answer could not be parsed");
                return;
            }
        };
        if let Some(reasoning) = generation.reasoning()
            && !send(chunk(
                vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        reasoning_content: Some(reasoning),
                        ..Delta::default()
                    },
                    finish_reason: None,
                }],
                None,
            ))
        {
            return;
        }
        if let Some(content) = outcome.content
            && !send(chunk(
                vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        content: Some(content),
                        ..Delta::default()
                    },
                    finish_reason: None,
                }],
                None,
            ))
        {
            return;
        }
        for (index, call) in outcome.tool_calls.into_iter().enumerate() {
            if !send(chunk(
                vec![ChunkChoice {
                    index: 0,
                    delta: Delta {
                        tool_calls: Some(vec![ToolCallDelta {
                            index: index as u32,
                            id: call.id,
                            kind: call.kind,
                            function: call.function,
                        }]),
                        ..Delta::default()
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
                finish_reason: Some(outcome.finish_reason),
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
                    ..Delta::default()
                },
                finish_reason: None,
            }],
            None,
        )) {
            return;
        }
        while let Some(piece) = generation.next_piece().await {
            let delta = match piece {
                AnswerPiece::Answer(text) => Delta {
                    content: Some(text),
                    ..Delta::default()
                },
                AnswerPiece::Reasoning(text) => Delta {
                    reasoning_content: Some(text),
                    ..Delta::default()
                },
            };
            if !send(chunk(
                vec![ChunkChoice {
                    index: 0,
                    delta,
                    finish_reason: None,
                }],
                None,
            )) {
                return;
            }
        }
        if let Some(error) = generation.failure() {
            // As for an unparsable tool answer: the stream ends without
            // `[DONE]`, and the cause is logged once.
            tracing::error!(%error, "the answer did not complete");
            return;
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

    #[test]
    fn a_matcher_whose_stops_were_taken_emits_everything() {
        let mut matcher = StopMatcher::new(vec!["}".to_string(), "END".to_string()]);
        assert_eq!(matcher.take_stops(), ["}", "END"]);
        assert!(
            matches!(matcher.push("{\"a\":1}"), StopOutcome::Emit(text) if text == "{\"a\":1}")
        );
        assert!(matches!(matcher.push("EN"), StopOutcome::Emit(text) if text == "EN"));
    }

    #[test]
    fn a_reply_is_cut_at_the_stop_string_that_comes_first() {
        let stops = ["b".to_string(), "zz".to_string()];
        assert_eq!(
            cut_at_first_stop("xzzab".to_string(), &stops),
            ("x".to_string(), Some("zz".to_string()))
        );
        assert_eq!(
            cut_at_first_stop("plain".to_string(), &stops),
            ("plain".to_string(), None)
        );
        assert_eq!(
            cut_at_first_stop("plain".to_string(), &[]),
            ("plain".to_string(), None)
        );
    }
}
