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
use serde::Serialize;
use std::convert::Infallible;
use std::num::NonZeroU32;
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Why an answer ended, as the chat-completions shape names it; each route
/// maps it to its own vocabulary (specs/0144, LCF-10).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// The model ended its answer, or a stop string did.
    Stop,
    /// The output cap or the context ended the answer.
    Length,
    /// The answer is tool calls.
    ToolCalls,
}

pub struct Generation {
    handle: CompletionHandle,
    stops: StopMatcher,
    max_tokens: NonZeroU32,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    finished: Option<FinishReason>,
    stopped_by: Option<String>,
    /// The request's place among its session's requests in flight, where
    /// the request came over the API. A streamed answer is still being
    /// written after its handler has returned, so the place is given up
    /// with the generation and not with the handler (specs/0120, LCS-34).
    in_flight: Option<super::InFlightSlot>,
    /// Where the answer's tokens and first-token time are counted
    /// (specs/0150, MET-4).
    counted: Option<CountedAnswer>,
}

struct CountedAnswer {
    metrics: std::sync::Arc<crate::metrics::Metrics>,
    model: String,
    taken_up: std::time::Instant,
    first_token_seen: bool,
}

impl Drop for Generation {
    fn drop(&mut self) {
        if let Some(counted) = &self.counted {
            counted.metrics.add_answer_tokens(
                &counted.model,
                self.prompt_tokens,
                self.cached_tokens.min(self.prompt_tokens),
                self.completion_tokens,
            );
        }
    }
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
            counted: None,
        })
    }

    /// Counts the answer for the metrics page: its tokens when it ends and
    /// the time from `taken_up` to its first answer token (MET-4).
    pub(super) fn counted(
        mut self,
        metrics: std::sync::Arc<crate::metrics::Metrics>,
        model: &str,
        taken_up: std::time::Instant,
    ) -> Self {
        self.counted = Some(CountedAnswer {
            metrics,
            model: model.to_string(),
            taken_up,
            first_token_seen: false,
        });
        self
    }

    fn note_token(&mut self) {
        self.completion_tokens += 1;
        if let Some(counted) = &mut self.counted
            && !counted.first_token_seen
        {
            counted.first_token_seen = true;
            counted
                .metrics
                .observe_first_token(&counted.model, counted.taken_up.elapsed());
        }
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
                    self.note_token();
                    if !text.is_empty() {
                        return Some(AnswerPiece::Reasoning(text));
                    }
                }
                Some(AnswerPiece::Answer(token)) => {
                    self.note_token();
                    match self.stops.push(&token) {
                        StopOutcome::Emit(text) => {
                            if !text.is_empty() {
                                return Some(AnswerPiece::Answer(text));
                            }
                        }
                        StopOutcome::Stopped { text, stop } => {
                            self.handle.stop();
                            self.finished = Some(FinishReason::Stop);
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
                    self.finished = Some(if out_of_room {
                        FinishReason::Length
                    } else {
                        FinishReason::Stop
                    });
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

    pub fn finish_reason(&self) -> FinishReason {
        self.finished.unwrap_or(FinishReason::Stop)
    }

    /// Why the answer ended before it finished, where the engine can tell
    /// (specs/0028, WRK-10); read once the text has ended. A refusal the
    /// worker sent after the answer started is one (specs/0144, LCF-10).
    pub fn failure(&self) -> Option<ServeError> {
        let stream = &self.handle.completion.stream;
        self.handle
            .failure()
            .or_else(|| stream.refusal().map(ServeError::Refused))
            .or_else(|| {
                stream
                    .failure()
                    .map(|failure| ServeError::Engine(failure.to_string()))
            })
    }

    /// Ends the generation before its answer is read, as a stop string
    /// would (specs/0023, VEN-7).
    pub fn stop(&mut self) {
        if self.finished.is_none() {
            self.handle.stop();
            self.finished = Some(FinishReason::Stop);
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
    pub finish_reason: FinishReason,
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
    if generation.finish_reason() == FinishReason::Length {
        return Ok(ToolOutcome {
            content: Some(text),
            tool_calls: Vec::new(),
            finish_reason: FinishReason::Length,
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
                finish_reason: FinishReason::Stop,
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
                finish_reason: FinishReason::ToolCalls,
            })
        }
    }
}

/// `collect_tool_answer` for a streamed answer, whose client is the
/// receiver of `client`. Nothing reaches the client while the answer is
/// collected, so its leaving is watched here: the generation is stopped and
/// `None` returned once it has left (specs/0144, LCF-19).
pub async fn collect_tool_answer_for<T>(
    client: &tokio::sync::mpsc::UnboundedSender<T>,
    generation: &mut Generation,
    plan: &ToolPlan,
    id_prefix: &str,
) -> Option<Result<ToolOutcome, ServeError>> {
    let collected = tokio::select! {
        outcome = collect_tool_answer(generation, plan, id_prefix) => Some(outcome),
        () = client.closed() => None,
    };
    if collected.is_none() {
        generation.stop();
    }
    collected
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
        let outcome = match collect_tool_answer_for(&tx, &mut generation, &plan, "call_").await {
            Some(Ok(outcome)) => outcome,
            Some(Err(error)) => {
                // The stream ends without `[DONE]`, which tells the client
                // the answer did not complete; the cause is logged once.
                tracing::error!(%error, "a tool answer could not be parsed");
                return;
            }
            None => return,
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
    use anet_explain::chat::{Completion, CompletionStart, TokenStreamAsync};
    use anet_explain::errors::Refusal;
    use anet_explain::llm::WriteOutput;

    async fn generation_of(outputs: Vec<WriteOutput>) -> Generation {
        generation_still_writing(outputs).await.0
    }

    /// A generation whose runtime has not ended it: the sender is the
    /// runtime's side, kept by the caller.
    async fn generation_still_writing(
        outputs: Vec<WriteOutput>,
    ) -> (Generation, tokio::sync::mpsc::UnboundedSender<WriteOutput>) {
        let (started, started_receiver) = tokio::sync::oneshot::channel();
        started
            .send(Ok(CompletionStart {
                prompt_tokens: 3,
                cached_tokens: 0,
            }))
            .unwrap();
        let (tokens, token_receiver) = tokio::sync::mpsc::unbounded_channel();
        for output in outputs {
            tokens.send(output).unwrap();
        }
        let handle = CompletionHandle::new(
            Completion {
                started: started_receiver,
                stream: TokenStreamAsync::new(token_receiver),
            },
            Box::new(|| {}),
            Box::new(|| {}),
        );
        let generation =
            Generation::start(handle, "model", Vec::new(), NonZeroU32::new(16).unwrap())
                .await
                .unwrap();
        (generation, tokens)
    }

    #[tokio::test]
    async fn a_tool_answer_stops_once_its_client_has_left() {
        let (mut generation, _runtime) =
            generation_still_writing(vec![WriteOutput::Token("{".to_string())]).await;
        let plan = ToolPlan {
            tools: Vec::new(),
            mode: crate::api::tools::ToolMode::Auto,
            max_calls: 1,
            schema: serde_json::Value::Null,
        };
        let (client, client_reader) = tokio::sync::mpsc::unbounded_channel::<()>();
        drop(client_reader);

        let collected = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            collect_tool_answer_for(&client, &mut generation, &plan, "call_"),
        )
        .await
        .expect("the collection ends once the client has left");

        assert!(collected.is_none());
        assert_eq!(generation.finish_reason(), FinishReason::Stop);
    }

    #[tokio::test]
    async fn a_refusal_after_the_answer_started_ends_it_with_that_error() {
        let mut generation = generation_of(vec![
            WriteOutput::Token("partial".to_string()),
            WriteOutput::Refused(Refusal::ControlTokenInContent),
        ])
        .await;

        assert_eq!(generation.next_text().await.as_deref(), Some("partial"));
        assert_eq!(generation.next_text().await, None);

        assert!(
            matches!(
                generation.failure(),
                Some(ServeError::Refused(Refusal::ControlTokenInContent))
            ),
            "the refusal is the answer's end, not a finish"
        );
    }

    #[tokio::test]
    async fn a_finished_answer_has_a_typed_finish_reason() {
        let mut generation = generation_of(vec![
            WriteOutput::Token("whole".to_string()),
            WriteOutput::Done("whole".to_string()),
        ])
        .await;

        while generation.next_text().await.is_some() {}

        assert!(generation.failure().is_none());
        assert_eq!(generation.finish_reason(), FinishReason::Stop);
        assert_eq!(
            serde_json::to_value(FinishReason::ToolCalls).unwrap(),
            "tool_calls"
        );
    }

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
