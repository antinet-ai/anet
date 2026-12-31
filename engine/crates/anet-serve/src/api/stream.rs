//! One generation delivered either as server-sent events or as one object
//! (specs/0015, SRV-12): stop strings are matched across token boundaries,
//! the finish reason is `length` when the cap stopped it, and the usage
//! counts come from the runtime.

use super::connected::{
    ConnectedAnswer, EarlierRounds, Evidence, NotOffered, RoundFailure, WrittenRound,
};
use super::tool_answer::{ToolAnswerPiece, ToolAnswerStream};
use super::tools::ToolPlan;
use super::types::{
    ChatCompletion, ChatCompletionChunk, Choice, ChunkChoice, CompletionTokensDetails, Delta,
    PromptTokensDetails, ResponseMessage, ToolCallDelta, Usage,
};
use crate::engine::{CompletionHandle, EarlyEnd};
use crate::errors::ServeError;
use anet_explain::chat::{AnswerPiece, CompletionStart};
use anet_explain::errors::RequestError;
use anet_explain::tool_conversation::ToolCall;
use aws_lc_rs::rand::SecureRandom;
use axum::Json;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::convert::Infallible;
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
    max_tokens: u32,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    finished: Option<FinishReason>,
    stopped_by: Option<String>,
    /// The engine hands tool calls over as the model writes them, so the
    /// answer's text is text alone (specs/0170, TCL-5).
    reads_tool_calls: bool,
    /// A stop string ends the answer's text and not the answer, which still
    /// owes a tool call (TCL-3).
    stops_only_text: bool,
    text_has_ended: bool,
    /// A call that came while text before it was still held back.
    next_call: Option<ToolCall>,
    /// The rounds of an answer that may read the site's connections
    /// (specs/0170, CNX-2). They run in here, so that every route delivers
    /// such an answer as it delivers any other.
    connected: Option<ConnectedAnswer>,
    /// The connections the caller may use that the model was not offered
    /// (specs/0201, WIC-4).
    not_offered: Vec<NotOffered>,
    earlier_rounds: EarlierRounds,
    /// The request's place among its session's requests in flight, where
    /// the request came over the API. A streamed answer is still being
    /// written after its handler has returned, so the place is given up
    /// with the generation and not with the handler (specs/0120, LCS-34).
    held_place: Option<super::HeldPlace>,
    /// Where the answer's tokens and first-token time are counted
    /// (specs/0150, MET-4).
    counted: Option<CountedAnswer>,
}

struct CountedAnswer {
    series: std::sync::Arc<crate::metrics::ModelSeries>,
    taken_up: std::time::Instant,
    first_token_seen: bool,
}

impl Drop for Generation {
    fn drop(&mut self) {
        if let Some(counted) = &self.counted {
            counted.series.add_answered_prompt(
                self.prompt_tokens,
                self.cached_tokens.min(self.prompt_tokens),
            );
        }
    }
}

impl Generation {
    /// Waits until the prompt is in the context, so an error of the
    /// runtime arrives as an error and not as an empty answer. `max_tokens`
    /// is 0 for a completion that only reads its prompt (specs/0172,
    /// FIM-12).
    pub async fn start(
        mut handle: CompletionHandle,
        model_name: &str,
        stops: Vec<String>,
        max_tokens: impl Into<u32>,
    ) -> Result<Self, ServeError> {
        let started = start_of(&mut handle, model_name).await?;
        Ok(Self {
            handle,
            stops: StopMatcher::new(stops),
            max_tokens: max_tokens.into(),
            prompt_tokens: started.prompt_tokens,
            cached_tokens: started.cached_tokens,
            completion_tokens: 0,
            finished: None,
            stopped_by: None,
            reads_tool_calls: started.reads_tool_calls,
            stops_only_text: false,
            text_has_ended: false,
            next_call: None,
            connected: None,
            not_offered: Vec::new(),
            earlier_rounds: EarlierRounds::default(),
            held_place: None,
            counted: None,
        })
    }

    /// Counts the answer for the metrics page: its answer tokens as they
    /// are written (specs/0199, TSC-35), its prompt when it ends, and the
    /// time from `taken_up` to its first answer token (MET-4).
    pub(super) fn counted(
        mut self,
        metrics: std::sync::Arc<crate::metrics::Metrics>,
        model: &str,
        taken_up: std::time::Instant,
    ) -> Self {
        self.counted = Some(CountedAnswer {
            series: metrics.model(model),
            taken_up,
            first_token_seen: false,
        });
        self
    }

    fn note_token(&mut self) {
        self.completion_tokens += 1;
        if let Some(counted) = &self.counted {
            counted.series.add_answer_token();
        }
        if let Some(counted) = &mut self.counted
            && !counted.first_token_seen
        {
            counted.first_token_seen = true;
            counted
                .series
                .observe_first_token(counted.taken_up.elapsed());
        }
    }

    pub(super) fn holding(mut self, place: super::HeldPlace) -> Self {
        self.held_place = Some(place);
        self
    }

    /// The answer goes on in further rounds while the model reads the
    /// site's connections.
    pub(super) fn reading_connections(mut self, connected: Option<ConnectedAnswer>) -> Self {
        self.connected = connected;
        self
    }

    pub(super) fn not_offering(mut self, not_offered: Vec<NotOffered>) -> Self {
        self.not_offered = not_offered;
        self
    }

    /// The connections the caller may use that the answer could not read,
    /// each with the reason, or `None` where there is none (specs/0201,
    /// WIC-4).
    pub(super) fn connections_not_offered(&self) -> Option<Vec<NotOffered>> {
        (!self.not_offered.is_empty()).then(|| self.not_offered.clone())
    }

    /// What the answer was read from, or `None` where it used no connection
    /// (CNX-5, CNX-6).
    pub(super) fn evidence(&self) -> Option<Vec<Evidence>> {
        self.connected
            .as_ref()
            .map(|connected| connected.evidence().to_vec())
            .filter(|evidence| !evidence.is_empty())
    }

    pub(super) fn reads_tool_calls(&self) -> bool {
        self.reads_tool_calls
    }

    pub(super) fn stopping_only_text(mut self) -> Self {
        self.stops_only_text = self.reads_tool_calls;
        self
    }

    /// Takes the stop strings out, so the whole answer is delivered.
    pub(super) fn take_stops(&mut self) -> Vec<String> {
        self.stops.take_stops()
    }

    /// Answer text up to a stop string, or `None` where nothing of it is to
    /// be delivered yet.
    fn deliverable(&mut self, text: &str) -> Option<AnswerPiece> {
        if self.text_has_ended {
            return None;
        }
        let text = match self.stops.push(text) {
            StopOutcome::Emit(text) => text,
            StopOutcome::Stopped { text, .. } if self.stops_only_text => {
                self.text_has_ended = true;
                text
            }
            StopOutcome::Stopped { text, stop } => {
                self.handle.end(EarlyEnd::AnswerComplete);
                self.finished = Some(FinishReason::Stop);
                self.stopped_by = Some(stop);
                text
            }
        };
        (!text.is_empty()).then_some(AnswerPiece::Answer(text))
    }

    /// The next piece to deliver, reasoning, answer text or a tool call, or
    /// `None` once the answer has ended. Stop strings apply to the answer
    /// text only (specs/0139, RSN-5).
    pub async fn next_piece(&mut self) -> Option<AnswerPiece> {
        loop {
            let piece = self.next_piece_of_round().await;
            let Some(connected) = &mut self.connected else {
                return piece;
            };
            match piece {
                Some(AnswerPiece::ToolCall(call)) => connected.note_call(call),
                Some(piece) => return Some(self.earlier_rounds.piece_after_them(piece)),
                None => {
                    if !self.start_next_round().await {
                        return self.closing_piece().await;
                    }
                }
            }
        }
    }

    /// The engine's own last lines, given once where the answer asked to
    /// change something (specs/0177, CHG-12).
    async fn closing_piece(&mut self) -> Option<AnswerPiece> {
        let ended_well = self.failure().is_none();
        match self.connected.as_mut()?.close(ended_well).await {
            Ok(lines) => {
                lines.map(|lines| AnswerPiece::Answer(self.earlier_rounds.lines_below_them(&lines)))
            }
            Err(error) => {
                self.earlier_rounds.failure = Some(RoundFailure::of(error));
                None
            }
        }
    }

    /// Runs the calls the round made and starts the next round. `false`
    /// where the answer has ended.
    async fn start_next_round(&mut self) -> bool {
        if self.finished != Some(FinishReason::Stop)
            || self.stopped_by.is_some()
            || self.failure().is_some()
        {
            return false;
        }
        match self.next_round().await {
            Ok(has_started) => has_started,
            Err(error) => {
                self.earlier_rounds.failure = Some(RoundFailure::of(error));
                false
            }
        }
    }

    async fn next_round(&mut self) -> Result<bool, ServeError> {
        let Some(connected) = self.connected.as_mut().filter(|rounds| rounds.has_calls()) else {
            return Ok(false);
        };
        let earlier = &mut self.earlier_rounds;
        if !connected.may_call() {
            if earlier.have_text() {
                return Ok(false);
            }
            return Err(ServeError::Engine(
                "the model asked for more calls than one answer may make, and gave no answer"
                    .to_string(),
            ));
        }
        let stream = &self.handle.completion.stream;
        let reasoning = stream.reasoning();
        let written = WrittenRound {
            text: earlier.take_text(),
            reasoning: (!reasoning.is_empty()).then(|| reasoning.to_string()),
        };
        // The round that ended stays in use until the next one has begun, so
        // the model is not unloaded while its calls run.
        let mut handle = connected.next_round(written).await?;
        let model = connected.model().to_string();
        let started = start_of(&mut handle, &model).await?;
        earlier.close_round(reasoning, stream.reasoning_tokens(), self.completion_tokens);
        self.prompt_tokens += started.prompt_tokens;
        self.cached_tokens += started.cached_tokens;
        self.finished = None;
        self.handle = handle;
        Ok(true)
    }

    async fn next_piece_of_round(&mut self) -> Option<AnswerPiece> {
        if let Some(call) = self.next_call.take() {
            return Some(AnswerPiece::ToolCall(call));
        }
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
                    if let Some(piece) = self.deliverable(&token) {
                        return Some(piece);
                    }
                }
                Some(AnswerPiece::HeldAnswer(text)) => {
                    if let Some(piece) = self.deliverable(&text) {
                        return Some(piece);
                    }
                }
                Some(AnswerPiece::HeldReasoning(text)) => {
                    return Some(AnswerPiece::Reasoning(text));
                }
                Some(AnswerPiece::ToolCall(call)) => {
                    let text_before_it = self.stops.flush();
                    if text_before_it.is_empty() {
                        return Some(AnswerPiece::ToolCall(call));
                    }
                    self.next_call = Some(call);
                    return Some(AnswerPiece::Answer(text_before_it));
                }
                None => {
                    let written_in_round =
                        self.completion_tokens - self.earlier_rounds.completion_tokens;
                    let out_of_room = written_in_round >= self.max_tokens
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

    /// As [`Self::next_piece`], for a streamed answer whose client is the
    /// receiver of `client`. A client can leave while nothing is sent to
    /// it, so its leaving is watched here and ends the generation
    /// (specs/0172, FIM-25).
    pub async fn next_piece_for<T>(
        &mut self,
        client: &tokio::sync::mpsc::UnboundedSender<T>,
    ) -> Option<AnswerPiece> {
        let read = tokio::select! {
            piece = self.next_piece() => Some(piece),
            () = client.closed() => None,
        };
        read.unwrap_or_else(|| {
            self.stop();
            None
        })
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

    /// As [`Self::next_text`], for a client as in [`Self::next_piece_for`].
    pub async fn next_text_for<T>(
        &mut self,
        client: &tokio::sync::mpsc::UnboundedSender<T>,
    ) -> Option<String> {
        while let Some(piece) = self.next_piece_for(client).await {
            if let AnswerPiece::Answer(text) = piece {
                return Some(text);
            }
        }
        None
    }

    /// The reasoning read so far, or `None` when the answer had none
    /// (specs/0139, RSN-5).
    pub fn reasoning(&self) -> Option<String> {
        let reasoning = self
            .earlier_rounds
            .reasoning_with(self.handle.completion.stream.reasoning());
        (!reasoning.is_empty()).then_some(reasoning)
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
            .or_else(|| {
                self.earlier_rounds
                    .failure
                    .as_ref()
                    .map(RoundFailure::error)
            })
            .or_else(|| stream.refusal().map(ServeError::Refused))
            .or_else(|| {
                stream
                    .failure()
                    .map(|failure| ServeError::Engine(failure.to_string()))
            })
    }

    /// Ends an answer its caller has all of and reads on to its close, for
    /// the tokens it took alone: neither what the model still writes nor
    /// how that ends is any part of the answer (specs/0180, CAR-9).
    pub(super) async fn close_as_complete(&mut self) {
        self.handle.end(EarlyEnd::AnswerComplete);
        while let Some(piece) = self.handle.completion.stream.next_token().await {
            if matches!(piece, AnswerPiece::Reasoning(_) | AnswerPiece::Answer(_)) {
                self.note_token();
            }
        }
        self.finished = Some(FinishReason::Stop);
    }

    /// Ends a generation whose answer nobody will use (specs/0023, VEN-7).
    pub fn stop(&mut self) {
        if self.finished.is_none() {
            self.handle.end(EarlyEnd::Abandoned);
            self.finished = Some(FinishReason::Stop);
        }
        self.connected = None;
    }

    /// The stop string that ended the answer, if one did (specs/0020).
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped_by.as_deref()
    }

    /// The precision of the cache the answer was computed with (specs/0173,
    /// KVC-12).
    pub fn cache_precision(&self) -> Option<anet_trust::CachePrecision> {
        self.handle.cache_precision()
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
                    .earlier_rounds
                    .reasoning_tokens
                    .saturating_add(self.handle.completion.stream.reasoning_tokens())
                    .min(self.completion_tokens),
            },
        }
    }
}

/// Waits until the prompt of a completion is in the context.
async fn start_of(
    handle: &mut CompletionHandle,
    model_name: &str,
) -> Result<CompletionStart, ServeError> {
    (&mut handle.completion.started)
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
        })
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

pub(super) fn created_now() -> i64 {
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
        evidence: generation.evidence(),
        connections_not_offered: generation.connections_not_offered(),
    })
    .into_response())
}

pub async fn tool_collected_response(
    generation: Generation,
    model: String,
    plan: ToolPlan,
) -> Result<Response, ServeError> {
    let id = completion_id()?;
    let created = created_now();
    let mut answer = ToolAnswerStream::new(generation, plan, "call_");
    let outcome = answer.collect().await?;
    let generation = answer.generation();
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
        evidence: None,
        connections_not_offered: generation.connections_not_offered(),
    })
    .into_response())
}

/// The streamed form of a tool answer (VEN-17; specs/0170, TCL-5): the role
/// chunk at once, then the text as it comes and one chunk per call, then
/// the finish chunk. The generation runs on its own task, so a client that
/// stops reading stops it.
pub fn tool_sse_response(
    generation: Generation,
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
            evidence: None,
            connections_not_offered: None,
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
        let mut answer = ToolAnswerStream::new(generation, plan, "call_");
        let mut call_count = 0;
        loop {
            let piece = match answer.next_for(&tx).await {
                Some(Ok(Some(piece))) => piece,
                Some(Ok(None)) => break,
                Some(Err(error)) => {
                    // The stream ends without `[DONE]`, which tells the client
                    // the answer did not complete; the cause is logged once.
                    tracing::error!(%error, "a tool answer did not complete");
                    return;
                }
                None => return,
            };
            let delta = match piece {
                ToolAnswerPiece::Reasoning(reasoning) => Delta {
                    reasoning_content: Some(reasoning),
                    ..Delta::default()
                },
                ToolAnswerPiece::Text(text) => Delta {
                    content: Some(text),
                    ..Delta::default()
                },
                ToolAnswerPiece::Call(call) => {
                    let index = call_count;
                    call_count += 1;
                    Delta {
                        tool_calls: Some(vec![ToolCallDelta {
                            index,
                            id: call.id,
                            kind: call.kind,
                            function: call.function,
                        }]),
                        ..Delta::default()
                    }
                }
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
        if !send(chunk(
            vec![ChunkChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(answer.finish_reason()),
            }],
            Some(answer.generation().usage()),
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
            evidence: None,
            connections_not_offered: None,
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
        while let Some(piece) = generation.next_piece_for(&tx).await {
            let delta = match piece {
                AnswerPiece::Answer(text) | AnswerPiece::HeldAnswer(text) => Delta {
                    content: Some(text),
                    ..Delta::default()
                },
                // Only a request with tools in effect gets calls.
                AnswerPiece::ToolCall(_) => continue,
                AnswerPiece::Reasoning(text) | AnswerPiece::HeldReasoning(text) => Delta {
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
        let last = chunk(
            vec![ChunkChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(generation.finish_reason()),
            }],
            Some(generation.usage()),
        );
        if !send(ChatCompletionChunk {
            evidence: generation.evidence(),
            connections_not_offered: generation.connections_not_offered(),
            ..last
        }) {
            return;
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// A generation whose runtime has not ended it: the sender is the runtime's
/// side, kept by the caller.
#[cfg(test)]
pub(super) async fn generation_still_writing(
    outputs: Vec<anet_explain::llm::WriteOutput>,
    reads_tool_calls: bool,
    stops: Vec<String>,
) -> (
    Generation,
    tokio::sync::mpsc::UnboundedSender<anet_explain::llm::WriteOutput>,
) {
    use anet_explain::chat::{Completion, CompletionStart, TokenStreamAsync};
    let (started, started_receiver) = tokio::sync::oneshot::channel();
    started
        .send(Ok(CompletionStart {
            prompt_tokens: 3,
            cached_tokens: 0,
            reads_tool_calls,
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
        Box::new(|_| {}),
        Box::new(|| {}),
    );
    let generation = Generation::start(handle, "model", stops, 16u32)
        .await
        .unwrap();
    (generation, tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_explain::chat::{Completion, CompletionStart, TokenStreamAsync};
    use anet_explain::errors::Refusal;
    use anet_explain::llm::WriteOutput;
    use std::sync::{Arc, Mutex};

    async fn generation_of(outputs: Vec<WriteOutput>) -> Generation {
        generation_still_writing(outputs, false, Vec::new()).await.0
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

    type Ends = Arc<Mutex<Vec<EarlyEnd>>>;

    /// A handle that records how it is ended early, and what feeds it.
    fn recorded_handle(
        outputs: Vec<WriteOutput>,
    ) -> (
        CompletionHandle,
        tokio::sync::oneshot::Sender<Result<CompletionStart, anet_explain::errors::RequestError>>,
        tokio::sync::mpsc::UnboundedSender<WriteOutput>,
        Ends,
    ) {
        let (started, started_receiver) = tokio::sync::oneshot::channel();
        let (tokens, token_receiver) = tokio::sync::mpsc::unbounded_channel();
        for output in outputs {
            tokens.send(output).unwrap();
        }
        let ends = Ends::default();
        let recorded = Arc::clone(&ends);
        let handle = CompletionHandle::new(
            Completion {
                started: started_receiver,
                stream: TokenStreamAsync::new(token_receiver),
            },
            Box::new(move |why| recorded.lock().unwrap().push(why)),
            Box::new(|| {}),
        );
        (handle, started, tokens, ends)
    }

    async fn recorded_generation(
        outputs: Vec<WriteOutput>,
        stops: Vec<String>,
    ) -> (
        Generation,
        tokio::sync::mpsc::UnboundedSender<WriteOutput>,
        Ends,
    ) {
        let (handle, started, tokens, ends) = recorded_handle(outputs);
        started
            .send(Ok(CompletionStart {
                prompt_tokens: 3,
                cached_tokens: 0,
                reads_tool_calls: false,
            }))
            .unwrap();
        let generation = Generation::start(handle, "model", stops, 16u32)
            .await
            .unwrap();
        (generation, tokens, ends)
    }

    /// specs/0172, FIM-25: a caller that leaves while its request waits or
    /// its prompt is read drops what waits for the answer's start.
    #[tokio::test]
    async fn a_generation_dropped_before_its_answer_starts_is_abandoned() {
        let (handle, _started, _tokens, ends) = recorded_handle(Vec::new());
        let starting = Generation::start(handle, "model", Vec::new(), 1u32);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), starting)
                .await
                .is_err()
        );
        assert_eq!(*ends.lock().unwrap(), [EarlyEnd::Abandoned]);
    }

    /// specs/0172, FIM-25: the client leaves while nothing is sent to it.
    #[tokio::test]
    async fn a_client_that_leaves_between_two_tokens_abandons_the_generation_once() {
        let (mut generation, _tokens, ends) = recorded_generation(Vec::new(), Vec::new()).await;
        let (client, client_receiver) = tokio::sync::mpsc::unbounded_channel::<()>();
        drop(client_receiver);

        assert!(generation.next_piece_for(&client).await.is_none());
        drop(generation);

        assert_eq!(*ends.lock().unwrap(), [EarlyEnd::Abandoned]);
    }

    /// specs/0172, FIM-27.
    #[tokio::test]
    async fn an_answer_that_reaches_a_stop_string_ends_as_complete() {
        let (mut generation, _tokens, ends) = recorded_generation(
            vec![WriteOutput::Token("whole END more".to_string())],
            vec!["END".to_string()],
        )
        .await;

        while generation.next_text().await.is_some() {}
        drop(generation);

        assert_eq!(*ends.lock().unwrap(), [EarlyEnd::AnswerComplete]);
    }

    #[tokio::test]
    async fn an_answer_the_model_ended_is_not_ended_again() {
        let (mut generation, _tokens, ends) =
            recorded_generation(vec![WriteOutput::Done(String::new())], Vec::new()).await;

        while generation.next_text().await.is_some() {}
        drop(generation);

        assert!(ends.lock().unwrap().is_empty());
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
}
