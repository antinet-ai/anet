//! The rounds of an answer: what the model wrote, the calls it made, their results, and the
//! prompt of the next round, within the bounds of CNX-11.

use super::evidence::Evidence;
use super::offer::{FIND_TOOLS, ToolOffer};
use crate::connections::{Connections, ReadFailure};
use crate::engine::{CompletionHandle, CompletionOptions, Conversation, Engine};
use crate::errors::ServeError;
use anet_connections::{CallError, CallLimits, CallResult, StopSignal};
use anet_explain::errors::Refusal;
use anet_explain::tool_conversation::{ToolCall, ToolChoice, ToolConversation};
use anet_trust::{Session, Sha256Digest};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MOST_ROUNDS_OF_CALLS: u32 = 8;
const TIME_FOR_ONE_CALL: Duration = Duration::from_secs(30);
const TIME_FOR_ALL_CALLS: Duration = Duration::from_secs(120);
const MOST_RESULT_BYTES: usize = 16 * 1024;
/// A result smaller than this says too little to be worth a call.
const LEAST_RESULT_BYTES: usize = 256;
/// What a prompt with tools must leave free, beside the answer's reserve,
/// for a call and its result.
const LEAST_ROOM_TOKENS: u32 = 512;
/// A first guess at how much text fits into a token. The prompt is counted
/// after every result, and a result that turns out too long is read again
/// with a smaller limit.
const BYTES_IN_A_TOKEN: usize = 3;
/// The part of the context kept for the answer where `max_tokens` asks for
/// more than that.
const ANSWER_PART_OF_CONTEXT: u32 = 4;

const NOT_RUN_YET: &str = "This call has not run yet.";
const NO_MORE_CALLS: &str = "[No more calls can be made for this question. Answer from the \
                             results above, and say what they leave open.]";

/// What the model wrote in the round that ended with calls.
pub struct WrittenRound {
    pub text: String,
    pub reasoning: Option<String>,
}

/// Why a call was not run. The model reads the message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
enum NotRun {
    #[error("There is no tool of that name.")]
    UnknownTool,
    #[error("Too many calls were made at once, so this one was not run. Make it again on its own.")]
    TooManyAtOnce,
    #[error("The call was not run: there is no room left for its result.")]
    NoRoom,
    #[error("The call was not run: the time for calls has run out.")]
    NoTime,
    #[error("The tool needs its words as a text.")]
    NoWords,
}

const REFUSED_TEXT: &str =
    "The result cannot be shown: it holds characters that only the engine may write.";

/// An answer that may read the site's connections. Dropping it stops a call
/// that is still running.
pub struct ConnectedAnswer {
    /// Away while a round's calls run on a thread that may block.
    rounds: Option<Box<Rounds>>,
    stop: StopSignal,
}

struct Rounds {
    engine: Arc<dyn Engine>,
    connections: Arc<Connections>,
    session: Session,
    model: String,
    conversation: Conversation,
    options: CompletionOptions,
    offer: ToolOffer,
    most_calls_in_a_round: usize,
    /// The most tokens a prompt may have and leave the answer its reserve.
    most_prompt_tokens: u32,
    /// The calls the round now being written has made.
    calls: Vec<ToolCall>,
    finished_rounds: u32,
    time_left: Duration,
    may_call: bool,
    evidence: Vec<Evidence>,
}

/// What an answer from connections needs from its request.
pub struct ConnectedRequest {
    pub engine: Arc<dyn Engine>,
    pub connections: Arc<Connections>,
    pub session: Session,
    pub model: String,
    /// The conversation with its messages as a chat template reads them.
    pub conversation: Conversation,
    pub options: CompletionOptions,
    pub context_tokens: u32,
    pub most_offered_tools: usize,
    pub most_calls_in_a_round: usize,
}

impl ConnectedAnswer {
    /// The answer's first round, or `None` where the caller may use no
    /// connection or the context has no room for their tools (CNX-2).
    /// Blocking: the engine counts the prompt.
    pub fn offer(request: ConnectedRequest) -> Result<Option<Self>, ServeError> {
        let sources = request.connections.usable(&request.session)?;
        let offer = ToolOffer::new(
            &sources,
            first_question(&request.conversation),
            request.most_offered_tools,
        );
        if offer.is_empty() {
            return Ok(None);
        }
        let answer_reserve = request
            .options
            .max_tokens
            .get()
            .min(request.context_tokens / ANSWER_PART_OF_CONTEXT);
        let mut rounds = Rounds {
            engine: request.engine,
            connections: request.connections,
            session: request.session,
            model: request.model,
            conversation: request.conversation,
            options: request.options,
            offer,
            most_calls_in_a_round: request.most_calls_in_a_round,
            most_prompt_tokens: request.context_tokens.saturating_sub(answer_reserve),
            calls: Vec::new(),
            finished_rounds: 0,
            time_left: TIME_FOR_ALL_CALLS,
            may_call: true,
            evidence: Vec::new(),
        };
        rounds.put_offer_in_prompt()?;
        let prompt_tokens = match rounds.prompt_tokens() {
            Ok(tokens) => tokens,
            // The request is answered as it came, and refused there where
            // its own text is the reason.
            Err(ServeError::Refused(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        if prompt_tokens.saturating_add(LEAST_ROOM_TOKENS) > rounds.most_prompt_tokens {
            return Ok(None);
        }
        Ok(Some(Self {
            rounds: Some(Box::new(rounds)),
            stop: StopSignal::after(TIME_FOR_ALL_CALLS),
        }))
    }

    /// The conversation of the first round.
    pub fn conversation(&self) -> Option<Conversation> {
        self.rounds
            .as_ref()
            .map(|rounds| rounds.conversation.clone())
    }

    /// The model that answers; empty only while a round's calls run.
    pub fn model(&self) -> &str {
        self.rounds.as_ref().map_or("", |rounds| &rounds.model)
    }

    pub fn note_call(&mut self, call: ToolCall) {
        if let Some(rounds) = &mut self.rounds {
            rounds.calls.push(call);
        }
    }

    /// Whether the round that ended made calls.
    pub fn has_calls(&self) -> bool {
        self.rounds
            .as_ref()
            .is_some_and(|rounds| !rounds.calls.is_empty())
    }

    /// Whether the round that ended was one that may make calls. A format
    /// that does not start a call with one token cannot be held to it.
    pub fn may_call(&self) -> bool {
        self.rounds.as_ref().is_some_and(|rounds| rounds.may_call)
    }

    pub fn evidence(&self) -> &[Evidence] {
        self.rounds
            .as_ref()
            .map_or(&[], |rounds| rounds.evidence.as_slice())
    }

    /// Runs the calls of the round that ended and starts the next one.
    pub async fn next_round(
        &mut self,
        written: WrittenRound,
    ) -> Result<CompletionHandle, ServeError> {
        let mut rounds = self
            .rounds
            .take()
            .ok_or_else(|| ServeError::Engine("the answer's rounds are gone".to_string()))?;
        let stop = self.stop.clone();
        let (rounds, answered) = tokio::task::spawn_blocking(move || {
            let answered = rounds.answer_calls(written, &stop);
            (rounds, answered)
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the calls' task failed: {error}")))?;
        let rounds = self.rounds.insert(rounds);
        answered?;
        rounds.engine.complete(
            &rounds.session,
            &rounds.model,
            rounds.conversation.clone(),
            rounds.options.clone(),
        )
    }
}

impl Drop for ConnectedAnswer {
    fn drop(&mut self) {
        self.stop.stop();
    }
}

impl Rounds {
    fn tools_in_prompt(&mut self) -> Result<&mut ToolConversation, ServeError> {
        self.conversation.tools.as_mut().ok_or_else(|| {
            ServeError::Engine("the conversation is not kept as a template reads it".to_string())
        })
    }

    fn put_offer_in_prompt(&mut self) -> Result<(), ServeError> {
        let tools = self.offer.definitions();
        let choice = if self.may_call {
            ToolChoice::Auto
        } else {
            ToolChoice::NoCall
        };
        let several_calls = self.most_calls_in_a_round > 1;
        let prompt = self.tools_in_prompt()?;
        prompt.tools = tools;
        prompt.choice = choice;
        prompt.several_calls = several_calls;
        Ok(())
    }

    fn prompt_tokens(&self) -> Result<u32, ServeError> {
        self.engine.count(
            &self.session,
            &self.model,
            self.conversation.clone(),
            self.options.clone(),
        )
    }

    /// Puts the round and the results of its calls into the prompt.
    fn answer_calls(&mut self, written: WrittenRound, stop: &StopSignal) -> Result<(), ServeError> {
        let calls = std::mem::take(&mut self.calls);
        let round = self.finished_rounds;
        let ids: Vec<String> = (0..calls.len())
            .map(|position| call_id(round, position))
            .collect();
        let messages = &mut self.tools_in_prompt()?.messages;
        messages.push(written_message(written, &calls, &ids));
        // Every call has a result from the start, since some templates
        // refuse a conversation in which one has none.
        let first_result = messages.len();
        for (call, id) in calls.iter().zip(&ids) {
            messages.push(result_message(call, id, NOT_RUN_YET, false));
        }
        let mut prompt_tokens = self.prompt_tokens().map_err(|error| match error {
            // Nothing the caller sent is new here, so it is not the caller's
            // text that is refused.
            ServeError::Refused(refusal) => ServeError::Engine(format!(
                "the model's own call cannot be put into its prompt: {refusal}"
            )),
            other => other,
        })?;
        for (position, call) in calls.iter().enumerate() {
            let asked = AskedCall {
                call,
                id: &ids[position],
                message: first_result + position,
                calls_left: calls.len() - position,
            };
            let not_run = if position >= self.most_calls_in_a_round {
                Some(NotRun::TooManyAtOnce)
            } else if call.name == FIND_TOOLS {
                self.find_tools(&asked)?
            } else {
                self.read_connection(&asked, prompt_tokens, stop)?
            };
            if let Some(not_run) = not_run {
                if matches!(not_run, NotRun::NoRoom | NotRun::NoTime) {
                    self.may_call = false;
                }
                self.set_result(&asked, &not_run.to_string(), true)?;
            }
            prompt_tokens = self.prompt_tokens()?;
        }
        self.finished_rounds += 1;
        if self.finished_rounds >= MOST_ROUNDS_OF_CALLS
            || self.time_left.is_zero()
            || prompt_tokens.saturating_add(LEAST_ROOM_TOKENS) > self.most_prompt_tokens
        {
            self.may_call = false;
        }
        if !self.may_call {
            self.say_that_no_call_is_left()?;
        }
        self.put_offer_in_prompt()
    }

    fn find_tools(&mut self, asked: &AskedCall<'_>) -> Result<Option<NotRun>, ServeError> {
        let Some(words) = asked.call.arguments["words"].as_str() else {
            return Ok(Some(NotRun::NoWords));
        };
        let found = self.offer.find_tools(words);
        self.put_offer_in_prompt()?;
        self.set_result(asked, &found, false)?;
        Ok(None)
    }

    /// Runs one call and puts its result into the prompt, read again with a
    /// smaller limit while the prompt has no room for it.
    fn read_connection(
        &mut self,
        asked: &AskedCall<'_>,
        prompt_tokens: u32,
        stop: &StopSignal,
    ) -> Result<Option<NotRun>, ServeError> {
        let Some(tool) = self.offer.take_up(&asked.call.name) else {
            return Ok(Some(NotRun::UnknownTool));
        };
        let room = self.most_prompt_tokens.saturating_sub(prompt_tokens) as usize;
        let mut most_bytes = (room / asked.calls_left * BYTES_IN_A_TOKEN).min(MOST_RESULT_BYTES);
        let mut last_read = None;
        loop {
            if most_bytes < LEAST_RESULT_BYTES || self.time_left.is_zero() {
                let not_run = if self.time_left.is_zero() {
                    NotRun::NoTime
                } else {
                    NotRun::NoRoom
                };
                // A call that ran is evidence even where the model could not
                // be given what it read.
                self.evidence
                    .extend(last_read.map(|_: CallResult| Evidence {
                        connection: tool.connection.clone(),
                        tool: tool.tool.to_string(),
                        arguments: asked.call.arguments.clone(),
                        sources: Vec::new(),
                        result_sha256: Sha256Digest::of_bytes(not_run.to_string().as_bytes()),
                        was_cut: true,
                        error: Some(not_run.to_string()),
                    }));
                return Ok(Some(not_run));
            }
            let limits = CallLimits {
                max_result_bytes: most_bytes,
                stop: stop.within(TIME_FOR_ONE_CALL.min(self.time_left)),
            };
            let started = Instant::now();
            let read = self.connections.read(
                &self.session,
                &tool.connection,
                tool.tool,
                &asked.call.arguments,
                &limits,
            )?;
            self.time_left = self.time_left.saturating_sub(started.elapsed());
            if matches!(read, Err(ReadFailure::Call(CallError::Stopped))) {
                return Err(ServeError::Engine(
                    "the caller left while a call ran".to_string(),
                ));
            }
            let (text, failed) = match &read {
                Ok(result) => (result.text.clone(), false),
                Err(failure) => (format!("The call failed: {failure}"), true),
            };
            self.set_result(asked, &text, failed)?;
            let fits = match self.prompt_tokens() {
                Ok(tokens) => tokens <= self.most_prompt_tokens,
                Err(ServeError::Refused(
                    Refusal::ControlTokenInContent
                    | Refusal::ToolMarkerInToolText
                    | Refusal::MediaMarkerInContent,
                )) => {
                    self.set_result(asked, REFUSED_TEXT, true)?;
                    self.note_evidence(&tool.connection, tool.tool, asked, REFUSED_TEXT, None);
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
            if fits || failed {
                self.note_evidence(&tool.connection, tool.tool, asked, &text, read.ok());
                return Ok(None);
            }
            most_bytes /= 2;
            last_read = read.ok();
        }
    }

    /// `result` is what the call gave; without one, `text` says why.
    fn note_evidence(
        &mut self,
        connection: &str,
        tool: &str,
        asked: &AskedCall<'_>,
        text: &str,
        result: Option<CallResult>,
    ) {
        let error = result.is_none().then(|| text.to_string());
        let (sources, was_cut) = result
            .map(|result| (result.sources, result.was_cut))
            .unwrap_or_default();
        self.evidence.push(Evidence {
            connection: connection.to_string(),
            tool: tool.to_string(),
            arguments: asked.call.arguments.clone(),
            sources,
            result_sha256: Sha256Digest::of_bytes(text.as_bytes()),
            was_cut,
            error,
        });
    }

    fn set_result(
        &mut self,
        asked: &AskedCall<'_>,
        text: &str,
        failed: bool,
    ) -> Result<(), ServeError> {
        self.tools_in_prompt()?.messages[asked.message] =
            result_message(asked.call, asked.id, text, failed);
        Ok(())
    }

    /// Asks the model for its answer below the last result, so that the
    /// prompt before it stays as the engine has already read it.
    fn say_that_no_call_is_left(&mut self) -> Result<(), ServeError> {
        if let Some(result) = self.tools_in_prompt()?.messages.last_mut()
            && let Some(text) = result["content"].as_str()
        {
            result["content"] = Value::String(format!("{text}\n{NO_MORE_CALLS}"));
        }
        Ok(())
    }
}

/// A call and the place of its result in the prompt.
struct AskedCall<'round> {
    call: &'round ToolCall,
    id: &'round str,
    message: usize,
    /// This call and those of the round that follow it, which share the room.
    calls_left: usize,
}

/// Nine letters and digits, the one shape of an id that every template takes.
fn call_id(round: u32, position: usize) -> String {
    format!("call{round:02}{position:03}")
}

fn first_question(conversation: &Conversation) -> &str {
    conversation
        .tools
        .iter()
        .flat_map(|tools| &tools.messages)
        .find(|message| message["role"] == "user")
        .and_then(|message| message["content"].as_str())
        .unwrap_or(&conversation.user_message)
}

fn written_message(written: WrittenRound, calls: &[ToolCall], ids: &[String]) -> Value {
    let calls: Vec<Value> = calls
        .iter()
        .zip(ids)
        .map(|(call, id)| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": call.name, "arguments": call.arguments }
            })
        })
        .collect();
    let text = (!written.text.is_empty()).then_some(written.text);
    let mut message = json!({ "role": "assistant", "content": text, "tool_calls": calls });
    if let Some(reasoning) = written.reasoning {
        message["reasoning_content"] = Value::String(reasoning);
    }
    message
}

fn result_message(call: &ToolCall, id: &str, text: &str, failed: bool) -> Value {
    let mut message = json!({
        "role": "tool",
        "tool_call_id": id,
        "name": call.name,
        "content": text
    });
    if failed {
        message["is_error"] = Value::Bool(true);
    }
    message
}
