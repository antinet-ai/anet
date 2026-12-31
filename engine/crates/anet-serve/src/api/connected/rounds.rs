//! The rounds of an answer: what the model wrote, the calls it made, their results, and the
//! prompt of the next round, within the bounds of CNX-11.

use super::evidence::Evidence;
use super::fitting::{LEAST_ROOM_TOKENS, PromptVerdict};
use super::not_offered::{NotOffered, WhyNotOffered};
use super::offer::{FIND_TOOLS, ToolOffer, WITHOUT_TABLE_TOOL};
use super::tables::{LEAST_ANSWER_TOKENS_FOR_A_QUERY, OfferedTables, most_description_bytes};
use crate::answer_drafts::AnswerDrafts;
use crate::connections::{Connections, UsableTools};
use crate::engine::{CompletionHandle, CompletionOptions, Conversation, Engine};
use crate::errors::ServeError;
use anet_connections::{FoundTables, ProgramDeaths, QUERY_TABLE_TOOL, StopSignal};
use anet_explain::tool_conversation::ToolCall;
use anet_trust::Session;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

const MOST_ROUNDS_OF_CALLS: u32 = 16;
const TIME_FOR_ALL_CALLS: Duration = Duration::from_secs(300);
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
pub(super) enum NotRun {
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
    #[error("The tools that match these words do not fit into this conversation.")]
    FoundToolsDoNotFit,
    #[error("This tool is for the first call only. Answer the request now.")]
    OnlyFirst,
    #[error(
        "This statement failed before, so it was not run again. Send a different one, or say \
         what cannot be answered."
    )]
    FailedBefore,
}

/// An answer that may read the site's connections. Dropping it stops a call
/// that is still running.
pub struct ConnectedAnswer {
    /// Away while a round's calls run on a thread that may block.
    rounds: Option<Box<Rounds>>,
    stop: StopSignal,
}

pub(super) struct Rounds {
    pub(super) engine: Arc<dyn Engine>,
    pub(super) connections: Arc<Connections>,
    pub(super) session: Session,
    pub(super) model: String,
    pub(super) conversation: Conversation,
    pub(super) options: CompletionOptions,
    pub(super) offer: ToolOffer,
    pub(super) tables: Option<OfferedTables>,
    pub(super) most_calls_in_a_round: usize,
    /// The most tokens a prompt may have and leave the answer its reserve.
    pub(super) most_prompt_tokens: u32,
    /// The calls the round now being written has made.
    pub(super) calls: Vec<ToolCall>,
    pub(super) finished_rounds: u32,
    pub(super) time_left: Duration,
    pub(super) may_call: bool,
    pub(super) program_deaths: ProgramDeaths,
    pub(super) evidence: Vec<Evidence>,
    /// The changes the answer prepares (specs/0177, CHG-7).
    pub(super) drafts: AnswerDrafts,
}

/// What a request is answered from beside its text.
#[derive(Default)]
pub struct Offered {
    /// The answer's first round, where the model is offered a connection or
    /// a table.
    pub answer: Option<ConnectedAnswer>,
    /// The connections the caller may use that the model is not offered
    /// (specs/0201, WIC-4).
    pub not_offered: Vec<NotOffered>,
}

/// What an answer from connections needs from its request.
pub struct ConnectedRequest {
    pub engine: Arc<dyn Engine>,
    pub connections: Arc<Connections>,
    /// Whether the caller may use one of the connections.
    pub reads_connections: bool,
    /// What the request says that may hold a table (specs/0186).
    pub texts: Vec<String>,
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
    /// The answer's first round, or none where there is neither a connection
    /// the caller may use nor a table, or no room for their tools (CNX-2).
    /// Blocking: the engine counts the prompt.
    pub fn offer(mut request: ConnectedRequest) -> Result<Offered, ServeError> {
        if request.options.max_tokens.get() < LEAST_ANSWER_TOKENS_FOR_A_QUERY {
            request.texts.clear();
        }
        let UsableTools { tools, drafts } = if request.reads_connections {
            request.connections.usable(&request.session)?
        } else {
            UsableTools::default()
        };
        let question = first_question(&request.conversation).to_string();
        let offer = ToolOffer::new(&tools, &question, request.most_offered_tools);
        if offer.is_empty() && request.texts.is_empty() {
            return Ok(Offered::default());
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
            offer: ToolOffer::default(),
            tables: None,
            most_calls_in_a_round: request.most_calls_in_a_round,
            most_prompt_tokens: request.context_tokens.saturating_sub(answer_reserve),
            calls: Vec::new(),
            finished_rounds: 0,
            time_left: TIME_FOR_ALL_CALLS,
            may_call: true,
            program_deaths: ProgramDeaths::default(),
            evidence: Vec::new(),
            drafts,
        };
        match rounds.prompt_verdict() {
            Ok(PromptVerdict::Fits) => {}
            // The conversation alone leaves no room for a call and its result.
            Ok(PromptVerdict::NoRoom) => {
                let with_tools = tools
                    .into_iter()
                    .filter(|(_, its_tools)| !its_tools.is_empty())
                    .map(|(connection, _)| connection);
                return Ok(Offered {
                    answer: None,
                    not_offered: NotOffered::each(with_tools, WhyNotOffered::NoRoom),
                });
            }
            // The request cannot be answered with no connection either, so the connections
            // are not the reason, and the answer without them says what is.
            Ok(PromptVerdict::NotTaken) | Err(_) => return Ok(Offered::default()),
        }
        // After the count, so that no more text is searched than the model can read.
        let tables = FoundTables::in_texts(request.texts.iter().map(String::as_str));
        if offer.is_empty() && tables.is_empty() {
            return Ok(Offered::default());
        }
        if !tables.is_empty() {
            rounds.offer_tables(tables, most_description_bytes(request.context_tokens))?;
        }
        let not_offered = rounds.offer_what_fits(tools, &question, request.most_offered_tools)?;
        if rounds.tables.is_some() {
            rounds.hold_first_call()?;
        } else if rounds.offer.is_empty() {
            return Ok(Offered {
                answer: None,
                not_offered,
            });
        }
        let answer = Self {
            rounds: Some(Box::new(rounds)),
            stop: StopSignal::after(TIME_FOR_ALL_CALLS),
        };
        Ok(Offered {
            answer: Some(answer),
            not_offered,
        })
    }

    /// The conversation of the first round.
    pub fn conversation(&self) -> Option<Conversation> {
        self.rounds
            .as_ref()
            .map(|rounds| rounds.conversation.clone())
    }

    /// The conversation of a first round that is not held to a call, or `None`
    /// where it never was. For a model whose runtime cannot be held to one.
    pub fn let_go_of_the_first_call(&mut self) -> Result<Option<Conversation>, ServeError> {
        let Some(rounds) = &mut self.rounds else {
            return Ok(None);
        };
        if !rounds.is_held_to_a_call() {
            return Ok(None);
        }
        rounds.set_first_call_held(false)?;
        Ok(Some(rounds.conversation.clone()))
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

    /// Ends the answer: keeps what it prepared where it ended well, and gives
    /// the engine's own last lines, once.
    pub async fn close(&mut self, ended_well: bool) -> Result<Option<String>, ServeError> {
        let Some(mut rounds) = self.rounds.take() else {
            return Ok(None);
        };
        // Calls that came too late to be run asked for a change all the same.
        for call in std::mem::take(&mut rounds.calls) {
            rounds.note_if_asked_to_change(&call);
        }
        if !ended_well {
            rounds.drafts.drop_all();
        }
        if !rounds.drafts.asked_to_change() {
            self.rounds = Some(rounds);
            return Ok(None);
        }
        let stop = self.stop.clone();
        let (rounds, lines) = tokio::task::spawn_blocking(move || {
            let lines = rounds.keep_changes(&stop);
            (rounds, lines)
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the changes' task failed: {error}")))?;
        self.rounds = Some(rounds);
        lines.map(Some)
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
        let has_query = calls.iter().any(|call| call.name == QUERY_TABLE_TOOL);
        for (position, call) in calls.iter().enumerate() {
            let asked = AskedCall {
                call,
                id: &ids[position],
                message: first_result + position,
                calls_left: calls.len() - position,
            };
            self.note_if_asked_to_change(call);
            let not_run = if position >= self.most_calls_in_a_round {
                Some(NotRun::TooManyAtOnce)
            } else if call.name == FIND_TOOLS {
                self.find_tools(&asked)?
            } else if call.name == WITHOUT_TABLE_TOOL {
                self.answer_without_table(&asked, has_query)?
            } else {
                self.call_connection(&asked, prompt_tokens, stop)?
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
        let earlier = self.offer.clone();
        let found = self.offer.find_tools(words);
        self.put_offer_in_prompt()?;
        self.set_result(asked, &found, false)?;
        if self.prompt_verdict()? == PromptVerdict::Fits {
            return Ok(None);
        }
        self.offer = earlier;
        self.put_offer_in_prompt()?;
        Ok(Some(NotRun::FoundToolsDoNotFit))
    }

    pub(super) fn set_result(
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
pub(super) struct AskedCall<'round> {
    pub(super) call: &'round ToolCall,
    id: &'round str,
    message: usize,
    /// This call and those of the round that follow it, which share the room.
    pub(super) calls_left: usize,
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
