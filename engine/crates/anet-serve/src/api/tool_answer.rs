//! An answer to a request with tools in effect, as pieces every route delivers the same way:
//! reasoning, text and whole calls.
//!
//! A model with a tool format of its own hands the pieces over as it writes them (specs/0170,
//! TCL-4 and TCL-5). Any other answers with one JSON object, which is only readable whole
//! (specs/0023, VEN-16), so its pieces come once the answer has ended.

use super::stream::{FinishReason, Generation, random_id};
use super::tools::{ToolAnswer, ToolMode, ToolPlan, check_call, parse_tool_answer};
use super::types::{FunctionCallObject, ToolCallObject};
use crate::errors::ServeError;
use anet_explain::chat::AnswerPiece;
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Debug)]
pub enum ToolAnswerPiece {
    Reasoning(String),
    Text(String),
    Call(ToolCallObject),
}

/// A finished tool answer (VEN-16): the reply text, the calls with their
/// identifiers, or the raw text of an answer the cap cut.
pub struct ToolOutcome {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCallObject>,
    pub finish_reason: FinishReason,
}

pub struct ToolAnswerStream {
    generation: Generation,
    plan: ToolPlan,
    /// Names the calls: `call_` on most routes, `toolu_` on the Messages route.
    id_prefix: &'static str,
    ready: VecDeque<ToolAnswerPiece>,
    call_count: u32,
    /// The answer was closed after the last call the request allows
    /// (specs/0180, CAR-9).
    is_closed: bool,
    /// How an answer in the engine's own JSON format ended, once it is read.
    json_answer_ended: Option<FinishReason>,
}

impl ToolAnswerStream {
    pub fn new(generation: Generation, plan: ToolPlan, id_prefix: &'static str) -> Self {
        let generation = match plan.mode {
            ToolMode::Auto => generation,
            ToolMode::Required | ToolMode::Named(_) => generation.stopping_only_text(),
        };
        Self {
            generation,
            plan,
            id_prefix,
            ready: VecDeque::new(),
            call_count: 0,
            is_closed: false,
            json_answer_ended: None,
        }
    }

    pub fn generation(&self) -> &Generation {
        &self.generation
    }

    /// Why the answer ended; read once [`Self::next`] has returned `None`.
    pub fn finish_reason(&self) -> FinishReason {
        if let Some(reason) = self.json_answer_ended {
            return reason;
        }
        match self.generation.finish_reason() {
            FinishReason::Length => FinishReason::Length,
            _ if self.call_count > 0 => FinishReason::ToolCalls,
            reason => reason,
        }
    }

    /// The next piece, or `None` once the answer has ended. An error ends
    /// the answer.
    pub async fn next(&mut self) -> Result<Option<ToolAnswerPiece>, ServeError> {
        let next = if self.generation.reads_tool_calls() {
            self.next_as_written().await
        } else {
            self.next_of_json_answer().await
        };
        if next.is_err() {
            self.generation.stop();
        }
        next
    }

    /// As [`Self::next`], for a streamed answer whose client is the receiver
    /// of `client`. A client can leave while nothing is sent to it, so its
    /// leaving is watched here: the generation is stopped and `None`
    /// returned once it has left (specs/0144, LCF-19).
    pub async fn next_for<T>(
        &mut self,
        client: &tokio::sync::mpsc::UnboundedSender<T>,
    ) -> Option<Result<Option<ToolAnswerPiece>, ServeError>> {
        let next = tokio::select! {
            next = self.next() => Some(next),
            () = client.closed() => None,
        };
        if next.is_none() {
            self.generation.stop();
        }
        next
    }

    /// The whole answer, for a route that does not stream.
    pub async fn collect(&mut self) -> Result<ToolOutcome, ServeError> {
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        while let Some(piece) = self.next().await? {
            match piece {
                // The generation keeps the reasoning whole.
                ToolAnswerPiece::Reasoning(_) => {}
                ToolAnswerPiece::Text(piece) => text.push_str(&piece),
                ToolAnswerPiece::Call(call) => tool_calls.push(call),
            }
        }
        Ok(ToolOutcome {
            content: (!text.is_empty() || tool_calls.is_empty()).then_some(text),
            tool_calls,
            finish_reason: self.finish_reason(),
        })
    }

    async fn next_as_written(&mut self) -> Result<Option<ToolAnswerPiece>, ServeError> {
        if self.call_count >= self.plan.max_own_format_calls {
            if !self.is_closed {
                self.generation.close_as_complete().await;
                self.is_closed = true;
            }
            return Ok(None);
        }
        match self.generation.next_piece().await {
            Some(AnswerPiece::Reasoning(text) | AnswerPiece::HeldReasoning(text)) => {
                Ok(Some(ToolAnswerPiece::Reasoning(text)))
            }
            Some(AnswerPiece::Answer(text) | AnswerPiece::HeldAnswer(text)) => {
                Ok(Some(ToolAnswerPiece::Text(text)))
            }
            Some(AnswerPiece::ToolCall(call)) => {
                check_call(&self.plan, &call.name, &call.arguments)?;
                let call = self.named(call.name, &call.arguments)?;
                Ok(Some(ToolAnswerPiece::Call(call)))
            }
            None => {
                if let Some(error) = self.generation.failure() {
                    return Err(error);
                }
                if self.plan.mode != ToolMode::Auto && self.finish_reason() == FinishReason::Stop {
                    return Err(ServeError::Engine(
                        "the answer ended without the tool call it had to make".to_string(),
                    ));
                }
                Ok(None)
            }
        }
    }

    async fn next_of_json_answer(&mut self) -> Result<Option<ToolAnswerPiece>, ServeError> {
        if self.json_answer_ended.is_none() {
            let ended = self.read_json_answer().await?;
            self.json_answer_ended = Some(ended);
        }
        Ok(self.ready.pop_front())
    }

    /// Collects the whole answer and makes its pieces ready.
    async fn read_json_answer(&mut self) -> Result<FinishReason, ServeError> {
        // A stop string applies to the reply, and the reply is a string inside
        // the answer's JSON: matched against the JSON as it is generated, a stop
        // string such as `}` cuts the JSON itself and the answer cannot be read
        // (specs/0120, LCS-37). The answer is collected whole and the stop
        // strings are applied to the reply once it is parsed.
        let stops = self.generation.take_stops();
        let mut text = String::new();
        while let Some(piece) = self.generation.next_text().await {
            text.push_str(&piece);
        }
        if let Some(error) = self.generation.failure() {
            return Err(error);
        }
        if let Some(reasoning) = self.generation.reasoning() {
            self.ready.push_back(ToolAnswerPiece::Reasoning(reasoning));
        }
        if self.generation.finish_reason() == FinishReason::Length {
            self.ready.push_back(ToolAnswerPiece::Text(text));
            return Ok(FinishReason::Length);
        }
        match parse_tool_answer(&text, &self.plan)? {
            ToolAnswer::Response(content) => {
                let content = cut_at_first_stop(content, &stops);
                self.ready.push_back(ToolAnswerPiece::Text(content));
                Ok(FinishReason::Stop)
            }
            ToolAnswer::Calls(calls) => {
                for call in calls {
                    let call = self.named(call.name, &call.arguments)?;
                    self.ready.push_back(ToolAnswerPiece::Call(call));
                }
                Ok(FinishReason::ToolCalls)
            }
        }
    }

    fn named(&mut self, name: String, arguments: &Value) -> Result<ToolCallObject, ServeError> {
        self.call_count += 1;
        Ok(ToolCallObject {
            id: random_id(self.id_prefix)?,
            kind: "function",
            function: FunctionCallObject {
                name,
                arguments: serde_json::to_string(arguments)
                    .map_err(|error| ServeError::Engine(error.to_string()))?,
            },
        })
    }
}

/// `text` up to the stop string that comes first in it; the whole text
/// where none occurs.
fn cut_at_first_stop(mut text: String, stops: &[String]) -> String {
    let first = stops
        .iter()
        .filter_map(|stop| text.find(stop.as_str()))
        .min();
    if let Some(index) = first {
        text.truncate(index);
    }
    text
}

/// A call's arguments as the object they are, for the routes that do not
/// carry them as a string.
pub fn arguments_of(call: &ToolCallObject) -> Result<Value, ServeError> {
    serde_json::from_str(&call.function.arguments)
        .map_err(|error| ServeError::Engine(format!("a call's arguments are not JSON: {error}")))
}

#[cfg(test)]
#[path = "tool_answer_tests.rs"]
mod tests;
