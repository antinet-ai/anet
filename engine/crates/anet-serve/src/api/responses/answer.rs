//! The `Response` object of a finished or running answer, its usage and
//! output items, and the collected answers (specs/0050, RSP-4, RSP-5;
//! specs/0171, CDA-29, CDA-30).

use super::pieces::Pieces;
use super::request::Echo;
use super::tool_names::ToolNames;
use crate::api::stream::{FinishReason, Generation, random_id};
use crate::api::tool_answer::ToolAnswerPiece;
use crate::api::types::ToolCallObject;
use crate::errors::ServeError;
use axum::Json;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

pub(super) fn unix_seconds() -> Result<i64, ServeError> {
    let elapsed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| ServeError::Engine(format!("the clock is before 1970: {error}")))?;
    i64::try_from(elapsed.as_secs())
        .map_err(|_| ServeError::Engine("the clock is out of range".to_string()))
}

/// How a response ended.
#[derive(Clone, Copy)]
pub(super) enum Ending {
    InProgress,
    Completed,
    /// The output cap ended the answer.
    Incomplete,
}

impl Ending {
    pub(super) fn of(finish_reason: FinishReason) -> Self {
        match finish_reason {
            FinishReason::Length => Self::Incomplete,
            FinishReason::Stop | FinishReason::ToolCalls => Self::Completed,
        }
    }

    fn status(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
        }
    }
}

/// The identity of one answer and what it echoes.
pub(super) struct Answer {
    id: String,
    created_at: i64,
    model: String,
    echo: Echo,
}

impl Answer {
    pub(super) fn new(model: String, echo: Echo) -> Result<Self, ServeError> {
        Ok(Self {
            id: random_id("resp_")?,
            created_at: unix_seconds()?,
            model,
            echo,
        })
    }

    pub(super) fn shows_reasoning(&self) -> bool {
        self.echo.reasoning.is_some()
    }

    pub(super) fn tool_names(&self) -> &ToolNames {
        &self.echo.tool_names
    }

    /// The `Response` object with every field the schema requires, null
    /// where empty (RSP-4).
    pub(super) fn object(
        &self,
        ending: Ending,
        output: Vec<Value>,
        usage: Value,
        error: Value,
        failed: bool,
    ) -> Result<Value, ServeError> {
        let status = if failed { "failed" } else { ending.status() };
        let completed_at = match (failed, ending) {
            (false, Ending::Completed) => json!(unix_seconds()?),
            _ => Value::Null,
        };
        let incomplete_details = match (failed, ending) {
            (false, Ending::Incomplete) => json!({ "reason": "max_output_tokens" }),
            _ => Value::Null,
        };
        Ok(json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "completed_at": completed_at,
            "error": error,
            "incomplete_details": incomplete_details,
            "instructions": self.echo.instructions,
            "max_output_tokens": self.echo.max_output_tokens,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.echo.parallel_tool_calls,
            "previous_response_id": null,
            "reasoning": self.echo.reasoning,
            "store": false,
            "temperature": self.echo.temperature,
            "text": self.echo.text,
            "tool_choice": self.echo.tool_choice,
            "tools": self.echo.tools,
            "top_p": self.echo.top_p,
            "truncation": "disabled",
            "usage": usage,
            "metadata": self.echo.metadata,
            "access_programs": null,
        }))
    }
}

/// The usage of a finished generation (RSP-5): the cached and the written
/// tokens add up to the input tokens.
pub(super) fn usage(generation: &Generation) -> Value {
    let counts = generation.usage();
    let cached = generation.cached_tokens().min(counts.prompt_tokens);
    json!({
        "input_tokens": counts.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": cached,
            "cache_write_tokens": counts.prompt_tokens - cached,
        },
        "output_tokens": counts.completion_tokens,
        "output_tokens_details": {
            "reasoning_tokens": counts.completion_tokens_details.reasoning_tokens,
        },
        "total_tokens": counts.total_tokens,
    })
}

/// Which of the two kinds of text an item holds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TextKind {
    Message,
    Reasoning,
}

impl TextKind {
    pub(super) fn new_id(self) -> Result<String, ServeError> {
        random_id(match self {
            Self::Message => "msg_",
            Self::Reasoning => "rs_",
        })
    }

    pub(super) fn part(self, text: &str) -> Value {
        match self {
            Self::Message => {
                json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] })
            }
            Self::Reasoning => json!({ "type": "reasoning_text", "text": text }),
        }
    }

    pub(super) fn item(self, id: &str, status: &str, content: Vec<Value>) -> Value {
        match self {
            Self::Message => {
                json!({ "type": "message", "id": id, "status": status, "role": "assistant", "content": content })
            }
            Self::Reasoning => {
                json!({ "type": "reasoning", "id": id, "status": status, "summary": [], "content": content })
            }
        }
    }
}

/// One text the model wrote without a break, as an output item.
pub(super) struct TextItem {
    pub(super) kind: TextKind,
    pub(super) id: String,
    pub(super) text: String,
}

impl TextItem {
    pub(super) fn new(kind: TextKind) -> Result<Self, ServeError> {
        Ok(Self {
            kind,
            id: kind.new_id()?,
            text: String::new(),
        })
    }

    pub(super) fn to_json(&self, status: &str) -> Value {
        self.kind
            .item(&self.id, status, vec![self.kind.part(&self.text)])
    }
}

pub(super) struct CallItem {
    pub(super) id: String,
    namespace: Option<String>,
    name: String,
    call: ToolCallObject,
}

impl CallItem {
    pub(super) fn new(call: ToolCallObject, names: &ToolNames) -> Result<Self, ServeError> {
        let (namespace, name) = names.of(&call.function.name);
        Ok(Self {
            id: random_id("fc_")?,
            namespace: namespace.map(str::to_string),
            name: name.to_string(),
            call,
        })
    }

    pub(super) fn arguments(&self) -> &str {
        &self.call.function.arguments
    }

    /// The item before its arguments have been sent.
    pub(super) fn opened(&self) -> Value {
        self.with("", "in_progress")
    }

    pub(super) fn to_json(&self) -> Value {
        self.with(self.arguments(), "completed")
    }

    fn with(&self, arguments: &str, status: &str) -> Value {
        let mut item = json!({
            "type": "function_call",
            "id": self.id,
            "call_id": self.call.id,
            "name": self.name,
            "arguments": arguments,
            "status": status,
        });
        if let Some(namespace) = &self.namespace {
            item["namespace"] = json!(namespace);
        }
        item
    }
}

pub(super) fn item_status(ending: Ending) -> &'static str {
    match ending {
        Ending::Incomplete => "incomplete",
        _ => "completed",
    }
}

enum OutputItem {
    Text(TextItem),
    Call(CallItem),
}

/// The items of an answer that is not streamed. With reasoning they stand
/// in the order the model wrote them; without, its text is one message
/// before its calls (RSP-4).
struct CollectedItems {
    items: Vec<OutputItem>,
    in_order: bool,
    /// From here on, text is as complete as the answer.
    last_written: usize,
}

impl CollectedItems {
    fn add_text(&mut self, kind: TextKind, text: &str) -> Result<(), ServeError> {
        let place = if self.in_order {
            self.items.last_mut()
        } else {
            self.items.first_mut()
        };
        if let Some(OutputItem::Text(item)) = place
            && item.kind == kind
        {
            item.text.push_str(text);
            return Ok(());
        }
        let mut item = TextItem::new(kind)?;
        item.text.push_str(text);
        let index = if self.in_order { self.items.len() } else { 0 };
        self.items.insert(index, OutputItem::Text(item));
        Ok(())
    }

    fn answers(&self) -> bool {
        self.items.iter().any(|item| match item {
            OutputItem::Text(text) => text.kind == TextKind::Message,
            OutputItem::Call(_) => true,
        })
    }

    fn finish(&mut self) -> Result<(), ServeError> {
        if self.in_order {
            self.last_written = self.items.len().saturating_sub(1);
        }
        // An answer without a call always has a message, if an empty one.
        if !self.answers() {
            self.add_text(TextKind::Message, "")?;
        }
        Ok(())
    }

    fn to_json(&self, ending: Ending) -> Vec<Value> {
        self.items
            .iter()
            .enumerate()
            .map(|(index, item)| match item {
                OutputItem::Text(text) if index >= self.last_written => {
                    text.to_json(item_status(ending))
                }
                OutputItem::Text(text) => text.to_json("completed"),
                OutputItem::Call(call) => call.to_json(),
            })
            .collect()
    }
}

/// The answer object with what it was read from, where it used a connection
/// (specs/0170, CNX-6), and with the connections it could not read
/// (specs/0201, WIC-4).
pub(super) fn with_evidence(mut object: Value, generation: &Generation) -> Value {
    if let Some(evidence) = generation.evidence() {
        object["evidence"] = json!(evidence);
    }
    if let Some(not_offered) = generation.connections_not_offered() {
        object["connections_not_offered"] = json!(not_offered);
    }
    object
}

pub(super) async fn collected(mut pieces: Pieces, answer: Answer) -> Result<Response, ServeError> {
    let mut collected = CollectedItems {
        items: Vec::new(),
        in_order: answer.shows_reasoning(),
        last_written: 0,
    };
    while let Some(piece) = pieces.next().await? {
        match piece {
            ToolAnswerPiece::Reasoning(text) if answer.shows_reasoning() => {
                collected.add_text(TextKind::Reasoning, &text)?;
            }
            ToolAnswerPiece::Reasoning(_) => {}
            ToolAnswerPiece::Text(text) => collected.add_text(TextKind::Message, &text)?,
            ToolAnswerPiece::Call(call) => {
                let call = CallItem::new(call, answer.tool_names())?;
                collected.items.push(OutputItem::Call(call));
            }
        }
    }
    collected.finish()?;
    let ending = Ending::of(pieces.finish_reason());
    let object = answer.object(
        ending,
        collected.to_json(ending),
        usage(pieces.generation()),
        Value::Null,
        false,
    )?;
    Ok(Json(with_evidence(object, pieces.generation())).into_response())
}
