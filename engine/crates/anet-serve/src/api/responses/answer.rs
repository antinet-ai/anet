//! The `Response` object of a finished or running answer, its usage and
//! output items, and the collected answers (specs/0050, RSP-4, RSP-5).

use super::request::Echo;
use crate::api::connected::Evidence;
use crate::api::stream::{FinishReason, Generation, random_id};
use crate::api::tool_answer::{ToolAnswerStream, ToolOutcome};
use crate::api::tools::ToolPlan;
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
            "reasoning": null,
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

/// The answer object with what it was read from, where it used a connection
/// (specs/0170, CNX-6).
pub(super) fn with_evidence(mut object: Value, evidence: Option<Vec<Evidence>>) -> Value {
    if let Some(evidence) = evidence {
        object["evidence"] = json!(evidence);
    }
    object
}

pub(super) fn text_part(text: &str) -> Value {
    json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] })
}

pub(super) fn message_item(id: &str, status: &str, content: Vec<Value>) -> Value {
    json!({ "type": "message", "id": id, "status": status, "role": "assistant", "content": content })
}

pub(super) fn function_call_item(
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
    status: &str,
) -> Value {
    json!({
        "type": "function_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    })
}

/// One output item of a tool answer.
pub(super) enum OutputItem {
    Message {
        id: String,
        text: String,
        status: &'static str,
    },
    FunctionCall {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

impl OutputItem {
    pub(super) fn to_json(&self) -> Value {
        match self {
            Self::Message { id, text, status } => message_item(id, status, vec![text_part(text)]),
            Self::FunctionCall {
                id,
                call_id,
                name,
                arguments,
            } => function_call_item(id, call_id, name, arguments, "completed"),
        }
    }
}

/// The output items of a tool answer: a message for its text, a
/// `function_call` per call.
fn tool_items(
    outcome: &ToolOutcome,
    item_status: &'static str,
) -> Result<Vec<OutputItem>, ServeError> {
    let mut items = Vec::with_capacity(outcome.tool_calls.len() + 1);
    if let Some(content) = &outcome.content {
        items.push(OutputItem::Message {
            id: random_id("msg_")?,
            text: content.clone(),
            status: item_status,
        });
    }
    for call in &outcome.tool_calls {
        items.push(call_item(call)?);
    }
    Ok(items)
}

pub(super) fn call_item(call: &ToolCallObject) -> Result<OutputItem, ServeError> {
    Ok(OutputItem::FunctionCall {
        id: random_id("fc_")?,
        call_id: call.id.clone(),
        name: call.function.name.clone(),
        arguments: call.function.arguments.clone(),
    })
}

pub(super) fn item_status(ending: Ending) -> &'static str {
    match ending {
        Ending::Incomplete => "incomplete",
        _ => "completed",
    }
}

pub(super) async fn collected(
    mut generation: Generation,
    answer: Answer,
) -> Result<Response, ServeError> {
    let mut text = String::new();
    while let Some(piece) = generation.next_text().await {
        text.push_str(&piece);
    }
    if let Some(error) = generation.failure() {
        return Err(error);
    }
    let ending = Ending::of(generation.finish_reason());
    let output = vec![message_item(
        &random_id("msg_")?,
        item_status(ending),
        vec![text_part(&text)],
    )];
    let object = answer.object(ending, output, usage(&generation), Value::Null, false)?;
    Ok(Json(with_evidence(object, generation.evidence())).into_response())
}

pub(super) async fn tool_collected(
    generation: Generation,
    answer: Answer,
    plan: ToolPlan,
) -> Result<Response, ServeError> {
    let mut tool_answer = ToolAnswerStream::new(generation, plan, "call_");
    let outcome = tool_answer.collect().await?;
    let ending = Ending::of(outcome.finish_reason);
    let output = tool_items(&outcome, item_status(ending))?
        .iter()
        .map(OutputItem::to_json)
        .collect();
    let object = answer.object(
        ending,
        output,
        usage(tool_answer.generation()),
        Value::Null,
        false,
    )?;
    Ok(Json(object).into_response())
}
