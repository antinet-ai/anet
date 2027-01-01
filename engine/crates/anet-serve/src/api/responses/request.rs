//! The fields of a Responses request the service reads or refuses
//! (specs/0050, RSP-2, RSP-3), and the values its answer echoes.

use super::tool_names::ToolNames;
use crate::errors::ServeError;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

/// The fields of `CreateResponse` the service reads (RSP-2) and the ones it
/// refuses because it cannot honour them (RSP-3). Every other field is
/// ignored, as on the other chat routes.
#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub input: Option<Value>,
    pub instructions: Option<Value>,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
    pub tools: Option<Value>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub text: Option<Value>,
    pub metadata: Option<Value>,
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
    pub keep_alive: Option<i64>,
    pub previous_response_id: Option<Value>,
    pub conversation: Option<Value>,
    pub store: Option<bool>,
    pub background: Option<bool>,
    pub prompt: Option<Value>,
    pub reasoning: Option<Value>,
    pub include: Option<Value>,
    pub truncation: Option<String>,
    pub max_tool_calls: Option<Value>,
    pub stream_options: Option<Value>,
}

/// The request's own values the answer repeats (RSP-4).
#[derive(Clone, Debug)]
pub(super) struct Echo {
    pub(super) instructions: Value,
    pub(super) max_output_tokens: Option<u32>,
    /// The temperature and `top_p` the answer is drawn with, known once its
    /// model is (specs/0202, SMP-22).
    pub(super) temperature: Option<f64>,
    pub(super) top_p: Option<f64>,
    pub(super) tools: Value,
    pub(super) tool_choice: Value,
    pub(super) parallel_tool_calls: bool,
    pub(super) text: Value,
    pub(super) metadata: Value,
    /// As asked; `None` where the request carried none, and its answer then
    /// holds no reasoning (specs/0171, CDA-29).
    pub(super) reasoning: Option<Value>,
    pub(super) tool_names: ToolNames,
}

const ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";
pub(super) const MAX_METADATA_PAIRS: usize = 16;
pub(super) const MAX_METADATA_KEY_CHARS: usize = 64;
pub(super) const MAX_METADATA_VALUE_CHARS: usize = 512;

pub(super) fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// Refuses what needs state the service does not keep, or a setting it
/// cannot honour, before anything runs (RSP-3).
pub(super) fn refuse_unsupported(request: &ResponsesRequest) -> Result<(), ServeError> {
    let no_storage =
        "the service keeps no responses or conversations; send the whole conversation as input";
    if request.previous_response_id.is_some() {
        return Err(bound("previous_response_id", no_storage));
    }
    if request.conversation.is_some() {
        return Err(bound("conversation", no_storage));
    }
    if request.store == Some(true) {
        return Err(bound(
            "store",
            "the service keeps no responses; leave store out or send false",
        ));
    }
    if request.background == Some(true) {
        return Err(bound(
            "background",
            "background responses are not supported",
        ));
    }
    if request.prompt.is_some() {
        return Err(bound(
            "prompt",
            "stored prompt templates are not supported; send instructions and input",
        ));
    }
    if request
        .reasoning
        .as_ref()
        .is_some_and(|reasoning| !reasoning.is_object())
    {
        return Err(bound(
            "reasoning",
            "reasoning is an object with effort and summary",
        ));
    }
    match &request.include {
        None => {}
        // Asked for by callers that send reasoning back; this service's is
        // not encrypted, and is in the item's own text.
        Some(Value::Array(items)) if items.iter().all(|item| item == ENCRYPTED_REASONING) => {}
        Some(_) => {
            return Err(bound(
                "include",
                format!("only {ENCRYPTED_REASONING} is taken; no other output data is available"),
            ));
        }
    }
    match request.truncation.as_deref() {
        None | Some("disabled") => {}
        Some(other) => {
            return Err(bound(
                "truncation",
                format!("{other:?} is not supported; only disabled is"),
            ));
        }
    }
    if request.max_tool_calls.is_some() {
        return Err(bound(
            "max_tool_calls",
            "a cap on tool calls is not supported",
        ));
    }
    if let Some(options) = &request.stream_options {
        match options.get("include_obfuscation") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {}
            Some(_) => {
                return Err(bound(
                    "stream_options",
                    "obfuscation padding is not supported; send include_obfuscation false",
                ));
            }
        }
    }
    if let Some(text) = &request.text
        && text
            .get("verbosity")
            .is_some_and(|verbosity| !verbosity.is_null())
    {
        return Err(bound("text", "verbosity is not supported"));
    }
    Ok(())
}
