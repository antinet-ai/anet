//! A request with tools as a model's own chat template reads it (specs/0170, TCL-2): the messages
//! with their calls and results, the tools, and which of them the answer may call.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The conversation of a request that offers tools, or whose messages hold calls or results.
///
/// It stands beside the same conversation in plain messages, which a model without a tool format
/// of its own reads instead (TCL-8).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolConversation {
    /// Every message in the OpenAI shape, with calls as `tool_calls` and results as `tool`
    /// messages. A result with `is_error` true is one of a call that failed.
    pub messages: Vec<Value>,
    /// The tools in the OpenAI shape; none where only the messages hold calls or results.
    pub tools: Vec<Value>,
    pub choice: ToolChoice,
    /// Whether one answer may hold more than one call.
    pub several_calls: bool,
}

/// Which tools an answer may or must call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// The model answers with text or calls tools.
    Auto,
    /// The model must call a tool.
    Required,
    /// The model must call this tool.
    Named(String),
    /// The tools stay in the prompt and the model calls none of them (CNX-11).
    NoCall,
}

/// One call the model wrote in its own format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

pub(crate) const ROLE_KEY: &str = "role";
pub(crate) const CONTENT_KEY: &str = "content";
pub(crate) const REASONING_KEY: &str = "reasoning_content";
pub(crate) const CALLS_KEY: &str = "tool_calls";
pub(crate) const FAILED_RESULT_KEY: &str = "is_error";

/// Who wrote a message of the conversation, as far as its rendering cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
    Other,
}

pub(crate) fn role_of(message: &Value) -> MessageRole {
    match message.get(ROLE_KEY).and_then(Value::as_str) {
        Some("system") => MessageRole::System,
        Some("user") => MessageRole::User,
        Some("assistant") => MessageRole::Assistant,
        Some("tool") => MessageRole::Tool,
        _ => MessageRole::Other,
    }
}

impl ToolConversation {
    pub fn offers_tools(&self) -> bool {
        !self.tools.is_empty()
    }

    /// The tools an answer may call: the named one alone, or all of them.
    pub(crate) fn callable_tools(&self) -> Vec<Value> {
        match &self.choice {
            ToolChoice::Auto | ToolChoice::Required | ToolChoice::NoCall => self.tools.clone(),
            ToolChoice::Named(name) => self
                .tools
                .iter()
                .filter(|tool| tool_name(tool) == Some(name))
                .cloned()
                .collect(),
        }
    }
}

fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("function")?.get("name")?.as_str()
}
