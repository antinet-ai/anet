//! Chat and embeddings (specs/0059, RS-3, RS-4): the OpenAI subset the
//! service reads and answers (specs/0015 SRV-10, specs/0023 VEN-12),
//! written for the client so a change on either side breaks a test rather
//! than compiling silently.

use crate::connection::Connection;
use crate::errors::AntinetError;
use crate::evidence::{ConnectionNotOffered, Evidence};
use hyper::body::Incoming;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    /// Null for an assistant message that only calls tools.
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// An answer's reasoning, apart from its content; sent back with the
    /// message in the next request's history (specs/0139).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl Message {
    fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::text(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::text(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::text(Role::Assistant, content)
    }

    /// The result of the tool call `call_id`, to send back to the model.
    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            tool_call_id: Some(call_id.into()),
            ..Self::text(Role::Tool, content)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// The arguments as the JSON text the model wrote.
    pub arguments: String,
}

/// A function the model may call, described by a JSON schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tool {
    #[serde(rename = "type")]
    kind: ToolKind,
    function: FunctionDefinition,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum ToolKind {
    Function,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionDefinition {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: serde_json::Value,
}

impl Tool {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Self {
            kind: ToolKind::Function,
            function: FunctionDefinition {
                name: name.into(),
                description: Some(description.into()),
                parameters,
            },
        }
    }
}

/// A chat-completions request; set the fields you need on `new`'s result.
/// Read from JSON (as the C interface does), a field it does not name is
/// refused rather than dropped.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,
    /// `{"type": "json_schema", "json_schema": {"schema": ...}}` and the
    /// other OpenAI forms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    /// `"auto"`, `"required"`, `"none"` or a named function.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Template settings such as `enable_thinking`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<BTreeMap<String, bool>>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            stop: None,
            seed: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            chat_template_kwargs: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptTokensDetails,
    pub completion_tokens_details: CompletionTokensDetails,
}

/// The prompt tokens the service kept from a cached prefix rather than
/// read anew, counted within `prompt_tokens` (specs/0066, specs/0077
/// EFM-8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

/// The answer tokens that were a thinking block kept out of its text,
/// counted within `completion_tokens` (specs/0077, EFM-8 and EFM-9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletion {
    pub id: String,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    /// What the answer was read from, where it used the site's connections.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<Evidence>,
    /// The connections the caller may use that the model was not offered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connections_not_offered: Vec<ConnectionNotOffered>,
}

impl ChatCompletion {
    /// The first choice's text, if it has any.
    pub fn text(&self) -> Option<&str> {
        self.choices.first()?.message.content.as_deref()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexedToolCall {
    pub index: u32,
    #[serde(flatten)]
    pub call: ToolCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Delta {
    #[serde(default)]
    pub role: Option<Role>,
    #[serde(default)]
    pub content: Option<String>,
    /// A piece of the answer's reasoning (specs/0139).
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<IndexedToolCall>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatChunk {
    pub id: String,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(default)]
    pub usage: Option<Usage>,
    /// As in [`ChatCompletion`], on the chunk with the finish reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<Evidence>,
    /// As in [`ChatCompletion`], on the chunk with the finish reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connections_not_offered: Vec<ConnectionNotOffered>,
}

/// A streamed answer. It borrows its client, because the stream occupies
/// the client's one connection until the service's `[DONE]`. Dropping it
/// earlier leaves the answer unread, which ends the connection, and with it
/// a logged-in person's session.
pub struct ChatStream<'client> {
    connection: &'client mut Connection,
    body: Incoming,
    buffer: String,
    finished: bool,
}

impl<'client> ChatStream<'client> {
    pub(crate) fn new(connection: &'client mut Connection, body: Incoming) -> Self {
        Self {
            connection,
            body,
            buffer: String::new(),
            finished: false,
        }
    }

    /// The next chunk; `None` once the service has sent `[DONE]`.
    pub async fn next(&mut self) -> Option<Result<ChatChunk, AntinetError>> {
        if self.finished {
            return None;
        }
        loop {
            if let Some(event) = take_event(&mut self.buffer) {
                match read_event(&event) {
                    Event::Done => {
                        self.finished = true;
                        // The body must be read to its end, or hyper treats
                        // the answer as abandoned and closes the connection,
                        // and with it a person's session (found by specs/0059's
                        // tests: the request after a stream failed).
                        return self.read_to_end().await.err().map(Err);
                    }
                    Event::Chunk(chunk) => return Some(chunk),
                    Event::Nothing => continue,
                }
            }
            match self.connection.next_frame(&mut self.body).await {
                Err(error) => {
                    // The body is over, by a timeout or a failed
                    // connection, and reading it again cannot continue it.
                    self.finished = true;
                    return Some(Err(error));
                }
                Ok(None) => {
                    self.finished = true;
                    return Some(Err(AntinetError::StreamCut));
                }
                Ok(Some(data)) => match std::str::from_utf8(&data) {
                    Ok(text) => self.buffer.push_str(text),
                    Err(error) => {
                        self.finished = true;
                        return Some(Err(AntinetError::Answer(format!(
                            "the stream is not UTF-8: {error}"
                        ))));
                    }
                },
            }
        }
    }
}

impl ChatStream<'_> {
    /// Reads the rest of the answer and drops it, for a caller that stops at
    /// a chunk it cannot use: the stream is then read to its end, so the
    /// connection, and a person's session on it, stay usable. A chunk that
    /// cannot be read is skipped; an error that ends the stream is returned.
    pub async fn finish(&mut self) -> Result<(), AntinetError> {
        while let Some(chunk) = self.next().await {
            if let Err(error) = chunk
                && self.finished
            {
                return Err(error);
            }
        }
        Ok(())
    }

    /// Reads what follows `[DONE]`, which may only be blank.
    async fn read_to_end(&mut self) -> Result<(), AntinetError> {
        if !self.buffer.trim().is_empty() {
            return Err(AntinetError::Answer(
                "data after the end of the stream".into(),
            ));
        }
        while let Some(data) = self.connection.next_frame(&mut self.body).await? {
            if !data.iter().all(u8::is_ascii_whitespace) {
                return Err(AntinetError::Answer(
                    "data after the end of the stream".into(),
                ));
            }
        }
        Ok(())
    }
}

enum Event {
    Done,
    Chunk(Result<ChatChunk, AntinetError>),
    Nothing,
}

/// One server-sent event, without its blank-line terminator.
fn take_event(buffer: &mut String) -> Option<String> {
    let end = buffer.find("\n\n")?;
    let event = buffer[..end].to_string();
    buffer.drain(..end + 2);
    Some(event)
}

fn read_event(event: &str) -> Event {
    let data: Vec<&str> = event
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .collect();
    if data.is_empty() {
        return Event::Nothing;
    }
    let data = data.join("\n");
    if data == "[DONE]" {
        return Event::Done;
    }
    Event::Chunk(
        serde_json::from_str(&data)
            .map_err(|error| AntinetError::Answer(format!("a stream chunk: {error}"))),
    )
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbeddingsAnswer {
    data: Vec<EmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

/// The vectors in the order of the texts asked for, each index present once.
pub(crate) fn vectors_in_order(
    answer: EmbeddingsAnswer,
    asked: usize,
) -> Result<Vec<Vec<f32>>, AntinetError> {
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; asked];
    for item in answer.data {
        let slot = vectors.get_mut(item.index).ok_or_else(|| {
            AntinetError::Answer(format!("an embedding for index {} of {asked}", item.index))
        })?;
        if slot.replace(item.embedding).is_some() {
            return Err(AntinetError::Answer(format!(
                "two embeddings for index {}",
                item.index
            )));
        }
    }
    vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| {
            vector.ok_or_else(|| AntinetError::Answer(format!("no embedding for index {index}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_read_across_frames_and_end_at_done() {
        let mut buffer = String::from(
            "data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\ndata: [DO",
        );
        let first = take_event(&mut buffer).unwrap();
        let Event::Chunk(Ok(chunk)) = read_event(&first) else {
            panic!("expected a chunk");
        };
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("Hi"));
        assert!(take_event(&mut buffer).is_none());
        buffer.push_str("NE]\n\n");
        assert!(matches!(
            read_event(&take_event(&mut buffer).unwrap()),
            Event::Done
        ));
        assert!(matches!(read_event(": keep-alive"), Event::Nothing));
        assert!(matches!(
            read_event("data: {\"id\": 1}"),
            Event::Chunk(Err(AntinetError::Answer(_)))
        ));
    }

    #[test]
    fn a_request_sends_only_what_is_set() {
        let mut request = ChatRequest::new("qwen3", vec![Message::user("hello")]);
        request.max_tokens = Some(12);
        request.tools = Some(vec![Tool::function(
            "get_weather",
            "The weather",
            serde_json::json!({"type": "object"}),
        )]);
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            serde_json::json!({
                "model": "qwen3",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 12,
                "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather", "parameters": {"type": "object"}}}]
            })
        );
    }

    #[test]
    fn embeddings_come_back_in_the_order_asked() {
        let answer: EmbeddingsAnswer = serde_json::from_value(serde_json::json!({
            "data": [{"index": 1, "embedding": [0.5]}, {"index": 0, "embedding": [0.25]}]
        }))
        .unwrap();
        assert_eq!(
            vectors_in_order(answer, 2).unwrap(),
            vec![vec![0.25], vec![0.5]]
        );
        let missing: EmbeddingsAnswer =
            serde_json::from_value(serde_json::json!({"data": [{"index": 0, "embedding": [1.0]}]}))
                .unwrap();
        assert!(vectors_in_order(missing, 2).is_err());
    }
}

#[cfg(test)]
mod usage_tests {
    use super::{ChatChunk, ChatCompletion};

    /// specs/0077 EFM-8: the cached and reasoning counts the service
    /// writes reach the client's usage, in an answer and in a stream's
    /// usage chunk.
    #[test]
    fn usage_carries_cached_and_reasoning_tokens() {
        let answer: ChatCompletion = serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "explainer",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "{}" },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 40,
                "total_tokens": 70,
                "prompt_tokens_details": { "cached_tokens": 29 },
                "completion_tokens_details": { "reasoning_tokens": 38 }
            }
        }))
        .unwrap();
        assert_eq!(answer.usage.prompt_tokens_details.cached_tokens, 29);
        assert_eq!(answer.usage.completion_tokens_details.reasoning_tokens, 38);

        let chunk: ChatChunk = serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "explainer",
            "choices": [],
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 2,
                "total_tokens": 32,
                "prompt_tokens_details": { "cached_tokens": 0 },
                "completion_tokens_details": { "reasoning_tokens": 0 }
            }
        }))
        .unwrap();
        assert_eq!(chunk.usage.unwrap().prompt_tokens_details.cached_tokens, 0);
    }
}
