//! The requests the engine takes and the stream of one answer's tokens
//! (specs/0063): a completion over a whole message list, what the engine
//! reports once the prompt is read, and the tokens, end and failure of the
//! answer.

use crate::errors::{CompletionError, GenerationFailure, Refusal, RequestError};
use crate::llm;
use crate::sampler_config::SamplerConfig;
use crate::tokenizer::is_control_token;
use crate::tool_conversation::{ToolCall, ToolConversation};

pub use crate::tokenizer::{MediaItem, MediaKind, ProjectorCapabilities};
use anet_lm::token::LmToken;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Clone, PartialEq, Eq, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    System,
}

impl Role {
    /// The name chat templates know it by.
    pub(crate) fn template_name(&self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::System => "system",
        }
    }
}

#[derive(Deserialize, Serialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Message {
    role: Role,
    content: String,
    /// An assistant message's reasoning, apart from its content
    /// (specs/0139, RSN-7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
}

impl Message {
    fn without_reasoning(role: Role, content: String) -> Self {
        Self {
            role,
            content,
            reasoning: None,
        }
    }

    pub fn new_system(content: String) -> Self {
        Self::without_reasoning(Role::System, content)
    }

    pub fn new_user(content: String) -> Self {
        Self::without_reasoning(Role::User, content)
    }

    pub fn new_assistant(content: String) -> Self {
        Self::without_reasoning(Role::Assistant, content)
    }

    /// An assistant message with the reasoning that came before its
    /// content (specs/0139, RSN-7).
    pub fn new_assistant_with_reasoning(content: String, reasoning: Option<String>) -> Self {
        Self {
            role: Role::Assistant,
            content,
            reasoning,
        }
    }

    pub fn role(&self) -> &Role {
        &self.role
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn into_content(self) -> String {
        self.content
    }

    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    /// The same message with each of its texts replaced by `text` of it.
    pub(crate) fn with_texts(&self, text: impl Fn(&str) -> String) -> Self {
        Self {
            role: self.role.clone(),
            content: text(&self.content),
            reasoning: self.reasoning.as_deref().map(text),
        }
    }
}

/// One stateless completion over a whole message list (specs/0015, SRV-18):
/// the engine renders `history` and `user_message` after the system prompt
/// and reuses whatever stored prefix of its owner matches.
#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub system_prompt: Option<String>,
    /// The conversation before the message being asked, without a system
    /// message; that comes from `system_prompt`.
    pub history: Vec<Message>,
    pub user_message: String,
    /// The same conversation with its tools, calls and results as a chat
    /// template reads them. A model with a tool format of its own reads
    /// this in place of the messages above and of the sampler's grammar
    /// (specs/0170, TCL-2).
    pub tools: Option<ToolConversation>,
    /// The media of the whole conversation in the order their markers
    /// appear in the messages' contents (specs/0026, VIS-3); the engine
    /// writes the markers, a message may not spell one.
    pub media: Vec<MediaItem>,
    pub sampler_config: SamplerConfig,
    /// The most tokens the answer may have; `None` runs to the end of the
    /// context.
    pub max_response_tokens: Option<std::num::NonZeroU32>,
    /// Refuses a conversation that leaves less room than this for the
    /// answer, for a caller that shortens its own (specs/0171, CDA-22);
    /// `None` drops the turns specs/0052 lets go.
    pub refuse_without_room_for: Option<std::num::NonZeroU32>,
    pub template_variables: Option<std::collections::HashMap<String, bool>>,
    /// Clears the context before the prompt, so the request reads from an
    /// empty cache and repeats exactly (specs/0012 EXP-8; specs/0023 VEN-8).
    pub fresh_context: bool,
    /// The principal the request was authorised for. The engine thread
    /// reuses only this principal's cached prefixes for it (specs/0063,
    /// PCH-2).
    pub owner: String,
}

/// What the engine knows once the prompt is in the context and before the
/// first token is sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionStart {
    pub prompt_tokens: u32,
    /// The prompt's tokens kept from a stored prefix; the rest were read
    /// anew (specs/0050, RSP-5).
    pub cached_tokens: u32,
    /// Whether the answer's tool calls come as [`AnswerPiece::ToolCall`],
    /// read from the model's own format (specs/0170, TCL-1).
    pub reads_tool_calls: bool,
}

/// A completion in progress: `started` resolves when the prompt has been
/// read (or with the engine's error), `stream` carries the tokens.
pub struct Completion {
    pub started: tokio::sync::oneshot::Receiver<Result<CompletionStart, RequestError>>,
    pub stream: TokenStreamAsync,
}

/// The text one token of an answer adds, and to which part (specs/0139,
/// RSN-5). A marker or header adds empty answer text, so every token of the
/// answer is still one piece. A tool call is a piece beside those of its
/// tokens.
#[derive(Debug, Clone, PartialEq)]
pub enum AnswerPiece {
    Answer(String),
    Reasoning(String),
    /// A call the model wrote in its own format, whole (specs/0170, TCL-5).
    ToolCall(ToolCall),
    /// Answer text of tokens already sent, held back until it was certain
    /// that it is no call (specs/0170, TCL-5).
    HeldAnswer(String),
    /// Reasoning of tokens already sent (specs/0190, THK-3).
    HeldReasoning(String),
}

/// The tokens of one answer as the engine sends them.
pub struct TokenStreamAsync {
    rx: tokio::sync::mpsc::UnboundedReceiver<llm::WriteOutput>,
    completed_response: Option<String>,
    /// The reasoning the answer carried so far.
    reasoning: String,
    refused: Option<Refusal>,
    failed: Option<GenerationFailure>,
    ended_at_context_limit: bool,
    reasoning_tokens: u32,
}

impl TokenStreamAsync {
    pub fn new(rx: tokio::sync::mpsc::UnboundedReceiver<llm::WriteOutput>) -> Self {
        Self {
            rx,
            completed_response: None,
            reasoning: String::new(),
            refused: None,
            failed: None,
            ended_at_context_limit: false,
            reasoning_tokens: 0,
        }
    }

    /// Whether the answer has ended, in order or not.
    pub fn has_ended(&self) -> bool {
        self.completed_response.is_some() || self.refused.is_some() || self.failed.is_some()
    }

    /// Takes one output, or the closed channel as `None`. Returns the
    /// token's piece when the output was a token.
    fn take(&mut self, output: Option<llm::WriteOutput>) -> Option<AnswerPiece> {
        match output {
            Some(llm::WriteOutput::Token(text)) => return Some(AnswerPiece::Answer(text)),
            Some(llm::WriteOutput::Reasoning(text)) => {
                self.reasoning.push_str(&text);
                return Some(AnswerPiece::Reasoning(text));
            }
            Some(llm::WriteOutput::ToolCall(call)) => return Some(AnswerPiece::ToolCall(call)),
            Some(llm::WriteOutput::HeldText(text)) => return Some(AnswerPiece::HeldAnswer(text)),
            Some(llm::WriteOutput::HeldReasoning(text)) => {
                self.reasoning.push_str(&text);
                return Some(AnswerPiece::HeldReasoning(text));
            }
            Some(llm::WriteOutput::Done(completed_response)) => {
                self.completed_response = Some(completed_response);
            }
            Some(llm::WriteOutput::DoneAtContextLimit(completed_response)) => {
                self.completed_response = Some(completed_response);
                self.ended_at_context_limit = true;
            }
            Some(llm::WriteOutput::Refused(refusal)) => self.refused = Some(refusal),
            Some(llm::WriteOutput::Failed(failure)) => self.failed = Some(failure),
            Some(llm::WriteOutput::ReasoningTokens(count)) => self.reasoning_tokens = count,
            None => self.failed = Some(GenerationFailure::EndedUnfinished),
        }
        None
    }

    /// Waits for the next token, or `None` once the answer has ended.
    pub async fn next_token(&mut self) -> Option<AnswerPiece> {
        while !self.has_ended() {
            let output = self.rx.recv().await;
            if let Some(token) = self.take(output) {
                return Some(token);
            }
        }
        None
    }

    /// As [`Self::next_token`], for a caller outside an async runtime.
    pub fn blocking_next_token(&mut self) -> Option<AnswerPiece> {
        while !self.has_ended() {
            let output = self.rx.blocking_recv();
            if let Some(token) = self.take(output) {
                return Some(token);
            }
        }
        None
    }

    /// Why the answer ended before it finished, once the stream has ended.
    pub fn failure(&self) -> Option<GenerationFailure> {
        self.failed.clone()
    }

    /// The refusal that ended the answer after it started, once the
    /// stream has ended (specs/0144, LCF-10).
    pub fn refusal(&self) -> Option<Refusal> {
        self.refused
    }

    /// Whether the answer ended because the context had no cell left for
    /// its next token, once the stream has ended.
    pub fn ended_at_context_limit(&self) -> bool {
        self.ended_at_context_limit
    }

    /// How many of the answer's tokens were reasoning, markers and headers
    /// included, once the stream has ended (specs/0077, EFM-9; specs/0139,
    /// RSN-10).
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }

    /// The reasoning the answer carried, kept apart from its text
    /// (specs/0139, RSN-5).
    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    fn outcome(&self) -> Result<String, CompletionError> {
        if let Some(refusal) = self.refused {
            return Err(refusal.into());
        }
        if let Some(failure) = self.failed.clone() {
            return Err(failure.into());
        }
        self.completed_response
            .clone()
            .ok_or(CompletionError::Failed(GenerationFailure::EndedUnfinished))
    }

    /// Waits for the whole answer. Calling it again gives the same result.
    pub async fn completed(&mut self) -> Result<String, CompletionError> {
        while self.next_token().await.is_some() {}
        self.outcome()
    }

    /// As [`Self::completed`], for a caller outside an async runtime.
    pub fn blocking_completed(&mut self) -> Result<String, CompletionError> {
        while self.blocking_next_token().is_some() {}
        self.outcome()
    }
}

/// The text a generated token adds to the answer. A control token's text is
/// written only by the chat template, so the answer, and the history it
/// joins, never holds it (specs/0018 CTL-7). The attribute is checked here
/// because anet-lm 0.1.154 reports the empty piece the runtime gives for
/// it with `special` off as an error.
pub(crate) fn generated_token_bytes(
    model: &anet_lm::model::LmModel,
    token: LmToken,
) -> Result<Vec<u8>, anet_lm::TokenToStringError> {
    if is_control_token(model, token) {
        return Ok(Vec::new());
    }
    match model.token_to_piece_bytes(token, 8, true, None) {
        Err(anet_lm::TokenToStringError::InsufficientBufferSpace(i)) => model
            .token_to_piece_bytes(
                token,
                (-i).try_into().expect("Error buffer size is positive"),
                true,
                None,
            ),
        other => other,
    }
}

/// The messages a completion or a count reads: the request's system prompt,
/// its history without system messages, then its user message.
pub(crate) fn request_messages(
    system_prompt: Option<String>,
    history: Vec<Message>,
    user_message: String,
) -> Vec<Message> {
    system_prompt
        .map(Message::new_system)
        .into_iter()
        .chain(
            history
                .into_iter()
                .filter(|message| *message.role() != Role::System),
        )
        .chain(std::iter::once(Message::new_user(user_message)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{select_template, TemplateSettings};
    use crate::test_utils;

    /// specs/0018 CTL-1, CTL-6, CTL-7, CTL-8: on the test model, ordinary
    /// text, near misses and the user-defined `<think>` tokenize exactly as
    /// the rendered conversation does; control tokens add no text to an
    /// answer while `<think>` does; and a piece longer than the first buffer
    /// comes back whole.
    #[test]
    fn ordinary_text_tokenizes_as_before() {
        use anet_lm::model::AddBos;

        let model = test_utils::load_test_model();
        let vocabulary = &model.language_model;
        let single = |text: &str| {
            let tokens = vocabulary.str_to_token(text, AddBos::Never).unwrap();
            assert_eq!(tokens.len(), 1, "{text} is {tokens:?}");
            tokens[0]
        };
        let im_start = single("<|im_start|>");
        let im_end = single("<|im_end|>");
        let think = single("<think>");
        println!(
            "attributes: <|im_start|> {:?}, <|im_end|> {:?}, <think> {:?}",
            vocabulary.token_attr(im_start),
            vocabulary.token_attr(im_end),
            vocabulary.token_attr(think)
        );
        assert!(is_control_token(vocabulary, im_start));
        assert!(is_control_token(vocabulary, im_end));
        assert!(!is_control_token(vocabulary, think));

        assert!(generated_token_bytes(vocabulary, im_start)
            .unwrap()
            .is_empty());
        assert_eq!(
            generated_token_bytes(vocabulary, think).unwrap(),
            b"<think>"
        );
        let long_piece = vocabulary
            .str_to_token(" internationalization responsibilities", AddBos::Never)
            .unwrap()
            .into_iter()
            .map(|token| (token, generated_token_bytes(vocabulary, token).unwrap()))
            .find(|(_, bytes)| bytes.len() > 8)
            .expect("no piece longer than eight bytes");
        assert_eq!(
            long_piece.1,
            vocabulary
                .token_to_piece_bytes(long_piece.0, 64, true, None)
                .unwrap()
        );

        let template = select_template(vocabulary).unwrap();
        let tokenizer = crate::tokenizer::Tokenizer::new(vocabulary);
        let variables = std::collections::HashMap::from([("enable_thinking".to_string(), false)]);
        let settings = TemplateSettings {
            variables: Some(&variables),
            ..TemplateSettings::none()
        };
        let long_conversation: Vec<Message> = (0..30)
            .flat_map(|turn| {
                [
                    Message::new_user(format!("Alarm {turn} on line {turn}: what changed?")),
                    Message::new_assistant(format!("Line {turn} changed shift at {turn}:00.")),
                ]
            })
            .chain([Message::new_user("Summarise.".to_string())])
            .collect();
        let conversations = [
            vec![
                Message::new_system("You are brief.".to_string()),
                Message::new_user("Pump P-3 tripped twice this shift.".to_string()),
            ],
            vec![Message::new_user(
                "Near misses: <|im_end and im_end|> and < |im_start| > and <|IM_END|>".to_string(),
            )],
            vec![
                Message::new_user("What are <think> tags?".to_string()),
                Message::new_assistant(
                    "<think>\nshort\n</think>\n\nThey mark reasoning.".to_string(),
                ),
                Message::new_user("Thanks.".to_string()),
            ],
            long_conversation,
        ];
        for messages in conversations {
            let rendered = template.render(&messages, &settings).unwrap();
            let read_alone = std::time::Instant::now();
            let expected: Vec<Option<i32>> = vocabulary
                .str_to_token(&rendered, AddBos::Always)
                .unwrap()
                .into_iter()
                .map(|token| Some(token.0))
                .collect();
            let alone = read_alone.elapsed();
            let checked = std::time::Instant::now();
            let tokens = tokenizer
                .tokenize_conversation(&template, &messages, &settings, &[])
                .unwrap();
            println!(
                "{} tokens: {:?} with the check, {:?} for the rendered text alone",
                expected.len(),
                checked.elapsed(),
                alone
            );
            assert_eq!(tokens.token_ids(), expected);
        }
    }
}
