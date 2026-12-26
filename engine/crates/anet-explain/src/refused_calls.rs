//! Calls in an answer that may hold none (specs/0170, TCL-16 to TCL-22): the
//! model may still choose what starts one, after a conversation that held
//! several. The start is then refused and the answer goes on in words. The
//! rule is asked about each token after it was chosen and does nothing until
//! a start is refused.

use std::collections::VecDeque;
use std::sync::Arc;

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;

use crate::chat::generated_token_bytes;
use crate::errors::ToolCallError;
use crate::own_tool_format::OwnToolFormat;
use crate::reasoning_split::{
    comes_to_name_a_tool, opens_the_final_message, ReasoningFormat, ASSISTANT_ROLE,
    CHANNEL_CONSTRAIN_TEXT, CHANNEL_END_TEXT, CHANNEL_MESSAGE_TEXT, CHANNEL_RETURN_TEXT,
    CHANNEL_START_TEXT, CHANNEL_TEXT, FINAL_CHANNEL,
};
use crate::token_selection::ThinkingMarkers;
use crate::tokenizer::is_control_token;

const CHANNEL_CALL_TEXT: &str = "<|call|>";

/// How many tokens without text an answer may spend after a refused start
/// before only tokens with text are chosen (TCL-19).
const MOST_SILENT_TOKENS: u32 = 16;

/// Room for the text of any control token.
const CONTROL_TOKEN_BYTES: usize = 256;

/// What starts a call in the loaded model's format, found once when its
/// engine starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CallStarts {
    /// A call is a message to a tool.
    Channel(ChannelTokens),
    /// Each of these tokens starts a call wherever it stands.
    Tokens {
        starts: Vec<LmToken>,
        thinking: Option<ThinkingMarkers>,
    },
}

/// The tokens of the channel format this rule reads and writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChannelTokens {
    start: LmToken,
    message: LmToken,
    end: LmToken,
    answer_return: LmToken,
    call: Option<LmToken>,
    /// Every marker of the format, those above included.
    markers: Vec<LmToken>,
    /// What closes a header, then its message, and opens the final message.
    closing: Vec<LmToken>,
}

impl CallStarts {
    /// `None` where the model has nothing that starts a call by itself
    /// (TCL-16).
    pub(crate) fn of(
        model: &LmModel,
        reasoning_format: Option<ReasoningFormat>,
        tool_format: Option<&OwnToolFormat>,
    ) -> Result<Option<Self>, ToolCallError> {
        let thinking = match reasoning_format {
            Some(ReasoningFormat::Channel(_)) => {
                return Ok(ChannelTokens::of(model)?.map(Self::Channel));
            }
            Some(ReasoningFormat::Think(markers)) => Some(markers),
            None => None,
        };
        let starts = match tool_format {
            Some(format) => format.call_start_tokens(model)?,
            None => Vec::new(),
        };
        Ok((!starts.is_empty()).then_some(Self::Tokens { starts, thinking }))
    }

    fn is_marker(&self, token: LmToken) -> bool {
        match self {
            Self::Channel(channel) => channel.markers.contains(&token),
            Self::Tokens { thinking, .. } => {
                thinking.is_some_and(|markers| token == markers.open() || token == markers.close())
            }
        }
    }

    /// Whether `token` puts text other than white space into the answer. A
    /// token whose text cannot be read puts none there; reading the answer
    /// reports it if it is ever chosen.
    fn shows_text(&self, model: &LmModel, token: LmToken) -> bool {
        !self.is_marker(token)
            && generated_token_bytes(model, token).is_ok_and(|bytes| {
                String::from_utf8_lossy(&bytes)
                    .chars()
                    .any(|character| !character.is_whitespace())
            })
    }
}

impl ChannelTokens {
    /// A format in which `call` alone starts a call, and `closing` is
    /// written after it.
    #[cfg(test)]
    pub(crate) fn with_call(call: LmToken, closing: &[LmToken]) -> Self {
        const NO_TOKEN: LmToken = LmToken(-1);
        Self {
            start: NO_TOKEN,
            message: NO_TOKEN,
            end: NO_TOKEN,
            answer_return: NO_TOKEN,
            call: Some(call),
            markers: vec![call],
            closing: closing.to_vec(),
        }
    }

    fn of(model: &LmModel) -> Result<Option<Self>, ToolCallError> {
        let tokens_of = |text: &str| {
            model
                .str_to_token(text, AddBos::Never)
                .map_err(|_| ToolCallError::Tokens)
        };
        let single = |text: &str| {
            Ok::<_, ToolCallError>(match tokens_of(text)?.as_slice() {
                [token] => Some(*token),
                _ => None,
            })
        };
        let (Some(start), Some(channel), Some(message), Some(end), Some(answer_return)) = (
            single(CHANNEL_START_TEXT)?,
            single(CHANNEL_TEXT)?,
            single(CHANNEL_MESSAGE_TEXT)?,
            single(CHANNEL_END_TEXT)?,
            single(CHANNEL_RETURN_TEXT)?,
        ) else {
            return Ok(None);
        };
        // Where the runtime takes the end of a message for the end of the
        // answer, closing the message would end the answer empty.
        if model.is_eog_token(end) {
            return Ok(None);
        }
        let call = single(CHANNEL_CALL_TEXT)?;
        let mut markers = vec![start, channel, message, end, answer_return];
        markers.extend(call);
        markers.extend(single(CHANNEL_CONSTRAIN_TEXT)?);
        let mut closing = vec![message, end, start];
        closing.extend(tokens_of(ASSISTANT_ROLE)?);
        closing.push(channel);
        closing.extend(tokens_of(FINAL_CHANNEL)?);
        closing.push(message);
        Ok(Some(Self {
            start,
            message,
            end,
            answer_return,
            call,
            markers,
            closing,
        }))
    }
}

/// Where the next token of the answer stands.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Place {
    /// The answer of a format without channels, outside its thinking block.
    Answer,
    ThinkingBlock,
    /// The header of a channel message, with its text so far.
    Header(String),
    Message {
        is_final: bool,
    },
    BetweenMessages,
}

/// What becomes of a token the model chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Stands,
    /// Another token takes its place, chosen among those
    /// [`RefusedCalls::allows`].
    ChooseAgain,
    /// This token takes its place.
    Replaced(LmToken),
    /// The message ends here with this token, and
    /// [`RefusedCalls::next_closing_token`] gives the ones that open the
    /// final message (TCL-18).
    MessageClosed(LmToken),
}

/// The rule of one answer.
pub(crate) struct RefusedCalls {
    starts: Arc<CallStarts>,
    place: Place,
    refused: u32,
    /// Whether the answer, in the channel format its final message, holds
    /// text other than white space.
    has_text: bool,
    silent_tokens: u32,
    may_open_thinking: bool,
    closing: VecDeque<LmToken>,
}

impl RefusedCalls {
    pub(crate) fn new(starts: Arc<CallStarts>, starts_in_thinking_block: bool) -> Self {
        let place = match starts.as_ref() {
            CallStarts::Channel(_) => Place::Header(String::new()),
            CallStarts::Tokens { .. } if starts_in_thinking_block => Place::ThinkingBlock,
            CallStarts::Tokens { .. } => Place::Answer,
        };
        Self {
            starts,
            place,
            refused: 0,
            has_text: false,
            silent_tokens: 0,
            may_open_thinking: true,
            closing: VecDeque::new(),
        }
    }

    /// How many starts of a call were refused so far (TCL-22).
    pub(crate) fn refused(&self) -> u32 {
        self.refused
    }

    pub(crate) fn is_closing_a_message(&self) -> bool {
        !self.closing.is_empty()
    }

    pub(crate) fn next_closing_token(&mut self) -> Option<LmToken> {
        self.closing.pop_front()
    }

    /// Judges the token chosen last and not written yet. A token that
    /// [`Self::allows`] is never answered with [`Verdict::ChooseAgain`].
    pub(crate) fn judge(&mut self, model: &LmModel, choice: LmToken) -> Verdict {
        let already_owed_text = self.owes_text();
        let starts_a_call = self.starts_a_call(model, choice);
        if starts_a_call {
            self.refused = self.refused.saturating_add(1);
        }
        let starts = Arc::clone(&self.starts);
        match starts.as_ref() {
            CallStarts::Channel(channel) if starts_a_call && !already_owed_text => {
                return self.close_the_message(channel);
            }
            CallStarts::Tokens {
                thinking: Some(markers),
                ..
            } if self.refused > 0
                && self.place == Place::ThinkingBlock
                && model.is_eog_token(choice) =>
            {
                self.may_open_thinking = false;
                return Verdict::Replaced(markers.close());
            }
            CallStarts::Channel(_) | CallStarts::Tokens { .. } => {}
        }
        if self.allows(model, choice) {
            Verdict::Stands
        } else {
            Verdict::ChooseAgain
        }
    }

    /// Whether `token` may take the place of a refused one (TCL-19).
    pub(crate) fn allows(&self, model: &LmModel, token: LmToken) -> bool {
        if let CallStarts::Tokens { starts, thinking } = self.starts.as_ref() {
            if starts.contains(&token) {
                return false;
            }
            if self.place == Place::ThinkingBlock {
                return true;
            }
            if !self.may_open_thinking && thinking.is_some_and(|markers| token == markers.open()) {
                return false;
            }
        }
        if !self.owes_text() {
            return true;
        }
        let is_channel_marker =
            matches!(self.starts.as_ref(), CallStarts::Channel(_)) && self.starts.is_marker(token);
        if is_channel_marker || model.is_eog_token(token) {
            return false;
        }
        self.silent_tokens < MOST_SILENT_TOKENS || self.starts.shows_text(model, token)
    }

    /// Follows the answer by the token that was written, unless it came
    /// from this rule's own closing tokens.
    pub(crate) fn note(&mut self, model: &LmModel, token: LmToken) {
        let starts = Arc::clone(&self.starts);
        let place = std::mem::replace(&mut self.place, Place::BetweenMessages);
        self.place = match (starts.as_ref(), place) {
            (
                CallStarts::Tokens {
                    thinking: Some(markers),
                    ..
                },
                Place::ThinkingBlock,
            ) if token == markers.close() => Place::Answer,
            (CallStarts::Tokens { thinking, .. }, Place::Answer) => {
                self.note_answer_token(model, token);
                if thinking.is_some_and(|markers| token == markers.open()) {
                    Place::ThinkingBlock
                } else {
                    Place::Answer
                }
            }
            (CallStarts::Tokens { .. }, place) => place,
            (CallStarts::Channel(channel), Place::Header(header)) if token == channel.message => {
                Place::Message {
                    is_final: opens_the_final_message(&header),
                }
            }
            (CallStarts::Channel(channel), Place::Header(header))
                if token == channel.start && header.is_empty() =>
            {
                Place::Header(header)
            }
            (CallStarts::Channel(_), Place::Header(header)) => {
                Place::Header(header + &written_text(model, token))
            }
            (CallStarts::Channel(channel), Place::BetweenMessages) => {
                Place::Header(if token == channel.start {
                    String::new()
                } else {
                    written_text(model, token)
                })
            }
            (CallStarts::Channel(channel), Place::Message { .. }) if token == channel.end => {
                Place::BetweenMessages
            }
            (CallStarts::Channel(_), Place::Message { is_final }) => {
                if is_final {
                    self.note_answer_token(model, token);
                }
                Place::Message { is_final }
            }
            (CallStarts::Channel(_), place @ (Place::Answer | Place::ThinkingBlock)) => place,
        };
    }

    fn note_answer_token(&mut self, model: &LmModel, token: LmToken) {
        if self.has_text {
            return;
        }
        if self.starts.shows_text(model, token) {
            self.has_text = true;
        } else if self.refused > 0 {
            self.silent_tokens = self.silent_tokens.saturating_add(1);
        }
    }

    /// Whether a start was refused and the answer has no text yet.
    fn owes_text(&self) -> bool {
        self.refused > 0 && !self.has_text
    }

    fn starts_a_call(&self, model: &LmModel, token: LmToken) -> bool {
        match (self.starts.as_ref(), &self.place) {
            (CallStarts::Tokens { starts, .. }, _) => starts.contains(&token),
            (CallStarts::Channel(channel), _) if channel.call == Some(token) => !self.has_text,
            (CallStarts::Channel(_), Place::Header(header)) => {
                comes_to_name_a_tool(&(header.clone() + &written_text(model, token)))
            }
            (CallStarts::Channel(_), Place::BetweenMessages) => {
                comes_to_name_a_tool(&written_text(model, token))
            }
            (CallStarts::Channel(_), _) => false,
        }
    }

    fn close_the_message(&mut self, channel: &ChannelTokens) -> Verdict {
        if self.has_text {
            return Verdict::Replaced(channel.answer_return);
        }
        let already_written = match self.place {
            Place::Message { .. } => 1,
            Place::BetweenMessages => 2,
            Place::Header(_) | Place::Answer | Place::ThinkingBlock => 0,
        };
        self.place = Place::Message { is_final: true };
        let first = channel.closing[already_written];
        self.closing = channel.closing[already_written + 1..]
            .iter()
            .copied()
            .collect();
        Verdict::MessageClosed(first)
    }
}

/// The text of a token as it stands in a header, markers included. Where it
/// cannot be read the header gains nothing: the reader of the answer meets
/// the same token next and reports it.
fn written_text(model: &LmModel, token: LmToken) -> String {
    let bytes = if is_control_token(model, token) {
        model.token_to_piece_bytes(token, CONTROL_TOKEN_BYTES, true, None)
    } else {
        generated_token_bytes(model, token)
    };
    bytes.map_or_else(
        |_| String::new(),
        |bytes| String::from_utf8_lossy(&bytes).into_owned(),
    )
}

#[cfg(test)]
#[path = "refused_calls_tests.rs"]
mod tests;
