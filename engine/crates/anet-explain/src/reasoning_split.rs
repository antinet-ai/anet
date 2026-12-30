//! Reads a generated answer, token by token, into the model's reasoning and
//! its answer text, for models that think in `<think>` blocks and for
//! models that write channel messages (specs/0139, RSN-1 to RSN-3, RSN-10,
//! RSN-14).
//! Markers are recognised by token id, so marker text a user typed or a
//! model spelled out of ordinary tokens is never taken for one.

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;

use crate::call_reader::EmptyBlock;
use crate::errors::{GenerationFailure, TokenSelectionError};
use crate::token_selection::{ThinkingGate, ThinkingMarkers};

pub(crate) const CHANNEL_START_TEXT: &str = "<|start|>";
pub(crate) const CHANNEL_TEXT: &str = "<|channel|>";
pub(crate) const CHANNEL_MESSAGE_TEXT: &str = "<|message|>";
pub(crate) const CHANNEL_END_TEXT: &str = "<|end|>";
pub(crate) const CHANNEL_RETURN_TEXT: &str = "<|return|>";
pub(crate) const CHANNEL_CONSTRAIN_TEXT: &str = "<|constrain|>";

/// The longest header a channel message may have before `<|message|>`.
pub(crate) const MAX_CHANNEL_HEADER_BYTES: usize = 256;

/// What names the recipient of a message in its header.
const RECIPIENT_TEXT: &str = " to=";

/// The role every generated channel message carries.
pub(crate) const ASSISTANT_ROLE: &str = "assistant";

/// The channel of the message that is the answer itself.
pub(crate) const FINAL_CHANNEL: &str = "final";

/// The channel that a stray header before the real one may name, with or
/// without this recipient; the reference reader accepts both.
const STRAY_COMMENTARY: &str = "commentary";
const STRAY_COMMENTARY_TO_ASSISTANT: &str = "commentary to=assistant";

/// The vocabulary tokens that frame a channel message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChannelMarkers {
    start: LmToken,
    message: LmToken,
    end: LmToken,
}

/// How a model writes its reasoning, found once when its engine starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningFormat {
    /// `<think>` … `</think>` around the reasoning.
    Think(ThinkingMarkers),
    /// `<|start|>assistant<|channel|>analysis<|message|>` … `<|end|>` messages.
    Channel(ChannelMarkers),
}

impl ReasoningFormat {
    /// The format of `model`, whose chat template is `template_text`, or
    /// `None` when its answers hold no reasoning the engine can tell apart
    /// (RSN-1).
    pub(crate) fn of(
        model: &LmModel,
        template_text: &str,
        thinking_markers: Option<ThinkingMarkers>,
    ) -> Result<Option<Self>, TokenSelectionError> {
        if template_text.contains(CHANNEL_TEXT) {
            let start = single_token(model, CHANNEL_START_TEXT)?;
            let channel = single_token(model, CHANNEL_TEXT)?;
            let message = single_token(model, CHANNEL_MESSAGE_TEXT)?;
            let end = single_token(model, CHANNEL_END_TEXT)?;
            let answer_return = single_token(model, CHANNEL_RETURN_TEXT)?;
            if let (Some(start), Some(_), Some(message), Some(end), Some(_)) =
                (start, channel, message, end, answer_return)
            {
                return Ok(Some(Self::Channel(ChannelMarkers {
                    start,
                    message,
                    end,
                })));
            }
        }
        Ok(thinking_markers.map(Self::Think))
    }
}

fn single_token(model: &LmModel, text: &str) -> Result<Option<LmToken>, TokenSelectionError> {
    let tokens = model.str_to_token(text, AddBos::Never)?;
    match tokens.as_slice() {
        [token] => Ok(Some(*token)),
        _ => Ok(None),
    }
}

/// What a token of the answer is, as far as the reader cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenKind {
    ThinkOpen,
    ThinkClose,
    ChannelStart,
    ChannelMessage,
    ChannelEnd,
    Other,
}

/// Where the text of one token goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenPlace {
    Reasoning,
    Answer,
    /// A marker or a header: in neither part, still one of the answer's
    /// tokens.
    Hidden,
    /// Part of a message to a tool.
    Call,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelBody {
    Analysis,
    Answer,
    /// A message to a tool (specs/0170, TCL-15).
    Call,
}

/// What an answer may hold besides reasoning, which decides how its first
/// token and its message headers are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnswerContent {
    Text,
    /// Text under the grammar of the request.
    UnderGrammar,
    /// Text and calls of the tools in effect.
    TextAndCalls,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReaderState {
    /// Every token is answer text.
    Plain,
    ThinkAnswer,
    ThinkBlock,
    /// Between `<|start|>` (or the prompt's) and `<|message|>`: the header
    /// text and how many tokens it took, its opening marker included.
    ChannelHeader {
        text: String,
        tokens: u32,
    },
    ChannelBody(ChannelBody),
    /// After `<|end|>`, before the next message's header.
    ChannelBetween,
}

/// Reads one answer.
#[derive(Debug, Clone)]
pub(crate) struct ReasoningReader {
    format: Option<ReasoningFormat>,
    state: ReaderState,
    reasoning_tokens: u32,
    reads_calls: bool,
}

impl ReasoningReader {
    /// The reader of an answer to a prompt that ends with `prompt_tail`. A
    /// request under a grammar on a channel-format model is read as plain
    /// answer text: the grammar applies from the first token, so the model
    /// writes no channel header (specs/0139, Scope).
    pub(crate) fn for_prompt(
        model: &LmModel,
        format: Option<ReasoningFormat>,
        content: AnswerContent,
        prompt_tail: &[LmToken],
    ) -> Self {
        let state = match format {
            None => ReaderState::Plain,
            Some(ReasoningFormat::Channel(_)) if content == AnswerContent::UnderGrammar => {
                ReaderState::Plain
            }
            Some(ReasoningFormat::Channel(_)) => ReaderState::ChannelHeader {
                text: String::new(),
                tokens: 0,
            },
            Some(ReasoningFormat::Think(markers)) => {
                match ThinkingGate::for_prompt(model, Some(markers), false, prompt_tail) {
                    ThinkingGate::Open(_) => ReaderState::ThinkBlock,
                    ThinkingGate::MayOpen(_) | ThinkingGate::Closed => ReaderState::ThinkAnswer,
                }
            }
        };
        Self {
            reads_calls: content == AnswerContent::TextAndCalls,
            ..Self::starting_in(format, state)
        }
    }

    /// Whether this answer's calls are messages of their own.
    pub(crate) fn calls_are_messages(&self) -> bool {
        self.reads_calls && matches!(self.format, Some(ReasoningFormat::Channel(_)))
    }

    fn starting_in(format: Option<ReasoningFormat>, state: ReaderState) -> Self {
        Self {
            format,
            state,
            reasoning_tokens: 0,
            reads_calls: false,
        }
    }

    /// Ends the `<think>` block where a call was started inside it, with
    /// `earlier_tokens` of the block's last tokens (specs/0190, THK-7), and
    /// returns the block's marks. `None` where no block is open.
    pub(crate) fn end_block_at_a_call(&mut self, earlier_tokens: u32) -> Option<EmptyBlock> {
        let Some(ReasoningFormat::Think(markers)) = self.format else {
            return None;
        };
        if self.state != ReaderState::ThinkBlock {
            return None;
        }
        self.state = ReaderState::ThinkAnswer;
        self.reasoning_tokens = self.reasoning_tokens.saturating_sub(earlier_tokens);
        Some(EmptyBlock {
            open: (markers.open(), THINK_OPEN_TEXT),
            close: (markers.close(), THINK_CLOSE_TEXT),
        })
    }

    /// Whether the next token stands in a `<think>` block.
    pub(crate) fn is_in_thinking_block(&self) -> bool {
        self.state == ReaderState::ThinkBlock
    }

    /// Reads one of the tokens the engine writes itself to close the message
    /// a refused call began in and to open the final one. An unfinished
    /// header is dropped, and the next token the model writes is answer text
    /// (specs/0170, TCL-18).
    pub(crate) fn read_closing_token(&mut self, kind: TokenKind) -> TokenPlace {
        let ends_the_reasoning = self.state == ReaderState::ChannelBody(ChannelBody::Analysis)
            && kind == TokenKind::ChannelEnd;
        if ends_the_reasoning {
            self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
        }
        self.state = ReaderState::ChannelBody(ChannelBody::Answer);
        TokenPlace::Hidden
    }

    /// What `token` is to this reader's format.
    pub(crate) fn kind_of(&self, token: LmToken) -> TokenKind {
        match self.format {
            Some(ReasoningFormat::Think(markers)) if token == markers.open() => {
                TokenKind::ThinkOpen
            }
            Some(ReasoningFormat::Think(markers)) if token == markers.close() => {
                TokenKind::ThinkClose
            }
            Some(ReasoningFormat::Channel(markers)) if token == markers.start => {
                TokenKind::ChannelStart
            }
            Some(ReasoningFormat::Channel(markers)) if token == markers.message => {
                TokenKind::ChannelMessage
            }
            Some(ReasoningFormat::Channel(markers)) if token == markers.end => {
                TokenKind::ChannelEnd
            }
            _ => TokenKind::Other,
        }
    }

    /// Where the next token of the answer, of `kind` and with `text`, goes.
    pub(crate) fn read(
        &mut self,
        kind: TokenKind,
        text: &str,
    ) -> Result<TokenPlace, GenerationFailure> {
        let state = std::mem::replace(&mut self.state, ReaderState::Plain);
        let (next, place, counts_as_reasoning) = match (state, kind) {
            (ReaderState::Plain, _) => (ReaderState::Plain, TokenPlace::Answer, false),

            (ReaderState::ThinkAnswer, TokenKind::ThinkOpen) => {
                (ReaderState::ThinkBlock, TokenPlace::Hidden, true)
            }
            (ReaderState::ThinkAnswer, TokenKind::ThinkClose) => {
                (ReaderState::ThinkAnswer, TokenPlace::Hidden, false)
            }
            (ReaderState::ThinkAnswer, _) => (ReaderState::ThinkAnswer, TokenPlace::Answer, false),
            (ReaderState::ThinkBlock, TokenKind::ThinkClose) => {
                (ReaderState::ThinkAnswer, TokenPlace::Hidden, true)
            }
            (ReaderState::ThinkBlock, TokenKind::ThinkOpen) => {
                (ReaderState::ThinkBlock, TokenPlace::Hidden, true)
            }
            (ReaderState::ThinkBlock, _) => (ReaderState::ThinkBlock, TokenPlace::Reasoning, true),

            (ReaderState::ChannelBetween, TokenKind::ChannelStart) => (
                ReaderState::ChannelHeader {
                    text: String::new(),
                    tokens: 1,
                },
                TokenPlace::Hidden,
                false,
            ),
            (ReaderState::ChannelBetween, TokenKind::ChannelEnd) => {
                return Err(unreadable_header(CHANNEL_END_TEXT));
            }
            (ReaderState::ChannelBetween, _) => {
                let mut header = String::new();
                return self.grow_header(&mut header, 0, kind, text);
            }
            (
                ReaderState::ChannelHeader {
                    text: mut header,
                    tokens,
                },
                kind,
            ) => {
                return self.grow_header(&mut header, tokens, kind, text);
            }
            (ReaderState::ChannelBody(body), TokenKind::ChannelEnd) => (
                ReaderState::ChannelBetween,
                TokenPlace::Hidden,
                body == ChannelBody::Analysis,
            ),
            (ReaderState::ChannelBody(ChannelBody::Analysis), _) => (
                ReaderState::ChannelBody(ChannelBody::Analysis),
                TokenPlace::Reasoning,
                true,
            ),
            (ReaderState::ChannelBody(ChannelBody::Answer), _) => (
                ReaderState::ChannelBody(ChannelBody::Answer),
                TokenPlace::Answer,
                false,
            ),
            (ReaderState::ChannelBody(ChannelBody::Call), _) => (
                ReaderState::ChannelBody(ChannelBody::Call),
                TokenPlace::Call,
                false,
            ),
        };
        self.state = next;
        if counts_as_reasoning {
            self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
        }
        Ok(place)
    }

    /// Takes one more token into a channel header, and reads the header
    /// when the token is `<|message|>`.
    fn grow_header(
        &mut self,
        header: &mut String,
        tokens: u32,
        kind: TokenKind,
        text: &str,
    ) -> Result<TokenPlace, GenerationFailure> {
        let tokens = tokens.saturating_add(1);
        match kind {
            TokenKind::ChannelMessage => {
                let body = if self.reads_calls && names_a_tool(header) {
                    ChannelBody::Call
                } else {
                    read_channel_header(header)?
                };
                if body == ChannelBody::Analysis {
                    self.reasoning_tokens = self.reasoning_tokens.saturating_add(tokens);
                }
                self.state = ReaderState::ChannelBody(body);
                Ok(match body {
                    ChannelBody::Call => TokenPlace::Call,
                    ChannelBody::Analysis | ChannelBody::Answer => TokenPlace::Hidden,
                })
            }
            TokenKind::ChannelEnd => {
                header.push_str(CHANNEL_END_TEXT);
                Err(unreadable_header(header))
            }
            TokenKind::ChannelStart if !header.is_empty() => {
                header.push_str(CHANNEL_START_TEXT);
                Err(unreadable_header(header))
            }
            TokenKind::ChannelStart
            | TokenKind::ThinkOpen
            | TokenKind::ThinkClose
            | TokenKind::Other => {
                if kind != TokenKind::ChannelStart {
                    header.push_str(text);
                }
                if header.len() > MAX_CHANNEL_HEADER_BYTES {
                    return Err(unreadable_header(header));
                }
                self.state = ReaderState::ChannelHeader {
                    text: std::mem::take(header),
                    tokens,
                };
                Ok(TokenPlace::Hidden)
            }
        }
    }

    /// The tokens of every reasoning block read so far, markers and
    /// headers included (RSN-10).
    pub(crate) fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }
}

/// The recipients a header names, each with whether its name is over.
fn recipients(header: &str) -> impl Iterator<Item = (&str, bool)> {
    header.split(RECIPIENT_TEXT).skip(1).map(|after| {
        match after.find(|character: char| character.is_whitespace() || character == '<') {
            Some(end) => (&after[..end], true),
            None => (after, false),
        }
    })
}

/// Whether a header sends its message to a tool: it names a recipient other
/// than the assistant itself (specs/0170, TCL-15).
fn names_a_tool(header: &str) -> bool {
    recipients(header).any(|(name, _)| !name.is_empty() && name != ASSISTANT_ROLE)
}

/// Whether an unfinished header can no longer be one without a recipient or
/// with the assistant as its recipient (specs/0170, TCL-16).
pub(crate) fn comes_to_name_a_tool(header: &str) -> bool {
    recipients(header).any(|(name, is_over)| {
        if is_over {
            name != ASSISTANT_ROLE
        } else {
            !ASSISTANT_ROLE.starts_with(name)
        }
    })
}

/// Whether a header opens the message that is the answer itself.
pub(crate) fn opens_the_final_message(header: &str) -> bool {
    header
        .rsplit_once(CHANNEL_TEXT)
        .is_some_and(|(_, channel)| name_and_constraint(channel).0 == FINAL_CHANNEL)
}

/// The name of a channel, and the format its body is written in.
fn name_and_constraint(channel: &str) -> (&str, Option<&str>) {
    match channel.split_once(' ') {
        Some((name, rest)) => (name, Some(rest)),
        None => match channel.split_once(CHANNEL_CONSTRAIN_TEXT) {
            Some((name, rest)) => (name, Some(rest)),
            None => (channel, None),
        },
    }
}

fn unreadable_header(header: &str) -> GenerationFailure {
    GenerationFailure::UnreadableChannelHeader {
        header: header.chars().take(MAX_CHANNEL_HEADER_BYTES + 16).collect(),
    }
}

/// The body a header opens: `analysis` is reasoning; `final`, and
/// `commentary` without a recipient, are answer text (RSN-2, RSN-14).
fn read_channel_header(header: &str) -> Result<ChannelBody, GenerationFailure> {
    let unreadable = || unreadable_header(header);
    let after_role = header.strip_prefix(ASSISTANT_ROLE).unwrap_or(header);
    let mut segments = after_role.split(CHANNEL_TEXT);
    if segments.next() != Some("") {
        return Err(unreadable());
    }
    let segments: Vec<&str> = segments.collect();
    let Some((channel, stray)) = segments.split_last() else {
        return Err(unreadable());
    };
    if !stray
        .iter()
        .all(|segment| *segment == STRAY_COMMENTARY || *segment == STRAY_COMMENTARY_TO_ASSISTANT)
    {
        return Err(unreadable());
    }
    let (name, constraint) = name_and_constraint(channel);
    if constraint.is_some_and(|constraint| !is_constraint(constraint)) {
        return Err(unreadable());
    }
    match name {
        "analysis" => Ok(ChannelBody::Analysis),
        FINAL_CHANNEL | "commentary" => Ok(ChannelBody::Answer),
        _ => Err(unreadable()),
    }
}

/// ` <|constrain|>json`, `<|constrain|>json` or `json` after the channel
/// name: the format the body is written in.
fn is_constraint(text: &str) -> bool {
    let text = text.strip_prefix(CHANNEL_CONSTRAIN_TEXT).unwrap_or(text);
    !text.is_empty()
        && text
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
}

/// The reasoning and the content of an earlier answer whose content still
/// holds the model's reasoning markup, as an answer is read (specs/0139,
/// RSN-8); `None` when it holds none. The markers are found as text here:
/// each is one token of the vocabulary, so the tokenizer would split the
/// content at the same places.
pub(crate) fn split_earlier_answer(
    format: Option<ReasoningFormat>,
    content: &str,
) -> Result<Option<(String, String)>, GenerationFailure> {
    let (markers, state): (&[(&str, TokenKind)], ReaderState) = match format {
        None => return Ok(None),
        Some(ReasoningFormat::Channel(_)) => {
            if !content.contains(CHANNEL_TEXT) && !content.contains(CHANNEL_MESSAGE_TEXT) {
                return Ok(None);
            }
            (
                &[
                    (CHANNEL_START_TEXT, TokenKind::ChannelStart),
                    (CHANNEL_MESSAGE_TEXT, TokenKind::ChannelMessage),
                    (CHANNEL_END_TEXT, TokenKind::ChannelEnd),
                ],
                ReaderState::ChannelHeader {
                    text: String::new(),
                    tokens: 0,
                },
            )
        }
        Some(ReasoningFormat::Think(_)) => {
            let first_open = content.find(THINK_OPEN_TEXT);
            let Some(first_close) = content.find(THINK_CLOSE_TEXT) else {
                if first_open.is_none() {
                    return Ok(None);
                }
                return Ok(Some(read_earlier_answer(
                    content,
                    &THINK_MARKERS,
                    ReaderState::ThinkAnswer,
                )?));
            };
            // An answer whose block the prompt opened starts with its
            // reasoning and holds no opening marker before the first close.
            let state = match first_open {
                Some(open) if open < first_close => ReaderState::ThinkAnswer,
                _ => ReaderState::ThinkBlock,
            };
            (&THINK_MARKERS[..], state)
        }
    };
    read_earlier_answer(content, markers, state).map(Some)
}

const THINK_OPEN_TEXT: &str = "<think>";
const THINK_CLOSE_TEXT: &str = "</think>";
const THINK_MARKERS: [(&str, TokenKind); 2] = [
    (THINK_OPEN_TEXT, TokenKind::ThinkOpen),
    (THINK_CLOSE_TEXT, TokenKind::ThinkClose),
];

fn read_earlier_answer(
    content: &str,
    markers: &[(&str, TokenKind)],
    state: ReaderState,
) -> Result<(String, String), GenerationFailure> {
    let mut reader = ReasoningReader::starting_in(None, state);
    let mut reasoning = String::new();
    let mut answer = String::new();
    let mut rest = content;
    while !rest.is_empty() {
        let next_marker = markers
            .iter()
            .filter_map(|(text, kind)| rest.find(text).map(|at| (at, *text, *kind)))
            .min_by_key(|(at, _, _)| *at);
        let (piece, kind, after) = match next_marker {
            Some((0, text, kind)) => (text, kind, &rest[text.len()..]),
            Some((at, _, _)) => (&rest[..at], TokenKind::Other, &rest[at..]),
            None => (rest, TokenKind::Other, ""),
        };
        match reader.read(kind, piece)? {
            TokenPlace::Reasoning => reasoning.push_str(piece),
            TokenPlace::Answer => answer.push_str(piece),
            TokenPlace::Hidden | TokenPlace::Call => {}
        }
        rest = after;
    }
    Ok((
        reasoning.trim().to_string(),
        answer.trim_start().to_string(),
    ))
}

#[cfg(test)]
#[path = "reasoning_split_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reasoning_template_tests.rs"]
mod template_tests;
