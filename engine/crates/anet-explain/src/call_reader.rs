//! Reads the tool calls out of an answer while it is written (specs/0170, TCL-4 and TCL-5): the
//! text before a call goes out as it comes, text that may still turn out to be a call is held
//! back, and each call comes out whole.

use anet_lm::token::LmToken;
use anet_lm::tool_format::{ToolAnswerReader, ToolFormatError};
use serde::Deserialize;
use serde_json::Value;
use std::ops::Range;

use crate::errors::GenerationFailure;
use crate::own_tool_format::CallTrigger;
use crate::tool_conversation::ToolCall;

/// Reading an answer costs time in proportion to its length, so an answer is read again only once
/// it has grown by this part of itself. The cost per token then stays the same however long the
/// answer gets (TCL-14).
const READ_AGAIN_AFTER_ONE_PART_IN: usize = 256;

/// How the start of a call is told apart from text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CallStart {
    /// The call starts with one of these words.
    Words(Vec<String>),
    /// The call is a message of its own, which the reasoning reader tells apart.
    Message,
    /// Only the format's own reader can tell.
    Unmarked,
}

impl CallStart {
    pub(crate) fn of(triggers: &[CallTrigger], calls_are_messages: bool) -> Self {
        if calls_are_messages {
            return Self::Message;
        }
        let words: Option<Vec<String>> = triggers
            .iter()
            .map(|trigger| {
                let word = trigger.word.as_deref()?.trim();
                (!word.is_empty()).then(|| word.to_string())
            })
            .collect();
        match words {
            Some(words) if !words.is_empty() => Self::Words(words),
            _ => Self::Unmarked,
        }
    }
}

/// An answer as the format's reader returns it.
#[derive(Debug, Deserialize)]
struct ReadAnswer {
    content: String,
    tool_calls: Vec<ReadCall>,
}

#[derive(Debug, Deserialize)]
struct ReadCall {
    name: String,
    arguments: String,
}

/// What became certain about the answer.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct NewlyRead {
    pub(crate) text: String,
    pub(crate) calls: Vec<ToolCall>,
}

/// Answer text that may still belong to a call. The marker of a call is often a control token,
/// which starts the call but is never text of the answer (specs/0018, CTL-7).
#[derive(Debug, Default)]
struct HeldAnswer {
    written: String,
    markers: Vec<Range<usize>>,
}

impl HeldAnswer {
    fn push(&mut self, written: &str, text: &str) {
        let start = self.written.len();
        self.written.push_str(written);
        if text.is_empty() && !written.is_empty() {
            self.markers.push(start..self.written.len());
        }
    }

    /// Takes the first `end` bytes and returns their text without the markers.
    fn take_text(&mut self, end: usize) -> String {
        let mut text = String::new();
        let mut text_from = 0;
        for marker in &self.markers {
            text.push_str(&self.written[text_from..marker.start.clamp(text_from, end)]);
            text_from = marker.end.clamp(text_from, end);
        }
        text.push_str(&self.written[text_from..end]);
        self.written.drain(..end);
        self.markers.retain(|marker| marker.end > end);
        for marker in &mut self.markers {
            *marker = marker.start.saturating_sub(end)..marker.end - end;
        }
        text
    }

    fn take_all_text(&mut self) -> String {
        self.take_text(self.written.len())
    }
}

pub(crate) struct CallReader {
    reader: ToolAnswerReader,
    start: CallStart,
    /// Everything the model wrote, reasoning and markup included, as the format's reader takes it.
    whole: String,
    tokens: Vec<LmToken>,
    /// Where in `whole` each of `tokens` ends.
    token_ends: Vec<usize>,
    held: HeldAnswer,
    call_has_begun: bool,
    /// The answer text the format's reader returned and that was sent on, for a format only it
    /// can read.
    sent_text: String,
    sent_calls: usize,
    read_bytes: usize,
}

impl CallReader {
    pub(crate) fn new(reader: ToolAnswerReader, start: CallStart) -> Self {
        Self {
            reader,
            start,
            whole: String::new(),
            tokens: Vec::new(),
            token_ends: Vec::new(),
            held: HeldAnswer::default(),
            call_has_begun: false,
            sent_text: String::new(),
            sent_calls: 0,
            read_bytes: 0,
        }
    }

    /// Takes the text of one token as the model wrote it, or text that is no token of its own.
    pub(crate) fn push_written(&mut self, text: &str, token: Option<LmToken>) {
        self.whole.push_str(text);
        if let Some(token) = token {
            self.tokens.push(token);
            self.token_ends.push(self.whole.len());
        }
    }

    /// Takes one token of the answer, as the model wrote it and as text of the answer (empty for a
    /// control token), and returns the text that is certainly no part of a call.
    pub(crate) fn push_answer_text(&mut self, written: &str, text: &str) -> String {
        let words = match &self.start {
            CallStart::Message => return text.to_string(),
            CallStart::Unmarked => return String::new(),
            CallStart::Words(words) => words,
        };
        self.held.push(written, text);
        if self.call_has_begun {
            return String::new();
        }
        let certain_end = match first_occurrence(&self.held.written, words) {
            Some(call_at) => {
                self.call_has_begun = true;
                call_at
            }
            None => {
                let held = &self.held.written;
                held.len() - longest_unfinished_word(held, words)
            }
        };
        // The space before a call is not text of the answer, so it waits as well.
        let certain_end = self.held.written[..certain_end].trim_end().len();
        self.held.take_text(certain_end)
    }

    /// Notes that the model writes a call as a message of its own.
    pub(crate) fn note_call_message(&mut self) {
        self.call_has_begun = true;
    }

    /// The text and the calls that became certain with the last token. A call is certain once the
    /// next one has begun; the last one waits for the answer's end.
    pub(crate) fn newly_read(&mut self) -> Result<NewlyRead, GenerationFailure> {
        let only_text_so_far = !self.call_has_begun && self.start != CallStart::Unmarked;
        let grown_by = self.whole.len() - self.read_bytes;
        let read_again_after = (self.whole.len() / READ_AGAIN_AFTER_ONE_PART_IN).max(1);
        if only_text_so_far || grown_by < read_again_after {
            return Ok(NewlyRead::default());
        }
        self.read_bytes = self.whole.len();
        let answer = match self.read(true) {
            Ok(answer) => answer,
            // An answer cut at any token need not be readable yet. The whole one is read at the
            // end, and what is wrong with it is reported then.
            Err(ToolFormatError::Answer) => return Ok(NewlyRead::default()),
            Err(_) => return Err(GenerationFailure::UnreadableToolCall),
        };
        let certain_calls = answer.tool_calls.len().saturating_sub(1);
        Ok(NewlyRead {
            text: self.take_new_text(&answer.content),
            calls: self.take_new_calls(answer.tool_calls, certain_calls)?,
        })
    }

    /// The rest of the text and the calls once the answer has ended. `was_cut` says a limit ended
    /// it: the call it ended in is then left out with its markup (TCL-4).
    pub(crate) fn finish(mut self, was_cut: bool) -> Result<NewlyRead, GenerationFailure> {
        if !self.call_has_begun && self.start != CallStart::Unmarked {
            return Ok(NewlyRead {
                text: self.held.take_all_text(),
                calls: Vec::new(),
            });
        }
        let answer = match self.read(was_cut) {
            Ok(answer) => answer,
            Err(ToolFormatError::Answer) if was_cut => return Ok(NewlyRead::default()),
            Err(_) => return Err(GenerationFailure::UnreadableToolCall),
        };
        let whole_calls = if was_cut {
            answer.tool_calls.len().saturating_sub(1)
        } else {
            answer.tool_calls.len()
        };
        let text = if self.start == CallStart::Unmarked {
            self.take_new_text(&answer.content)
        } else if answer.tool_calls.is_empty() && !was_cut {
            self.held.take_all_text()
        } else {
            String::new()
        };
        Ok(NewlyRead {
            text,
            calls: self.take_new_calls(answer.tool_calls, whole_calls)?,
        })
    }

    fn read(&self, is_partial: bool) -> Result<ReadAnswer, ToolFormatError> {
        let read = self
            .reader
            .read(&self.whole, &self.tokens, &self.token_ends, is_partial)?;
        serde_json::from_str(&read).map_err(|_| ToolFormatError::NotUtf8)
    }

    fn take_new_text(&mut self, content: &str) -> String {
        if self.start != CallStart::Unmarked {
            return String::new();
        }
        let new_text = content
            .strip_prefix(self.sent_text.as_str())
            .unwrap_or_default()
            .to_string();
        self.sent_text.push_str(&new_text);
        new_text
    }

    fn take_new_calls(
        &mut self,
        calls: Vec<ReadCall>,
        certain_calls: usize,
    ) -> Result<Vec<ToolCall>, GenerationFailure> {
        let new_calls = calls
            .into_iter()
            .take(certain_calls)
            .skip(self.sent_calls)
            .map(|call| {
                let arguments = with_control_characters_escaped(&call.arguments);
                if has_an_integer_beyond_64_bits(&arguments) {
                    return Err(GenerationFailure::UnreadableToolCall);
                }
                let arguments: Value = serde_json::from_str(&arguments)
                    .map_err(|_| GenerationFailure::UnreadableToolCall)?;
                Ok(ToolCall {
                    name: call.name,
                    arguments,
                })
            })
            .collect::<Result<Vec<ToolCall>, GenerationFailure>>()?;
        self.sent_calls += new_calls.len();
        Ok(new_calls)
    }
}

/// A JSON value would hold such an integer rounded, so a call would name another line or record
/// than the model did.
fn has_an_integer_beyond_64_bits(json: &str) -> bool {
    outside_texts(json)
        .split(|character: char| !matches!(character, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .filter(|number| number.ends_with(|character: char| character.is_ascii_digit()))
        .filter(|number| !number.contains(['.', 'e', 'E']))
        .any(|integer| integer.parse::<i64>().is_err() && integer.parse::<u64>().is_err())
}

/// `json` with each of its texts left out.
fn outside_texts(json: &str) -> String {
    let mut outside = String::with_capacity(json.len());
    let mut is_in_text = false;
    let mut follows_backslash = false;
    for character in json.chars() {
        if character == '"' && !follows_backslash {
            is_in_text = !is_in_text;
            outside.push('"');
        } else if !is_in_text {
            outside.push(character);
        }
        follows_backslash = character == '\\' && is_in_text && !follows_backslash;
    }
    outside
}

/// Models write line breaks and tabs into a text as they are, which JSON does not allow.
fn with_control_characters_escaped(json: &str) -> String {
    let mut escaped = String::with_capacity(json.len());
    let mut is_in_text = false;
    let mut follows_backslash = false;
    for character in json.chars() {
        if is_in_text && character < ' ' {
            escaped.push_str(&format!("\\u{:04x}", u32::from(character)));
        } else {
            escaped.push(character);
        }
        if character == '"' && !follows_backslash {
            is_in_text = !is_in_text;
        }
        follows_backslash = character == '\\' && is_in_text && !follows_backslash;
    }
    escaped
}

fn first_occurrence(text: &str, words: &[String]) -> Option<usize> {
    words
        .iter()
        .filter_map(|word| text.find(word.as_str()))
        .min()
}

/// The bytes at the end of `text` that are the beginning of one of `words`.
fn longest_unfinished_word(text: &str, words: &[String]) -> usize {
    words
        .iter()
        .map(|word| {
            word.char_indices()
                .map(|(end, _)| end)
                .rev()
                .find(|end| text.ends_with(&word[..*end]))
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "call_reader_tests.rs"]
pub(crate) mod tests;
