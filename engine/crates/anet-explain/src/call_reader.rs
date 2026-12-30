//! Reads the tool calls out of an answer while it is written (specs/0170, TCL-4 and TCL-5): the
//! text before a call goes out as it comes, text that may still turn out to be a call is held
//! back, and each call comes out whole. For a model that marks its thinking in a way of its own
//! it also reads the thinking apart, with tools and without (specs/0190, THK-2).

use anet_lm::token::LmToken;
use anet_lm::tool_format::{ToolAnswerReader, ToolFormatError};
use serde::Deserialize;
use serde_json::Value;
use std::ops::Range;
use std::rc::Rc;

use crate::errors::GenerationFailure;
use crate::mark::Written;
use crate::own_tool_format::CallTrigger;
use crate::thinking_marks::ThinkingMarks;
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
    reasoning_content: String,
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
    /// Always empty for a model whose thinking is read token by token.
    pub(crate) reasoning: String,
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

/// The two tokens of a `<think>` block, each with its text.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmptyBlock {
    pub(crate) open: (LmToken, &'static str),
    pub(crate) close: (LmToken, &'static str),
}

/// The end of a `<think>` block that may lead to a call: the beginning of a start that takes
/// several tokens, or the marks some formats write before it (specs/0190, THK-7).
#[derive(Debug, Default)]
struct HeldThinking {
    starts: Vec<String>,
    text: HeldAnswer,
    /// Where in the held text its last run of tokens begins that are no ordinary text.
    marks_from: Option<usize>,
}

impl HeldThinking {
    fn push(&mut self, written: &str, text: &str, is_special: bool) -> String {
        let written_from = self.text.written.len();
        self.text.push(written, text);
        self.marks_from = is_special.then(|| self.marks_from.unwrap_or(written_from));
        let held = &self.text.written;
        let start_from = held.len() - longest_unfinished_word(held, &self.starts);
        let certain_end = start_from.min(self.marks_from.unwrap_or(held.len()));
        self.marks_from = self.marks_from.map(|from| from - certain_end);
        self.text.take_text(certain_end)
    }
}

/// The thinking of an answer that the format's reader tells apart.
struct ThinkingInTheAnswer {
    marks: Rc<ThinkingMarks>,
    sent: String,
    /// The texts of the control tokens in the answer. They are never text of it (specs/0018,
    /// CTL-7), and some readers leave them in what they return.
    control_texts: Vec<String>,
    /// Where in the answer its special tokens begin.
    special_starts: Vec<usize>,
    /// Whether a mark may have ended a part since the answer was read last.
    a_mark_was_written: bool,
}

impl ThinkingInTheAnswer {
    /// `part` of the answer `whole`, without the control tokens a reader left in it. The same text
    /// spelled in ordinary tokens stays, so each is told by its place: those of a part are the last
    /// ones before the parts after it, which `after` holds, and before the mark that ended it.
    fn without_control_tokens(&self, part: &str, whole: &str, after: &str) -> String {
        let mut kept = part.to_string();
        for control in &self.control_texts {
            let in_the_part = kept.matches(control.as_str()).count();
            if in_the_part == 0 {
                continue;
            }
            let mut are_tokens: Vec<bool> = whole
                .match_indices(control.as_str())
                .map(|(at, _)| self.special_starts.contains(&at))
                .collect();
            let before_the_rest = are_tokens
                .len()
                .saturating_sub(after.matches(control.as_str()).count());
            are_tokens.truncate(before_the_rest);
            let was_ended_by_it = self.marks.end_with(control) && are_tokens.last() == Some(&true);
            if was_ended_by_it && are_tokens.len() > in_the_part {
                are_tokens.pop();
            }
            let first = are_tokens.len().saturating_sub(in_the_part);
            let mut pieces = kept.split(control.as_str());
            let mut text = pieces.next().unwrap_or_default().to_string();
            for (index, piece) in pieces.enumerate() {
                if are_tokens.get(first + index) != Some(&true) {
                    text.push_str(control);
                }
                text.push_str(piece);
            }
            kept = text;
        }
        kept
    }
}

pub(crate) struct CallReader {
    reader: Rc<ToolAnswerReader>,
    start: CallStart,
    /// Whether the answer may hold calls.
    reads_calls: bool,
    thinking: Option<ThinkingInTheAnswer>,
    /// Everything the model wrote, reasoning and markup included, as the format's reader takes it.
    whole: String,
    tokens: Vec<LmToken>,
    /// Where in `whole` each of `tokens` ends.
    token_ends: Vec<usize>,
    held: HeldAnswer,
    held_thinking: Option<HeldThinking>,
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
            reader: Rc::new(reader),
            start,
            reads_calls: true,
            thinking: None,
            whole: String::new(),
            tokens: Vec::new(),
            token_ends: Vec::new(),
            held: HeldAnswer::default(),
            held_thinking: None,
            call_has_begun: false,
            sent_text: String::new(),
            sent_calls: 0,
            read_bytes: 0,
        }
    }

    /// The reader of an answer without tools whose thinking `marks` frame.
    pub(crate) fn of_thinking(reader: Rc<ToolAnswerReader>, marks: Rc<ThinkingMarks>) -> Self {
        Self {
            reader,
            start: CallStart::Unmarked,
            reads_calls: false,
            thinking: None,
            whole: String::new(),
            tokens: Vec::new(),
            token_ends: Vec::new(),
            held: HeldAnswer::default(),
            held_thinking: None,
            call_has_begun: false,
            sent_text: String::new(),
            sent_calls: 0,
            read_bytes: 0,
        }
        .reading_thinking(marks)
    }

    /// As it was, reading the thinking that `marks` frame as well. Only the format's own reader can
    /// tell thinking, text and calls apart then.
    pub(crate) fn reading_thinking(mut self, marks: Rc<ThinkingMarks>) -> Self {
        self.start = CallStart::Unmarked;
        self.thinking = Some(ThinkingInTheAnswer {
            marks,
            sent: String::new(),
            control_texts: Vec::new(),
            special_starts: Vec::new(),
            a_mark_was_written: false,
        });
        self
    }

    /// As it was, for a format whose calls may start inside a `<think>` block, `starts` being the
    /// starts that take several tokens.
    pub(crate) fn with_calls_in_thinking(mut self, starts: Vec<String>) -> Self {
        self.held_thinking = Some(HeldThinking {
            starts,
            ..HeldThinking::default()
        });
        self
    }

    /// Takes one token of a `<think>` block, as the model wrote it and as text, and returns the
    /// thinking that is certainly no part of a call.
    pub(crate) fn push_thinking(&mut self, written: &str, text: &str, is_special: bool) -> String {
        match &mut self.held_thinking {
            Some(held) => held.push(written, text, is_special),
            None => text.to_string(),
        }
    }

    /// The thinking held back as a possible call, once the block ended without one.
    pub(crate) fn rest_of_thinking(&mut self) -> String {
        self.held_thinking
            .as_mut()
            .map(|held| held.text.take_all_text())
            .unwrap_or_default()
    }

    /// Notes that the token to come completes the start of a call inside a `<think>` block, of
    /// which the last `earlier_tokens` belong to that start. What was held back there leads to it.
    ///
    /// From here on the format's reader is given the block as if it held nothing and were closed.
    /// The block's text is sent already, and may speak of calls, which the reader would take for
    /// this one.
    pub(crate) fn begin_call_in_thinking(&mut self, block: EmptyBlock, earlier_tokens: u32) {
        self.held_thinking = None;
        self.call_has_begun = true;
        let first = self.tokens.len().saturating_sub(earlier_tokens as usize);
        let start = first.checked_sub(1).map_or(0, |last| self.token_ends[last]);
        let was_opened_by_the_model = self.tokens.first() == Some(&block.open.0);
        let marks = [
            was_opened_by_the_model.then_some(block.open),
            Some(block.close),
        ];
        let mut before = String::new();
        let mut tokens = Vec::new();
        let mut token_ends = Vec::new();
        for (token, text) in marks.into_iter().flatten() {
            before.push_str(text);
            tokens.push(token);
            token_ends.push(before.len());
        }
        tokens.extend(&self.tokens[first..]);
        token_ends.extend(
            self.token_ends[first..]
                .iter()
                .map(|end| end - start + before.len()),
        );
        self.whole = before + &self.whole[start..];
        self.tokens = tokens;
        self.token_ends = token_ends;
        self.read_bytes = 0;
    }

    pub(crate) fn reads_calls(&self) -> bool {
        self.reads_calls
    }

    pub(crate) fn reads_thinking(&self) -> bool {
        self.thinking.is_some()
    }

    /// Notes that the next token, written as `text`, is one its vocabulary keeps apart from
    /// ordinary text. Many of those are no marks: runs of spaces, or the tags of a page.
    pub(crate) fn note_special_token(&mut self, text: &str, is_control: bool) {
        let Some(thinking) = &mut self.thinking else {
            return;
        };
        thinking.a_mark_was_written |= thinking.marks.hold(text);
        thinking.special_starts.push(self.whole.len());
        let is_new = !thinking.control_texts.iter().any(|known| known == text);
        if is_control && is_new && !text.is_empty() {
            thinking.control_texts.push(text.to_string());
        }
    }

    /// How many tokens of the answer belong to its thinking, `None` where another reader counts
    /// them.
    pub(crate) fn thinking_tokens(&self) -> Option<u32> {
        self.thinking.as_ref().map(|thinking| {
            let written = Written::of(&self.whole, &thinking.special_starts);
            thinking.marks.thinking_tokens(&written, &self.token_ends)
        })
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
        let a_mark_was_written = self
            .thinking
            .as_ref()
            .is_some_and(|thinking| thinking.a_mark_was_written);
        if only_text_so_far || (grown_by < read_again_after && !a_mark_was_written) {
            return Ok(NewlyRead::default());
        }
        self.read_bytes = self.whole.len();
        if let Some(thinking) = &mut self.thinking {
            thinking.a_mark_was_written = false;
        }
        let answer = match self.read(true) {
            Ok(answer) => answer,
            // An answer cut at any token need not be readable yet. The whole one is read at the
            // end, and what is wrong with it is reported then.
            Err(ToolFormatError::Answer) => return Ok(NewlyRead::default()),
            Err(_) => return Err(GenerationFailure::UnreadableToolCall),
        };
        let certain_calls = answer.tool_calls.len().saturating_sub(1);
        Ok(NewlyRead {
            reasoning: self.take_new_reasoning(&answer.reasoning_content, &answer.content)?,
            text: self.take_new_text(&answer.content)?,
            calls: self.take_new_calls(answer.tool_calls, certain_calls)?,
        })
    }

    /// The rest of the text and the calls once the answer has ended. `was_cut` says a limit ended
    /// it: the call it ended in is then left out with its markup (TCL-4).
    pub(crate) fn finish(mut self, was_cut: bool) -> Result<NewlyRead, GenerationFailure> {
        let rest_of_thinking = self.rest_of_thinking();
        let read = self.finish_the_answer(was_cut)?;
        Ok(NewlyRead {
            reasoning: rest_of_thinking + &read.reasoning,
            ..read
        })
    }

    fn finish_the_answer(&mut self, was_cut: bool) -> Result<NewlyRead, GenerationFailure> {
        if !self.call_has_begun && self.start != CallStart::Unmarked {
            return Ok(NewlyRead {
                text: self.held.take_all_text(),
                ..NewlyRead::default()
            });
        }
        let read = match self.read(was_cut) {
            // The token that ends an answer is no text of it, and some formats ask for it.
            Err(ToolFormatError::Answer) if self.thinking.is_some() && !was_cut => self.read(true),
            read => read,
        };
        let answer = match read {
            Ok(answer) => answer,
            Err(ToolFormatError::Answer) if was_cut => return Ok(NewlyRead::default()),
            Err(_) if self.thinking.is_some() => return Err(GenerationFailure::UnreadableAnswer),
            Err(_) => return Err(GenerationFailure::UnreadableToolCall),
        };
        let reasoning = self.take_new_reasoning(&answer.reasoning_content, &answer.content)?;
        let whole_calls = if was_cut {
            answer.tool_calls.len().saturating_sub(1)
        } else {
            answer.tool_calls.len()
        };
        let text = if self.start == CallStart::Unmarked {
            self.take_new_text(&answer.content)?
        } else if answer.tool_calls.is_empty() && !was_cut {
            self.held.take_all_text()
        } else {
            String::new()
        };
        Ok(NewlyRead {
            reasoning,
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

    fn take_new_text(&mut self, content: &str) -> Result<String, GenerationFailure> {
        if self.start != CallStart::Unmarked {
            return Ok(String::new());
        }
        let Some(thinking) = &self.thinking else {
            let new_text = content
                .strip_prefix(self.sent_text.as_str())
                .unwrap_or_default()
                .to_string();
            self.sent_text.push_str(&new_text);
            return Ok(new_text);
        };
        let content = thinking.without_control_tokens(content, &self.whole, "");
        take_new(&content, &mut self.sent_text)
    }

    fn take_new_reasoning(
        &mut self,
        reasoning: &str,
        content: &str,
    ) -> Result<String, GenerationFailure> {
        let Some(thinking) = &mut self.thinking else {
            return Ok(String::new());
        };
        let reasoning = thinking.without_control_tokens(reasoning, &self.whole, content);
        take_new(&reasoning, &mut thinking.sent)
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

/// What `read` holds beyond what was sent. A reader that took sent text back would leave the caller
/// with an answer the model did not give (specs/0190, THK-6).
fn take_new(read: &str, sent: &mut String) -> Result<String, GenerationFailure> {
    let new_text = read
        .strip_prefix(sent.as_str())
        .ok_or(GenerationFailure::UnreadableAnswer)?
        .to_string();
    sent.push_str(&new_text);
    Ok(new_text)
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
