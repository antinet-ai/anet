//! The texts a model writes around its thinking (specs/0190): the opening
//! begins it, a closing ends it, the bridge leads from there to the answer,
//! and the answer opening begins an answer without thinking.

use std::collections::HashSet;
use std::ops::Range;

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use crate::calls_in_thinking::token_text;
use crate::errors::ToolCallError;
use crate::framed_thinking::{TRIAL_ANSWER, TRIAL_THOUGHT};
use crate::mark::{is_special, tokens_as_written, Mark, Written};
use crate::own_tool_format::RenderedConversation;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ThinkingMarks {
    /// What the prompt ends with to open the answer.
    pub(crate) prompt_opening: String,
    pub(crate) prompt_opens_thinking: bool,
    /// Whether the prompt is past the thinking: it opened and closed it, or
    /// opened the answer itself.
    pub(crate) prompt_closes_thinking: bool,
    /// What begins the thinking, whoever writes it.
    opening: Mark,
    /// The part of the opening the prompt leaves to the model.
    opening_by_the_model: Mark,
    /// What ends the thinking; the first is the one the template writes.
    closings: Vec<Mark>,
    /// What starts a call, which some models write before they end their
    /// thinking.
    call_starts: Vec<Mark>,
    /// The template's text from the end of the thinking to the answer.
    between: String,
    bridge: String,
    answer_opening: String,
    /// The beginning of the answer, where the model writes one.
    answer_start: Mark,
}

impl ThinkingMarks {
    /// The marks of a template: `asked` is its prompt for a question, and
    /// `answered` how it writes the trial's answer after that question.
    pub(crate) fn of(
        asked: &RenderedConversation,
        answered: &str,
        call_starts: Vec<String>,
    ) -> Option<Self> {
        let opening = asked.thinking_start.trim().to_string();
        if !asked.thinks || opening.is_empty() {
            return None;
        }
        let thought_at = answered.find(TRIAL_THOUGHT)?;
        let answer_at = answered.rfind(TRIAL_ANSWER)?;
        let before_the_thought = &answered[..thought_at];
        let between = answered
            .get(thought_at + TRIAL_THOUGHT.len()..answer_at)?
            .to_string();
        let ends: Vec<&str> = asked.thinking_ends.iter().map(|end| end.trim()).collect();
        let closing = *ends
            .iter()
            .find(|end| !end.is_empty() && between.trim_start().starts_with(**end))?;
        let bridge = between.split_once(closing)?.1.to_string();
        let prompt = asked.prompt.as_str();
        let prompt_opening = asked.generation_prompt.clone();
        let prompt_opens_thinking = prompt.trim_end().ends_with(&opening);
        let answer_opening = without_what_is_written(prompt, &bridge).to_string();
        let prompt_opens_the_answer = !bridge.trim().is_empty() && answer_opening.is_empty();
        let prompt_closes_thinking = !prompt_opens_thinking
            && (prompt_opens_the_answer
                || prompt_opening
                    .rfind(&opening)
                    .is_some_and(|at| prompt_opening[at..].contains(closing)));
        let opening_by_the_model = if prompt_opens_thinking {
            String::new()
        } else {
            without_what_is_written(prompt, before_the_thought).to_string()
        };
        // The library names the start of a call among the ends of some models.
        let starts_a_call = |end: &str| {
            call_starts
                .iter()
                .any(|start| start.starts_with(end) || end.starts_with(start.as_str()))
        };
        let mut closings = vec![Mark::spelled(closing)];
        closings.extend(
            ends.iter()
                .filter(|end| !end.is_empty() && **end != closing && !starts_a_call(end))
                .map(|end| Mark::spelled(end)),
        );
        Some(Self {
            prompt_opening,
            prompt_opens_thinking,
            prompt_closes_thinking,
            opening: Mark::spelled(&opening),
            opening_by_the_model: Mark::spelled(&opening_by_the_model),
            closings,
            call_starts: call_starts
                .iter()
                .map(|start| Mark::spelled(start))
                .collect(),
            between,
            answer_start: Mark::spelled(bridge.trim()),
            bridge,
            answer_opening,
        })
    }

    /// The same marks as `model` writes them, so that what an answer only
    /// spells is none.
    pub(crate) fn in_the_tokens_of(mut self, model: &LmModel) -> Self {
        let marks = [
            &mut self.opening,
            &mut self.opening_by_the_model,
            &mut self.answer_start,
        ];
        for mark in marks
            .into_iter()
            .chain(&mut self.closings)
            .chain(&mut self.call_starts)
        {
            *mark = Mark::of(model, mark.text());
        }
        self
    }

    /// What the model writes to begin its thinking, what ends it, and what
    /// leads from there to the answer.
    #[cfg(test)]
    pub(crate) fn as_texts(&self) -> (String, String, String) {
        (
            self.opening_by_the_model.text().to_string(),
            self.closings[0].text().to_string(),
            self.bridge.clone(),
        )
    }

    /// The part of the opening the prompt leaves to the model, empty where it
    /// writes the whole.
    pub(crate) fn opening_by_the_model(&self) -> &Mark {
        &self.opening_by_the_model
    }

    /// What the template ends the thinking with.
    pub(crate) fn closing(&self) -> &Mark {
        &self.closings[0]
    }

    pub(crate) fn opening(&self) -> &Mark {
        &self.opening
    }

    pub(crate) fn closings(&self) -> &[Mark] {
        &self.closings
    }

    /// Empty where nothing marks the beginning of an answer.
    pub(crate) fn answer_start(&self) -> &Mark {
        &self.answer_start
    }

    pub(crate) fn bridge(&self) -> &str {
        &self.bridge
    }

    /// What the model writes to answer without thinking.
    pub(crate) fn answer_opening(&self) -> &str {
        &self.answer_opening
    }

    /// The tokens of the marks that their vocabulary keeps apart from ordinary
    /// text.
    pub(crate) fn special_tokens(
        &self,
        model: &LmModel,
    ) -> Result<HashSet<LmToken>, ToolCallError> {
        let marks = self
            .closings
            .iter()
            .chain(&self.call_starts)
            .chain([&self.opening])
            .map(Mark::text)
            .chain([self.bridge.as_str(), self.answer_opening.as_str()]);
        let mut tokens = HashSet::new();
        for mark in marks {
            tokens.extend(
                tokens_as_written(model, mark)?
                    .into_iter()
                    .filter(|token| is_special(model, *token))
                    .filter(|token| {
                        !token_text(model, *token)
                            .iter()
                            .all(u8::is_ascii_whitespace)
                    }),
            );
        }
        Ok(tokens)
    }

    /// The opening up to the first word or token in which it parts from the
    /// way to an answer, such as the name of the thinking channel.
    pub(crate) fn opening_alone(&self, model: &LmModel) -> Result<&str, ToolCallError> {
        let opening = self.opening.text();
        let mut end = 0;
        let mut special = Vec::new();
        for token in tokens_as_written(model, opening)? {
            let start = end;
            end += token_text(model, token).len();
            if is_special(model, token) {
                special.push(start..end);
            }
        }
        let ways_to_an_answer = [self.bridge.as_str(), self.answer_opening.as_str()];
        let shared = ways_to_an_answer
            .iter()
            .flat_map(|way| way.char_indices().map(|(from, _)| &way[from..]))
            .map(|way| shared_beginning(way, opening))
            .max()
            .unwrap_or_default();
        let parts_from = special
            .iter()
            .find(|token| token.start < shared && shared < token.end)
            .map_or(shared, |token| token.start);
        let parts_until = special
            .iter()
            .find(|token| token.start == parts_from)
            .map(|token| token.end)
            .or_else(|| {
                let word = opening[parts_from..].trim_start();
                let word_from = opening.len() - word.len();
                let next_token = special.iter().map(|token| token.start);
                let next_space = word.find(char::is_whitespace).map(|at| word_from + at);
                next_token
                    .filter(|start| *start > parts_from)
                    .chain(next_space)
                    .min()
            });
        Ok(parts_until
            .and_then(|end| opening.get(..end))
            .unwrap_or(opening))
    }

    /// Whether a mark that ends the thinking holds `text`.
    pub(crate) fn end_with(&self, text: &str) -> bool {
        self.closings
            .iter()
            .chain([&self.answer_start])
            .any(|mark| mark.text().contains(text))
    }

    /// Whether `text`, a token's, is one of the marks or a part of one.
    pub(crate) fn hold(&self, text: &str) -> bool {
        let text = text.trim();
        !text.is_empty()
            && self
                .closings
                .iter()
                .chain(&self.call_starts)
                .chain([&self.opening, &self.answer_start])
                .any(|mark| mark.text().contains(text))
    }

    pub(crate) fn trial_with_thinking(&self) -> String {
        [
            self.opening_by_the_model.text(),
            TRIAL_THOUGHT,
            &self.between,
            TRIAL_ANSWER,
        ]
        .concat()
    }

    pub(crate) fn trial_without_thinking(&self) -> String {
        let before_the_answer = if self.prompt_opens_thinking {
            &self.between
        } else {
            &self.answer_opening
        };
        [before_the_answer.as_str(), TRIAL_ANSWER].concat()
    }

    /// The thinking and the text of an answer whose content still holds the
    /// marks (THK-5).
    pub(crate) fn split(&self, content: &str) -> Option<(String, String)> {
        let content = content.trim_start();
        let first_opening = content.find(self.opening.text());
        let written_by_the_model = self.opening_by_the_model.text().trim();
        let thinking_at = if first_opening == Some(0) {
            self.opening.text().len()
        } else if !written_by_the_model.is_empty() && content.starts_with(written_by_the_model) {
            written_by_the_model.len()
        } else if self.prompt_opens_thinking {
            0
        } else {
            return None;
        };
        let closing = self
            .closings
            .iter()
            .filter_map(|closing| {
                let at = thinking_at + content[thinking_at..].find(closing.text())?;
                Some(at..at + closing.text().len())
            })
            .min_by_key(|closing| closing.start)?;
        let an_opening_comes_first =
            thinking_at == 0 && first_opening.is_some_and(|at| at < closing.start);
        if an_opening_comes_first {
            return None;
        }
        let thought = content[thinking_at..closing.start].trim().to_string();
        let rest = &content[closing.end..];
        let answer = rest
            .strip_prefix(self.bridge.as_str())
            .unwrap_or(rest)
            .trim_start()
            .to_string();
        Some((thought, answer))
    }

    /// How many of the tokens that end at `token_ends` of `answer` belong to
    /// thinking, its marks included (THK-4).
    pub(crate) fn thinking_tokens(&self, answer: &Written, token_ends: &[usize]) -> u32 {
        let spans = self.thinking_spans(answer);
        let mut start = 0;
        let mut count: u32 = 0;
        for end in token_ends {
            let is_thinking = spans
                .iter()
                .any(|span| start < span.end && *end > span.start);
            count = count.saturating_add(u32::from(is_thinking));
            start = *end;
        }
        count
    }

    fn thinking_spans(&self, answer: &Written) -> Vec<Range<usize>> {
        let mut spans = Vec::new();
        let opened_at_once = self
            .opening_by_the_model
            .find_in(answer, 0)
            .filter(|opening| opening.start == 0);
        let mut next = if self.prompt_opens_thinking {
            Some(0..0)
        } else {
            opened_at_once.or_else(|| self.opening.find_in(answer, 0))
        };
        while let Some(opening) = next {
            let end = self.end_of_thinking(answer, opening.end);
            spans.push(opening.start..end);
            next = self.opening.find_in(answer, end);
        }
        spans
    }

    /// Some models go on to their answer or a call without a closing.
    fn end_of_thinking(&self, answer: &Written, from: usize) -> usize {
        let first_of = |marks: &mut dyn Iterator<Item = &Mark>| {
            marks
                .filter_map(|mark| mark.find_in(answer, from))
                .min_by_key(|found| found.start)
        };
        let closing = first_of(&mut self.closings.iter());
        let begins = first_of(&mut self.call_starts.iter().chain([&self.answer_start]));
        match (closing, begins) {
            (Some(closing), Some(begins)) if begins.start < closing.start => begins.start,
            (Some(closing), _) => closing.end,
            (None, Some(begins)) => begins.start,
            (None, None) => answer.text.len(),
        }
    }
}

/// How many bytes both texts begin with.
fn shared_beginning(one: &str, other: &str) -> usize {
    one.chars()
        .zip(other.chars())
        .take_while(|(left, right)| left == right)
        .map(|(character, _)| character.len_utf8())
        .sum()
}

/// `next` without the beginning that `written` already ends with.
fn without_what_is_written<'text>(written: &str, next: &'text str) -> &'text str {
    next.char_indices()
        .map(|(at, _)| at)
        .chain([next.len()])
        .rev()
        .find(|at| written.ends_with(&next[..*at]))
        .map_or(next, |at| &next[at..])
}

#[cfg(test)]
#[path = "thinking_marks_tests.rs"]
pub(crate) mod tests;
