//! Follows an answer of a model that thinks between marks of its own or in
//! channel messages, and ends its thinking where a limit, a switch or the form
//! of the answer asks for it (specs/0190, parts B to D). It says which token the engine writes next
//! and which tokens the model may not choose; the selector asks it about each
//! token.

use std::collections::VecDeque;
use std::rc::Rc;

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use crate::calls_in_thinking::{token_text, CallStartWatch, CallWords};
use crate::errors::ToolCallError;
use crate::mark::{is_special, is_spelled_as_it_is, tokens_as_written, Mark, Written};
use crate::owed_text::{holds_text, MOST_SILENT_TOKENS};
use crate::thinking_marks::ThinkingMarks;

#[path = "marked_form.rs"]
mod form;

pub(crate) use form::FormStep;

/// Where the next token of an answer stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarkedPlace {
    /// The model has written nothing, or a part of the opening.
    BeforeThinking,
    Thinking,
    /// The thinking is over, or the answer began without any. The model may
    /// think again.
    AfterThinking,
    /// A call or the form of the answer has begun, and what stands in it is no
    /// mark.
    PastAllThinking,
}

/// What a token did to the thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarkedStep {
    GoesOn,
    StartsACall,
}

/// What a request asks of the thinking of its answer.
#[derive(Debug, Clone, Default)]
pub(crate) struct AskedOfThinking {
    /// The most tokens it may take; `None` sets no limit.
    pub(crate) limit: Option<u32>,
    pub(crate) is_switched_off: bool,
    /// The words that start a call.
    pub(crate) calls: Option<Rc<CallWords>>,
    /// Whether the start of a call ends the thinking.
    pub(crate) calls_end_it: bool,
    pub(crate) may_call: bool,
    /// Whether it must hold a call, whose start is then written or bound from
    /// its first token.
    pub(crate) must_call: bool,
}

/// Text the answer owes after its thinking, so that it does not end empty
/// (THK-13).
#[derive(Debug, Clone, Default)]
struct OwedText {
    /// What was written since the thinking ended, as long as it is the
    /// beginning of the bridge.
    of_the_bridge: String,
    silent_tokens: u32,
}

#[derive(Debug)]
pub(crate) struct MarkedThinking {
    opening: Mark,
    /// The part of the opening the prompt left to the model.
    opening_by_the_model: Mark,
    closings: Vec<Mark>,
    /// The beginning of the answer, which ends the thinking of a model that
    /// writes no closing.
    answer_start: Mark,
    /// The beginning of the opening that nothing else in an answer has.
    opening_alone: Mark,
    bridge: String,
    closing: Vec<LmToken>,
    /// What the engine writes after the closing: the whole bridge, or what
    /// calls and answers have in common of it.
    onward: Vec<LmToken>,
    place: MarkedPlace,
    limit: Option<u32>,
    spent: u32,
    /// The white space the opening ends with, and how much of it may still
    /// come. It is no thinking.
    opening_space: usize,
    opening_space_left: usize,
    is_over_for_good: bool,
    /// What the model wrote of the opening.
    begun: Written,
    /// The end of what was written, as long as the longest mark.
    tail: Written,
    longest_mark: usize,
    /// The last tokens, no more than the closing has.
    last_tokens: VecDeque<LmToken>,
    calls: Option<CallStartWatch>,
    calls_end_it: bool,
    owed: Option<OwedText>,
    /// Tokens the answer goes on with whatever the model prefers.
    settled: VecDeque<LmToken>,
    form: Option<form::Form>,
}

impl MarkedThinking {
    /// The state of an answer to a prompt that `marks` were learned for.
    pub(crate) fn new(
        model: &LmModel,
        marks: &ThinkingMarks,
        asked: AskedOfThinking,
    ) -> Result<Self, ToolCallError> {
        let closing = tokens_as_written(model, marks.closing().text())?;
        let can_be_ended = can_be_ended(model, marks, &closing)?;
        let limit = if asked.is_switched_off {
            Some(0)
        } else {
            asked.limit
        };
        let whole_opening = marks.opening_by_the_model().text();
        let opening_space = whole_opening.len() - whole_opening.trim_end().len();
        let opening_by_the_model = Mark::of(model, whole_opening.trim_end());
        let place = if marks.prompt_opens_thinking {
            MarkedPlace::Thinking
        } else if marks.prompt_closes_thinking
            || limit == Some(0)
            || opening_by_the_model.is_empty()
        {
            MarkedPlace::AfterThinking
        } else {
            MarkedPlace::BeforeThinking
        };
        let bridge = tokens_as_written(model, marks.bridge())?;
        let onward = match (&asked.calls, asked.may_call) {
            (_, false) => bridge,
            _ if asked.must_call => Vec::new(),
            (Some(words), true) => words.common_beginning(model, bridge)?,
            (None, true) => Vec::new(),
        };
        let mut tail = Written::default();
        if place != MarkedPlace::Thinking {
            for token in tokens_as_written(model, &marks.prompt_opening)? {
                tail.push(&token_text(model, token), is_special(model, token));
            }
        }
        let longest_mark = marks
            .closings()
            .iter()
            .chain([marks.opening(), marks.answer_start()])
            .map(|mark| mark.text().len())
            .max()
            .unwrap_or_default();
        tail.keep_the_last(longest_mark);
        Ok(Self {
            opening: marks.opening().clone(),
            opening_by_the_model,
            closings: marks.closings().to_vec(),
            answer_start: marks.answer_start().clone(),
            opening_alone: Mark::of(model, marks.opening_alone(model)?),
            bridge: marks.bridge().to_string(),
            closing,
            onward,
            place,
            limit: limit.filter(|_| can_be_ended),
            spent: 0,
            opening_space,
            opening_space_left: 0,
            is_over_for_good: false,
            begun: Written::default(),
            tail,
            longest_mark,
            last_tokens: VecDeque::new(),
            calls: asked
                .calls
                .filter(|_| asked.may_call)
                .map(CallStartWatch::new),
            calls_end_it: asked.calls_end_it,
            owed: None,
            settled: VecDeque::new(),
            form: None,
        })
    }

    pub(crate) fn place(&self) -> MarkedPlace {
        self.place
    }

    /// Whether the engine and not the model says what comes next.
    pub(crate) fn sets_the_next_token(&self) -> bool {
        !self.settled.is_empty() || self.limit_is_reached() || self.is_choosing_how_to_open()
    }

    pub(crate) fn limit_is_reached(&self) -> bool {
        let is_being_ended = !self.settled.is_empty();
        self.place == MarkedPlace::Thinking
            && !is_being_ended
            && self.limit.is_some_and(|limit| self.spent >= limit)
    }

    /// Lets the thinking reach its limit where the model would end its answer
    /// inside it. Returns whether there is a thinking the engine may end.
    pub(crate) fn reach_the_limit(&mut self) -> bool {
        let has_an_end = self.limit.is_some() || self.form.is_some();
        let has_one = self.place == MarkedPlace::Thinking && has_an_end;
        if has_one {
            self.limit = Some(self.spent);
        }
        has_one
    }

    pub(crate) fn next_settled_token(&mut self) -> Option<LmToken> {
        self.settled.pop_front()
    }

    /// The ways the engine can end the thinking here, the fullest first. What
    /// the model already wrote of the closing is not written again.
    pub(crate) fn ways_to_end(&self) -> [Vec<LmToken>; 2] {
        let written = (0..self.closing.len())
            .rev()
            .find(|count| {
                let from = self.last_tokens.len().checked_sub(*count);
                from.is_some_and(|from| {
                    self.last_tokens
                        .range(from..)
                        .eq(self.closing[..*count].iter())
                })
            })
            .unwrap_or_default();
        let closing = &self.closing[written..];
        [[closing, &self.onward].concat(), closing.to_vec()]
    }

    /// Ends the thinking for good with `tokens`, one of [`Self::ways_to_end`].
    pub(crate) fn end_with(&mut self, tokens: Vec<LmToken>) {
        self.settled.extend(tokens);
        self.is_over_for_good = true;
    }

    /// Whether `token` begins the opening or goes on with it.
    pub(crate) fn may_open_with(&self, model: &LmModel, token: LmToken) -> bool {
        let text = token_text(model, token);
        let mut opened = self.begun.clone();
        opened.push(&text, is_special(model, token));
        !text.is_empty() && self.opening_by_the_model.may_begin(&opened)
    }

    /// Whether the model may choose `token` here. An end of the answer inside
    /// the thinking is the selector's to replace.
    pub(crate) fn allows(&self, model: &LmModel, token: LmToken) -> bool {
        if self.applies_the_form() {
            return model.is_eog_token(token) || !self.is_a_mark(token);
        }
        if self.place != MarkedPlace::AfterThinking {
            return true;
        }
        if self.is_over_for_good && self.would_think_again(model, token) {
            return false;
        }
        match &self.owed {
            None => true,
            // A second closing would hide the answer from the reader of some
            // formats.
            Some(_) if model.is_eog_token(token) || self.closes_again(model, token) => false,
            Some(owed) => owed.silent_tokens < MOST_SILENT_TOKENS || holds_text(model, token),
        }
    }

    fn closes_again(&self, model: &LmModel, token: LmToken) -> bool {
        self.closing.first() == Some(&token) && is_special(model, token)
    }

    fn would_think_again(&self, model: &LmModel, token: LmToken) -> bool {
        let text = token_text(model, token);
        if text.is_empty() {
            return false;
        }
        let mut written = self.tail.clone();
        written.keep_the_last(self.opening_alone.text().len().saturating_sub(1));
        written.push(&text, is_special(model, token));
        self.opening_alone.find_in(&written, 0).is_some()
    }

    /// Says that a call has begun, so that nothing after it is thinking.
    pub(crate) fn note_a_call(&mut self) {
        self.place = MarkedPlace::PastAllThinking;
        self.owed = None;
    }

    /// Takes the token the answer goes on with.
    pub(crate) fn note(&mut self, model: &LmModel, token: LmToken) -> MarkedStep {
        if self.applies_the_form() {
            self.place = MarkedPlace::PastAllThinking;
        }
        if self.place == MarkedPlace::PastAllThinking {
            return MarkedStep::GoesOn;
        }
        let (text, is_special) = (token_text(model, token), is_special(model, token));
        self.tail.push(&text, is_special);
        self.last_tokens.push_back(token);
        if self.last_tokens.len() > self.closing.len() {
            self.last_tokens.pop_front();
        }
        let is_thinking = self.place == MarkedPlace::Thinking;
        if !is_thinking && self.opens_thinking(&text, is_special) {
            self.begin_thinking();
            return MarkedStep::GoesOn;
        }
        let is_closed = is_thinking && self.closings.iter().any(|mark| self.holds(mark));
        let is_over = is_closed || (is_thinking && self.holds(&self.answer_start));
        let starts_a_call = !is_over
            && (self.calls_end_it || !is_thinking)
            && self
                .calls
                .as_mut()
                .is_some_and(|calls| calls.note(model, token).is_some());
        if starts_a_call {
            self.note_a_call();
            return MarkedStep::StartsACall;
        }
        if is_over {
            self.end_thinking(is_closed);
        } else if is_thinking {
            self.count_thinking(&text);
        } else if let Some(owed) = self.owed.take() {
            self.owed = owed.after(model, token, &self.bridge);
        }
        self.tail.keep_the_last(self.longest_mark);
        MarkedStep::GoesOn
    }

    fn holds(&self, mark: &Mark) -> bool {
        mark.find_in(&self.tail, 0).is_some()
    }

    fn opens_thinking(&mut self, text: &[u8], is_special: bool) -> bool {
        if self.place == MarkedPlace::BeforeThinking {
            self.begun.push(text, is_special);
            if self.opening_by_the_model.find_in(&self.begun, 0).is_some() {
                return true;
            }
            if !self.opening_by_the_model.may_begin(&self.begun) {
                self.place = MarkedPlace::AfterThinking;
            }
        }
        self.holds(&self.opening)
    }

    fn begin_thinking(&mut self) {
        self.place = MarkedPlace::Thinking;
        self.opening_space_left = self.opening_space;
        self.tail.clear();
        self.last_tokens.clear();
        self.owed = None;
        if let Some(calls) = &mut self.calls {
            calls.forget();
        }
    }

    fn count_thinking(&mut self, text: &[u8]) {
        let belongs_to_the_opening = text.iter().all(u8::is_ascii_whitespace)
            && (1..=self.opening_space_left).contains(&text.len());
        if belongs_to_the_opening {
            self.opening_space_left -= text.len();
        } else {
            self.opening_space_left = 0;
            self.spent = self.spent.saturating_add(1);
        }
    }

    fn end_thinking(&mut self, is_closed: bool) {
        if self.last_tokens.iter().eq(self.closing.iter()) {
            // Up to its last token the closing was counted as thinking.
            let counted = self.closing.len().saturating_sub(1) as u32;
            self.spent = self.spent.saturating_sub(counted);
        }
        self.place = MarkedPlace::AfterThinking;
        self.tail.clear();
        self.owed = Some(OwedText {
            of_the_bridge: if is_closed {
                String::new()
            } else {
                self.bridge.clone()
            },
            silent_tokens: 0,
        });
        if let Some(calls) = &mut self.calls {
            calls.forget();
        }
        // A closing the model spelled itself leads to the form as well.
        if let Some(form) = self.form.as_ref().filter(|_| is_closed) {
            if self.settled.is_empty() {
                self.settled.extend(&form.bridge);
            }
        }
    }

    /// How many tokens of `draft` may be drafted: none where the engine writes
    /// the next token or the next ones decide how the answer opens, and none
    /// beyond the limit of the thinking (THK-23).
    pub(crate) fn drafts_that_stand(&self, draft: &[LmToken]) -> usize {
        if self.sets_the_next_token() {
            return 0;
        }
        match self.place {
            MarkedPlace::BeforeThinking => 0,
            MarkedPlace::AfterThinking | MarkedPlace::PastAllThinking => draft.len(),
            MarkedPlace::Thinking if self.form.is_some() => {
                let left = self.limit.map(|limit| limit.saturating_sub(self.spent));
                let up_to_a_mark = draft
                    .iter()
                    .position(|token| self.is_a_mark(*token))
                    .map_or(draft.len(), |at| at + 1);
                left.map_or(up_to_a_mark, |left| up_to_a_mark.min(left as usize))
            }
            MarkedPlace::Thinking => {
                let left = self
                    .limit
                    .map(|limit| limit.saturating_sub(self.spent) as usize);
                let closes_at = draft
                    .windows(self.closing.len())
                    .position(|tokens| tokens == self.closing);
                match (left, closes_at) {
                    (Some(left), Some(closes_at)) if closes_at < left => draft.len(),
                    (Some(left), _) => draft.len().min(left),
                    (None, _) => draft.len(),
                }
            }
        }
    }
}

/// Whether the engine can end the thinking: not where the closing ends the
/// answer as well, nor where the vocabulary spells the marks in another way
/// than the template, since neither the answer's reader nor the follower would
/// know them.
fn can_be_ended(
    model: &LmModel,
    marks: &ThinkingMarks,
    closing: &[LmToken],
) -> Result<bool, ToolCallError> {
    if closing.is_empty() || closing.iter().any(|token| model.is_eog_token(*token)) {
        return Ok(false);
    }
    for text in [
        marks.opening().text(),
        marks.opening_by_the_model().text(),
        marks.answer_opening(),
        marks.closing().text(),
        marks.bridge(),
    ] {
        if !is_spelled_as_it_is(model, text)? {
            return Ok(false);
        }
    }
    Ok(true)
}

impl OwedText {
    /// What is owed after `token`: nothing once there is text that is not the
    /// bridge's.
    fn after(mut self, model: &LmModel, token: LmToken, bridge: &str) -> Option<Self> {
        let written = String::from_utf8_lossy(&token_text(model, token)).into_owned();
        let of_the_bridge = [self.of_the_bridge.as_str(), &written].concat();
        let begun = of_the_bridge.trim_start();
        if !begun.is_empty() && bridge.trim_start().starts_with(begun) {
            self.of_the_bridge = of_the_bridge;
            return Some(self);
        }
        if holds_text(model, token) {
            return None;
        }
        self.silent_tokens = self.silent_tokens.saturating_add(1);
        Some(self)
    }
}

#[cfg(test)]
#[path = "marked_thinking_tests.rs"]
pub(crate) mod tests;
