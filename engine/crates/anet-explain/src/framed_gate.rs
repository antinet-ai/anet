//! Where an answer that must hold a call stands towards the thinking of a
//! model with marks of its own (specs/0190, THK-8 and THK-9): it may think
//! first, within its limit, and the call is owed once that is over.

use std::rc::Rc;

use anet_lm::model::{AddBos, LmModel};
use anet_lm::token::LmToken;

use crate::calls_in_thinking::{token_text, CallStartWatch, CallWords};
use crate::errors::ToolCallError;
use crate::mark::{is_special, Mark, Written};
use crate::thinking_marks::ThinkingMarks;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FramedPlace {
    /// The model has written nothing, or a part of the opening.
    BeforeThinking,
    Thinking,
    /// The thinking is over, or the answer began without any.
    AfterThinking,
}

/// What a token did to the thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FramedStep {
    GoesOn,
    /// The token completes what starts a call inside the thinking.
    StartsACall,
}

#[derive(Debug)]
pub(crate) struct FramedGate {
    opening: Mark,
    ends: Vec<Mark>,
    closing_tokens: Vec<LmToken>,
    place: FramedPlace,
    /// The opening so far, or the end of the thinking so far, no longer than
    /// the longest of its ends.
    written: Written,
    calls: Option<CallStartWatch>,
}

impl FramedGate {
    /// The gate of an answer to a prompt that `marks` were learned for. A
    /// model that is told not to think has its call started at once, as long
    /// as the prompt does not open the thinking all the same.
    pub(crate) fn new(
        model: &LmModel,
        marks: &ThinkingMarks,
        call_words: Option<Rc<CallWords>>,
        thinking_disabled: bool,
    ) -> Result<Self, ToolCallError> {
        let opening = Mark::of(model, marks.opening_by_the_model().text().trim_end());
        let place = if marks.prompt_opens_thinking {
            FramedPlace::Thinking
        } else if marks.prompt_closes_thinking || thinking_disabled || opening.is_empty() {
            FramedPlace::AfterThinking
        } else {
            FramedPlace::BeforeThinking
        };
        let closing_tokens = model
            .str_to_token(marks.closing().text(), AddBos::Never)
            .map_err(|_| ToolCallError::Tokens)?;
        Ok(Self {
            opening,
            ends: marks.ends(),
            closing_tokens,
            place,
            written: Written::default(),
            calls: call_words.map(CallStartWatch::new),
        })
    }

    pub(crate) fn place(&self) -> FramedPlace {
        self.place
    }

    /// The tokens that end the thinking.
    pub(crate) fn closing_tokens(&self) -> &[LmToken] {
        &self.closing_tokens
    }

    /// Whether `token` begins the opening or goes on with it.
    pub(crate) fn may_open_with(&self, model: &LmModel, token: LmToken) -> bool {
        let text = token_text(model, token);
        let mut opened = self.written.clone();
        opened.push(&text, is_special(model, token));
        !text.is_empty() && self.opening.may_begin(&opened)
    }

    /// Takes the token the answer goes on with.
    pub(crate) fn note(&mut self, model: &LmModel, token: LmToken) -> FramedStep {
        if self.place == FramedPlace::AfterThinking {
            return FramedStep::GoesOn;
        }
        self.written
            .push(&token_text(model, token), is_special(model, token));
        if self.place == FramedPlace::BeforeThinking {
            if self.opening.find_in(&self.written, 0).is_some() {
                self.written.clear();
                self.place = FramedPlace::Thinking;
            }
            return FramedStep::GoesOn;
        }
        let is_over = self
            .ends
            .iter()
            .any(|end| end.find_in(&self.written, 0).is_some());
        let starts_a_call = !is_over
            && self
                .calls
                .as_mut()
                .is_some_and(|calls| calls.note(model, token).is_some());
        if is_over || starts_a_call {
            self.place = FramedPlace::AfterThinking;
            self.written.clear();
        } else {
            let longest = self.ends.iter().map(|end| end.text().len()).max();
            self.written.keep_the_last(longest.unwrap_or_default());
        }
        if starts_a_call {
            FramedStep::StartsACall
        } else {
            FramedStep::GoesOn
        }
    }
}

#[cfg(test)]
#[path = "framed_gate_tests.rs"]
pub(crate) mod tests;
