//! An answer held to a form by a model that thinks between marks of its own or
//! in channel messages (specs/0190, part D): how it opens, its thinking, and
//! the form after that. The form's grammar is asked about nothing before.

use std::collections::HashSet;

use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use super::{can_be_ended, MarkedPlace, MarkedThinking};
use crate::errors::ToolCallError;
use crate::mark::tokens_as_written;
use crate::thinking_marks::ThinkingMarks;
use crate::tokenizer::is_control_token;

/// How the model may open its answer (THK-15).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Opening {
    /// Both ways begin with words of their own, after what they share.
    Either {
        thinks: Vec<LmToken>,
        answers: Vec<LmToken>,
    },
    /// Only thinking begins with a mark; any other token is the form's first.
    ThinksWith(Vec<LmToken>),
    /// The prompt, a switch or the model has settled it.
    Settled,
}

#[derive(Debug, Clone)]
pub(super) struct Form {
    opening: Opening,
    pub(super) bridge: Vec<LmToken>,
    /// Every token that marks something in the model's answers.
    marks: HashSet<LmToken>,
}

/// What the next token of an answer held to a form is chosen by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FormStep {
    /// The model chooses between a token that begins its thinking and one that
    /// begins its answer.
    ChooseBetween {
        thinks: LmToken,
        answers: LmToken,
    },
    /// This token begins the thinking, and any other is the form's.
    ThinksWith(LmToken),
    Thinks,
    FormApplies,
}

impl MarkedThinking {
    /// The same answer held to a form. `None` for a model whose thinking the
    /// engine cannot end, since the form might then never begin.
    pub(crate) fn held_to_a_form(
        mut self,
        model: &LmModel,
        marks: &ThinkingMarks,
    ) -> Result<Option<Self>, ToolCallError> {
        if !can_be_ended(model, marks, &self.closing)? {
            return Ok(None);
        }
        let thinks = tokens_as_written(model, marks.opening_by_the_model().text())?;
        let answers = tokens_as_written(model, marks.answer_opening())?;
        let opening = match self.place {
            MarkedPlace::Thinking => Opening::Settled,
            MarkedPlace::BeforeThinking if marks.answer_opening().trim().is_empty() => {
                Opening::ThinksWith(thinks)
            }
            MarkedPlace::BeforeThinking => {
                let shared = thinks
                    .iter()
                    .zip(&answers)
                    .take_while(|(left, right)| left == right)
                    .count();
                self.settled.extend(&thinks[..shared]);
                match (thinks.get(shared), answers.get(shared)) {
                    (Some(_), Some(_)) => Opening::Either {
                        thinks: thinks[shared..].to_vec(),
                        answers: answers[shared..].to_vec(),
                    },
                    _ => return Ok(None),
                }
            }
            MarkedPlace::AfterThinking | MarkedPlace::PastAllThinking => {
                self.settled.extend(answers);
                Opening::Settled
            }
        };
        self.form = Some(Form {
            opening,
            bridge: tokens_as_written(model, marks.bridge())?,
            marks: marks.special_tokens(model)?,
        });
        Ok(Some(self))
    }

    /// `None` where the answer is held to no form, or the engine writes the
    /// next token.
    pub(crate) fn form_step(&self) -> Option<FormStep> {
        let form = self.form.as_ref().filter(|_| self.settled.is_empty())?;
        match (&form.opening, self.place) {
            (Opening::Either { thinks, answers }, _) => Some(FormStep::ChooseBetween {
                thinks: *thinks.first()?,
                answers: *answers.first()?,
            }),
            (Opening::ThinksWith(thinks), _) => Some(FormStep::ThinksWith(*thinks.first()?)),
            (Opening::Settled, MarkedPlace::Thinking) => Some(FormStep::Thinks),
            (Opening::Settled, MarkedPlace::AfterThinking | MarkedPlace::PastAllThinking) => {
                Some(FormStep::FormApplies)
            }
            // The last token of the opening is chosen and not noted yet.
            (Opening::Settled, MarkedPlace::BeforeThinking) => None,
        }
    }

    /// Whether the next tokens decide how the answer opens.
    pub(super) fn is_choosing_how_to_open(&self) -> bool {
        self.form
            .as_ref()
            .is_some_and(|form| form.opening != Opening::Settled)
    }

    /// Opens the answer the way that begins with `token`, whose rest the
    /// engine writes.
    pub(crate) fn open_with(&mut self, token: LmToken) {
        let Some(form) = &mut self.form else {
            return;
        };
        match std::mem::replace(&mut form.opening, Opening::Settled) {
            Opening::Either { thinks, .. } if thinks.first() == Some(&token) => {
                self.settled.extend(thinks);
            }
            Opening::Either { answers, .. } => self.settled.extend(answers),
            Opening::ThinksWith(thinks) if thinks.first() == Some(&token) => {
                self.settled.extend(thinks);
            }
            Opening::ThinksWith(_) => self.place = MarkedPlace::PastAllThinking,
            Opening::Settled => {}
        }
    }

    /// Whether `token` cannot stand in the thinking before a form: an end of
    /// the answer, or a mark (THK-17). The first token of the closing is one,
    /// since the engine writes the rest of it.
    pub(crate) fn has_no_place_in_thinking(&self, model: &LmModel, token: LmToken) -> bool {
        model.is_eog_token(token) || is_control_token(model, token) || self.is_a_mark(token)
    }

    pub(super) fn is_a_mark(&self, token: LmToken) -> bool {
        self.form
            .as_ref()
            .is_some_and(|form| form.marks.contains(&token))
    }

    pub(super) fn applies_the_form(&self) -> bool {
        self.form_step() == Some(FormStep::FormApplies)
    }
}
