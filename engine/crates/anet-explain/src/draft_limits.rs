//! How much of a draft the rules of an answer let stand, asked before the
//! target reads it (specs/0174, DRM-2 and DRM-3).

use anet_lm::token::LmToken;

use super::{
    BudgetedThinking, ConstrainedSelector, GrammarScope, ThinkingBudget, ThinkingGate,
    ThinkingMarkers, TokenSelector,
};
use crate::errors::TokenSelectionError;
use crate::marked_thinking::{MarkedPlace, MarkedThinking};
use crate::refused_calls::RefusedCalls;

/// The start of a draft that stays inside a thinking block or closes it.
struct ThinkingPart {
    tokens: usize,
    closes_the_block: bool,
}

/// A spent budget closes the block whatever the model prefers, so nothing
/// is drafted past it.
fn thinking_part(
    draft: &[LmToken],
    markers: ThinkingMarkers,
    budget: Option<ThinkingBudget>,
) -> ThinkingPart {
    let within_the_budget = budget.map_or(draft.len(), |budget| {
        draft.len().min(budget.tokens_left() as usize)
    });
    let close = draft
        .iter()
        .take(within_the_budget)
        .position(|token| *token == markers.close());
    ThinkingPart {
        tokens: close.map_or(within_the_budget, |close| close + 1),
        closes_the_block: close.is_some(),
    }
}

impl TokenSelector {
    /// Whether the token after the last chosen one may be set by the answer's
    /// own rules, whatever the model prefers. A draft is wasted there.
    pub(crate) fn sets_the_next_token(&self) -> bool {
        match self {
            Self::Unconstrained(selector) => {
                selector
                    .thinking
                    .as_ref()
                    .is_some_and(BudgetedThinking::is_spent)
                    || selector
                        .refused_calls
                        .as_ref()
                        .is_some_and(RefusedCalls::is_closing_a_message)
                    || selector
                        .marked
                        .as_ref()
                        .is_some_and(MarkedThinking::sets_the_next_token)
            }
            Self::Constrained(selector) => selector.sets_the_next_token(),
        }
    }

    /// How many tokens of `draft` may follow the last chosen token. Neither
    /// the grammar nor the thinking state moves.
    pub(crate) fn drafts_that_stand(
        &mut self,
        draft: &[LmToken],
    ) -> Result<usize, TokenSelectionError> {
        match self {
            Self::Unconstrained(selector) => {
                let in_a_block = selector
                    .thinking
                    .as_ref()
                    .map_or(draft.len(), |thinking| thinking.drafts_that_stand(draft));
                Ok(selector.marked.as_ref().map_or(in_a_block, |marked| {
                    marked.drafts_that_stand(&draft[..in_a_block])
                }))
            }
            Self::Constrained(selector) => selector.drafts_that_stand(draft),
        }
    }
}

impl BudgetedThinking {
    fn is_spent(&self) -> bool {
        matches!(self.gate, ThinkingGate::Open(_)) && self.budget.is_spent()
    }

    fn drafts_that_stand(&self, draft: &[LmToken]) -> usize {
        let ThinkingGate::Open(markers) = self.gate else {
            return draft.len();
        };
        let thinking = thinking_part(draft, markers, Some(self.budget));
        if thinking.closes_the_block {
            draft.len()
        } else {
            thinking.tokens
        }
    }
}

impl ConstrainedSelector {
    fn sets_the_next_token(&self) -> bool {
        if let Some(marked) = &self.marked {
            match marked.place() {
                _ if marked.sets_the_next_token() => return true,
                MarkedPlace::BeforeThinking | MarkedPlace::Thinking => {
                    return !self.settled.is_empty();
                }
                MarkedPlace::AfterThinking | MarkedPlace::PastAllThinking => {}
            }
        }
        let budget_is_spent = self.budget.is_some_and(|budget| budget.is_spent());
        let is_thinking = matches!(self.gate, ThinkingGate::Open(_));
        let owes_a_call = self.scope == GrammarScope::TurnWithCalls
            && self.gate == ThinkingGate::Closed
            && !self.call_started
            && !self.grammar.required_start().is_empty();
        !self.settled.is_empty() || owes_a_call || (is_thinking && budget_is_spent)
    }

    fn drafts_that_stand(&mut self, draft: &[LmToken]) -> Result<usize, TokenSelectionError> {
        if self.sets_the_next_token() {
            return Ok(0);
        }
        if let Some(marked) = &self.marked {
            let standing = marked.drafts_that_stand(draft);
            let is_before_its_form =
                marked.form_step().is_some() && marked.place() == MarkedPlace::Thinking;
            if is_before_its_form {
                return Ok(standing);
            }
            return self.grammar.accepted_run(&draft[..standing]);
        }
        match self.gate {
            ThinkingGate::Open(markers) => {
                let thinking = thinking_part(draft, markers, self.budget);
                if self.scope == GrammarScope::TurnWithCalls {
                    return self.grammar.accepted_run(&draft[..thinking.tokens]);
                }
                // The grammar holds from the start of a call on. A start of
                // several tokens is not looked for: what is drafted past it
                // is wasted, and every token is still chosen by the rules.
                Ok(self.call_start.as_ref().map_or(thinking.tokens, |watch| {
                    watch.up_to_a_start(&draft[..thinking.tokens])
                }))
            }
            // Only the first token of an answer is chosen here, before
            // anything is drafted.
            ThinkingGate::MayOpen(_) => Ok(0),
            ThinkingGate::Closed => self.grammar.accepted_run(draft),
        }
    }
}

#[cfg(test)]
#[path = "draft_limits_tests.rs"]
mod tests;
