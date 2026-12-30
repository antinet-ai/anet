//! Drafts cut by an answer's rules (specs/0174, DRM-2 and DRM-3), without
//! a model.

use std::rc::Rc;
use std::sync::Arc;

use anet_lm::sampling::LmSampler;
use anet_lm::token::data_array::LmTokenDataArray;

use super::super::GrammarOrder;
use super::*;
use crate::calls_in_thinking::{CallWords, CallsInThinking};
use crate::grammar_engine::TokenConstraint;
use crate::marked_thinking::tests::{following, token, vocabulary};
use crate::refused_calls::CallStarts;

const OPEN: LmToken = LmToken(1);
const CLOSE: LmToken = LmToken(2);
const CALL: LmToken = LmToken(3);
const REFUSED: LmToken = LmToken(9);
const WORD: LmToken = LmToken(20);

/// Accepts every token but one, and must never be moved by a draft.
struct AllButOne {
    required_start: Vec<LmToken>,
}

impl TokenConstraint for AllButOne {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        Ok(token != REFUSED)
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        Ok(tokens
            .iter()
            .position(|token| *token == REFUSED)
            .unwrap_or(tokens.len()))
    }

    fn mask(&mut self, _candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        panic!("a draft needs no mask")
    }

    fn advance(&mut self, _token: LmToken) -> Result<(), TokenSelectionError> {
        panic!("a draft moved the grammar")
    }

    fn required_start(&self) -> &[LmToken] {
        &self.required_start
    }
}

fn markers() -> ThinkingMarkers {
    ThinkingMarkers::from_tokens(OPEN, CLOSE)
}

fn constrained(
    scope: GrammarScope,
    gate: ThinkingGate,
    budget: Option<u32>,
    required_start: &[LmToken],
) -> TokenSelector {
    TokenSelector::constrained(
        LmSampler::greedy(),
        Box::new(AllButOne {
            required_start: required_start.to_vec(),
        }),
        scope,
        GrammarOrder::CheckFirst,
        gate,
        budget.map(ThinkingBudget::new),
    )
}

fn stands(selector: &mut TokenSelector, draft: &[LmToken]) -> usize {
    let first = selector.drafts_that_stand(draft).expect("the rules answer");
    let again = selector.drafts_that_stand(draft).expect("the rules answer");
    assert_eq!(first, again, "asking moved the rules");
    first
}

#[test]
fn a_draft_ends_before_the_first_token_the_grammar_refuses() {
    for scope in [GrammarScope::WholeAnswer, GrammarScope::CallsAfterThinking] {
        let mut selector = constrained(scope, ThinkingGate::Closed, None, &[]);
        assert_eq!(stands(&mut selector, &[WORD, WORD, REFUSED, WORD]), 2);
        assert_eq!(stands(&mut selector, &[WORD, WORD]), 2);
        assert_eq!(stands(&mut selector, &[REFUSED]), 0);
    }
}

#[test]
fn thinking_the_grammar_does_not_cover_is_not_checked_and_ends_the_draft() {
    for scope in [GrammarScope::WholeAnswer, GrammarScope::CallsAfterThinking] {
        let mut selector = constrained(scope, ThinkingGate::Open(markers()), None, &[]);
        assert_eq!(stands(&mut selector, &[WORD, REFUSED, WORD]), 3);
        assert_eq!(stands(&mut selector, &[REFUSED, CLOSE, WORD, WORD]), 2);
    }
}

#[test]
fn a_turn_whose_thinking_the_grammar_covers_is_checked_and_ends_at_the_close() {
    let gate = ThinkingGate::Open(markers());
    let mut selector = constrained(GrammarScope::TurnWithCalls, gate, None, &[CALL]);
    assert!(!selector.sets_the_next_token());
    assert_eq!(stands(&mut selector, &[WORD, REFUSED, WORD]), 1);
    assert_eq!(stands(&mut selector, &[WORD, CLOSE, CALL]), 2);
}

#[test]
fn nothing_is_drafted_where_a_call_is_owed() {
    let mut selector = constrained(
        GrammarScope::TurnWithCalls,
        ThinkingGate::Closed,
        None,
        &[CALL],
    );
    assert!(selector.sets_the_next_token());
    assert_eq!(stands(&mut selector, &[CALL, WORD]), 0);

    let mut no_one_way_to_start =
        constrained(GrammarScope::TurnWithCalls, ThinkingGate::Closed, None, &[]);
    assert!(!no_one_way_to_start.sets_the_next_token());
    assert_eq!(stands(&mut no_one_way_to_start, &[WORD, REFUSED]), 1);
}

#[test]
fn a_draft_does_not_pass_the_thinking_budget() {
    let gate = ThinkingGate::Open(markers());
    for scope in [
        GrammarScope::WholeAnswer,
        GrammarScope::CallsAfterThinking,
        GrammarScope::TurnWithCalls,
    ] {
        let mut selector = constrained(scope, gate, Some(2), &[]);
        assert!(!selector.sets_the_next_token());
        assert_eq!(stands(&mut selector, &[WORD, WORD, WORD]), 2);
        let mut spent = constrained(scope, gate, Some(0), &[]);
        assert!(spent.sets_the_next_token());
        assert_eq!(stands(&mut spent, &[CLOSE]), 0);
    }
}

/// specs/0170, TCL-20: the start of a refused call cuts no draft.
#[test]
fn a_rule_against_calls_cuts_no_draft() {
    let starts = CallStarts::Tokens {
        starts: vec![CALL],
        thinking: Some(markers()),
    };
    let rule = RefusedCalls::new(Arc::new(starts), false);
    let mut selector =
        TokenSelector::unconstrained(LmSampler::greedy(), None).refusing_calls(Some(rule));
    assert!(!selector.sets_the_next_token());
    assert_eq!(stands(&mut selector, &[WORD, CALL, WORD, CLOSE]), 4);
}

#[test]
fn without_a_grammar_only_the_thinking_budget_cuts() {
    let mut free = TokenSelector::unconstrained(LmSampler::greedy(), None);
    assert!(!free.sets_the_next_token());
    assert_eq!(stands(&mut free, &[WORD, REFUSED, CLOSE, WORD]), 4);

    let thinking = |limit| {
        TokenSelector::unconstrained(
            LmSampler::greedy(),
            Some(BudgetedThinking::new(
                ThinkingGate::Open(markers()),
                ThinkingBudget::new(limit),
            )),
        )
    };
    assert_eq!(stands(&mut thinking(2), &[WORD, WORD, WORD]), 2);
    assert_eq!(stands(&mut thinking(2), &[WORD, CLOSE, WORD, WORD]), 4);
    assert!(thinking(0).sets_the_next_token());
}

/// specs/0190, THK-23: the grammar holds from the start of a call on.
#[test]
fn a_draft_ends_at_the_start_of_a_call_inside_the_thinking() {
    let gate = ThinkingGate::Open(markers());
    let words = Rc::new(CallWords::of_one_token(CALL));
    let mut selector = constrained(GrammarScope::CallsAfterThinking, gate, None, &[])
        .with_calls_in_thinking(CallsInThinking::EndIt(words));
    assert_eq!(stands(&mut selector, &[WORD, CALL, WORD, WORD]), 2);
    assert_eq!(stands(&mut selector, &[WORD, WORD]), 2);
}

/// specs/0190, THK-23: thinking between marks of the model's own.
#[test]
fn a_draft_beside_framed_thinking_keeps_to_its_rules() {
    let model = vocabulary();
    let with_gate = |opened: bool, budget: Option<u32>| {
        constrained(
            GrammarScope::TurnWithCalls,
            ThinkingGate::Closed,
            None,
            &[CALL],
        )
        .following_marks(Some(following(&model, opened, budget)))
    };
    let mut before = with_gate(false, None);
    assert!(!before.sets_the_next_token());
    assert_eq!(stands(&mut before, &[token(&model, "<in>"), WORD]), 0);

    let mut thinking = with_gate(true, None);
    assert!(!thinking.sets_the_next_token());
    assert_eq!(stands(&mut thinking, &[WORD, WORD, REFUSED, WORD]), 2);
    assert_eq!(stands(&mut with_gate(true, Some(1)), &[WORD, WORD]), 1);
    assert!(with_gate(true, Some(0)).sets_the_next_token());
}
