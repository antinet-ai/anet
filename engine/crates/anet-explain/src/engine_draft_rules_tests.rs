//! What the engine leaves of a draft agrees with what it then chooses
//! (specs/0174, DRM-2 and DRM-3): beside a drafter that proposes the
//! undrafted answer's own tokens, the answer is the same and most of its
//! tokens come from drafts, whatever rules it has.

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use anet_lm::sampling::LmSampler;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;

use super::drafter_harness::*;
use crate::chat::CompletionRequest;
use crate::engine_loop::EngineSettings;
use crate::errors::TokenSelectionError;
use crate::grammar_engine::TokenConstraint;
use crate::llm::Model;
use crate::sampler_config::{SampleStep, SamplerPresets};
use crate::small_models::{model_beside_ordinary_drafter, model_with_tokens, Agreement};
use crate::token_selection::{
    BudgetedThinking, GrammarOrder, GrammarScope, ThinkingBudget, ThinkingGate, ThinkingMarkers,
    TokenSelector,
};

const TOKENS: u32 = 40;
/// Where in the answer its thinking ends, late enough for drafts to have
/// begun.
const END_OF_THINKING: usize = 12;
const OPEN: LmToken = LmToken(299);
const CALL_START: [LmToken; 2] = [LmToken(300), LmToken(302)];

/// A grammar of even tokens.
struct EvenTokens {
    required_start: Vec<LmToken>,
    marker: LmToken,
}

impl EvenTokens {
    fn takes(&self, token: LmToken) -> bool {
        token.0 % 2 == 0 || token == self.marker
    }
}

impl TokenConstraint for EvenTokens {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        Ok(self.takes(token))
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        Ok(tokens
            .iter()
            .take_while(|token| self.takes(**token))
            .count())
    }

    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        for candidate in &mut candidates.data {
            if !self.takes(candidate.id()) {
                candidate.set_logit(f32::NEG_INFINITY);
            }
        }
        Ok(())
    }

    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError> {
        assert!(self.takes(token), "{token:?} was chosen against the rules");
        Ok(())
    }

    fn required_start(&self) -> &[LmToken] {
        &self.required_start
    }
}

#[derive(Debug, Clone, Copy)]
struct Rules {
    scope: Option<GrammarScope>,
    thinks: bool,
    budget: Option<u32>,
    owes_a_call: bool,
}

impl Rules {
    fn selector(&self, close: LmToken) -> TokenSelector {
        let gate = if self.thinks {
            ThinkingGate::Open(ThinkingMarkers::from_tokens(OPEN, close))
        } else {
            ThinkingGate::Closed
        };
        let budget = self.budget.map(ThinkingBudget::new);
        let Some(scope) = self.scope else {
            let thinking = budget.map(|budget| BudgetedThinking::new(gate, budget));
            return TokenSelector::unconstrained(LmSampler::greedy(), thinking);
        };
        let required_start = if self.owes_a_call {
            CALL_START.to_vec()
        } else {
            Vec::new()
        };
        TokenSelector::constrained(
            LmSampler::greedy(),
            Box::new(EvenTokens {
                required_start,
                marker: close,
            }),
            scope,
            GrammarOrder::CheckFirst,
            gate,
            budget,
        )
    }
}

struct Ran {
    answer: Result<String, String>,
    /// The tokens of the prompt and the answer, by position.
    text: Vec<i32>,
    prompt_tokens: usize,
    turns: u64,
}

fn run(engine: &mut Stepped<'_>, request: CompletionRequest, rules: Option<TokenSelector>) -> Ran {
    let mut output = engine.submit_request(FIRST, request);
    let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
    if let Some(rules) = rules {
        active.token_selector = rules;
    }
    let mut text = active.tokens_so_far().to_vec();
    let prompt_tokens = text.len();
    while engine.thread.step() {
        if let Some(active) = engine.thread.active.get(&FIRST) {
            text = active.tokens_so_far().to_vec();
        }
    }
    Ran {
        answer: whole_answer(&mut output),
        text,
        prompt_tokens,
        turns: engine.thread.stats.decode_turns,
    }
}

fn without_drafts(model: &Arc<Model>) -> Stepped<'_> {
    let settings = EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    Stepped::with_settings(model, &settings)
}

fn long_request() -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(TOKENS),
        ..request("a question")
    }
}

/// Returns whether the answer was long enough to show how much was drafted.
fn assert_drafts_agree(
    model: &Arc<Model>,
    request: &CompletionRequest,
    selector: impl Fn() -> Option<TokenSelector>,
    case: &str,
) -> bool {
    let plain = run(&mut without_drafts(model), request.clone(), selector());
    let script = Rc::new(RefCell::new(Script {
        known_text: plain.text.clone(),
        ..Script::default()
    }));
    let mut engine = Stepped::new(model, 1).with_drafter(&script);
    let drafted = run(&mut engine, request.clone(), selector());

    assert_eq!(drafted.answer, plain.answer, "{case}");
    let shorter = drafted.text.len().min(plain.text.len());
    assert_eq!(drafted.text[..shorter], plain.text[..shorter], "{case}");
    if plain.turns < 30 {
        return false;
    }
    assert!(
        2 * drafted.turns < plain.turns,
        "{case}: {} turns drafted, {} plain",
        drafted.turns,
        plain.turns
    );
    true
}

#[test]
fn drafts_that_stand_are_what_the_rules_then_choose() {
    let model = model_with_tokens(&[]);
    let never_chosen = LmToken(model.language_model.n_vocab() - 1);
    let grammars = [
        (None, false),
        (Some(GrammarScope::WholeAnswer), false),
        (Some(GrammarScope::CallsAfterThinking), false),
        (Some(GrammarScope::TurnWithCalls), false),
        (Some(GrammarScope::TurnWithCalls), true),
    ];
    let mut long_answers = 0;
    for (scope, owes_a_call) in grammars {
        for (thinks, budget) in [
            (false, None),
            (true, None),
            (true, Some(0)),
            (true, Some(END_OF_THINKING as u32)),
            (true, Some(1_000)),
        ] {
            let rules = Rules {
                scope,
                thinks,
                budget,
                owes_a_call,
            };
            let unended = Rules {
                budget: None,
                ..rules
            };
            let mut engine = without_drafts(&model);
            let thinking = run(
                &mut engine,
                long_request(),
                Some(unended.selector(never_chosen)),
            );
            let close = LmToken(thinking.text[thinking.prompt_tokens + END_OF_THINKING]);
            for close in [close, never_chosen] {
                let is_long = assert_drafts_agree(
                    &model,
                    &long_request(),
                    || Some(rules.selector(close)),
                    &format!("{rules:?} closed by {close:?}"),
                );
                long_answers += u32::from(is_long);
            }
        }
    }
    assert!(long_answers >= 40, "only {long_answers} of 50 were long");
}

/// DRM-2: a drafter that is right but for every third token, which the
/// grammar refuses. Were a cut too loose, the answer would still be the
/// same, so the tokens the target reads are looked at.
#[test]
fn the_target_reads_no_draft_the_grammar_refuses() {
    let model = model_with_tokens(&[]);
    let never_chosen = LmToken(model.language_model.n_vocab() - 1);
    for (scope, thinks) in [
        (GrammarScope::WholeAnswer, false),
        (GrammarScope::CallsAfterThinking, false),
        (GrammarScope::TurnWithCalls, false),
        (GrammarScope::TurnWithCalls, true),
    ] {
        let rules = Rules {
            scope: Some(scope),
            thinks,
            budget: None,
            owes_a_call: false,
        };
        let selector = || Some(rules.selector(never_chosen));
        let plain = run(&mut without_drafts(&model), long_request(), selector());
        let mut known_text = plain.text.clone();
        for token in known_text.iter_mut().skip(plain.prompt_tokens).step_by(3) {
            *token += 1;
        }
        let script = Rc::new(RefCell::new(Script {
            known_text,
            ..Script::default()
        }));
        let mut engine = Stepped::new(&model, 1).with_drafter(&script);
        let drafted = run(&mut engine, long_request(), selector());

        assert_eq!(drafted.answer, plain.answer, "{rules:?}");
        let script = script.borrow();
        let read = || script.read_after_a_pass.iter().map(|read| &read[1..]);
        assert!(read().any(|drafts| !drafts.is_empty()), "{rules:?}");
        for drafts in read() {
            assert!(
                drafts.iter().all(|token| token % 2 == 0),
                "{rules:?} let {drafts:?} stand"
            );
        }
    }
}

/// DRM-28: the engine's own sampler draws once for each token of an answer
/// that is drawn with a seed, however many drafts were judged for it. The
/// tokens are drawn again from the scores of the same steps, since rounding
/// can turn a draw where the scores of an undrafted run are compared.
#[test]
fn the_sampler_draws_once_for_each_token_beside_drafts() {
    let model = model_beside_ordinary_drafter(Agreement::Seldom);
    let mut engine = Stepped::new(&model, 1);
    let mut answers = Vec::new();
    for seed in 1..=8 {
        let sampler_config = SamplerPresets::temperature(0.8).with_seed(seed);
        let mut again = sampler_config
            .to_token_selector(&model, ThinkingGate::Closed)
            .expect("the sampler is built");
        let drawn = CompletionRequest {
            sampler_config,
            max_response_tokens: NonZeroU32::new(200),
            ..request("a question")
        };
        let _output = engine.submit_request(FIRST, drawn);
        let prompt_tokens = engine.thread.active[&FIRST].tokens_so_far().len();
        let mut drawn_again = Vec::new();
        let mut answer = Vec::new();
        let mut accepted_before = engine.thread.stats.accepted_draft_tokens;
        while engine.thread.step() {
            let accepted = engine.thread.stats.accepted_draft_tokens;
            let drawn_here = 1 + usize::try_from(accepted - accepted_before).expect("few drafts");
            accepted_before = accepted;
            let context = &engine.thread.context;
            for row in context.rows_of_last_step().into_iter().take(drawn_here) {
                let selected = context
                    .select_token(&mut again, row)
                    .expect("a token is drawn");
                drawn_again.push(selected.token.0);
            }
            // The last step takes the request away.
            if let Some(active) = engine.thread.active.get(&FIRST) {
                answer = active.tokens_so_far()[prompt_tokens..].to_vec();
                assert!(drawn_again.starts_with(&answer), "seed {seed}");
                assert_eq!(drawn_again.len(), answer.len() + 1, "seed {seed}");
            }
        }
        answers.push(answer);
    }
    assert!(answers.iter().any(|answer| answer.len() > 100));
    answers.dedup();
    assert!(answers.len() > 1, "every seed drew the same answer");
    let drafts = engine.thread.stats.from_the_drafter;
    assert!(drafts.accepted > 0, "{drafts:?}");
    assert!(drafts.drafted > drafts.accepted, "{drafts:?}");
}

#[test]
fn drafts_that_stand_under_a_schema_are_what_is_then_chosen() {
    let model = model_with_tokens(&[]);
    let as_json = CompletionRequest {
        sampler_config: SamplerPresets::json().sample(SampleStep::Greedy),
        ..long_request()
    };
    assert!(assert_drafts_agree(&model, &as_json, || None, "JSON"));
}
