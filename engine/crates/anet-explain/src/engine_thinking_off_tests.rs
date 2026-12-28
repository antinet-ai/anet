//! Thinking that is switched off (specs/0136, TBG-14 and TBG-15), on a small
//! model with random weights whose choices the test makes.

use std::collections::HashMap;

use super::answer_room_tests::Anything;
use super::*;
use crate::grammar_engine::GrammarSource;
use crate::small_models::model_with_tokens_and_template;
use crate::token_selection::{
    GrammarOrder, GrammarScope, ThinkingBudget, ThinkingGate, TokenSelector,
};

const PROMPT_OPENS_A_BLOCK: &str = "{% for message in messages %}{{ message.content }}\
    {% endfor %}{% if add_generation_prompt %}<think>{% endif %}";
const PROMPT_CLOSES_ITS_BLOCK: &str = "{% for message in messages %}{{ message.content }}\
    {% endfor %}{% if add_generation_prompt %}<think></think>{% endif %}";

/// The tokens a model prefers, one list for each token of its answer.
type Choices<'choice> = &'choice [&'choice [&'choice str]];

const WANTS_A_LATER_BLOCK: Choices<'static> = &[&["Q"], &["<think>", "Y"], &["Z"], &["</s>"]];

fn without_thinking(sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        template_variables: Some(HashMap::from([("enable_thinking".to_string(), false)])),
        ..long_request(sampler_config)
    }
}

/// How many open markers the answer to `request` holds. `selector` takes the
/// place of the one the engine built.
fn markers_written(
    model: &Arc<Model>,
    request: CompletionRequest,
    selector: Option<TokenSelector>,
    choices: Choices<'_>,
) -> usize {
    let language_model = &model.language_model;
    let mut engine = thinking_engine(model);
    let mut output = engine.submit_request(FIRST, request);
    let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
    let prompt_tokens = active.tokens_so_far().len();
    if let Some(selector) = selector {
        active.token_selector = selector;
    }
    let mut choices = choices.iter();
    let mut text = Vec::new();
    while scripted_step(&mut engine, language_model, &mut choices).is_some() {
        if let Some(active) = engine.thread.active.get(&FIRST) {
            text = active.tokens_so_far()[prompt_tokens..].to_vec();
        }
    }
    whole_answer(&mut output).expect("it is answered");
    let marker = token_of(language_model, "<think>").0;
    text.into_iter().filter(|token| *token == marker).count()
}

/// TBG-15: a budget bars another block after one the prompt closed; without
/// a budget the answer is chosen as before (TBG-3).
#[test]
fn a_budget_bars_a_block_after_the_one_the_prompt_closed() {
    let model = model_with_tokens_and_template(&THINKING_TOKENS, PROMPT_CLOSES_ITS_BLOCK);
    let markers_with = |sampler_config: SamplerConfig| {
        let request = without_thinking(sampler_config);
        markers_written(&model, request, None, WANTS_A_LATER_BLOCK)
    };
    assert_eq!(
        markers_with(SamplerConfig::greedy().with_thinking_budget(0)),
        0
    );
    assert_eq!(markers_with(SamplerConfig::greedy()), 1);
}

/// TBG-15 with tools on offer, where the prompt closed the block, the answer
/// opened none, and the answer closed its own.
#[test]
fn a_budget_bars_another_block_in_an_answer_that_may_call() {
    let model = thinking_model();
    let markers = ThinkingMarkers::of(&model.language_model)
        .expect("a vocabulary")
        .expect("markers");
    let selector = |gate, limit, closed_by_prompt| {
        TokenSelector::constrained(
            LmSampler::greedy(),
            Box::new(Anything),
            GrammarScope::CallsAfterThinking,
            GrammarOrder::CheckFirst,
            gate,
            limit,
        )
        .after_block_closed_by_prompt(closed_by_prompt)
    };
    let own_block_first: Choices<'_> = &[
        &["<think>"],
        &["X"],
        &["</think>"],
        &["Q"],
        &["<think>", "Z"],
        &["Z"],
        &["</s>"],
    ];
    let cases: [(_, Option<ThinkingMarkers>, Choices<'_>, usize); 3] = [
        (ThinkingGate::Closed, Some(markers), WANTS_A_LATER_BLOCK, 0),
        (ThinkingGate::MayOpen(markers), None, WANTS_A_LATER_BLOCK, 0),
        (ThinkingGate::MayOpen(markers), None, own_block_first, 1),
    ];
    for (gate, closed_by_prompt, choices, first_blocks) in cases {
        let markers_under = |limit: Option<ThinkingBudget>| {
            let request = long_request(SamplerConfig::greedy());
            let selector = selector(gate, limit, closed_by_prompt);
            markers_written(&model, request, Some(selector), choices)
        };
        let asked_for = ThinkingBudget::new(8);
        assert_eq!(markers_under(Some(asked_for)), first_blocks, "{gate:?}");
        assert_eq!(markers_under(None), first_blocks + 1, "{gate:?}");
        let of_the_engine = ThinkingBudget::keeping_room_to_answer(8);
        assert_eq!(
            markers_under(Some(of_the_engine)),
            first_blocks + 1,
            "{gate:?}"
        );
    }
}

/// TBG-14: the model's template opens a block and does not read the switch,
/// so the grammar's text must come after the block and be the answer.
#[test]
fn an_answer_under_a_grammar_follows_the_block_its_prompt_opened() {
    let model = model_with_tokens_and_template(&THINKING_TOKENS, PROMPT_OPENS_A_BLOCK);
    let grammar = GrammarSource::Lark("start: \"QZ\"".to_string());
    let switched_off = SamplerConfig::greedy()
        .with_grammar(grammar.clone())
        .with_thinking_budget(0);
    let bounded = SamplerConfig::greedy()
        .with_grammar(grammar)
        .keeping_room_to_answer();
    for (sampler_config, choices) in [
        (switched_off, &[][..]),
        (bounded, &[&["X"][..], &["</think>"]][..]),
    ] {
        let answer = scripted_answer(
            &mut thinking_engine(&model),
            &model.language_model,
            without_thinking(sampler_config),
            choices,
        );
        assert_eq!(answer, Ok("QZ".to_string()));
    }
}
