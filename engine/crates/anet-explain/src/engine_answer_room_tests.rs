//! Room left to answer after thinking (specs/0184), on a small model with
//! random weights whose choices the test makes.

use std::collections::HashMap;

use super::*;
use crate::errors::TokenSelectionError;
use crate::grammar_engine::TokenConstraint;
use crate::llm::WriteOutput;
use crate::sampler_config::most_thinking_tokens;
use crate::token_selection::{
    GrammarOrder, GrammarScope, ThinkingBudget, ThinkingGate, TokenSelector,
};
use anet_lm::token::data_array::LmTokenDataArray;

const ROOM: u32 = 16;
/// Three quarters of [`ROOM`].
const BOUND: usize = 12;

const OPENS: &[&str] = &["<think>"];
const CLOSES: &[&str] = &["</think>"];
const THINKS: &[&str] = &["X"];
const ENDS: &[&str] = &["</s>"];

fn with_room_for(tokens: u32, sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(tokens),
        ..long_request(sampler_config)
    }
}

fn keeping_room() -> SamplerConfig {
    SamplerConfig::greedy().keeping_room_to_answer()
}

/// Opens a block, thinks for `thinking_tokens` and goes on with `rest`.
fn thinking_for(
    thinking_tokens: usize,
    rest: &[&'static [&'static str]],
) -> Vec<&'static [&'static str]> {
    let mut choices = vec![OPENS];
    choices.extend(std::iter::repeat_n(THINKS, thinking_tokens));
    choices.extend(rest);
    choices
}

fn answer_to(request: CompletionRequest, choices: &[&[&str]]) -> Result<String, String> {
    let model = thinking_model();
    let mut engine = thinking_engine(&model);
    scripted_answer(&mut engine, &model.language_model, request, choices)
}

/// RTA-1 and RTA-7.
#[test]
fn a_block_that_would_fill_the_answer_is_closed_for_good_in_time() {
    let choices = thinking_for(BOUND, &[&["<think>", "Q"], &["<think>", "Z"]]);
    let bounded = answer_to(with_room_for(ROOM, keeping_room()), &choices);
    assert_eq!(bounded, Ok("QZ".to_string()));
    let unbounded = answer_to(with_room_for(ROOM, SamplerConfig::greedy()), &choices);
    assert_eq!(unbounded, Ok(String::new()));
}

/// RTA-8: the model's template does not read the switch.
#[test]
fn a_model_that_thinks_although_it_is_switched_off_is_bounded_too() {
    let request = CompletionRequest {
        template_variables: Some(HashMap::from([("enable_thinking".to_string(), false)])),
        ..with_room_for(ROOM, keeping_room())
    };
    let answer = answer_to(request, &thinking_for(BOUND, &[&["Q"], &["Z"]]));
    assert_eq!(answer, Ok("QZ".to_string()));
}

/// RTA-2: a budget by effort is a budget, and is held to the bound.
#[test]
fn a_budget_is_held_to_the_bound_and_stays_a_budget() {
    let far_budget = keeping_room().with_thinking_budget(256);
    let answer = answer_to(
        with_room_for(ROOM, far_budget.clone()),
        &thinking_for(BOUND, &[&["Q"], &["Z"]]),
    );
    assert_eq!(answer, Ok("QZ".to_string()));

    let writes_the_marker: [&[&str]; 6] = [OPENS, THINKS, CLOSES, &["Q"], &["<think>", "Z"], ENDS];
    let answer = answer_to(with_room_for(ROOM, far_budget), &writes_the_marker);
    assert_eq!(answer, Ok("QZ".to_string()));
}

/// RTA-4: the answer holds the marker, after its block and without one.
#[test]
fn an_answer_within_the_bound_may_hold_the_marker_as_text() {
    let after_a_block: &[&[&str]] = &[OPENS, THINKS, CLOSES, &["Q"], OPENS, &["Z"], ENDS];
    let without_a_block: &[&[&str]] = &[&["Q"], OPENS, &["Z"], ENDS];
    let model = thinking_model();
    let tokens_of = |sampler_config: SamplerConfig, choices: &[&[&str]]| {
        let mut engine = thinking_engine(&model);
        let mut output = engine.submit_request(FIRST, with_room_for(ROOM, sampler_config));
        let mut choices = choices.iter();
        let mut text = Vec::new();
        while scripted_step(&mut engine, &model.language_model, &mut choices).is_some() {
            if let Some(active) = engine.thread.active.get(&FIRST) {
                text = active.tokens_so_far().to_vec();
            }
        }
        (whole_answer(&mut output), text)
    };
    let marker = token_of(&model.language_model, "<think>").0;
    for choices in [after_a_block, without_a_block] {
        let bounded = tokens_of(keeping_room(), choices);
        assert_eq!(bounded, tokens_of(SamplerConfig::greedy(), choices));
        let markers = bounded.1.iter().filter(|token| **token == marker).count();
        let written = choices.iter().filter(|choice| **choice == OPENS).count();
        assert_eq!(markers, written, "{bounded:?}");
    }
}

/// RTA-1: the context leaves less than the request asked for, or the
/// request asked for no number.
#[test]
fn the_room_is_what_the_context_leaves_after_the_prompt() {
    const SMALL_CONTEXT: u32 = 256;
    let model = thinking_model();
    let markers = ThinkingMarkers::of(&model.language_model)
        .expect("a vocabulary")
        .expect("markers");
    for asked in [None, NonZeroU32::new(100 * SMALL_CONTEXT)] {
        let settings = EngineSettings {
            context_cells: SMALL_CONTEXT,
            max_draft_tokens: 0,
            ..settings(1)
        };
        let mut engine = Stepped::with_settings(&model, &settings);
        let format = ReasoningFormat::Think(markers);
        engine.thread.reasoning_format = Some(format);
        let mut output = engine.submit_request(
            FIRST,
            CompletionRequest {
                max_response_tokens: asked,
                ..long_request(keeping_room())
            },
        );
        let prompt_tokens = engine.thread.active[&FIRST].tokens_so_far().len();
        let room = engine.thread.context.context_cells() - prompt_tokens as u32;
        let bound = most_thinking_tokens(room) as usize;
        let choices = thinking_for(room as usize, &[]);
        let mut choices = choices.iter();
        let mut text = Vec::new();
        while scripted_step(&mut engine, &model.language_model, &mut choices).is_some() {
            if let Some(active) = engine.thread.active.get(&FIRST) {
                text = active.tokens_so_far()[prompt_tokens..].to_vec();
            }
        }
        let closed_at = text.iter().position(|token| *token == markers.close().0);
        assert_eq!(closed_at, Some(bound + 1), "{asked:?}: {text:?}");
        let answer =
            std::iter::from_fn(|| output.try_recv().ok()).find_map(|written| match written {
                WriteOutput::Done(text) | WriteOutput::DoneAtContextLimit(text) => Some(text),
                _ => None,
            });
        assert!(answer.is_some_and(|text| !text.is_empty()), "{asked:?}");
    }
}

/// Lets an answer write anything, as the rules of offered tools do until a
/// call starts.
pub(super) struct Anything;

impl TokenConstraint for Anything {
    fn accepts(&mut self, _token: LmToken) -> Result<bool, TokenSelectionError> {
        Ok(true)
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        Ok(tokens.len())
    }

    fn mask(&mut self, _candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        Ok(())
    }

    fn advance(&mut self, _token: LmToken) -> Result<(), TokenSelectionError> {
        Ok(())
    }
}

/// RTA-7 with tools on offer: the block a spent limit closed stays closed,
/// and one the model closed itself settles nothing.
#[test]
fn an_answer_that_may_call_opens_no_other_block_after_a_spent_limit() {
    let model = thinking_model();
    let language_model = &model.language_model;
    let markers = ThinkingMarkers::of(language_model)
        .expect("a vocabulary")
        .expect("markers");
    let markers_written = |limit: ThinkingBudget, choices: &[&[&str]]| {
        let mut engine = thinking_engine(&model);
        let request = with_room_for(ROOM, SamplerConfig::greedy());
        let mut output = engine.submit_request(FIRST, request);
        let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
        active.token_selector = TokenSelector::constrained(
            LmSampler::greedy(),
            Box::new(Anything),
            GrammarScope::CallsAfterThinking,
            GrammarOrder::CheckFirst,
            ThinkingGate::MayOpen(markers),
            Some(limit),
        );
        let mut choices = choices.iter();
        let mut text = Vec::new();
        while scripted_step(&mut engine, language_model, &mut choices).is_some() {
            if let Some(active) = engine.thread.active.get(&FIRST) {
                text = active.tokens_so_far().to_vec();
            }
        }
        whole_answer(&mut output).expect("it is answered");
        text.into_iter()
            .filter(|token| *token == markers.open().0)
            .count()
    };
    let tries_again: &[&[&str]] = &[OPENS, THINKS, THINKS, &["<think>", "Q"], &["Z"], ENDS];
    for limit in [
        ThinkingBudget::new(2),
        ThinkingBudget::keeping_room_to_answer(2),
    ] {
        assert_eq!(markers_written(limit, tries_again), 1, "{limit:?}");
    }
    let closes_itself: &[&[&str]] = &[OPENS, THINKS, CLOSES, &["Q"], OPENS, &["Z"], ENDS];
    let bound = ThinkingBudget::keeping_room_to_answer(BOUND as u32);
    assert_eq!(markers_written(bound, closes_itself), 2);
}

const SPACE: &[&str] = &[" "];

/// What the caller gets of an answer that makes `choices` with a limit on
/// its thinking.
fn answer_with_limit(
    model: &Arc<Model>,
    offers_tools: bool,
    limit: u32,
    choices: &[&[&str]],
) -> String {
    let language_model = &model.language_model;
    let markers = ThinkingMarkers::of(language_model)
        .expect("a vocabulary")
        .expect("markers");
    let mut engine = thinking_engine(model);
    let sampler = SamplerConfig::greedy().with_thinking_budget(limit);
    let mut output = engine.submit_request(FIRST, with_room_for(64, sampler));
    if offers_tools {
        let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
        active.token_selector = TokenSelector::constrained(
            LmSampler::greedy(),
            Box::new(Anything),
            GrammarScope::CallsAfterThinking,
            GrammarOrder::CheckFirst,
            ThinkingGate::MayOpen(markers),
            Some(ThinkingBudget::new(limit)),
        );
    }
    let mut choices = choices.iter();
    while scripted_step(&mut engine, language_model, &mut choices).is_some() {}
    whole_answer(&mut output).expect("it is answered")
}

/// A limit closes the block, the model closes it, or the model would end its
/// answer inside it. Each has a limit and the choices up to the answer.
fn ways_out_of_a_block() -> [(u32, Vec<&'static [&'static str]>); 3] {
    [
        (2, thinking_for(2, &[])),
        (8, thinking_for(2, &[CLOSES])),
        (8, thinking_for(2, &[ENDS])),
    ]
}

/// specs/0186, TQA-18.
#[test]
fn an_answer_does_not_end_empty_after_its_block() {
    let model = thinking_model();
    let mut only_spaces = vec![SPACE; 16];
    only_spaces.extend::<[&[&str]; 2]>([&[" ", "Q"], ENDS]);
    let answers: [(&[&'static [&'static str]], &str); 3] = [
        (&[&["</s>", "Q"], ENDS], "Q"),
        (&[SPACE, &["</s>", "Q"], &["Z"], ENDS], "QZ"),
        (&only_spaces, "Q"),
    ];
    for offers_tools in [false, true] {
        for (limit, start) in ways_out_of_a_block() {
            for (rest, wanted) in answers {
                let choices = [start.as_slice(), rest].concat();
                let answer = answer_with_limit(&model, offers_tools, limit, &choices);
                let case = format!("tools: {offers_tools}, limit: {limit}, {choices:?}");
                assert_eq!(answer.trim(), wanted, "{case}");
            }
        }
    }
}

/// specs/0186, TQA-18: the bound the engine set by itself bars no second
/// block, and still leaves no answer empty.
#[test]
fn an_answer_within_the_engines_own_bound_does_not_end_empty() {
    let at_once: &[&[&str]] = &[&["</s>", "Q"], ENDS];
    let after_another_block: &[&[&str]] = &[&["<think>", "Q"], ENDS];
    for closes in [CLOSES, ENDS] {
        for rest in [at_once, after_another_block] {
            let choices = [&[OPENS, THINKS, closes], rest].concat();
            let answer = answer_to(with_room_for(ROOM, keeping_room()), &choices);
            assert_eq!(answer, Ok("Q".to_string()), "{choices:?}");
        }
    }
}
