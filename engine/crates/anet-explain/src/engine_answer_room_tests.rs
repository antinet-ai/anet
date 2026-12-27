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
    let closes_itself: &[&[&str]] = &[OPENS, THINKS, CLOSES, OPENS, &["Q"], &["Z"], ENDS];
    let bound = ThinkingBudget::keeping_room_to_answer(BOUND as u32);
    assert_eq!(markers_written(bound, closes_itself), 2);
}

const SPACE: &[&str] = &[" "];

/// What the scripted answer holds after the block that a limit of two
/// tokens closed.
fn after_a_closed_block(offers_tools: bool, rest: &[&'static [&'static str]]) -> String {
    let model = thinking_model();
    let language_model = &model.language_model;
    let markers = ThinkingMarkers::of(language_model)
        .expect("a vocabulary")
        .expect("markers");
    let mut engine = thinking_engine(&model);
    let sampler = SamplerConfig::greedy().with_thinking_budget(2);
    let mut output = engine.submit_request(FIRST, with_room_for(64, sampler));
    if offers_tools {
        let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
        active.token_selector = TokenSelector::constrained(
            LmSampler::greedy(),
            Box::new(Anything),
            GrammarScope::CallsAfterThinking,
            GrammarOrder::CheckFirst,
            ThinkingGate::MayOpen(markers),
            Some(ThinkingBudget::new(2)),
        );
    }
    let choices = thinking_for(2, rest);
    let mut choices = choices.iter();
    while scripted_step(&mut engine, language_model, &mut choices).is_some() {}
    whole_answer(&mut output).expect("it is answered")
}

/// specs/0186, TQA-18.
#[test]
fn an_answer_does_not_end_empty_after_the_engine_closed_its_block() {
    for offers_tools in [false, true] {
        let ends_at_once = after_a_closed_block(offers_tools, &[&["</s>", "Q"], ENDS]);
        assert_eq!(ends_at_once.trim(), "Q", "tools: {offers_tools}");

        let after_a_space: &[&[&str]] = &[SPACE, &["</s>", "Q"], &["Z"], ENDS];
        let after_a_space = after_a_closed_block(offers_tools, after_a_space);
        assert_eq!(after_a_space.trim(), "QZ", "tools: {offers_tools}");

        let mut only_spaces = vec![SPACE; 16];
        only_spaces.push(&[" ", "Q"]);
        only_spaces.push(ENDS);
        let only_spaces = after_a_closed_block(offers_tools, &only_spaces);
        assert_eq!(only_spaces.trim(), "Q", "tools: {offers_tools}");
    }
}

/// specs/0186, TQA-18: a block the model closed itself settles nothing.
#[test]
fn a_model_that_closes_its_own_block_may_end_there() {
    let choices: &[&[&str]] = &[OPENS, THINKS, CLOSES, ENDS];
    let sampler = SamplerConfig::greedy().with_thinking_budget(8);
    let answer = answer_to(with_room_for(ROOM, sampler), choices);
    assert_eq!(answer, Ok(String::new()));
}
