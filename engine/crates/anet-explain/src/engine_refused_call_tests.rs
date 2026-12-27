//! Refused calls in the engine (specs/0170, TCL-16 to TCL-22), on a small
//! model with random weights whose choices the test makes or knows.

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use anet_lm::model::LmModel;
use anet_lm::sampling::LmSampler;
use anet_lm::token::logit_bias::LmLogitBias;
use anet_lm::token::LmToken;

use super::drafter_harness::*;
use crate::captured_log::log_while;
use crate::chat::CompletionRequest;
use crate::engine_loop::EngineSettings;
use crate::llm::Model;
use crate::reasoning_split::ReasoningFormat;
use crate::refused_calls::{CallStarts, ChannelTokens};
use crate::sampler_config::SamplerConfig;
use crate::small_models::{model_with_tokens, CONTROL_TOKEN, USER_DEFINED_TOKEN};
use crate::token_selection::ThinkingMarkers;

const TOKENS: u32 = 40;
/// Where in an answer its first refused token is looked for, late enough
/// for drafts to have begun.
const FIRST_REFUSAL: usize = 8;
/// More than any score of the model.
const STRONGLY: f32 = 10_000.0;

fn without_drafts(model: &Arc<Model>) -> Stepped<'_> {
    let settings = EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    Stepped::with_settings(model, &settings)
}

fn long_request(sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(TOKENS),
        sampler_config,
        ..request("a question")
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Ran {
    answer: Result<String, String>,
    /// The answer's tokens that were decoded.
    tokens: Vec<i32>,
    refused: u32,
}

/// Runs `request` under the rule of `starts` alone, and also returns every
/// token by position.
fn run(
    engine: &mut Stepped<'_>,
    request: CompletionRequest,
    starts: Option<CallStarts>,
) -> (Ran, Vec<i32>) {
    engine.thread.call_starts = starts.map(Arc::new);
    let mut output = engine.submit_request(FIRST, request);
    let active = engine.thread.active.get(&FIRST).expect("it runs");
    let mut text = active.tokens_so_far().to_vec();
    let prompt_tokens = text.len();
    let mut refused = 0;
    while engine.thread.step() {
        if let Some(active) = engine.thread.active.get(&FIRST) {
            text = active.tokens_so_far().to_vec();
            refused = active.token_selector.refused_calls();
        }
    }
    let ran = Ran {
        answer: whole_answer(&mut output),
        tokens: text[prompt_tokens..].to_vec(),
        refused,
    };
    (ran, text)
}

/// The tokens of `tokens` that first stand at [`FIRST_REFUSAL`] or later.
fn late_tokens(tokens: &[i32]) -> Vec<LmToken> {
    (FIRST_REFUSAL..tokens.len())
        .filter(|index| !tokens[..*index].contains(&tokens[*index]))
        .map(|index| LmToken(tokens[index]))
        .collect()
}

/// Whether the first refusal of a start in `starts` falls on a token the
/// target read as part of a draft.
fn is_first_refused_inside_a_draft(
    model: &Arc<Model>,
    known_text: &[i32],
    start: LmToken,
    starts: &CallStarts,
) -> bool {
    let script = Rc::new(RefCell::new(Script {
        known_text: known_text.to_vec(),
        ..Script::default()
    }));
    let mut engine = Stepped::new(model, 1).with_drafter(&script);
    engine.thread.call_starts = Some(Arc::new(starts.clone()));
    let request = long_request(SamplerConfig::greedy());
    let _output = engine.submit_request(FIRST, request);
    loop {
        let drafts_before = script.borrow().read_after_a_pass.len();
        assert!(engine.thread.step(), "nothing was refused");
        let active = engine.thread.active.get(&FIRST).expect("it runs");
        if active.token_selector.refused_calls() > 0 {
            let script = script.borrow();
            return script.read_after_a_pass[drafts_before..]
                .iter()
                .any(|read| read[1..].contains(&start.0));
        }
    }
}

/// TCL-19 and TCL-20: a start inside a draft is refused as it is without
/// drafts, and the answer goes on the same way.
#[test]
fn a_start_inside_a_draft_is_refused_as_without_drafts() {
    let model = model_with_tokens(&[]);
    let greedy = || long_request(SamplerConfig::greedy());
    let (_, unruled_text) = run(&mut without_drafts(&model), greedy(), None);
    let (unruled, _) = run(&mut without_drafts(&model), greedy(), None);
    let closing: Vec<LmToken> = unruled.tokens[..5].iter().copied().map(LmToken).collect();
    let start = late_tokens(&unruled.tokens)
        .into_iter()
        .find(|start| {
            let starts = CallStarts::Tokens {
                starts: vec![*start],
                thinking: None,
            };
            is_first_refused_inside_a_draft(&model, &unruled_text, *start, &starts)
        })
        .expect("a start that stands inside a draft");
    for starts in [
        CallStarts::Tokens {
            starts: vec![start],
            thinking: None,
        },
        CallStarts::Channel(ChannelTokens::with_call(start, &closing)),
    ] {
        let (plain, _) = run(&mut without_drafts(&model), greedy(), Some(starts.clone()));
        assert!(plain.refused > 0, "{starts:?}");
        assert_ne!(plain.tokens, unruled.tokens, "{starts:?}");

        let script = Rc::new(RefCell::new(Script {
            known_text: unruled_text.clone(),
            ..Script::default()
        }));
        let mut engine = Stepped::new(&model, 1).with_drafter(&script);
        let (drafted, _) = run(&mut engine, greedy(), Some(starts.clone()));
        assert_eq!(drafted.answer, plain.answer, "{starts:?}");
        // The last step of a run decodes as many tokens as it drafted.
        let shorter = drafted.tokens.len().min(plain.tokens.len());
        assert_eq!(drafted.tokens[..shorter], plain.tokens[..shorter]);
        assert!(drafted.refused > 0, "{starts:?}");
        assert!(engine.thread.stats.accepted_draft_tokens > 0, "{starts:?}");
        assert!(is_first_refused_inside_a_draft(
            &model,
            &unruled_text,
            start,
            &starts
        ));
    }
}

const CHANNEL_TOKENS: [(&str, i32); 6] = [
    ("<|start|>", USER_DEFINED_TOKEN),
    ("<|channel|>", USER_DEFINED_TOKEN),
    ("<|message|>", USER_DEFINED_TOKEN),
    ("<|end|>", USER_DEFINED_TOKEN),
    ("<|return|>", CONTROL_TOKEN),
    ("<|call|>", CONTROL_TOKEN),
];

fn token_of(model: &LmModel, text: &str) -> LmToken {
    (0..model.n_vocab())
        .rev()
        .map(LmToken)
        .find(|token| {
            model
                .token_to_piece_bytes(*token, 64, true, None)
                .is_ok_and(|bytes| bytes == text.as_bytes())
        })
        .unwrap_or_else(|| panic!("no token is {text:?}"))
}

/// Makes the model prefer `preferences`, the first one most.
fn preferring(model: &LmModel, preferences: &[&str]) -> LmSampler {
    let biases: Vec<LmLogitBias> = preferences
        .iter()
        .zip((1..=preferences.len()).rev())
        .map(|(text, rank)| LmLogitBias::new(token_of(model, text), STRONGLY * rank as f32))
        .collect();
    LmSampler::chain_simple([
        LmSampler::logit_bias(model.n_vocab(), &biases),
        LmSampler::greedy(),
    ])
}

/// An engine that reads `model` as a channel-format one.
fn channel_engine(model: &Arc<Model>) -> Stepped<'_> {
    let language_model = &model.language_model;
    let mut engine = without_drafts(model);
    let format = ReasoningFormat::of(language_model, "<|channel|>", None).expect("a vocabulary");
    engine.thread.reasoning_format = format;
    engine.thread.call_starts = CallStarts::of(language_model, format, None)
        .expect("a vocabulary")
        .map(Arc::new);
    assert!(engine.thread.call_starts.is_some());
    engine
}

/// As [`scripted_answer`], of a channel-format model.
fn channel_answer(
    model: &Arc<Model>,
    most_tokens: u32,
    choices: &[&[&str]],
) -> Result<String, String> {
    let request = CompletionRequest {
        max_response_tokens: NonZeroU32::new(most_tokens),
        ..request("a question")
    };
    scripted_answer(
        &mut channel_engine(model),
        &model.language_model,
        request,
        choices,
    )
}

/// One step of an engine whose model prefers the next of `choices`, unless
/// its rules set the token. Returns whether they did, or `None` once the
/// answer has ended.
fn scripted_step<'choice>(
    engine: &mut Stepped<'_>,
    language_model: &LmModel,
    choices: &mut impl Iterator<Item = &'choice &'choice [&'choice str]>,
) -> Option<bool> {
    let active = engine.thread.active.get_mut(&FIRST)?;
    let is_closing = active.token_selector.sets_the_next_token();
    if !is_closing {
        if let Some(preferences) = choices.next() {
            let chain = preferring(language_model, preferences);
            active.token_selector.replace_chain(chain);
        }
    }
    engine.thread.step();
    Some(is_closing)
}

/// The answer to `request` of a model that prefers, for each token its rules
/// leave to it, the next of `choices`.
fn scripted_answer(
    engine: &mut Stepped<'_>,
    language_model: &LmModel,
    request: CompletionRequest,
    choices: &[&[&str]],
) -> Result<String, String> {
    let mut output = engine.submit_request(FIRST, request);
    let mut choices = choices.iter();
    while scripted_step(engine, language_model, &mut choices).is_some() {}
    whole_answer(&mut output)
}

/// ` to=files` letter by letter, up to the one that makes it a call.
const CALL: [&[&str]; 5] = [&[" "], &["t"], &["o"], &["="], &["f"]];

/// TCL-17, TCL-18 and TCL-22.
#[test]
fn a_call_nobody_offered_becomes_an_answer_and_is_logged_without_its_words() {
    let model = model_with_tokens(&CHANNEL_TOKENS);
    let mut choices = CALL.to_vec();
    choices.extend([
        &["<|call|>", "<|return|>", "Q"][..],
        &["Z"],
        &["<|return|>"],
    ]);
    let log = log_while(|| {
        assert_eq!(channel_answer(&model, 60, &choices), Ok("QZ".to_string()));
    });
    let line = log
        .lines()
        .find(|line| line.contains("tried to call"))
        .expect("the refusals are logged");
    assert!(line.contains("request=1"), "{line}");
    assert!(line.contains("refused_calls=2"), "{line}");
    assert!(!log.contains("QZ") && !log.contains("to=f"), "{log}");
}

#[test]
fn a_token_limit_ends_an_answer_among_the_closing_tokens() {
    let model = model_with_tokens(&CHANNEL_TOKENS);
    let limit_inside_the_closing = CALL.len() as u32 + 3;
    let answer = channel_answer(&model, limit_inside_the_closing, &CALL);
    assert_eq!(answer, Ok(String::new()));
}

const THINKING_TOKENS: [(&str, i32); 3] = [
    ("<think>", USER_DEFINED_TOKEN),
    ("</think>", USER_DEFINED_TOKEN),
    ("<tool_call>", USER_DEFINED_TOKEN),
];

fn thinking_model() -> Arc<Model> {
    model_with_tokens(&THINKING_TOKENS)
}

fn thinking_engine(model: &Arc<Model>) -> Stepped<'_> {
    let language_model = &model.language_model;
    let mut engine = without_drafts(model);
    let markers = ThinkingMarkers::of(language_model)
        .expect("a vocabulary")
        .expect("markers");
    engine.thread.reasoning_format = Some(ReasoningFormat::Think(markers));
    engine.thread.call_starts = Some(Arc::new(CallStarts::Tokens {
        starts: vec![token_of(language_model, "<tool_call>")],
        thinking: Some(markers),
    }));
    engine
}

/// TCL-19 beside specs/0136 and specs/0140: a spent budget closes the block
/// for the rule too, and the block stays closed.
#[test]
fn a_call_after_a_spent_thinking_budget_is_refused_in_the_answer() {
    let model = thinking_model();
    let request = long_request(SamplerConfig::greedy().with_thinking_budget(2));
    let choices: [&[&str]; 6] = [
        &["<think>"],
        &["X"],
        &["Y"],
        &["<think>", "<tool_call>", "</s>", "Q"],
        &["<think>", "Z"],
        &["</s>"],
    ];
    let mut engine = thinking_engine(&model);
    let answer = scripted_answer(&mut engine, &model.language_model, request, &choices);
    assert_eq!(answer, Ok("QZ".to_string()));
}

/// TCL-18: a request that gives up its cells while closing tokens wait to
/// be written goes on with the next of them.
#[test]
fn an_answer_suspended_among_the_closing_tokens_goes_on_with_them() {
    const CLOSING_TOKENS: usize = 250;
    let model = model_with_tokens(&[]);
    let settings = |sequences| EngineSettings {
        context_cells: 512,
        max_draft_tokens: 0,
        ..settings(sequences)
    };
    let request = || CompletionRequest {
        max_response_tokens: NonZeroU32::new(300),
        ..request("a question")
    };
    let mut alone = Stepped::with_settings(&model, &settings(1));
    let (unruled, _) = run(&mut alone, long_request(SamplerConfig::greedy()), None);
    let closing: Vec<LmToken> = (0..CLOSING_TOKENS)
        .map(|index| LmToken(300 + (index % 40) as i32))
        .collect();
    let starts = CallStarts::Channel(ChannelTokens::with_call(
        *late_tokens(&unruled.tokens).first().expect("a new token"),
        &closing,
    ));
    let (expected, _) = run(&mut alone, request(), Some(starts.clone()));
    assert!(expected.refused > 0);

    let mut both = Stepped::with_settings(&model, &settings(2));
    both.thread.call_starts = Some(Arc::new(starts));
    let mut outputs = [FIRST, SECOND].map(|id| both.submit_request(id, request()));
    let mut was_suspended_while_closing = false;
    let mut both_ran = false;
    while both.thread.step() {
        both_ran |= both.thread.scheduler.running_count() == 2;
        let is_closing = both
            .thread
            .active
            .values()
            .all(|active| active.token_selector.sets_the_next_token());
        was_suspended_while_closing |=
            both_ran && is_closing && both.thread.scheduler.waiting_count() > 0;
    }
    assert!(was_suspended_while_closing);
    for output in &mut outputs {
        assert_eq!(whole_answer(output), expected.answer);
    }
}

#[path = "engine_refused_call_scope_tests.rs"]
mod scope_tests;

#[path = "engine_refused_call_stop_tests.rs"]
mod stop_tests;

#[path = "engine_unrefused_answer_tests.rs"]
mod unrefused_tests;

#[path = "engine_answer_room_tests.rs"]
mod answer_room_tests;

#[path = "engine_thinking_off_tests.rs"]
mod thinking_off_tests;
