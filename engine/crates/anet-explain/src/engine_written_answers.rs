//! Answers whose every token a test chooses, on small models with random
//! weights, and what their caller receives of them (specs/0190).

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use anet_lm::model::LmModel;
use anet_lm::sampling::LmSampler;
use anet_lm::token::logit_bias::LmLogitBias;
use anet_lm::token::LmToken;

use super::drafter_harness::*;
use crate::chat::CompletionRequest;
use crate::engine_loop::EngineSettings;
use crate::llm::{Model, WriteOutput};
use crate::tool_conversation::ToolCall;

/// More than any score of the model.
const STRONGLY: f32 = 10_000.0;
const END_OF_ANSWER: &str = "</s>";

pub(super) fn engine_of(model: &Arc<Model>) -> Stepped<'_> {
    let settings = EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    Stepped::with_settings(model, &settings)
}

fn spelled(model: &LmModel, token: LmToken) -> Vec<u8> {
    model
        .token_to_piece_bytes(token, 64, true, None)
        .unwrap_or_default()
}

/// `text` in the longest tokens the vocabulary has for it.
pub(super) fn tokens_of(model: &LmModel, text: &str) -> Vec<LmToken> {
    let vocabulary: HashMap<Vec<u8>, LmToken> = (0..model.n_vocab())
        .map(LmToken)
        .map(|token| (spelled(model, token), token))
        .collect();
    let longest = vocabulary.keys().map(Vec::len).max().unwrap_or_default();
    let mut rest = text.as_bytes();
    let mut tokens = Vec::new();
    while !rest.is_empty() {
        let (length, token) = (1..=longest.min(rest.len()))
            .rev()
            .find_map(|length| Some((length, *vocabulary.get(&rest[..length])?)))
            .unwrap_or_else(|| panic!("no token begins {:?}", String::from_utf8_lossy(rest)));
        tokens.push(token);
        rest = &rest[length..];
    }
    tokens
}

pub(super) fn always(model: &LmModel, token: LmToken) -> LmSampler {
    LmSampler::chain_simple([
        LmSampler::logit_bias(model.n_vocab(), &[LmLogitBias::new(token, STRONGLY)]),
        LmSampler::greedy(),
    ])
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Received {
    pub(super) reasoning: String,
    pub(super) text: String,
    pub(super) calls: Vec<ToolCall>,
    /// How many tokens the pieces stand for.
    pub(super) tokens: u32,
    pub(super) reasoning_tokens: u32,
    /// The answer's text as the end of the answer gives it, or its failure.
    pub(super) end: Option<Result<String, String>>,
}

/// What the caller gets of an answer in which the model writes `written`.
pub(super) fn received(model: &Arc<Model>, request: CompletionRequest, written: &str) -> Received {
    received_from(
        &mut engine_of(model),
        &model.language_model,
        request,
        written,
    )
}

/// As [`received`]. The model prefers one token of `written` after another,
/// also where the engine sets the token itself.
pub(super) fn received_from(
    engine: &mut Stepped<'_>,
    language_model: &LmModel,
    request: CompletionRequest,
    written: &str,
) -> Received {
    received_tokens(
        engine,
        language_model,
        request,
        &tokens_of(language_model, written),
    )
}

pub(super) fn received_tokens(
    engine: &mut Stepped<'_>,
    language_model: &LmModel,
    request: CompletionRequest,
    written: &[LmToken],
) -> Received {
    let mut output = engine.submit_request(FIRST, request);
    for token in written {
        // A long prompt takes several steps, and only the last chooses.
        while let Some(active) = engine.thread.active.get_mut(&FIRST) {
            let had_chosen = active.chosen_token.is_some();
            active
                .token_selector
                .replace_chain(always(language_model, *token));
            engine.thread.step();
            let active = engine.thread.active.get(&FIRST);
            let has_chosen = active.is_none_or(|active| active.chosen_token.is_some());
            if had_chosen || has_chosen {
                break;
            }
        }
    }
    while engine.thread.step() {}
    let mut received = Received::default();
    while let Ok(piece) = output.try_recv() {
        match piece {
            WriteOutput::Token(text) => {
                received.tokens += 1;
                received.text += &text;
            }
            WriteOutput::Reasoning(text) => {
                received.tokens += 1;
                received.reasoning += &text;
            }
            WriteOutput::HeldText(text) => received.text += &text,
            WriteOutput::HeldReasoning(text) => received.reasoning += &text,
            WriteOutput::ToolCall(call) => received.calls.push(call),
            WriteOutput::ReasoningTokens(count) => received.reasoning_tokens = count,
            WriteOutput::Done(text) | WriteOutput::DoneAtContextLimit(text) => {
                received.end = Some(Ok(text));
            }
            WriteOutput::Failed(failure) => received.end = Some(Err(failure.to_string())),
            other => panic!("unexpected {other:?}"),
        }
    }
    received
}

pub(super) fn asked(most_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(most_tokens),
        ..request("a question")
    }
}

pub(super) fn whole(written: &str) -> String {
    [written, END_OF_ANSWER].concat()
}
