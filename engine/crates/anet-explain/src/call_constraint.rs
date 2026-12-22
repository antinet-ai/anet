//! The grammar of a model's own tool calls as a constraint on its tokens (specs/0170, TCL-3).

use anet_lm::model::{AddBos, LmModel};
use anet_lm::sampling::LmSampler;
use anet_lm::token::data::LmTokenData;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;

use crate::errors::{TokenSelectionError, ToolCallError};
use crate::grammar_engine::TokenConstraint;
use crate::own_tool_format::{CallTrigger, RenderedCalls};

const GRAMMAR_ROOT: &str = "root";

pub(crate) struct CallConstraint {
    rule: CallRule,
    /// The tokens that start a call, where the answer must hold one.
    call_start: Vec<LmToken>,
}

enum CallRule {
    Grammar(LmSampler),
    /// None of these tokens, each of which starts a call, may come.
    NoCall(Vec<LmToken>),
}

impl CallConstraint {
    /// The constraint of an answer that may hold no call (CNX-11). It binds the formats that start
    /// a call with one token; for any other, whoever reads the answer has to turn a call away.
    pub(crate) fn without_calls(
        model: &LmModel,
        call_starts: &[CallTrigger],
    ) -> Result<Self, ToolCallError> {
        let mut start_tokens = Vec::new();
        for word in call_starts
            .iter()
            .filter_map(|trigger| trigger.word.as_deref())
        {
            start_tokens.extend(single_token(model, word.trim())?);
        }
        Ok(Self {
            rule: CallRule::NoCall(start_tokens),
            call_start: Vec::new(),
        })
    }

    /// The constraint of an answer that may hold calls: it accepts everything until the model
    /// writes what starts a call.
    pub(crate) fn from_the_first_call(
        model: &LmModel,
        rendered: &RenderedCalls,
    ) -> Result<Self, ToolCallError> {
        let mut start_tokens = Vec::new();
        let mut start_patterns = Vec::new();
        for trigger in &rendered.triggers {
            let single_token = match &trigger.word {
                Some(word) => single_token(model, word)?,
                None => None,
            };
            match single_token {
                Some(token) => start_tokens.push(token),
                None => start_patterns.push(trigger.pattern.clone()),
            }
        }
        let grammar = LmSampler::grammar_lazy_patterns(
            model,
            &rendered.grammar,
            GRAMMAR_ROOT,
            &start_patterns,
            &start_tokens,
        )
        .map_err(|_| ToolCallError::Grammar)?;
        Ok(Self {
            rule: CallRule::Grammar(grammar),
            call_start: Vec::new(),
        })
    }

    /// The constraint of an answer that must hold a call. The grammar covers what the prompt wrote
    /// of the model's turn, so that is read first.
    pub(crate) fn from_the_first_token(
        model: &LmModel,
        rendered: &RenderedCalls,
        call_starts: &[CallTrigger],
    ) -> Result<Self, ToolCallError> {
        let call_start = match call_starts {
            [CallTrigger {
                word: Some(word), ..
            }] => model
                .str_to_token(word, AddBos::Never)
                .map_err(|_| ToolCallError::Tokens)?,
            _ => Vec::new(),
        };
        let mut grammar = LmSampler::grammar(model, &rendered.grammar, GRAMMAR_ROOT)
            .map_err(|_| ToolCallError::Grammar)?;
        for token in prompt_tokens_of_the_turn(model, &rendered.generation_prompt)? {
            grammar
                .try_accept(token)
                .map_err(|_| ToolCallError::Grammar)?;
        }
        Ok(Self {
            rule: CallRule::Grammar(grammar),
            call_start,
        })
    }
}

fn single_token(model: &LmModel, text: &str) -> Result<Option<LmToken>, ToolCallError> {
    let tokens = model
        .str_to_token(text, AddBos::Never)
        .map_err(|_| ToolCallError::Tokens)?;
    Ok(match tokens.as_slice() {
        [token] => Some(*token),
        _ => None,
    })
}

fn prompt_tokens_of_the_turn(
    model: &LmModel,
    generation_prompt: &str,
) -> Result<Vec<LmToken>, ToolCallError> {
    let mut tokens = model
        .str_to_token(generation_prompt, AddBos::Never)
        .map_err(|_| ToolCallError::Tokens)?;
    // Some vocabularies put a space before the text they are given, which the grammar does not
    // know of.
    if let Some(first) = tokens.first() {
        let first_text = model
            .token_to_piece_bytes(*first, 64, true, None)
            .map_err(|_| ToolCallError::Tokens)?;
        if first_text == b" " && !generation_prompt.starts_with(' ') {
            tokens.remove(0);
        }
    }
    Ok(tokens)
}

fn grammar_failed(_: impl std::error::Error) -> TokenSelectionError {
    TokenSelectionError::ToolCalls(ToolCallError::Grammar)
}

impl TokenConstraint for CallConstraint {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        let mut only_candidate =
            LmTokenDataArray::new(vec![LmTokenData::new(token, 0.0, 0.0)], false);
        self.mask(&mut only_candidate)?;
        Ok(only_candidate
            .data
            .iter()
            .all(|candidate| candidate.logit() != f32::NEG_INFINITY))
    }

    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        match &mut self.rule {
            CallRule::Grammar(grammar) => grammar.try_apply(candidates).map_err(grammar_failed),
            CallRule::NoCall(call_starts) => {
                for candidate in &mut candidates.data {
                    if call_starts.contains(&candidate.id()) {
                        candidate.set_logit(f32::NEG_INFINITY);
                    }
                }
                Ok(())
            }
        }
    }

    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError> {
        match &mut self.rule {
            CallRule::Grammar(grammar) => grammar.try_accept(token).map_err(grammar_failed),
            CallRule::NoCall(_) => Ok(()),
        }
    }

    fn required_start(&self) -> &[LmToken] {
        &self.call_start
    }
}
