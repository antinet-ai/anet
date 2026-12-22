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

/// What the prompt ends with where a model writes messages to named channels and recipients.
const CHANNEL_TURN: &str = "<|start|>assistant";
/// Such a turn without a call: its reasoning, if any, and the answer. Nothing else may follow the
/// reasoning, because a model that still wants to call goes on reasoning, or writes the call into
/// a message for the reader.
const CHANNEL_TURN_WITHOUT_CALLS: &str = r#"root ::= reasoning? <|channel|> "final" <|message|> text
reasoning ::= <|channel|> "analysis" <|message|> text <|end|> <|start|> "assistant"
text ::= !<|end|>*
"#;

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
    /// a call with one token and those that send it as a message to the tool; for any other,
    /// whoever reads the answer has to turn a call away.
    pub(crate) fn without_calls(
        model: &LmModel,
        rendered: &RenderedCalls,
    ) -> Result<Self, ToolCallError> {
        if rendered.generation_prompt == CHANNEL_TURN {
            return Self::from_grammar_text(model, CHANNEL_TURN_WITHOUT_CALLS);
        }
        let mut start_tokens = Vec::new();
        for word in rendered
            .triggers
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

    fn from_grammar_text(model: &LmModel, grammar: &str) -> Result<Self, ToolCallError> {
        let grammar =
            LmSampler::grammar(model, grammar, GRAMMAR_ROOT).map_err(|_| ToolCallError::Grammar)?;
        Ok(Self {
            rule: CallRule::Grammar(grammar),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// How far the constraint lets `answer` come, as text.
    fn accepted(model: &LmModel, answer: &str) -> String {
        let rendered = RenderedCalls {
            grammar: String::new(),
            triggers: Vec::new(),
            generation_prompt: CHANNEL_TURN.to_string(),
        };
        let mut constraint = CallConstraint::without_calls(model, &rendered).expect("a constraint");
        let mut text = Vec::new();
        for token in model.str_to_token(answer, AddBos::Never).expect("tokens") {
            if !constraint.accepts(token).expect("the grammar answers") {
                break;
            }
            constraint.advance(token).expect("an accepted token");
            text.extend(model.token_to_piece_bytes(token, 64, true, None).unwrap());
        }
        String::from_utf8(text).unwrap()
    }

    #[test]
    #[ignore = "needs a channel-format model"]
    fn a_turn_without_calls_sends_no_message_to_a_tool() {
        let path = std::env::var_os("ANET_TEST_CHANNEL_MODEL")
            .expect("Set ANET_TEST_CHANNEL_MODEL to a channel-format model's GGUF file");
        let parameters = anet_lm::model::params::LmModelParams::default().with_vocab_only(true);
        let backend = &crate::llm::LM_BACKEND;
        let model = LmModel::load_from_file(backend, path, &parameters).expect("a vocabulary");

        let reasoning =
            "<|channel|>analysis<|message|>Is it to=functions?<|end|><|start|>assistant";
        let answer = "<|channel|>final<|message|>Your notes do not say.<|return|>";
        assert_eq!(accepted(&model, answer), answer);
        let whole = format!("{reasoning}{answer}");
        assert_eq!(accepted(&model, &whole), whole);
        for (turn, up_to) in [
            (" to=functions.notes_read<|channel|>commentary", ""),
            (
                "<|channel|>commentary to=functions.notes_read",
                "<|channel|>",
            ),
            (
                "<|channel|>analysis to=functions.notes_read",
                "<|channel|>analysis",
            ),
        ] {
            assert_eq!(accepted(&model, turn), up_to);
            assert_eq!(
                accepted(&model, &format!("{reasoning}{turn}")),
                if up_to.ends_with("analysis") {
                    format!("{reasoning}<|channel|>")
                } else {
                    format!("{reasoning}{up_to}")
                }
            );
        }
    }
}
