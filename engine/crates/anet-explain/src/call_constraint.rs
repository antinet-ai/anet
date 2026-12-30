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
const CHANNEL_MARK: &str = "<|channel|>";
const CHANNEL_MARK_IN_A_PATTERN: &str = r"<\|channel\|>";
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
        // Other formats open a turn with the same words and have no channels.
        let names_channels = rendered.triggers.iter().any(|trigger| {
            let word = trigger.word.as_deref().unwrap_or(&trigger.pattern);
            word.contains(CHANNEL_MARK) || word.contains(CHANNEL_MARK_IN_A_PATTERN)
        });
        if rendered.generation_prompt == CHANNEL_TURN && names_channels {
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

    /// The constraint of an answer that must hold a call.
    pub(crate) fn of_a_must(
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
        Ok(Self {
            call_start,
            ..Self::from_the_first_token(model, rendered)?
        })
    }

    /// The constraint of an answer that may hold calls, by a grammar that finds their start itself.
    /// It covers what the prompt wrote of the model's turn, so that is read first.
    pub(crate) fn from_the_first_token(
        model: &LmModel,
        rendered: &RenderedCalls,
    ) -> Result<Self, ToolCallError> {
        let mut grammar = LmSampler::grammar(model, &rendered.grammar, GRAMMAR_ROOT)
            .map_err(|_| ToolCallError::Grammar)?;
        for token in prompt_tokens_of_the_turn(model, &rendered.generation_prompt)? {
            grammar
                .try_accept(token)
                .map_err(|_| ToolCallError::Grammar)?;
        }
        Ok(Self {
            rule: CallRule::Grammar(grammar),
            call_start: Vec::new(),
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
    let tokens = model
        .str_to_token(generation_prompt, AddBos::Never)
        .map_err(|_| ToolCallError::Tokens)?;
    // Some vocabularies put a space before the text they are given and after each control token,
    // which the grammar does not know of.
    let mut rest = generation_prompt.as_bytes();
    let mut written = Vec::with_capacity(tokens.len());
    for token in tokens {
        let text = model
            .token_to_piece_bytes(token, 64, true, None)
            .map_err(|_| ToolCallError::Tokens)?;
        match rest.strip_prefix(text.as_slice()) {
            Some(after) => rest = after,
            None if text == b" " => continue,
            None => {}
        }
        written.push(token);
    }
    Ok(written)
}

fn grammar_failed(_: impl std::error::Error) -> TokenSelectionError {
    TokenSelectionError::ToolCalls(ToolCallError::Grammar)
}

fn only(token: LmToken) -> LmTokenDataArray {
    LmTokenDataArray::new(vec![LmTokenData::new(token, 0.0, 0.0)], false)
}

fn is_allowed(candidates: &LmTokenDataArray) -> bool {
    candidates
        .data
        .iter()
        .all(|candidate| candidate.logit() != f32::NEG_INFINITY)
}

/// How many of `tokens` the grammar takes one after the other. The grammar
/// cannot go back, so a copy of it reads them, made only once the first is
/// known to pass.
fn run_of_grammar(grammar: &LmSampler, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
    let mut copy: Option<LmSampler> = None;
    for (index, token) in tokens.iter().enumerate() {
        let mut candidate = only(*token);
        copy.as_ref()
            .unwrap_or(grammar)
            .try_apply(&mut candidate)
            .map_err(grammar_failed)?;
        if !is_allowed(&candidate) {
            return Ok(index);
        }
        if index + 1 == tokens.len() {
            break;
        }
        let reader = match copy.take() {
            Some(reader) => reader,
            None => grammar
                .try_clone()
                .ok_or(TokenSelectionError::ToolCalls(ToolCallError::Grammar))?,
        };
        // A token may start the grammar in its middle and not fit it from
        // there. The grammar itself says so when the token is chosen.
        if copy.insert(reader).try_accept(*token).is_err() {
            return Ok(index);
        }
    }
    Ok(tokens.len())
}

impl TokenConstraint for CallConstraint {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        let mut only_candidate = only(token);
        self.mask(&mut only_candidate)?;
        Ok(is_allowed(&only_candidate))
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        match &self.rule {
            CallRule::Grammar(grammar) => run_of_grammar(grammar, tokens),
            CallRule::NoCall(call_starts) => Ok(tokens
                .iter()
                .position(|token| call_starts.contains(token))
                .unwrap_or(tokens.len())),
        }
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

    /// The token that completes the start of a call can hold text that no call
    /// goes on with. A grammar that waits for the start says so only when it
    /// is given the token, so a copy of it reads them all.
    fn takes_all(&mut self, tokens: &[LmToken]) -> Result<bool, TokenSelectionError> {
        let CallRule::Grammar(grammar) = &mut self.rule else {
            return Ok(true);
        };
        let mut copy = grammar
            .try_clone()
            .ok_or(TokenSelectionError::ToolCalls(ToolCallError::Grammar))?;
        for token in tokens {
            let mut candidate = only(*token);
            copy.try_apply(&mut candidate).map_err(grammar_failed)?;
            if !is_allowed(&candidate) || copy.try_accept(*token).is_err() {
                return Ok(false);
            }
        }
        *grammar = copy;
        Ok(true)
    }

    fn required_start(&self) -> &[LmToken] {
        &self.call_start
    }
}

#[cfg(test)]
#[path = "call_grammar_tests.rs"]
mod call_grammar_tests;

#[cfg(test)]
#[path = "call_value_tests.rs"]
mod call_value_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// How far the constraint lets `answer` come, as text.
    fn accepted(model: &LmModel, answer: &str) -> String {
        let rendered = RenderedCalls {
            grammar: String::new(),
            triggers: vec![CallTrigger {
                word: Some(format!(
                    "{CHANNEL_TURN}{CHANNEL_MARK}commentary to=functions."
                )),
                pattern: String::new(),
            }],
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

    /// A format without channels may open a turn with the same words.
    #[test]
    fn channels_bind_only_the_formats_that_have_them() {
        let model = crate::small_models::model_with_tokens(&[]);
        let rendered = RenderedCalls {
            grammar: String::new(),
            triggers: Vec::new(),
            generation_prompt: CHANNEL_TURN.to_string(),
        };
        let constraint =
            CallConstraint::without_calls(&model.language_model, &rendered).expect("a constraint");
        assert!(matches!(constraint.rule, CallRule::NoCall(starts) if starts.is_empty()));
    }

    /// specs/0174, DRM-2: a draft is judged without moving the grammar.
    #[test]
    fn a_run_of_tokens_is_judged_and_the_grammar_stays_where_it_was() {
        let model = crate::small_models::model_with_tokens(&[]);
        let language_model = &model.language_model;
        let token = |letter: char| {
            (0..language_model.n_vocab())
                .map(LmToken)
                .find(|token| {
                    language_model
                        .token_to_piece_bytes(*token, 64, true, None)
                        .is_ok_and(|bytes| bytes == letter.to_string().as_bytes())
                })
                .expect("a token of one letter")
        };
        let tokens = |text: &str| text.chars().map(token).collect::<Vec<LmToken>>();
        let mut constraint =
            CallConstraint::from_grammar_text(language_model, r#"root ::= "ab" [0-9]+ "c""#)
                .expect("a constraint");
        for _ in 0..2 {
            for (draft, accepted) in [
                ("ab12c", 5),
                ("ab1x", 3),
                ("b", 0),
                ("abc", 2),
                ("ab1cc", 4),
                ("", 0),
            ] {
                let run = constraint.accepted_run(&tokens(draft));
                assert_eq!(run.expect("the grammar answers"), accepted, "{draft}");
            }
        }
        constraint
            .advance(token('a'))
            .expect("the first letter is accepted");
        assert_eq!(constraint.accepted_run(&tokens("b1c")).expect("a run"), 3);

        let mut no_call = CallConstraint {
            rule: CallRule::NoCall(tokens("c")),
            call_start: Vec::new(),
        };
        assert_eq!(no_call.accepted_run(&tokens("abcab")).expect("a run"), 2);
    }

    /// A grammar that waits for its start takes any text before it. A token
    /// that starts it and does not fit from there ends the run, as the
    /// grammar then ends the answer.
    #[test]
    fn a_run_ends_where_a_waiting_grammar_starts_and_does_not_fit() {
        let model = crate::small_models::model_with_tokens(&[]);
        let language_model = &model.language_model;
        let letters = |text: &str| {
            text.chars()
                .map(|letter| {
                    (0..language_model.n_vocab())
                        .map(LmToken)
                        .find(|token| {
                            language_model
                                .token_to_piece_bytes(*token, 64, true, None)
                                .is_ok_and(|bytes| bytes == letter.to_string().as_bytes())
                        })
                        .expect("a token of one letter")
                })
                .collect::<Vec<LmToken>>()
        };
        let grammar = LmSampler::grammar_lazy_patterns(
            language_model,
            r#"root ::= "ab" [0-9]+"#,
            "root",
            &["[\\s\\S]*?(a[bc])[\\s\\S]*".to_string()],
            &[],
        )
        .expect("a grammar");
        for _ in 0..2 {
            for (draft, accepted) in [("xyx", 3), ("xab12", 5), ("xab1x", 4), ("xacx", 2)] {
                let run = run_of_grammar(&grammar, &letters(draft));
                assert_eq!(run.expect("the grammar answers"), accepted, "{draft}");
            }
        }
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
