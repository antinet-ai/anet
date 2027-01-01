//! What the penalties count (specs/0202, SMP-26, SMP-27 and SMP-29), on
//! a small model with random weights: the scores the first token of an
//! answer is chosen from, after the answer's sampling steps.

use std::cell::RefCell;
use std::rc::Rc;

use anet_lm::token::data::LmTokenData;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;

use super::drafter_harness::*;
use super::written_answers::engine_of;
use crate::chat::CompletionRequest;
use crate::grammar_engine::GrammarSource;
use crate::sampler_config::{RepetitionPenalties, SamplerConfig, WHOLE_CONTEXT};
use crate::small_models::model_with_tokens;

const PENALTY: f32 = 2.0;
/// Every token's score before the steps.
const SCORE: f32 = 4.0;

/// The penalties for presence and for frequency together.
const ANSWER_ONLY: f32 = 0.75;

fn answer_penalised() -> SamplerConfig {
    SamplerConfig {
        penalties: Some(RepetitionPenalties {
            last_tokens: WHOLE_CONTEXT,
            repeat: 1.0,
            frequency: 0.25,
            presence: 0.5,
        }),
        ..SamplerConfig::greedy()
    }
}

fn penalised_over(last_tokens: i32) -> SamplerConfig {
    SamplerConfig {
        penalties: Some(RepetitionPenalties {
            last_tokens,
            repeat: PENALTY,
            frequency: 0.0,
            presence: 0.0,
        }),
        ..SamplerConfig::greedy()
    }
}

struct FirstScores {
    of_the_prompts_last_token: f32,
    of_the_prompts_first_token: f32,
    of_a_token_the_prompt_lacks: f32,
    prompt_tokens: usize,
}

fn first_scores(sampler_config: SamplerConfig) -> FirstScores {
    scores_after(sampler_config, false)
}

/// The scores the next token is chosen from; `says_the_lacking_token` has
/// the answer hold the token the prompt lacks.
fn scores_after(sampler_config: SamplerConfig, says_the_lacking_token: bool) -> FirstScores {
    let model = model_with_tokens(&[]);
    let mut engine = engine_of(&model);
    let _output = engine.submit_request(
        FIRST,
        CompletionRequest {
            sampler_config,
            ..request("a question")
        },
    );
    let active = engine.thread.active.get_mut(&FIRST).expect("the request");
    let prompt = active.tokens_so_far().to_vec();
    let first = *prompt.first().expect("a prompt");
    let last = *prompt.last().expect("a prompt");
    let lacking = (0..model.language_model.n_vocab())
        .find(|token| !prompt.contains(token))
        .expect("a token the prompt lacks");
    if says_the_lacking_token {
        active
            .token_selector
            .sampling_chain_mut()
            .accept(LmToken(lacking));
    }
    let mut candidates = LmTokenDataArray::from_iter(
        [last, first, lacking].map(|token| LmTokenData::new(LmToken(token), SCORE, 0.0)),
        false,
    );
    active
        .token_selector
        .sampling_chain_mut()
        .apply(&mut candidates);
    let score_of = |token: i32| {
        candidates
            .data
            .iter()
            .find(|candidate| candidate.id() == LmToken(token))
            .map(LmTokenData::logit)
            .expect("the step keeps every candidate")
    };
    FirstScores {
        of_the_prompts_last_token: score_of(last),
        of_the_prompts_first_token: score_of(first),
        of_a_token_the_prompt_lacks: score_of(lacking),
        prompt_tokens: prompt.len(),
    }
}

/// SMP-26: before the answer has a token of its own, the tokens of the
/// prompt are already penalised.
#[test]
fn a_penalty_counts_the_prompt() {
    let scores = first_scores(penalised_over(4096));
    assert_eq!(scores.of_the_prompts_last_token, SCORE / PENALTY);
    assert_eq!(scores.of_the_prompts_first_token, SCORE / PENALTY);
    assert_eq!(scores.of_a_token_the_prompt_lacks, SCORE);
}

/// SMP-26: only as far back as the penalty looks.
#[test]
fn a_penalty_counts_the_prompt_as_far_back_as_it_looks() {
    let scores = first_scores(penalised_over(1));
    assert!(scores.prompt_tokens > 1, "{}", scores.prompt_tokens);
    assert_eq!(scores.of_the_prompts_last_token, SCORE / PENALTY);
    assert_eq!(scores.of_the_prompts_first_token, SCORE);
}

/// SMP-29: presence and frequency count the answer, whatever the prompt
/// holds, and a word of the answer is counted by every penalty.
#[test]
fn presence_and_frequency_count_the_answer_only() {
    let before = first_scores(answer_penalised());
    assert_eq!(before.of_the_prompts_last_token, SCORE);
    assert_eq!(before.of_the_prompts_first_token, SCORE);
    let after = scores_after(answer_penalised(), true);
    assert_eq!(after.of_a_token_the_prompt_lacks, SCORE - ANSWER_ONLY);
    assert_eq!(after.of_the_prompts_last_token, SCORE);
    let repeating = scores_after(penalised_over(WHOLE_CONTEXT), true);
    assert_eq!(repeating.of_a_token_the_prompt_lacks, SCORE / PENALTY);
}

/// SMP-27: -1 looks back over the whole context, where the runtime would
/// read it as no penalty.
#[test]
fn a_look_back_of_minus_one_is_the_whole_context() {
    let scores = first_scores(penalised_over(WHOLE_CONTEXT));
    assert_eq!(scores.of_the_prompts_last_token, SCORE / PENALTY);
    assert_eq!(scores.of_the_prompts_first_token, SCORE / PENALTY);
    assert_eq!(scores.of_a_token_the_prompt_lacks, SCORE);
}

#[test]
fn a_look_back_of_zero_and_no_penalty_change_no_score() {
    for sampler_config in [penalised_over(0), SamplerConfig::greedy()] {
        let scores = first_scores(sampler_config);
        assert_eq!(scores.of_the_prompts_last_token, SCORE);
        assert_eq!(scores.of_a_token_the_prompt_lacks, SCORE);
    }
}

fn long_answer(sampler_config: SamplerConfig) -> CompletionRequest {
    CompletionRequest {
        sampler_config,
        fresh_context: false,
        ..request("a question with words that come again, a question")
    }
}

/// The whole answer, and the prompt with every token of it that was
/// decoded.
fn answer_and_tokens(
    engine: &mut Stepped<'_>,
    request: CompletionRequest,
) -> (Result<String, String>, Vec<i32>) {
    let mut output = engine.submit_request(FIRST, request);
    let mut tokens = Vec::new();
    while engine.thread.step() {
        if let Some(active) = engine.thread.active.get(&FIRST) {
            tokens = active.tokens_so_far().to_vec();
        }
    }
    (whole_answer(&mut output), tokens)
}

/// SMP-26 and SMP-29: each word that was drafted is judged under the
/// penalties of the words before it, so the answer is the undrafted one.
#[test]
fn drafted_words_are_judged_under_the_penalties() {
    let both = SamplerConfig {
        penalties: Some(RepetitionPenalties {
            last_tokens: WHOLE_CONTEXT,
            repeat: 1.3,
            frequency: 0.2,
            presence: 0.4,
        }),
        ..SamplerConfig::greedy()
    };
    let model = model_with_tokens(&[]);
    let (undrafted, tokens) = answer_and_tokens(&mut engine_of(&model), long_answer(both.clone()));
    let (unpenalised, _) =
        answer_and_tokens(&mut engine_of(&model), long_answer(SamplerConfig::greedy()));
    assert_ne!(undrafted, unpenalised, "the penalties change the answer");

    let script = Rc::new(RefCell::new(Script {
        known_text: tokens,
        ..Script::default()
    }));
    let mut beside_a_drafter = Stepped::new(&model, 1).with_drafter(&script);
    let (drafted, _) = answer_and_tokens(&mut beside_a_drafter, long_answer(both));
    assert_eq!(drafted, undrafted);
    let was_drafted = script
        .borrow()
        .read_after_a_pass
        .iter()
        .any(|read| read.len() > 1);
    assert!(was_drafted, "no step held a drafted word");
}

/// SMP-26: a prompt that is taken from the cache is counted as one that is
/// read.
#[test]
fn a_cached_prompt_is_counted() {
    let model = model_with_tokens(&[]);
    let mut engine = engine_of(&model);
    let penalised = || long_answer(penalised_over(WHOLE_CONTEXT));
    let (read, _) = answer_and_tokens(&mut engine, penalised());
    let (mut output, start) = engine.submit_and_hear_the_start(FIRST, penalised());
    assert!(start.expect("it starts").cached_tokens > 0);
    assert_eq!(whole_answer(&mut output), read);
}

/// SMP-26: an answer that stands under a schema, whose selector is another.
#[test]
fn a_penalty_counts_the_prompt_under_a_schema() {
    let under_a_schema =
        penalised_over(WHOLE_CONTEXT).with_grammar(GrammarSource::any_json_object());
    let scores = first_scores(under_a_schema);
    assert_eq!(scores.of_the_prompts_last_token, SCORE / PENALTY);
    assert_eq!(scores.of_a_token_the_prompt_lacks, SCORE);
}
