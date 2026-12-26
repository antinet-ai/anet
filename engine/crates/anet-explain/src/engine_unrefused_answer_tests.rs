//! An answer that starts no call is the one the engine gives without the
//! rule against calls (specs/0170, TCL-20).

use super::*;
use crate::sampler_config::{SampleStep, ShiftStep};
use crate::small_models::model_with_tokens_and_template;

fn sampler_configs() -> Vec<SamplerConfig> {
    let steps = [
        ShiftStep::TopK { top_k: 20 },
        ShiftStep::TopP {
            min_keep: 1,
            top_p: 0.8,
        },
        ShiftStep::MinP {
            min_keep: 1,
            min_p: 0.05,
        },
        ShiftStep::XTC {
            xtc_probability: 0.5,
            xtc_threshold: 0.001,
            min_keep: 1,
        },
        ShiftStep::TypicalP {
            typ_p: 0.7,
            min_keep: 1,
        },
        ShiftStep::DRY {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: -1,
            seq_breakers: vec!["\n".to_string()],
        },
        ShiftStep::Penalties {
            penalty_last_n: 64,
            penalty_repeat: 1.3,
            penalty_freq: 0.4,
            penalty_present: 0.4,
        },
        ShiftStep::Temperature { temperature: 1.4 },
    ];
    let mut configs: Vec<SamplerConfig> = steps
        .into_iter()
        .map(|step| SamplerConfig::new().shift(step).sample(SampleStep::Dist))
        .collect();
    configs.push(SamplerPresets::greedy());
    for step in [
        SampleStep::Dist,
        SampleStep::MirostatV1 {
            tau: 5.0,
            eta: 0.1,
            m: 100,
        },
        SampleStep::MirostatV2 { tau: 5.0, eta: 0.1 },
    ] {
        configs.push(SamplerConfig::new().sample(step));
    }
    configs
}

/// Runs every sampling step without the rule and then with one that names
/// every token the answer does not hold. It refuses none of them, and
/// masking them before the choice would change the answer.
fn assert_the_rule_changes_nothing(
    engine: &mut Stepped<'_>,
    language_model: &LmModel,
    thinking: Option<ThinkingMarkers>,
    thinking_budget: Option<u32>,
) {
    let with_room_for = |tokens: u32, config: &SamplerConfig| CompletionRequest {
        max_response_tokens: NonZeroU32::new(tokens),
        ..long_request(config.clone())
    };
    for config in sampler_configs() {
        let mut compared = 0;
        let mut seeds = 1..=6;
        while compared < 3 {
            let seed = seeds
                .next()
                .unwrap_or_else(|| panic!("only {compared} answers of {config:?}"));
            let mut config = config.clone().with_seed(seed);
            if let Some(budget) = thinking_budget {
                config = config.with_thinking_budget(budget);
            }
            let (unruled, _) = run(engine, with_room_for(TOKENS, &config), None);
            // The token chosen last is never decoded, so an answer with room
            // for one more shows it.
            let (one_longer, _) = run(engine, with_room_for(TOKENS + 1, &config), None);
            // An answer the model ended itself does not show its last word.
            if one_longer.tokens.len() < TOKENS as usize {
                continue;
            }
            assert!(one_longer.tokens.starts_with(&unruled.tokens), "{config:?}");
            let starts: Vec<LmToken> = (0..language_model.n_vocab())
                .map(LmToken)
                .filter(|token| !one_longer.tokens.contains(&token.0))
                .filter(|token| !language_model.is_eog_token(*token))
                .collect();
            assert!(starts.len() > 200, "{config:?}");
            let starts = CallStarts::Tokens { starts, thinking };
            let (ruled, _) = run(engine, with_room_for(TOKENS, &config), Some(starts));
            assert_eq!(ruled, unruled, "{config:?}");
            compared += 1;
        }
    }
}

#[test]
fn an_answer_that_starts_no_call_is_the_same_under_every_sampling_step() {
    let model = model_with_tokens(&[]);
    let mut engine = without_drafts(&model);
    assert_the_rule_changes_nothing(&mut engine, &model.language_model, None, None);
}

/// Once its budget is spent, the block is closed and may not open again.
#[test]
fn an_answer_after_a_spent_thinking_budget_starts_no_call_and_is_the_same() {
    let template = "{% for message in messages %}{{ message.content }}{% endfor %}\
        {% if add_generation_prompt %}<think>{% endif %}";
    let model = model_with_tokens_and_template(&THINKING_TOKENS, template);
    let mut engine = thinking_engine(&model);
    let markers = ThinkingMarkers::of(&model.language_model).expect("a vocabulary");
    assert_the_rule_changes_nothing(&mut engine, &model.language_model, markers, Some(2));
}
