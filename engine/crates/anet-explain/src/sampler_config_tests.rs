use super::*;
use crate::test_utils;

/// Every step set to a value that changes the scores.
pub(crate) fn every_step(draw: TokenDraw) -> SamplerConfig {
    SamplerConfig {
        penalties: Some(RepetitionPenalties {
            last_tokens: 64,
            repeat: 1.3,
            frequency: 0.4,
            presence: 0.4,
        }),
        dry: Some(DryPenalty {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 2,
            last_tokens: -1,
            sequence_breakers: vec!["\n".to_string()],
        }),
        top_k: Some(20),
        typical_p: Some(0.7),
        top_p: Some(0.8),
        min_p: Some(0.05),
        xtc: Some(XtcExclusion {
            probability: 0.5,
            threshold: 0.001,
        }),
        temperature: Some(1.4),
        ..SamplerConfig::without_steps(draw)
    }
}

fn step_names(config: &SamplerConfig) -> Vec<&'static str> {
    let model = test_utils::load_test_model();
    config
        .steps(
            &model.language_model,
            AnswerPlace {
                room_tokens: 256,
                context_tokens: 512,
                prompt: &PromptTokens::default(),
            },
        )
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

/// specs/0183 CCO-7.
#[test]
fn the_steps_that_are_set_stand_in_one_order() {
    assert_eq!(
        step_names(&every_step(TokenDraw::Random)),
        [
            "repeat_penalty",
            "presence_and_frequency_penalty",
            "dry",
            "top_k",
            "typical_p",
            "top_p",
            "min_p",
            "xtc",
            "temperature",
            "draw"
        ]
    );
    assert_eq!(step_names(&SamplerConfig::greedy()), ["draw"]);
    assert_eq!(
        step_names(&SamplerConfig::default()),
        ["top_k", "top_p", "temperature", "draw"]
    );
}

/// specs/0063 GRD-1 and GRD-11, specs/0183 CCO-15: what counts is whether a
/// step removes candidates at its value, not whether it is set.
#[test]
fn the_grammar_is_asked_first_only_where_that_is_exact() {
    let random = || SamplerConfig::without_steps(TokenDraw::Random);
    let greedy = SamplerConfig::greedy;
    let first = [
        greedy(),
        SamplerConfig {
            top_k: Some(20),
            top_p: Some(0.9),
            min_p: Some(0.1),
            ..greedy()
        },
        SamplerConfig::at_temperature(0.7),
        SamplerConfig {
            top_k: Some(0),
            top_p: Some(1.0),
            min_p: Some(0.0),
            ..random()
        },
    ];
    for config in first {
        assert_eq!(
            config.grammar_order(),
            GrammarOrder::CheckFirst,
            "{config:?}"
        );
    }
    let xtc = Some(XtcExclusion {
        probability: 0.0,
        threshold: 0.1,
    });
    let masked = [
        SamplerConfig {
            top_k: Some(20),
            ..random()
        },
        SamplerConfig {
            top_p: Some(0.9),
            ..random()
        },
        SamplerConfig {
            min_p: Some(0.1),
            ..random()
        },
        SamplerConfig {
            typical_p: Some(1.0),
            ..greedy()
        },
        SamplerConfig { xtc, ..greedy() },
        SamplerConfig::without_steps(TokenDraw::MirostatV2 {
            surprise: 5.0,
            learning_rate: 0.1,
        }),
    ];
    for config in masked {
        assert_eq!(
            config.grammar_order(),
            GrammarOrder::MaskFirst,
            "{config:?}"
        );
    }
}

/// specs/0094 CCR-3 and CCR-5.
#[test]
fn settings_a_plain_runtime_can_apply_are_handed_on_and_the_others_named() {
    let sampled = SamplerConfig {
        top_k: Some(40),
        top_p: Some(0.9),
        ..SamplerConfig::at_temperature(0.7).with_seed(7)
    };
    assert_eq!(
        sampled.plain_settings(),
        PlainSamplerSettings {
            greedy: false,
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            seed: 7,
            json_schema: None,
            unsupported: Vec::new(),
        }
    );
    assert!(SamplerConfig::greedy().plain_settings().greedy);

    let everything = every_step(TokenDraw::MirostatV2 {
        surprise: 5.0,
        learning_rate: 0.1,
    })
    .with_grammar(GrammarSource::any_json_object())
    .with_thinking_budget(8);
    assert_eq!(
        everything.plain_settings().unsupported,
        [
            "grammar",
            "repeat_penalty",
            "presence_penalty",
            "frequency_penalty",
            "dry",
            "typical_p",
            "min_p",
            "xtc",
            "mirostat",
            "thinking_budget"
        ]
    );
}

/// specs/0108 INP-3: a grammar in the engine's grammar language has no
/// schema to hand on.
#[test]
fn only_a_schema_is_handed_on() {
    let schema = serde_json::json!({ "type": "object" });
    let under = |grammar| {
        SamplerConfig::greedy()
            .with_grammar(grammar)
            .plain_settings()
    };
    let json = under(GrammarSource::JsonSchema(schema.clone()));
    assert_eq!(json.json_schema, Some(schema));
    assert_eq!(json.unsupported, ["grammar"]);
    let lark = under(GrammarSource::Lark("start: \"yes\" | \"no\"".to_string()));
    assert_eq!(lark.json_schema, None);
    assert_eq!(lark.unsupported, ["grammar"]);
}

/// specs/0183 CCO-9: what the service writes the worker reads, and nothing
/// else.
#[test]
fn settings_travel_whole_or_not_at_all() {
    let sent = every_step(TokenDraw::Mirostat {
        surprise: 5.0,
        learning_rate: 0.1,
        candidates: 100,
    })
    .with_grammar(GrammarSource::any_json_object())
    .with_thinking_budget(8)
    .with_reasoning_effort(ReasoningEffort::High);
    let json = serde_json::to_value(&sent).unwrap();
    assert_eq!(
        serde_json::from_value::<SamplerConfig>(json.clone()).unwrap(),
        sent
    );
    for lost in ["seed", "draw"] {
        let mut short = json.clone();
        short.as_object_mut().unwrap().remove(lost);
        assert!(
            serde_json::from_value::<SamplerConfig>(short).is_err(),
            "{lost}"
        );
    }
    let mut foreign = json;
    foreign["steps"] = serde_json::json!([]);
    assert!(serde_json::from_value::<SamplerConfig>(foreign).is_err());
}
