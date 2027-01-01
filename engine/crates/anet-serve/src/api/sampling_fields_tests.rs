use super::*;
use crate::sampling::{Chosen, ValueSource};

fn request(fields: serde_json::Value) -> ChatCompletionRequest {
    let mut body = serde_json::json!({ "model": "m", "messages": [] });
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

fn named(fields: serde_json::Value) -> Result<NamedSampling, ServeError> {
    NamedSampling::of(&request(fields))
}

fn catalogs_set() -> ChosenSet {
    let from_the_catalog = |value| Chosen {
        value,
        source: ValueSource::Catalog,
    };
    ChosenSet([0.2, 1.0, 80.0, 0.15, 1.05, -1.0, 1.5].map(from_the_catalog))
}

fn greedy_or_random() -> SamplerConfig {
    SamplerConfig::greedy().with_seed(7)
}

/// SMP-17: each of the four fields is read, and refused out of its bounds
/// with its name.
#[test]
fn the_four_fields_are_read_and_bounded() {
    let sent = named(serde_json::json!({
        "min_p": 0.05, "repeat_penalty": 1.1, "presence_penalty": 1.5, "frequency_penalty": 0.5
    }))
    .unwrap();
    let drawn = sent.completed_from(None, false);
    assert_eq!(drawn.value(SamplingValue::MinP), 0.05);
    assert_eq!(drawn.value(SamplingValue::RepeatPenalty), 1.1);
    assert_eq!(drawn.value(SamplingValue::PresencePenalty), 1.5);
    assert_eq!(drawn.value(SamplingValue::FrequencyPenalty), 0.5);
    assert_eq!(drawn.value(SamplingValue::Temperature), 0.8);

    for (field, value) in [
        ("temperature", 2.5),
        ("top_p", 0.0),
        ("top_p", 1.5),
        ("min_p", 1.0),
        ("min_p", -0.1),
        ("repeat_penalty", 0.5),
        ("repeat_penalty", 2.5),
        ("presence_penalty", -2.5),
        ("presence_penalty", 2.5),
        ("frequency_penalty", -2.5),
        ("repetition_penalty", 2.5),
        ("frequency_penalty", 2.5),
    ] {
        match named(serde_json::json!({ field: value })) {
            Err(ServeError::Bound { field: refused, .. }) => {
                assert_eq!(refused, field.replace("repetition", "repeat"));
            }
            other => panic!("{field} {value}: {other:?}"),
        }
    }
    assert!(matches!(
        named(serde_json::json!({ "top_k": 1001 })),
        Err(ServeError::Bound { field: "top_k", .. })
    ));
}

/// SMP-1 to SMP-3: a named value is used as it is, and every other value
/// comes from the model's set.
#[test]
fn a_request_that_names_one_value_gets_the_others_from_the_model() {
    let set = catalogs_set();
    let drawn = named(serde_json::json!({ "temperature": 1.25 }))
        .unwrap()
        .completed_from(Some(&set), false);
    assert_eq!(drawn.value(SamplingValue::Temperature), 1.25);
    assert_eq!(drawn.value(SamplingValue::TopK), 80.0);
    assert_eq!(drawn.value(SamplingValue::MinP), 0.15);
    assert_eq!(drawn.value(SamplingValue::RepeatPenalty), 1.05);
    assert_eq!(drawn.value(SamplingValue::RepeatLastN), -1.0);
    assert_eq!(drawn.value(SamplingValue::PresencePenalty), 1.5);
    assert_eq!(drawn.value(SamplingValue::FrequencyPenalty), 0.0);

    let sampler = drawn.steps_of(greedy_or_random());
    assert_eq!(sampler.temperature, Some(1.25));
    assert_eq!(sampler.top_k, Some(80));
    assert_eq!(sampler.top_p, Some(1.0));
    assert_eq!(sampler.min_p, Some(0.15));
    assert_eq!(
        sampler.penalties,
        Some(RepetitionPenalties {
            last_tokens: -1,
            repeat: 1.05,
            frequency: 0.0,
            presence: 1.5,
        })
    );
    assert_eq!(sampler.draw, TokenDraw::Random);
    assert_eq!(sampler.seed, 7);
}

/// SMP-17: a named 0 stands against a catalog's penalty.
#[test]
fn a_named_value_that_switches_a_step_off_wins_over_the_models() {
    let set = catalogs_set();
    let drawn = named(serde_json::json!({
        "presence_penalty": 0, "repeat_penalty": 1.0, "min_p": 0, "top_k": 0
    }))
    .unwrap()
    .completed_from(Some(&set), false);
    let sampler = drawn.steps_of(greedy_or_random());
    assert_eq!(sampler.penalties, None);
    assert_eq!(sampler.min_p, None);
    assert_eq!(sampler.top_k, None);
    assert_eq!(sampler.temperature, Some(0.2));
}

/// SMP-4: at temperature 0 the likeliest word is taken, whatever penalty
/// the model's set holds.
#[test]
fn no_other_value_changes_an_answer_at_temperature_zero() {
    let set = catalogs_set();
    let drawn = named(serde_json::json!({ "temperature": 0 }))
        .unwrap()
        .completed_from(Some(&set), false);
    let sampler = drawn.steps_of(greedy_or_random());
    assert_eq!(sampler, greedy_or_random());
    assert_eq!(sampler.draw, TokenDraw::Likeliest);
}

/// SMP-5: without a model's set the engine's own values stand.
#[test]
fn the_engines_own_values_stand_where_nothing_is_stated() {
    let sampler = named(serde_json::json!({}))
        .unwrap()
        .completed_from(None, false)
        .steps_of(greedy_or_random());
    assert_eq!(sampler.temperature, Some(0.8));
    assert_eq!(sampler.top_p, Some(0.95));
    assert_eq!(sampler.top_k, Some(40));
    assert_eq!(sampler.min_p, None);
    assert_eq!(sampler.penalties, None);
}

/// SMP-23 and SMP-24: a worker that applies three values gets no other
/// from the model, and keeps one the request itself names, which that
/// worker's request then refuses.
#[test]
fn a_three_value_worker_is_given_no_other_value_of_the_model() {
    let set = catalogs_set();
    let sampler = named(serde_json::json!({}))
        .unwrap()
        .completed_from(Some(&set), true)
        .steps_of(greedy_or_random());
    assert_eq!(sampler.temperature, Some(0.2));
    assert_eq!(sampler.top_k, Some(80));
    assert_eq!(sampler.min_p, None);
    assert_eq!(sampler.penalties, None);
    assert!(sampler.plain_settings().unsupported.is_empty());

    let sampler = named(serde_json::json!({ "min_p": 0.1, "repeat_penalty": 1.2 }))
        .unwrap()
        .completed_from(Some(&set), true)
        .steps_of(greedy_or_random());
    assert_eq!(
        sampler.plain_settings().unsupported,
        ["repeat_penalty", "min_p"]
    );
}

/// SMP-4: a penalty the request itself names stands at temperature 0, and
/// the model's own beside it does not.
#[test]
fn a_named_penalty_stands_at_temperature_zero() {
    let set = catalogs_set();
    let sampler = named(serde_json::json!({ "temperature": 0, "presence_penalty": 0.5 }))
        .unwrap()
        .completed_from(Some(&set), false)
        .steps_of(greedy_or_random());
    assert_eq!(sampler.draw, TokenDraw::Likeliest);
    assert_eq!(
        sampler.penalties,
        Some(RepetitionPenalties {
            last_tokens: -1,
            repeat: 1.0,
            frequency: 0.0,
            presence: 0.5,
        })
    );
}

/// SMP-4: a temperature 0 from the model's set is no other than a named one.
#[test]
fn a_models_temperature_zero_takes_the_likeliest_word_too() {
    let mut set = catalogs_set();
    set.0[0].value = 0.0;
    let sampler = named(serde_json::json!({}))
        .unwrap()
        .completed_from(Some(&set), false)
        .steps_of(greedy_or_random());
    assert_eq!(sampler, greedy_or_random());
}

/// SMP-17: both names of the penalty for repeating, and one of the two
/// where they differ.
#[test]
fn the_penalty_for_repeating_has_two_names() {
    for name in ["repeat_penalty", "repetition_penalty"] {
        let drawn = named(serde_json::json!({ name: 1.25, "repeat_last_n": 64 }))
            .unwrap()
            .completed_from(None, false);
        assert_eq!(drawn.value(SamplingValue::RepeatPenalty), 1.25, "{name}");
        assert_eq!(drawn.value(SamplingValue::RepeatLastN), 64.0);
    }
    assert!(named(serde_json::json!({ "repeat_penalty": 1.1, "repetition_penalty": 1.1 })).is_ok());
    assert!(matches!(
        named(serde_json::json!({ "repeat_penalty": 1.1, "repetition_penalty": 1.2 })),
        Err(ServeError::Bound {
            field: "repetition_penalty",
            ..
        })
    ));
}

/// SMP-30: a look-back of 0 from another place does not switch off the
/// penalty a request names; one the request names itself does.
#[test]
fn a_models_look_back_of_zero_leaves_a_named_penalty_on() {
    let mut set = catalogs_set();
    set.0[5].value = 0.0;
    let penalties = |fields| {
        named(fields)
            .unwrap()
            .completed_from(Some(&set), false)
            .steps_of(greedy_or_random())
            .penalties
    };
    let kept = penalties(serde_json::json!({ "presence_penalty": 1.5 })).unwrap();
    assert_eq!(
        (kept.last_tokens, kept.presence, kept.repeat),
        (-1, 1.5, 1.0),
        "the model's own penalty stays off"
    );
    assert_eq!(penalties(serde_json::json!({})), None);
    let off = serde_json::json!({ "presence_penalty": 1.5, "repeat_last_n": 0 });
    assert_eq!(penalties(off), None);
}
