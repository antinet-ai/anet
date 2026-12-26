use super::*;
use serde_json::json;

fn wanted_of(request: Value) -> Result<Wanted, ServeError> {
    wanted(serde_json::from_value(request).unwrap())
}

fn refused_field(request: Value) -> &'static str {
    match wanted_of(request) {
        Err(ServeError::Bound { field, .. }) => field,
        Err(other) => panic!("another refusal: {other}"),
        Ok(_) => panic!("the request was taken"),
    }
}

#[test]
fn a_bare_request_gets_the_defaults() {
    let wanted = wanted_of(json!({"model": "qwen2.5-coder:1.5b", "prompt": "fn"})).unwrap();
    assert!(!wanted.stream && !wanted.include_usage);
    let completion = wanted.completion;
    assert_eq!(completion.model, "qwen2.5-coder-1.5b");
    assert_eq!(completion.max_tokens, Some(16));
    assert_eq!(completion.suffix, None);
    let bounded = bounded(&completion, &ServeSettings::default()).unwrap();
    assert_eq!(bounded.max_tokens, 16);
    let greedy = build_sampler(0.0, 1.0, 0, None, None).unwrap();
    let written = |sampler: &SamplerConfig| serde_json::to_value(sampler).unwrap();
    assert_eq!(written(&bounded.sampler), written(&greedy));
}

#[test]
fn null_and_values_that_change_nothing_are_taken() {
    let wanted = wanted_of(json!({
        "model": "m", "prompt": "p", "suffix": null, "max_tokens": null, "temperature": null,
        "top_p": null, "seed": null, "stop": null, "stream": null, "stream_options": null,
        "n": 1, "best_of": 1, "echo": false, "logprobs": null, "logit_bias": {},
        "presence_penalty": 0, "frequency_penalty": 0.0, "user": "someone",
        "a_field_of_tomorrow": [1]
    }))
    .unwrap();
    assert_eq!(wanted.completion.max_tokens, Some(16));
}

#[test]
fn what_would_change_the_answer_is_refused_by_name() {
    for (field, value) in [
        ("n", json!(2)),
        ("best_of", json!(3)),
        ("echo", json!(true)),
        ("logprobs", json!(0)),
        ("logit_bias", json!({"50256": -100})),
        ("presence_penalty", json!(0.5)),
        ("frequency_penalty", json!(-0.5)),
        ("repeat_penalty", json!(1.1)),
        ("min_p", json!(0.05)),
        ("response_format", json!({"type": "json_object"})),
        ("max_completion_tokens", json!(16)),
        ("grammar", json!("root ::= \"a\"")),
        ("guided_json", json!({"type": "object"})),
        ("guided_choice", json!(["a", "b"])),
        ("structured_outputs", json!({"regex": "a"})),
        ("ignore_eos", json!(true)),
        ("mirostat", json!(2)),
        ("typical_p", json!(0.9)),
        ("prompt", json!(["a", "b"])),
        ("prompt", json!([1, 2])),
        ("prompt", json!(null)),
        ("model", json!(null)),
    ] {
        let mut request = json!({"model": "m", "prompt": "p"});
        request[field] = value;
        assert_eq!(refused_field(request), field);
    }
}

#[test]
fn sixteen_stop_strings_are_taken_and_no_more() {
    let stops = |count: usize| -> Vec<String> { (0..count).map(|n| format!("s{n}")).collect() };
    let request = |stop: Value| json!({"model": "m", "prompt": "p", "stop": stop});
    let taken = wanted_of(request(json!(stops(16)))).unwrap();
    assert_eq!(taken.completion.stop.len(), 16);
    assert_eq!(refused_field(request(json!(stops(17)))), "stop");
    assert_eq!(refused_field(request(json!("x".repeat(65)))), "stop");
    assert_eq!(refused_field(request(json!([""]))), "stop");
    assert!(
        wanted_of(request(json!([])))
            .unwrap()
            .completion
            .stop
            .is_empty()
    );
}

#[test]
fn the_models_answer_limit_holds() {
    let settings = ServeSettings::default();
    let completion = |max_tokens: Value| {
        wanted_of(json!({"model": "m", "prompt": "p", "max_tokens": max_tokens}))
            .unwrap()
            .completion
    };
    let limit = settings.max_response_tokens;
    let above = bounded(&completion(json!(limit + 1)), &settings).unwrap();
    assert_eq!(above.max_tokens, limit);
    let nothing = bounded(&completion(json!(0)), &settings).unwrap();
    assert_eq!(nothing.max_tokens, 0);
    let mut open = completion(json!(1));
    open.max_tokens = None;
    assert_eq!(bounded(&open, &settings).unwrap().max_tokens, limit);
}

#[test]
fn a_text_that_would_end_early_is_refused() {
    for field in ["prompt", "suffix"] {
        let mut request = json!({"model": "m", "prompt": "p", "suffix": "s"});
        request[field] = json!("a\0b");
        let wanted = wanted_of(request).unwrap();
        match bounded(&wanted.completion, &ServeSettings::default()) {
            Err(ServeError::Bound { field: refused, .. }) => assert_eq!(refused, field),
            other => panic!("{other:?}"),
        }
    }
}
