use super::*;
use crate::compare::stub_engine::{
    REQUESTS_AT_ONCE, Seen, WAIT_BEFORE_THE_FIRST_TOKEN, start_stub_engine,
};
use std::sync::atomic::Ordering;

fn settings() -> WorkloadSettings {
    WorkloadSettings {
        model: "stub".to_string(),
        output_token_limit: 8,
        concurrency_levels: vec![REQUESTS_AT_ONCE],
        no_thinking_fields: serde_json::Map::new(),
    }
}

async fn rounds_on(target: &Target, rounds: usize) -> WorkloadResults {
    let mut samples = Samples::default();
    for round in 0..rounds {
        samples
            .take_round(target, &settings(), round, || {})
            .await
            .unwrap();
    }
    samples.summarise().unwrap()
}

/// The texts sent one at a time, in order, and those sent together as a
/// sorted list: requests sent together may arrive in any order.
fn in_order_and_together(seen: &Seen) -> (Vec<String>, Vec<String>) {
    let texts = seen.user_texts.lock().unwrap().clone();
    let (mut together, in_order): (Vec<String>, Vec<String>) = texts
        .into_iter()
        .partition(|text| text.starts_with("Task at_once"));
    together.sort();
    (in_order, together)
}

#[tokio::test(flavor = "multi_thread")]
async fn two_engines_get_the_same_requests_in_the_same_order_at_the_same_concurrency() {
    let first = start_stub_engine(true).await;
    let second = start_stub_engine(true).await;

    rounds_on(&first.target, 2).await;
    rounds_on(&second.target, 2).await;

    let (first_in_order, first_together) = in_order_and_together(&first.seen);
    let (second_in_order, second_together) = in_order_and_together(&second.seen);
    assert!(!first_in_order.is_empty() && !first_together.is_empty());
    assert_eq!(first_in_order, second_in_order);
    assert_eq!(first_together, second_together);
    for stub in [&first, &second] {
        assert_eq!(
            stub.seen.most_open_requests.load(Ordering::SeqCst),
            REQUESTS_AT_ONCE
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_round_warms_up_then_records_and_no_prompt_is_sent_in_two_passes() {
    let stub = start_stub_engine(true).await;

    let results = rounds_on(&stub.target, 3).await;

    let texts = stub.seen.user_texts.lock().unwrap().clone();
    let single: Vec<&String> = texts
        .iter()
        .filter(|text| text.starts_with("Task single"))
        .collect();
    assert_eq!(
        single.len(),
        6,
        "a warm-up and a recorded pass in each round"
    );
    let distinct: std::collections::BTreeSet<&&String> = single.iter().collect();
    assert_eq!(distinct.len(), single.len());
    // The figures cover the three recorded passes only.
    let Cell::Measured { median, .. } = &results.cells["schema.valid_answers"] else {
        panic!("the schema answers were not counted");
    };
    assert_eq!(*median, 0.0, "the stub's answers are not the schema's JSON");
}

#[tokio::test(flavor = "multi_thread")]
async fn times_are_taken_on_the_load_generators_clock_and_tokens_from_the_engines_usage() {
    let stub = start_stub_engine(true).await;

    let results = rounds_on(&stub.target, 2).await;

    let Cell::Measured { lowest, .. } = &results.cells["short_prompt.first_token"] else {
        panic!("the first token was not timed");
    };
    assert!(*lowest >= WAIT_BEFORE_THE_FIRST_TOKEN.as_secs_f64());
    // Three tokens reported, the last two one wait apart each: 25 a second,
    // with room for the jitter of two arrivals.
    let Cell::Measured { highest, unit, .. } = &results.cells["short_prompt.output_rate"] else {
        panic!("the output was not timed");
    };
    assert_eq!(unit, "tokens/s");
    assert!(*highest <= 1.5 / WAIT_BEFORE_THE_FIRST_TOKEN.as_secs_f64());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_engine_that_reports_no_usage_gets_no_rate_and_the_cell_says_why() {
    let stub = start_stub_engine(false).await;

    let results = rounds_on(&stub.target, 2).await;

    assert!(matches!(
        results.cells["short_prompt.first_token"],
        Cell::Measured { .. }
    ));
    for row in ["short_prompt.output_rate", "at_once_3.total_output_rate"] {
        let Cell::Unavailable { reason } = &results.cells[row] else {
            panic!("{row} carries a figure without a usage report");
        };
        assert!(reason.contains("reported no usage"), "{reason}");
    }
}

fn answer_cut_at_the_limit(reasoning_streamed: bool) -> CallResult {
    CallResult {
        status: 200,
        seconds_to_first_token: reasoning_streamed.then_some(0.1),
        seconds_from_first_to_last_token: reasoning_streamed.then_some(2.0),
        output_tokens: Some(128),
        prompt_tokens: Some(20),
        cached_tokens: None,
        text: String::new(),
        finish_reason: Some("length".to_string()),
        refusal: None,
        stream_end: StreamEnd::EndMarker,
    }
}

#[test]
fn an_answer_spent_on_reasoning_reads_the_same_whether_the_reasoning_was_streamed_or_not() {
    let streamed = failure_of(&answer_cut_at_the_limit(true));
    let hidden = failure_of(&answer_cut_at_the_limit(false));
    assert_eq!(streamed, hidden);
    assert!(
        streamed
            .as_deref()
            .is_some_and(|reason| reason.contains("before any answer text")),
        "{streamed:?}"
    );
    let cell = valid_share(&[answer_cut_at_the_limit(true)]).unwrap();
    assert!(matches!(cell, Cell::Unavailable { .. }), "{cell:?}");
}
