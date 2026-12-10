use super::*;
use crate::compare::client::StreamEnd;
use crate::compare::record::Cell;
use crate::compare::stub_engine::{WAIT_BEFORE_THE_FIRST_TOKEN, start_stub_engine};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

fn settings() -> WorkloadSettings {
    WorkloadSettings {
        model: "stub".to_string(),
        output_token_limit: 8,
        concurrency_levels: Vec::new(),
        no_thinking_fields: serde_json::Map::new(),
    }
}

fn empty_results() -> WorkloadResults {
    WorkloadResults {
        cells: BTreeMap::new(),
        notes: BTreeMap::new(),
    }
}

fn answer(seconds_to_first_token: f64, finish_reason: &str) -> CallResult {
    CallResult {
        status: 200,
        seconds_to_first_token: Some(seconds_to_first_token),
        seconds_from_first_to_last_token: Some(1.0),
        output_tokens: Some(128),
        prompt_tokens: Some(2000),
        cached_tokens: None,
        text: "A pump".to_string(),
        finish_reason: Some(finish_reason.to_string()),
        refusal: None,
        stream_end: StreamEnd::EndMarker,
    }
}

#[test]
fn every_prompt_of_a_round_starts_with_a_word_of_its_own_and_the_deeper_case_is_longer() {
    let mut first_words = BTreeSet::new();
    for case_index in 0..DEEP_CASES.len() {
        for request in 0..REQUESTS_AT_ONCE {
            let text = deep_prompt(case_index, 3, request);
            assert!(text.contains(END_OF_THE_REPORT));
            first_words.insert(text.split(' ').next().unwrap().to_string());
        }
    }
    assert_eq!(first_words.len(), DEEP_CASES.len() * REQUESTS_AT_ONCE);
    assert_ne!(deep_prompt(0, 1, 0), deep_prompt(0, 2, 0));
    assert!(deep_prompt(1, 0, 0).len() > 2 * deep_prompt(0, 0, 0).len() - 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn each_case_sends_four_requests_together_and_gives_its_two_figures() {
    let stub = start_stub_engine(true).await;
    let mut samples = DeepSamples::default();
    for round in 0..2 {
        samples
            .take_round(&stub.target, &settings(), round)
            .await
            .unwrap();
    }
    let mut results = empty_results();
    samples.summarise_into(&mut results);

    assert_eq!(
        stub.seen.most_open_requests.load(Ordering::SeqCst),
        REQUESTS_AT_ONCE
    );
    let texts = stub.seen.user_texts.lock().unwrap().clone();
    assert_eq!(texts.len(), 2 * DEEP_CASES.len() * REQUESTS_AT_ONCE);
    let distinct: BTreeSet<&String> = texts.iter().collect();
    assert_eq!(distinct.len(), texts.len(), "a prompt was sent twice");

    let wait = WAIT_BEFORE_THE_FIRST_TOKEN.as_secs_f64();
    for case in DEEP_CASES {
        let Cell::Measured { lowest, unit, .. } =
            &results.cells[&format!("{}.slowest_first_token", case.name)]
        else {
            panic!("{}: the first tokens were not timed", case.name);
        };
        assert_eq!(unit, "s");
        assert!(*lowest >= wait);
        let Cell::Measured {
            lowest: fastest_pass,
            ..
        } = &results.cells[&format!("{}.seconds_for_all", case.name)]
        else {
            panic!("{}: the passes were not timed", case.name);
        };
        assert!(
            *fastest_pass >= 3.0 * wait,
            "the stub's three tokens are a wait apart"
        );
        assert_eq!(
            results.notes[&format!("{}.prompt_tokens", case.name)],
            "5 to 5 in each request"
        );
    }
}

#[test]
fn the_slowest_first_token_of_each_pass_is_the_one_counted() {
    let mut samples = DeepSamples::default();
    for slowest in [40.0, 50.0, 60.0] {
        samples
            .passes
            .entry(DEEP_CASES[1].name)
            .or_default()
            .push(ConcurrentPass {
                seconds: slowest + 10.0,
                results: vec![answer(1.0, "length"), answer(slowest, "length")],
            });
    }
    let mut results = empty_results();
    samples.summarise_into(&mut results);

    let Cell::Measured {
        median,
        lowest,
        highest,
        ..
    } = results.cells["at_once_4_deep_2000.slowest_first_token"]
    else {
        panic!("no figure");
    };
    assert_eq!((median, lowest, highest), (50.0, 40.0, 60.0));
    let Cell::Measured { median, .. } = results.cells["at_once_4_deep_2000.seconds_for_all"] else {
        panic!("no figure");
    };
    assert_eq!(median, 60.0);
    assert!(
        !results
            .cells
            .contains_key("at_once_4_deep_1000.seconds_for_all"),
        "a case that was not run has no cell"
    );
}

#[test]
fn an_answer_that_ended_before_the_limit_gives_no_figure_and_the_cell_says_why() {
    let mut samples = DeepSamples::default();
    samples
        .passes
        .entry(DEEP_CASES[0].name)
        .or_default()
        .push(ConcurrentPass {
            seconds: 30.0,
            results: vec![answer(1.0, "length"), answer(2.0, "stop")],
        });
    let mut results = empty_results();
    samples.summarise_into(&mut results);

    for figure in ["seconds_for_all", "slowest_first_token"] {
        let Cell::Unavailable { reason } = &results.cells[&format!("at_once_4_deep_1000.{figure}")]
        else {
            panic!("{figure} carries a figure although an answer ended early");
        };
        assert!(reason.contains("ended before the output limit"), "{reason}");
    }
}
