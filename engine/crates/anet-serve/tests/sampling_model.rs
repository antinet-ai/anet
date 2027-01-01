//! The values an answer's words are drawn with, on the signed test model, in
//! process and through the worker (specs/0202). Needs `TEST_MODEL`.

mod common;

use anet_serve::WorkerConfig;
use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use anet_trust::SamplingValues;
use common::{Connection, Running, events_named};
use serde_json::{Value, json};
use std::path::PathBuf;

const MEMORY_BYTES: u64 = 16 << 30;

async fn started(site: &Site, in_a_worker: bool) -> Running {
    let mut config = common::config(site, MEMORY_BYTES);
    config.worker = in_a_worker.then(|| WorkerConfig {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
        cgroup_directory: None,
    });
    Running::start(config).await
}

fn site_with_a_temperature() -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        let values = SamplingValues {
            temperature: Some(0.3),
            ..SamplingValues::default()
        };
        settings
            .serve
            .sampling_values
            .insert(MODEL_NAME.to_string(), values);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

async fn repeated_line(client: &mut Connection, penalty: Value) -> String {
    let mut body = json!({
        "model": MODEL_NAME, "temperature": 0, "max_tokens": 24,
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [{
            "role": "user",
            "content": "Repeat this line exactly, and write nothing else: red green blue red green blue"
        }]
    });
    body.as_object_mut()
        .unwrap()
        .extend(penalty.as_object().unwrap().clone());
    let (status, answer) = client
        .request("POST", "/v1/chat/completions", Some(body))
        .await;
    assert_eq!(status, 200, "{answer}");
    answer["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .trim()
        .to_string()
}

/// SMP-21: the record of the load names each value and where it comes from.
/// SMP-26 and SMP-27: a named penalty for repeating changes an answer that
/// takes its words from the prompt from its start on, also with a look-back
/// of -1, and a look-back of 0 switches it off.
async fn a_load_and_its_answers(in_a_worker: bool) {
    let site = site_with_a_temperature();
    let running = started(&site, in_a_worker).await;
    let mut client = running.connect().await;

    let plain = repeated_line(&mut client, json!({})).await;
    assert!(plain.starts_with("red green blue red"), "{plain}");
    let whole = json!({ "repeat_penalty": 2.0, "repeat_last_n": -1 });
    let whole = repeated_line(&mut client, whole).await;
    assert!(!whole.starts_with("red green blue"), "{whole}");
    let unnamed = repeated_line(&mut client, json!({ "repeat_penalty": 2.0 })).await;
    assert_eq!(unnamed, whole, "no look-back is the whole context");
    let off = json!({ "repeat_penalty": 2.0, "repeat_last_n": 0 });
    assert_eq!(repeated_line(&mut client, off).await, plain);

    let loads = events_named(&site, &running.log, "model_loaded");
    assert_eq!(loads.len(), 1, "{loads:?}");
    let fields = &loads[0]["fields"];
    assert_eq!(fields["sampling_temperature"], "0.3 (site)", "{fields}");
    assert_eq!(fields["sampling_top_p"], "0.95 (engine)");
    assert_eq!(fields["sampling_top_k"], "40 (engine)");
    assert_eq!(fields["sampling_repeat_last_n"], "-1 (engine)");
    assert_eq!(fields["sampling_presence_penalty"], "0 (engine)");
    assert!(fields["sampling_without_thinking_temperature"].is_null());
    running.stop().await;
}

#[tokio::test]
async fn a_load_in_process_names_its_values_and_penalties_count_the_prompt() {
    a_load_and_its_answers(false).await;
}

#[tokio::test]
async fn a_load_in_a_worker_names_its_values_and_penalties_count_the_prompt() {
    a_load_and_its_answers(true).await;
}
