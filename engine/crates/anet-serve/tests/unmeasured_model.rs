//! A model whose measurement never ends (specs/0191, MSR-10 and MSR-12): the
//! listing shows it without its figures instead of waiting, and a load of it
//! is refused, while the service goes on answering. The measuring program is
//! the whole process's, so this test has one to itself. Needs `TEST_MODEL`.
#![cfg(unix)]

mod common;

use anet_serve::MeasuringProgram;
use anet_test_support::{SIGNED_MODEL_NAME, SignedModelSite as Site};
use common::Running;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const LARGE_BUDGET: u64 = 16 << 30;

#[tokio::test(flavor = "multi_thread")]
async fn a_measurement_that_never_ends_holds_up_no_listing_and_no_service() {
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, LARGE_BUDGET);
    config.measuring = Some(MeasuringProgram {
        executable: "/bin/sleep".into(),
        arguments: vec!["600".into()],
    });
    let running = Running::start(config).await;
    let mut person = running.connect().await;

    let started = Instant::now();
    let (status, listed) = person.request("GET", "/v1/models", None).await;
    let waited = started.elapsed();
    assert_eq!(status, 200, "{listed}");
    assert!(waited < Duration::from_secs(6), "{waited:?}");
    let model = &listed["data"][0];
    assert_eq!(model["id"], SIGNED_MODEL_NAME);
    assert_eq!(model["loaded"], false);
    // What needs no measurement is there, and the rest is left out.
    assert_eq!(model["family"], "qwen3");
    assert_eq!(model["has_own_tool_format"], true);
    for unknown in ["estimated_bytes", "limits", "cache"] {
        assert_eq!(model[unknown], Value::Null, "{unknown} in {model}");
    }

    let load = json!({ "model": SIGNED_MODEL_NAME });
    let (status, refused) = person.request("POST", "/v1/models/load", Some(load)).await;
    assert!((400..600).contains(&status), "{refused}");
    assert!(
        refused.to_string().contains("longer than 30 seconds"),
        "{refused}"
    );
    let (status, state) = person.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0, "{state}");
    running.stop().await;
}
