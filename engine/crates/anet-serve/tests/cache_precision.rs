//! The precision of a chat model's cache through the service (specs/0173,
//! KVC-6 to KVC-12), with the engine in this process and in a worker, on
//! the signed test model. Needs `TEST_MODEL`.

mod common;

use anet_serve::{ServeConfig, WorkerConfig};
use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use anet_trust::{CachePrecisionSetting, ServeSettings};
use common::{Connection, Running, events_named};
use serde_json::{Value, json};
use std::path::PathBuf;
#[cfg(unix)]
use std::time::Duration;

const LARGE_BUDGET: u64 = 16 << 30;

fn site_with(change: impl Fn(&mut ServeSettings)) -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        change(&mut settings.serve);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

/// A site whose models have 4,096 tokens and no fewer: one that left its
/// context open would get a shorter one instead of a refusal.
fn with_exact_limits() -> Site {
    site_with(|serve| serve.exact_limits = true)
}

fn config(site: &Site, in_worker: bool, memory_bytes: u64) -> ServeConfig {
    let mut config = common::config(site, memory_bytes);
    config.worker = in_worker.then(|| WorkerConfig {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
        cgroup_directory: None,
    });
    config
}

async fn listed(connection: &mut Connection) -> Value {
    let (status, models) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models}");
    models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == MODEL_NAME)
        .unwrap_or_else(|| panic!("{models}"))
        .clone()
}

async fn load(connection: &mut Connection) -> (u16, Value) {
    connection
        .request(
            "POST",
            "/v1/models/load",
            Some(json!({ "model": MODEL_NAME })),
        )
        .await
}

async fn unload(connection: &mut Connection) {
    let (status, answer) = connection
        .request(
            "POST",
            "/v1/models/unload",
            Some(json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
}

async fn reserved_bytes(connection: &mut Connection) -> u64 {
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    state["reserved_bytes"].as_u64().unwrap()
}

async fn answer(connection: &mut Connection) -> Value {
    let request = json!({
        "model": MODEL_NAME,
        "instructions": "You are a helpful assistant.",
        "input": "Name one kind of tree. Answer with one word.",
        "max_output_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false }
    });
    let (status, body) = connection
        .request("POST", "/v1/responses", Some(request))
        .await;
    assert_eq!(status, 200, "{body}");
    body
}

fn cached_tokens(answer: &Value) -> u64 {
    answer["usage"]["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap()
}

async fn set_precision(running: &Running, setting: CachePrecisionSetting) {
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    settings["serve"]["cache_precision"] = json!(setting);
    let (status, stored) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{stored}");
}

/// KVC-9 and KVC-11: the listing names the precision the load then makes,
/// in this process and in a worker, and the load is recorded with it.
#[tokio::test(flavor = "multi_thread")]
async fn a_load_makes_the_cache_its_listing_named() {
    for in_worker in [false, true] {
        let mut cache_bytes = Vec::new();
        for (setting, precision, reason) in [
            (CachePrecisionSetting::Full, "full", "setting"),
            (CachePrecisionSetting::Automatic, "full", "fits_in_full"),
            (CachePrecisionSetting::EightBit, "eight_bit", "setting"),
        ] {
            let case = format!("{setting:?} in a worker: {in_worker}");
            let site = site_with(|serve| serve.cache_precision = setting);
            let running = Running::start(config(&site, in_worker, LARGE_BUDGET)).await;
            let mut connection = running.connect().await;
            let before = listed(&mut connection).await;
            assert_eq!(before["cache"]["precision"], precision, "{case}: {before}");
            assert_eq!(before["cache"]["reason"], reason, "{case}: {before}");
            assert_eq!(before["cache"]["decided_by_the_load"], false, "{case}");
            assert!(before["cache"]["made"].is_null(), "{case}: {before}");

            let (status, loaded) = load(&mut connection).await;
            assert_eq!(status, 200, "{case}: {loaded}");
            let after = listed(&mut connection).await;
            assert_eq!(after["cache"], loaded["cache"], "{case}");
            assert_eq!(
                after["estimated_bytes"], before["estimated_bytes"],
                "{case}"
            );
            assert_eq!(loaded["cache"]["precision"], precision, "{case}: {loaded}");
            assert_eq!(loaded["cache"]["reason"], reason, "{case}: {loaded}");
            let is_eight_bit = precision == "eight_bit";
            let made = &loaded["cache"]["made"];
            assert_eq!(made["rotated"], is_eight_bit, "{case}: {loaded}");
            assert_eq!(made["flash_attention"], true, "{case}: {loaded}");
            assert_eq!(
                loaded["cache"]["notice"]
                    .as_str()
                    .is_some_and(|notice| notice.contains("serve.cache_precision")),
                is_eight_bit,
                "{case}: {loaded}"
            );
            assert!(
                reserved_bytes(&mut connection).await <= after["estimated_bytes"].as_u64().unwrap(),
                "{case}"
            );
            cache_bytes.push(made["bytes"].as_u64().unwrap());

            let recorded = events_named(&site, &running.log, "model_loaded");
            assert_eq!(recorded.len(), 1, "{case}: {recorded:?}");
            let fields = &recorded[0]["fields"];
            assert_eq!(fields["cache_precision"], precision, "{case}: {fields}");
            assert_eq!(fields["cache_precision_reason"], reason, "{case}: {fields}");
            assert_eq!(fields["cache_rotated"], is_eight_bit, "{case}: {fields}");
            assert_eq!(fields["cache_bytes"], made["bytes"], "{case}: {fields}");
            assert!(!answer(&mut connection).await["output"][0].is_null());
            running.stop().await;
        }
        let [full, automatic, eight_bit] = cache_bytes[..] else {
            panic!("{cache_bytes:?}");
        };
        assert_eq!(full, automatic);
        // A cell is 34 bytes for 32 values against 64 (KVC-5). Beside the
        // cells each layer of the test model has a table of 128 by 128
        // values that turns its keys, and one of 64 by 64 for its values.
        const LAYERS: u64 = 28;
        const TABLES: u64 = LAYERS * 4 * (128 * 128 + 64 * 64);
        assert_eq!((eight_bit - TABLES) * 64, full * 34);
    }
}

/// KVC-6 and KVC-11: a budget between the two needs refuses the load in
/// full precision with both figures and the setting that lets it through,
/// and with that setting the model loads and answers.
#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_for_memory_names_the_setting_that_would_let_the_model_load() {
    let site = with_exact_limits();
    let running = Running::start(config(&site, false, LARGE_BUDGET)).await;
    let cache = listed(&mut running.connect().await).await["cache"].clone();
    running.stop().await;
    let full = cache["needed_bytes_in_full"].as_u64().unwrap();
    let eight_bit = cache["needed_bytes_in_eight_bits"].as_u64().unwrap();
    assert!(eight_bit < full, "{cache}");

    for in_worker in [false, true] {
        let site = with_exact_limits();
        let running = Running::start(config(&site, in_worker, full - 1)).await;
        let mut connection = running.connect().await;
        let (status, refused) = load(&mut connection).await;
        assert_eq!(status, 503, "{refused}");
        assert_eq!(refused["error"]["type"], "budget", "{refused}");
        let message = refused["error"]["message"].as_str().unwrap();
        for part in [
            format!("{} MiB", full >> 20),
            format!("{} MiB in eight bits", eight_bit >> 20),
            "serve.cache_precision = eight_bit".to_string(),
        ] {
            assert!(message.contains(&part), "{part:?} is not in {message}");
        }
        assert_eq!(reserved_bytes(&mut connection).await, 0);

        set_precision(&running, CachePrecisionSetting::EightBit).await;
        let (status, loaded) = load(&mut connection).await;
        assert_eq!(status, 200, "{loaded}");
        assert_eq!(loaded["cache"]["precision"], "eight_bit", "{loaded}");
        assert!(reserved_bytes(&mut connection).await < full);
        answer(&mut connection).await;
        running.stop().await;

        let site = with_exact_limits();
        let running = Running::start(config(&site, in_worker, eight_bit - 1)).await;
        let (status, refused) = load(&mut running.connect().await).await;
        assert_eq!(status, 503, "{refused}");
        let message = refused["error"]["message"].as_str().unwrap();
        assert!(message.contains("in eight bits"), "{message}");
        assert!(!message.contains("serve.cache_precision"), "{message}");
        running.stop().await;
    }
}

/// KVC-19: a model whose worker died is loaded again at the precision its
/// load was given, also where the setting has changed since.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_killed_worker_keeps_the_precision() {
    let site = site_with(|serve| serve.cache_precision = CachePrecisionSetting::EightBit);
    let running = Running::start(config(&site, true, LARGE_BUDGET)).await;
    let mut connection = running.connect().await;
    let (status, loaded) = load(&mut connection).await;
    assert_eq!(status, 200, "{loaded}");
    set_precision(&running, CachePrecisionSetting::Full).await;
    let worker = events_named(&site, &running.log, "worker_started")[0]["fields"]["process"]
        .as_u64()
        .unwrap();
    let killed = std::process::Command::new("kill")
        .args(["-9", &worker.to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while events_named(&site, &running.log, "worker_exited").is_empty() {
        assert!(std::time::Instant::now() < deadline, "the exit is recorded");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let between = listed(&mut connection).await;
    assert_eq!(between["cache"], loaded["cache"], "{between}");

    answer(&mut connection).await;
    let recorded = events_named(&site, &running.log, "model_loaded");
    assert_eq!(recorded.len(), 2, "{recorded:?}");
    assert_eq!(recorded[1]["fields"]["cache_precision"], "eight_bit");
    assert_eq!(
        listed(&mut connection).await["cache"]["precision"],
        "eight_bit"
    );

    unload(&mut connection).await;
    let (status, loaded) = load(&mut connection).await;
    assert_eq!(status, 200, "{loaded}");
    assert_eq!(loaded["cache"]["precision"], "full", "{loaded}");
    running.stop().await;
}

/// KVC-9: prefixes parked by a model at one precision are never read into
/// a cache of the other.
#[tokio::test(flavor = "multi_thread")]
async fn parked_prefixes_are_kept_for_their_own_precision_alone() {
    let site = site_with(|serve| {
        serve.prefix_park_seconds = 3_600;
    });
    let running = Running::start(config(&site, false, LARGE_BUDGET)).await;
    let mut connection = running.connect().await;
    for _ in 0..3 {
        answer(&mut connection).await;
    }
    unload(&mut connection).await;
    let kept = answer(&mut connection).await;
    assert!(cached_tokens(&kept) > 0, "{kept}");

    unload(&mut connection).await;
    set_precision(&running, CachePrecisionSetting::EightBit).await;
    let other = answer(&mut connection).await;
    assert_eq!(cached_tokens(&other), 0, "{other}");
    assert_eq!(
        listed(&mut connection).await["cache"]["precision"],
        "eight_bit"
    );
    running.stop().await;
}
