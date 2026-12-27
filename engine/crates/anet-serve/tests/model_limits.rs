//! One model's own limits (specs/0171, CDA-14): in the estimate, the
//! listing, the load and the requests. Needs `TEST_MODEL`.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use serde_json::{Value, json};

const OTHER: &str = "other";
const BUDGET: u64 = 16 << 30;

fn import_other(site: &Site) {
    let entry = format!("{OTHER}.gguf");
    let directory = site_directory(site, OTHER);
    std::fs::hard_link(&site.model_path, directory.join(&entry))
        .or_else(|_| std::fs::copy(&site.model_path, directory.join(&entry)).map(|_| ()))
        .unwrap();
    import_bundle(
        site,
        &directory,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 2,
            base_bundle: None,
            entry,
        },
    );
}

async fn as_person(running: &Running, name: &str) -> Connection {
    let mut connection = running.connect().await;
    connection.login(name).await;
    connection
}

async fn details(connection: &mut Connection, model: &str) -> Value {
    let (status, listed) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{listed}");
    listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|listed| listed["id"] == model)
        .cloned()
        .unwrap_or_else(|| panic!("{model} is listed in {listed}"))
}

fn limits(context: u32, output: u32, messages: u32, tools: u32) -> Value {
    json!({
        "context_tokens": context,
        "max_response_tokens": output,
        "max_messages": messages,
        "max_tools": tools,
    })
}

fn limits_path(model: &str) -> String {
    format!("/v1/models/{model}/limits")
}

/// A count reads the prompt without an answer, and is bounded as a chat is.
fn counted(model: &str, messages: usize, tool_count: usize, max_tokens: u32) -> Value {
    let turns: Vec<Value> = (0..messages)
        .map(|index| {
            let role = if index % 2 == 0 { "user" } else { "assistant" };
            json!({ "role": role, "content": "a" })
        })
        .collect();
    let mut request = json!({
        "model": model,
        "messages": turns,
        "max_tokens": max_tokens,
    });
    if tool_count > 0 {
        request["tools"] = (0..tool_count)
            .map(|index| {
                json!({
                    "name": format!("tool_{index}"),
                    "input_schema": { "type": "object", "properties": {} },
                })
            })
            .collect();
    }
    request
}

async fn count_status(connection: &mut Connection, request: Value) -> (u16, Value) {
    connection
        .request("POST", "/v1/messages/count_tokens", Some(request))
        .await
}

#[tokio::test(flavor = "multi_thread")]
async fn one_models_limits_reach_its_estimate_load_and_requests_and_no_other_models() {
    let site = Site::prepare(|_| {});
    import_other(&site);
    let running = Running::start(config(&site, BUDGET)).await;
    let mut admin = as_person(&running, "configure-admin").await;
    let mut engineer = as_person(&running, "engineer").await;
    let before = details(&mut engineer, OTHER).await;
    let site_limits = before["limits"].clone();
    assert_eq!(before["context_follows_the_machine"], true, "{before}");
    assert_eq!(
        site_limits["max_response_tokens"].as_u64().unwrap() * 2,
        site_limits["context_tokens"].as_u64().unwrap(),
        "an answer has half of the context (specs/0182, RFW-4)"
    );

    let wanted = limits(16384, 1024, 5, 2);
    let path = limits_path(OTHER);
    let (status, refused) = engineer.request("PUT", &path, Some(wanted.clone())).await;
    assert_eq!(status, 403, "{refused}");
    let (status, unknown) = admin
        .request("PUT", &limits_path("no-such-model"), Some(wanted.clone()))
        .await;
    assert_eq!(status, 404, "{unknown}");
    let (status, changed) = admin.request("PUT", &path, Some(wanted.clone())).await;
    assert_eq!(status, 200, "{changed}");
    assert_eq!(changed["limits"], wanted);
    assert_eq!(changed["earlier"], Value::Null);

    let after = details(&mut engineer, OTHER).await;
    assert_eq!(after["limits"], wanted);
    assert_eq!(after["context_follows_the_machine"], false, "{after}");
    assert!(
        after["estimated_bytes"].as_u64() < before["estimated_bytes"].as_u64(),
        "a shorter context needs less memory: {before} {after}"
    );
    let unchanged = details(&mut engineer, MODEL_NAME).await;
    assert_eq!(unchanged["limits"], site_limits);

    let (status, loaded) = engineer
        .request("POST", "/v1/models/load", Some(json!({ "model": OTHER })))
        .await;
    assert_eq!(status, 200, "{loaded}");
    assert_eq!(loaded["limits"], wanted);
    let (status, body) = count_status(&mut engineer, counted(OTHER, 5, 2, 1024)).await;
    assert_eq!(status, 200, "{body}");
    for (request, field) in [
        (counted(OTHER, 7, 2, 1024), "messages"),
        (counted(OTHER, 5, 3, 1024), "tools"),
    ] {
        let (status, body) = count_status(&mut engineer, request).await;
        assert_eq!(status, 400, "{body}");
        assert!(body.to_string().contains(field), "{field}: {body}");
    }
    let (status, body) = count_status(&mut engineer, counted(MODEL_NAME, 7, 3, 1025)).await;
    assert_eq!(status, 200, "the site's figures stand: {body}");
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_loaded_model_keeps_its_limits_until_it_is_loaded_again() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut admin = as_person(&running, "configure-admin").await;
    let mut engineer = as_person(&running, "engineer").await;
    let path = limits_path(MODEL_NAME);
    let agent = limits(8192, 1024, 100, 40);
    let before = details(&mut engineer, MODEL_NAME).await;
    let site_limits = before["limits"].clone();
    let load = || Some(json!({ "model": MODEL_NAME }));

    let (status, body) = admin.request("PUT", &path, Some(agent.clone())).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = engineer.request("POST", "/v1/models/load", load()).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = admin.request("DELETE", &path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["earlier"], agent);
    assert_eq!(body["limits"], Value::Null);

    let (status, body) = count_status(&mut engineer, counted(MODEL_NAME, 99, 40, 1024)).await;
    assert_eq!(status, 200, "the agent at work goes on: {body}");
    let served = details(&mut engineer, MODEL_NAME).await;
    assert_eq!(served["limits"], agent);
    assert_eq!(served["limits_when_loaded_again"], site_limits);
    assert_eq!(
        served["drafter"]["room"], before["drafter"]["room"],
        "a drafter is loaded with the next load"
    );
    let (_, body) = engineer.request("POST", "/v1/models/load", load()).await;
    assert_eq!(body["limits"], agent, "a loaded model is left as it is");

    let (status, body) = engineer.request("POST", "/v1/models/unload", load()).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = engineer.request("POST", "/v1/models/load", load()).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["limits"], site_limits);
    assert_eq!(body["limits_when_loaded_again"], Value::Null);
    let (status, body) = count_status(&mut engineer, counted(MODEL_NAME, 101, 0, 1024)).await;
    assert_eq!(status, 200, "the site's figures stand again: {body}");
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn removing_a_model_removes_its_limits() {
    let site = Site::prepare(|_| {});
    import_other(&site);
    let running = Running::start(config(&site, BUDGET)).await;
    let mut admin = as_person(&running, "configure-admin").await;
    let mut engineer = as_person(&running, "engineer").await;
    for model in [OTHER, MODEL_NAME] {
        let (status, body) = admin
            .request(
                "PUT",
                &limits_path(model),
                Some(limits(8192, 1024, 100, 40)),
            )
            .await;
        assert_eq!(status, 200, "{body}");
    }
    let (status, body) = engineer
        .request("DELETE", &format!("/v1/models/{OTHER}"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let (status, settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    let kept = settings["serve"]["model_limits"].as_object().unwrap();
    assert_eq!(kept.keys().collect::<Vec<_>>(), [MODEL_NAME]);
    let changes = events_named(&site, &running.log, "settings_changed");
    let last = &changes.last().unwrap()["fields"];
    assert_eq!(last["change"], "model_limits_removed_with_model");
    assert_eq!(last["model"], OTHER);
    running.stop().await;
}

/// CDA-13: a context is judged by the estimate its load would get, and
/// judging it changes nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_context_is_judged_without_being_stored() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_person(&running, "engineer").await;
    let before = details(&mut engineer, MODEL_NAME).await;
    let path = limits_path(MODEL_NAME);
    let (status, judged) = engineer
        .request("GET", &format!("{path}/16384"), None)
        .await;
    assert_eq!(status, 200, "{judged}");
    assert_eq!(judged["context_tokens"], 16384);
    assert_eq!(judged["budget_bytes"], BUDGET);
    assert_eq!(details(&mut engineer, MODEL_NAME).await, before);

    let mut admin = as_person(&running, "configure-admin").await;
    let (status, stored) = admin
        .request("PUT", &path, Some(limits(16384, 1024, 64, 16)))
        .await;
    assert_eq!(status, 200, "{stored}");
    let after = details(&mut engineer, MODEL_NAME).await;
    assert_eq!(after["estimated_bytes"], judged["estimated_bytes"]);
    assert_ne!(after["estimated_bytes"], before["estimated_bytes"]);

    for (refused, expected) in [
        ("/v1/models/nobody/limits/16384".to_string(), 404),
        (format!("{path}/many"), 400),
        (format!("{path}/0"), 400),
        (format!("{path}/262145"), 400),
    ] {
        let (status, _, _) = engineer.raw("GET", &refused, None).await;
        assert_eq!(status, expected, "{refused}");
    }
    running.stop().await;
}

/// CDA-13: stored prefixes take what a budget leaves, so they never keep a
/// context that fits it from being judged as fitting.
#[tokio::test(flavor = "multi_thread")]
async fn a_context_that_just_fits_the_budget_is_judged_to_fit() {
    const CONTEXT: u32 = 16_384;
    let judge = format!("{}/{CONTEXT}", limits_path(MODEL_NAME));
    let without_stored_prefixes = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.prefix_store_megabytes = Some(0);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(config(&without_stored_prefixes, BUDGET)).await;
    let mut engineer = as_person(&running, "engineer").await;
    let (status, judged) = engineer.request("GET", &judge, None).await;
    assert_eq!(status, 200, "{judged}");
    let just_enough = judged["estimated_bytes"].as_u64().unwrap();
    running.stop().await;

    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, just_enough)).await;
    let mut engineer = as_person(&running, "engineer").await;
    let (status, judged) = engineer.request("GET", &judge, None).await;
    assert_eq!(status, 200, "{judged}");
    assert!(
        judged["estimated_bytes"].as_u64().unwrap() <= just_enough,
        "{judged}"
    );
    let mut admin = as_person(&running, "configure-admin").await;
    let (status, stored) = admin
        .request(
            "PUT",
            &limits_path(MODEL_NAME),
            Some(limits(CONTEXT, 1024, 64, 16)),
        )
        .await;
    assert_eq!(status, 200, "{stored}");
    let (status, loaded) = engineer
        .request(
            "POST",
            "/v1/models/load",
            Some(json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{loaded}");
    running.stop().await;
}

/// RFW-3 and RFW-7 (specs/0182): beside a model that is answering, a second
/// one is given the context there is room for, and says so everywhere.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_gets_a_shorter_context_beside_one_that_is_answering() {
    let site = Site::prepare(|_| {});
    import_other(&site);
    let running = Running::start(config(&site, 6 << 30)).await;
    let mut engineer = as_person(&running, "engineer").await;
    let planned = details(&mut engineer, OTHER).await["limits"].clone();

    let mut busy = running.connect().await;
    let long_answer = tokio::spawn(async move {
        let story = json!({
            "model": MODEL_NAME, "max_tokens": 8192,
            "messages": [{ "role": "user", "content": "Write a very long story." }],
        });
        busy.request("POST", "/v1/chat/completions", Some(story))
            .await
    });
    for _ in 0..600 {
        let (_, status) = engineer.request("GET", "/v1/status", None).await;
        if status["loaded"][0]["in_flight"] == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    let load = Some(json!({ "model": OTHER }));
    let (status, loaded) = engineer.request("POST", "/v1/models/load", load).await;
    assert_eq!(status, 200, "{loaded}");
    assert!(!long_answer.is_finished(), "the first model was let go");
    let context = |limits: &Value| limits["context_tokens"].as_u64().unwrap();
    assert!(context(&loaded["limits"]) < context(&planned), "{loaded}");
    assert!(context(&loaded["limits"]) >= 4096, "{loaded}");
    assert_eq!(loaded["context_follows_the_machine"], true, "{loaded}");
    assert_eq!(loaded["limits_when_loaded_again"], planned, "{loaded}");

    let mut product = running.connect().await;
    let short = json!({
        "model": OTHER, "max_tokens": 1,
        "messages": [{ "role": "user", "content": "Say hi." }],
    });
    let (status, answer) = product
        .request("POST", "/v1/chat/completions", Some(short))
        .await;
    assert_eq!(status, 200, "{answer}");
    long_answer.abort();
    running.stop().await;
}
