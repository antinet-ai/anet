//! `DELETE /v1/models/{name}`, `DELETE /api/delete`, the model details in
//! both APIs and who may stop the service (specs/0156, CMD-7, CMD-11,
//! CMD-15). Needs `TEST_MODEL`.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use serde_json::{Value, json};

const ENTRY: &str = "twice.gguf";
const NAME: &str = "twice";

/// The test model imported under one name in two versions.
fn import_two_versions(site: &Site) {
    // Version 1 is the fixture's own model, from the same signer.
    for version in [2, 3] {
        let directory = site_directory(site, &format!("twice-{version}"));
        std::fs::hard_link(&site.model_path, directory.join(ENTRY))
            .or_else(|_| std::fs::copy(&site.model_path, directory.join(ENTRY)).map(|_| ()))
            .unwrap();
        import_bundle(
            site,
            &directory,
            &BundleSpec {
                role: ModelRole::explanation(),
                kind: BundleKind::Base,
                version,
                base_bundle: None,
                entry: ENTRY.to_string(),
            },
        );
    }
}

async fn listed_names(connection: &mut Connection) -> Vec<String> {
    let (status, listed) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{listed}");
    listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_is_removed_by_name_with_every_version_and_unloaded_first() {
    let site = Site::prepare(|_| {});
    import_two_versions(&site);
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let path = format!("/v1/models/{NAME}");

    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, refused) = operator.request("DELETE", &path, None).await;
    assert_eq!(status, 403, "{refused}");
    let (status, unknown) = engineer
        .request("DELETE", "/v1/models/no-such-model", None)
        .await;
    assert_eq!(status, 404, "{unknown}");
    assert_eq!(unknown["error"]["type"], "unknown_model", "{unknown}");
    assert!(
        listed_names(&mut engineer)
            .await
            .contains(&NAME.to_string())
    );

    let (status, loaded) = engineer
        .request("POST", "/v1/models/load", Some(json!({ "model": NAME })))
        .await;
    assert_eq!(status, 200, "{loaded}");
    let (status, removed) = engineer.request("DELETE", &path, None).await;
    assert_eq!(status, 200, "{removed}");
    assert_eq!(removed["model"], NAME);
    let versions: Vec<u64> = removed["removed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|bundle| bundle["version"].as_u64().unwrap())
        .collect();
    assert_eq!(versions, [2, 3]);
    assert_eq!(listed_names(&mut engineer).await, [MODEL_NAME]);
    let (_, status_page) = engineer.request("GET", "/v1/status", None).await;
    assert_eq!(status_page["loaded"], json!([]), "{status_page}");
    for bundle in removed["removed"].as_array().unwrap() {
        let digest = bundle["digest"].as_str().unwrap();
        assert!(
            events_named(&site, &running.log, "bundle_removed")
                .iter()
                .any(|event| event.to_string().contains(digest)),
            "the removal of {digest} is recorded"
        );
    }
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_local_api_describes_and_removes_a_model() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;

    let (_, listed) = engineer.request("GET", "/v1/models", None).await;
    let model = &listed["data"][0];
    let header = anet_gguf::read(&site.model_path).unwrap();
    let described = anet_gguf::ModelDescription::of_header(&header).unwrap();
    assert_eq!(model["family"], described.family.as_str(), "{model}");
    assert_eq!(model["parameters"], described.parameters);
    assert_eq!(model["quantization"], described.quantization.as_str());
    assert_eq!(model["context_length"], json!(described.context_length));

    let details = json!({
        "format": "gguf",
        "family": described.family,
        "families": [described.family],
        "parameter_size": described.parameter_size(),
        "quantization_level": described.quantization,
    });
    let (_, tags) = engineer.request("GET", "/api/tags", None).await;
    assert_eq!(tags["models"][0]["details"], details, "{tags}");
    let named = Some(json!({ "model": MODEL_NAME }));
    let (status, shown) = engineer.request("POST", "/api/show", named.clone()).await;
    assert_eq!(status, 200, "{shown}");
    assert_eq!(shown["details"], details);
    assert_eq!(
        shown["model_info"]["general.parameter_count"],
        described.parameters
    );

    let (status, _, body) = engineer.raw("DELETE", "/api/delete", named.clone()).await;
    assert_eq!((status, body.len()), (200, 0));
    let (status, again) = engineer.request("DELETE", "/api/delete", named).await;
    assert_eq!(status, 404, "{again}");
    assert!(again["error"].is_string(), "{again}");
    running.stop().await;
}

/// CMD-11: an enterprise site's service is not stopped over its socket,
/// whoever asks. A personal one is, in `anet-cli`'s tests.
#[tokio::test(flavor = "multi_thread")]
async fn an_enterprise_service_is_not_stopped_over_its_socket() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 512 << 20)).await;
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, refused) = operator.request("POST", "/v1/service/stop", None).await;
    assert_eq!(status, 403, "{refused}");
    assert_eq!(refused["error"]["type"], "refused", "{refused}");
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, refused) = admin.request("POST", "/v1/service/stop", None).await;
    assert_eq!(status, 403, "{refused}");
    assert_eq!(refused["error"]["type"], "stop_not_offered", "{refused}");
    let (status, answered): (u16, Value) = admin.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{answered}");
    assert_eq!(answered["profile"], "enterprise");
    assert_eq!(answered["release"], Value::Null);
    assert_eq!(answered["build"], anet_serve::build_mark().unwrap());
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_is_answering_is_not_removed() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let question = json!({
        "model": MODEL_NAME,
        "messages": [{ "role": "user", "content": "Count from 1 to 500." }],
        "stream": true,
        "max_tokens": 1500,
    });
    // An operator may ask a loaded model and not load one: that is a missing
    // permission, not a failed load.
    let (status, refused) = operator
        .request("POST", "/v1/chat/completions", Some(question.clone()))
        .await;
    assert_eq!(status, 403, "{refused}");
    assert_eq!(refused["error"]["type"], "refused", "{refused}");

    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let (status, loaded) = engineer
        .request(
            "POST",
            "/v1/models/load",
            Some(json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{loaded}");
    let answer = operator
        .open_request("POST", "/v1/chat/completions", Some(question))
        .await;
    assert_eq!(answer.status(), 200);
    let path = format!("/v1/models/{MODEL_NAME}");
    let (status, refused) = engineer.request("DELETE", &path, None).await;
    assert_eq!(status, 409, "{refused}");
    assert_eq!(refused["error"]["type"], "model_answering", "{refused}");
    assert_eq!(listed_names(&mut engineer).await, [MODEL_NAME]);
    drop(answer);
    drop(operator);
    running.stop().await;
}
