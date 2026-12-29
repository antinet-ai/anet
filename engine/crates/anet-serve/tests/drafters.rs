//! Drafters through the service (specs/0174, DRM-20 to DRM-26, DRM-39 and
//! DRM-46): one that is added to a stored model, where a pull learns that
//! none is wanted, and what the status tells each caller. The test model
//! drafts for itself here. Needs `TEST_MODEL`.

mod common;

use anet_client::{Client, CompanionImport, ConnectOptions, ModelImport, ModelSource};
use anet_serve::{ServeConfig, WorkerConfig};
use anet_test_support::{PERSON_PASSWORD, SignedModelSite as Site};
use anet_trust::{CachePrecisionSetting, ServeSettings, Sha256Digest};
use common::{Connection, Running, events_named};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const LARGE_BUDGET: u64 = 16 << 30;
const NAME: &str = "drafted-model";

fn site_with(change: impl Fn(&mut ServeSettings)) -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.allow_pull = true;
        // The budget is larger than a small machine's memory, and a context
        // that followed it would fill it.
        settings.serve.exact_limits = true;
        change(&mut settings.serve);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

/// The engine is in this process, where drafters are, whatever
/// `ANET_TEST_ENGINE` says.
fn config(site: &Site) -> ServeConfig {
    let mut config = common::config(site, LARGE_BUDGET);
    config.worker = None;
    config
}

/// Signed in on a connection of its own. An upload may be refused before all
/// of it was read, which ends the connection it came on and the sign-in with
/// it, so a test asks for another one after every refused upload.
async fn connect_engineer(site: &Site) -> Client {
    let options = ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut client = Client::connect(&options).await.unwrap();
    client.login("engineer", PERSON_PASSWORD).await.unwrap();
    client
}

fn digest_of(path: &Path) -> String {
    Sha256Digest::of_bytes(&std::fs::read(path).unwrap()).to_string()
}

fn pulled(sha256: &str, drafter: Option<&str>) -> ModelSource {
    ModelSource {
        url: "https://hub.example/o/model/resolve/1/model.gguf".to_string(),
        sha256: sha256.to_string(),
        digest_source: "signed-catalog".to_string(),
        licence: None,
        parts: Vec::new(),
        drafter: drafter.map(|sha256| anet_client::ModelSourcePart {
            url: "https://hub.example/o/small/resolve/1/small.gguf".to_string(),
            sha256: sha256.to_string(),
        }),
        projector: None,
        pieces: Vec::new(),
    }
}

async fn import(
    client: &mut Client,
    model: &Path,
    drafter: Option<PathBuf>,
    source: ModelSource,
) -> Result<Value, anet_client::AnetError> {
    client
        .import_model(&ModelImport {
            model: model.to_path_buf(),
            parts: Vec::new(),
            name: NAME.to_string(),
            version: None,
            role: None,
            projector: None,
            drafter,
            for_board: false,
            ports: None,
            source: Some(source),
        })
        .await
}

/// The model as it is listed once it is measured (specs/0191, MSR-12).
async fn listed(client: &mut Client) -> Value {
    for _ in 0..30 {
        let models = client.models().await.unwrap();
        let model = models
            .iter()
            .find(|model| model["id"] == NAME)
            .unwrap_or_else(|| panic!("{models:?}"));
        if model["estimated_bytes"].is_u64() {
            return model.clone();
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    panic!("the model was not measured");
}

fn chat(prompt: &str, max_tokens: u32) -> Value {
    json!({
        "model": NAME,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false }
    })
}

async fn answer(connection: &mut Connection, prompt: &str, max_tokens: u32) -> Value {
    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat(prompt, max_tokens)),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    body
}

async fn loaded_status(connection: &mut Connection) -> Value {
    let (status, body) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{body}");
    body["loaded"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["name"] == NAME)
        .unwrap_or_else(|| panic!("{body}"))
        .clone()
}

/// DRM-22 and DRM-39: the next version is the stored files with the drafter,
/// is what answers from then on, and keeps the precision of the one before.
#[tokio::test(flavor = "multi_thread")]
async fn a_stored_model_gets_a_drafter_and_keeps_the_version_before() {
    let site = site_with(|_| {});
    let running = Running::start(config(&site)).await;
    let mut client = connect_engineer(&site).await;
    let sha256 = digest_of(&site.model_path);
    let first = import(&mut client, &site.model_path, None, pulled(&sha256, None))
        .await
        .unwrap();
    let before = listed(&mut client).await;
    assert!(before["drafter"]["sha256"].is_null(), "{before}");
    assert!(before["drafter"]["room"]["free_bytes"].as_u64().unwrap() > 0);

    let mut product = running.connect().await;
    answer(&mut product, "Say hello.", 8).await;
    let addition = CompanionImport {
        bundle: before["digest"].as_str().unwrap().to_string(),
        file: site.model_path.clone(),
        source: pulled(&sha256, Some(&sha256)),
    };
    let next = client.import_drafter(&addition).await.unwrap();
    assert_eq!(next["name"], NAME);
    assert!(
        next["version"].as_u64() > first["version"].as_u64(),
        "{next}"
    );
    let after = listed(&mut client).await;
    assert_eq!(after["digest"], next["digest"]);
    assert_eq!(after["drafter"]["sha256"], sha256.as_str());
    assert_eq!(after["files"], before["files"]);
    assert_eq!(after["cache"], before["cache"]);
    assert_eq!(after["drafter"]["room"], before["drafter"]["room"]);
    assert!(
        site.store_root
            .join("bundles")
            .join(first["digest"].as_str().unwrap())
            .is_dir()
    );
    let pulls = events_named(&site, &running.log, "model_pulled");
    assert_eq!(pulls.len(), 2, "{pulls:?}");
    assert!(pulls[0]["fields"]["drafter_sha256"].is_null());
    assert_eq!(pulls[1]["fields"]["drafter_sha256"], sha256.as_str());

    // The version before is still loaded, so it cannot be removed.
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let first_bundle = format!("/v1/bundles/{}", first["digest"].as_str().unwrap());
    let (status, body) = engineer.request("DELETE", &first_bundle, None).await;
    assert_eq!(status, 409, "{body}");
    let unload = Some(json!({ "model": NAME }));
    let (status, body) = engineer.request("POST", "/v1/models/unload", unload).await;
    assert_eq!(status, 200, "{body}");
    answer(&mut product, "Say hello.", 8).await;
    let status = loaded_status(&mut product).await;
    assert_eq!(status["drafter"]["state"], "loaded", "{status}");

    // Nor is anything made of it: the result would replace what is served.
    let refused = client.import_drafter(&addition).await.unwrap_err();
    assert!(refused.to_string().contains("newer version"), "{refused}");
    let mut client = connect_engineer(&site).await;
    assert_eq!(listed(&mut client).await["digest"], after["digest"]);

    // The bundle that answers now has its drafter.
    let again = CompanionImport {
        bundle: after["digest"].as_str().unwrap().to_string(),
        ..addition
    };
    let refused = client.import_drafter(&again).await.unwrap_err().to_string();
    assert!(refused.contains("has a drafter already"), "{refused}");
    running.stop().await;
}

/// A drafter that is not the named file, for another model or from someone
/// who imports nothing, changes nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_that_was_not_named_is_not_stored() {
    let site = site_with(|_| {});
    let running = Running::start(config(&site)).await;
    let mut client = connect_engineer(&site).await;
    let sha256 = digest_of(&site.model_path);
    let other = "f".repeat(64);
    for source in [pulled(&sha256, Some(&other)), pulled(&sha256, None)] {
        let drafter = Some(site.model_path.clone());
        let mut client = connect_engineer(&site).await;
        import(&mut client, &site.model_path, drafter, source)
            .await
            .unwrap_err();
    }
    import(&mut client, &site.model_path, None, pulled(&sha256, None))
        .await
        .unwrap();
    let before = listed(&mut client).await;

    for (source, reason) in [
        (
            pulled(&sha256, Some(&other)),
            "the pulled drafter's SHA-256",
        ),
        (pulled(&other, Some(&sha256)), "the pulled model's SHA-256"),
        (pulled(&sha256, None), "does not name"),
    ] {
        let refused = connect_engineer(&site)
            .await
            .import_drafter(&CompanionImport {
                bundle: before["digest"].as_str().unwrap().to_string(),
                file: site.model_path.clone(),
                source,
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(refused.contains(reason), "{refused}");
    }
    assert_eq!(listed(&mut client).await["digest"], before["digest"]);
    let staged = std::fs::read_dir(site.store_root.join("imports")).unwrap();
    assert_eq!(staged.count(), 0);

    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, _, _) = operator
        .raw_bytes("POST", "/v1/models/import/drafter", &[], Vec::new())
        .await;
    assert_eq!(status, 403);
    running.stop().await;
}

/// DRM-46: what a pull reads to learn that the site would load no drafter,
/// and the reason the load then gives for one that is there.
#[tokio::test(flavor = "multi_thread")]
async fn a_site_that_loads_no_drafter_says_so_before_and_after() {
    type Change = fn(&mut ServeSettings);
    let cases: [(Change, bool, &str); 3] = [
        (|serve| serve.draft_tokens = 0, false, "drafting_is_off"),
        (
            |serve| serve.cache_precision = CachePrecisionSetting::EightBit,
            false,
            "eight_bit_cells",
        ),
        (|_| {}, true, "worker_processes"),
    ];
    for (change, in_worker, reason) in cases {
        let site = site_with(change);
        let mut config = config(&site);
        config.worker = in_worker.then(|| WorkerConfig {
            executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
            cgroup_directory: None,
        });
        let running = Running::start(config).await;
        let mut client = connect_engineer(&site).await;
        let sha256 = digest_of(&site.model_path);
        let drafter = Some(site.model_path.clone());
        import(
            &mut client,
            &site.model_path,
            drafter,
            pulled(&sha256, Some(&sha256)),
        )
        .await
        .unwrap();

        let status = client.status().await.unwrap();
        assert_eq!(status["runs_models_in_workers"], in_worker, "{status}");
        assert!(status["store_free_bytes"].as_u64().unwrap() > 0);
        let settings: anet_serve::fit::LoadSettings =
            serde_json::from_value(status["load"].clone()).unwrap();
        let room = serde_json::from_value(listed(&mut client).await["drafter"]["room"].clone());
        let ruled_out = settings.rules_out_a_drafter(&room.unwrap());
        assert_eq!(ruled_out.is_some(), !in_worker, "{reason}: {ruled_out:?}");

        let mut product = running.connect().await;
        answer(&mut product, "Say hello.", 4).await;
        let status = loaded_status(&mut product).await;
        assert_eq!(status["drafter"]["state"], "left_out", "{reason}: {status}");
        assert_eq!(status["drafter"]["reason"], reason, "{status}");
        running.stop().await;
    }
}

/// DRM-26: two callers chat with one model, and each reads how the sources
/// stand with its own chats.
#[tokio::test(flavor = "multi_thread")]
async fn each_caller_is_told_of_its_own_drafting() {
    let site = site_with(|_| {});
    let running = Running::start(config(&site)).await;
    let mut client = connect_engineer(&site).await;
    let sha256 = digest_of(&site.model_path);
    let drafter = Some(site.model_path.clone());
    import(
        &mut client,
        &site.model_path,
        drafter,
        pulled(&sha256, Some(&sha256)),
    )
    .await
    .unwrap();

    let mut product = running.connect().await;
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let prompt = "Count from one to sixty in words, one number on each line.";
    answer(&mut product, prompt, 128).await;
    let of_the_product = loaded_status(&mut product).await;
    assert!(
        of_the_product["drafting"]["your_chats"].is_object(),
        "{of_the_product}"
    );
    let of_the_operator = loaded_status(&mut operator).await;
    assert!(
        of_the_operator["drafting"]["your_chats"].is_null(),
        "{of_the_operator}"
    );
    answer(&mut operator, prompt, 128).await;
    let of_the_operator = loaded_status(&mut operator).await;
    assert!(
        of_the_operator["drafting"]["your_chats"].is_object(),
        "{of_the_operator}"
    );
    let drafted = |status: &Value| status["drafting"]["drafted_tokens"].as_u64().unwrap();
    assert!(drafted(&of_the_operator) >= drafted(&of_the_product));
    assert!(drafted(&of_the_operator) > 0, "{of_the_operator}");
    running.stop().await;
}
