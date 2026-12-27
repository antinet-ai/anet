//! The metrics page over the service on signed models (specs/0150): a
//! caller the site's rules keep from `ReadModels` refused and recorded,
//! embeddings and rerank tokens counted by model, the gauges as
//! `/v1/status` shows them, every load and unload counted with its outcome
//! or reason, and the build's labels. Needs `TEST_MODEL` (the chat model
//! the fixture imports), `ANET_TEST_EMBEDDING_MODEL` (an embedding model's
//! GGUF file) and `ANET_TEST_RERANK_MODEL` (a reranker's GGUF file).

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as CHAT_MODEL, SignedModelSite as Site};
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole, ServeSettings};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use serde_json::json;

const EMBEDDING_MODEL: &str = "metrics-embedding";
const RERANK_MODEL: &str = "metrics-reranker";
const RULE_KEEPING_OBSERVERS_FROM_MODELS: &str = "observers-read-no-models";

/// Signs the GGUF file `variable` names under `name` and `role` with the
/// vendor's keys and imports it.
fn import_model(site: &Site, variable: &str, name: &str, role: ModelRole) {
    let model = std::path::PathBuf::from(
        std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to a GGUF file")),
    )
    .canonicalize()
    .unwrap();
    let entry = format!("{name}.gguf");
    let source = site_directory(site, &format!("{name}-source"));
    std::fs::hard_link(&model, source.join(&entry))
        .or_else(|_| std::fs::copy(&model, source.join(&entry)).map(|_| ()))
        .unwrap();
    import_bundle(
        site,
        &source,
        &BundleSpec {
            role,
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
    );
}

/// The site with the chat model, an embedding model and a reranker, whose
/// rules keep observers from `ReadModels`.
fn site_with_three_models(change: impl FnOnce(&mut ServeSettings)) -> Site {
    let site = Site::prepare(|fixture| {
        let rule = format!(
            r#"@id("{RULE_KEEPING_OBSERVERS_FROM_MODELS}")
            forbid(principal in Role::"Observer", action == Action::"ReadModels", resource is Engine);"#
        );
        fixture
            .control
            .set_site_policies(&fixture.security_admin, &rule)
            .unwrap();
        let mut settings = fixture.control.settings();
        // These budgets are larger than a small machine's memory, and a
        // context that followed them would fill it.
        settings.serve.exact_limits = true;
        change(&mut settings.serve);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    import_model(
        &site,
        "ANET_TEST_EMBEDDING_MODEL",
        EMBEDDING_MODEL,
        ModelRole::embedding(),
    );
    import_model(
        &site,
        "ANET_TEST_RERANK_MODEL",
        RERANK_MODEL,
        ModelRole::reranking(),
    );
    site
}

async fn page(client: &mut Connection) -> String {
    let (status, content_type, body) = client.raw("GET", "/metrics", None).await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    assert_eq!(content_type, anet_serve::metrics::CONTENT_TYPE);
    String::from_utf8(body.to_vec()).unwrap()
}

/// The value of the one sample whose name and labels are `series`.
fn sample(page: &str, series: &str) -> Option<u64> {
    page.lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| {
            let (name, value) = line.rsplit_once(' ')?;
            (name == series).then(|| value.parse().unwrap())
        })
}

fn loads(page: &str, model: &str, outcome: &str) -> Option<u64> {
    sample(
        page,
        &format!("anet_model_loads_total{{model=\"{model}\",outcome=\"{outcome}\"}}"),
    )
}

fn unloads(page: &str, model: &str, reason: &str) -> Option<u64> {
    sample(
        page,
        &format!("anet_model_unloads_total{{model=\"{model}\",reason=\"{reason}\"}}"),
    )
}

fn prompt_tokens(page: &str, model: &str) -> Option<u64> {
    sample(
        page,
        &format!("anet_prompt_tokens_total{{model=\"{model}\"}}"),
    )
}

async fn load(client: &mut Connection, path: &str, model: &str) {
    let (status, body) = client
        .request("POST", path, Some(json!({ "model": model })))
        .await;
    assert_eq!(status, 200, "{path} {model}: {body}");
}

/// MET-2, MET-4, MET-5, MET-6, MET-7. The site keeps one model loaded at a
/// time, so each model a request reaches unloads the idle one before it.
#[tokio::test(flavor = "multi_thread")]
async fn the_metrics_page_on_signed_models() {
    let site = site_with_three_models(|serve| serve.max_loaded_models = 1);
    let running = Running::start(config(&site, 16 << 30)).await;

    // MET-2: an observer the site's rules keep from `ReadModels` is refused,
    // and the refusal is in the security log.
    let mut observer = running.connect().await;
    observer.login("observer").await;
    let (status, body) = observer.request("GET", "/metrics", None).await;
    assert_eq!(status, 403, "{body}");
    let refusals = events_named(&site, &running.log, "access_refused");
    assert!(
        refusals.iter().any(|event| {
            event["fields"]["action"] == "ReadModels"
                && event["fields"]["resource"] == "Engine::\"site\""
                && event["fields"]["policies"]
                    == format!("site-{RULE_KEEPING_OBSERVERS_FROM_MODELS}")
        }),
        "{refusals:?}"
    );

    let mut client = running.connect().await;
    load(&mut client, "/v1/models/load", CHAT_MODEL).await;

    // MET-4: embeddings and rerank tokens, each as the answer's usage says.
    let (status, embedded) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(json!({ "model": EMBEDDING_MODEL, "input": ["valve seat wear", "pump"] })),
        )
        .await;
    assert_eq!(status, 200, "{embedded}");
    let embedded_tokens = embedded["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(embedded_tokens > 0, "{embedded}");
    let (status, ranked) = client
        .request(
            "POST",
            "/v1/rerank",
            Some(json!({
                "model": RERANK_MODEL,
                "query": "boiler feed pump",
                "documents": ["night shift rota", "the pump that feeds the boiler"]
            })),
        )
        .await;
    assert_eq!(status, 200, "{ranked}");
    let ranked_tokens = ranked["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(ranked_tokens > 0, "{ranked}");

    // MET-5: the gauges are what `/v1/status` shows.
    let (status, service) = client.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{service}");
    let shown = page(&mut client).await;
    let loaded = service["loaded"].as_array().unwrap();
    assert_eq!(loaded.len(), 1, "{service}");
    assert_eq!(loaded[0]["name"], RERANK_MODEL, "{service}");
    assert_eq!(
        sample(
            &shown,
            &format!("anet_model_loaded{{model=\"{RERANK_MODEL}\"}}")
        ),
        Some(1),
        "{shown}"
    );
    assert_eq!(
        sample(
            &shown,
            &format!("anet_requests_in_flight{{model=\"{RERANK_MODEL}\"}}")
        ),
        loaded[0]["in_flight"].as_u64(),
        "{shown}"
    );
    for (gauge, field) in [
        ("anet_memory_budget_bytes", "budget_bytes"),
        ("anet_memory_reserved_bytes", "reserved_bytes"),
        ("anet_threads", "threads"),
        ("anet_requests_waiting", "waiting"),
    ] {
        assert_eq!(sample(&shown, gauge), service[field].as_u64(), "{gauge}");
    }
    let uptime_shown = sample(&shown, "anet_uptime_seconds").unwrap();
    let uptime_status = service["uptime_seconds"].as_u64().unwrap();
    assert!(
        (uptime_status..=uptime_status + 5).contains(&uptime_shown),
        "{uptime_status} then {uptime_shown}"
    );
    for model in [CHAT_MODEL, EMBEDDING_MODEL] {
        assert!(
            !shown.contains(&format!("anet_model_loaded{{model=\"{model}\"}}")),
            "{shown}"
        );
    }

    // MET-7: the build's version and the site's profile.
    assert_eq!(
        sample(
            &shown,
            &format!(
                "anet_build_info{{version=\"{}\",profile=\"enterprise\"}}",
                env!("CARGO_PKG_VERSION")
            )
        ),
        Some(1),
        "{shown}"
    );

    let (status, body) = client
        .request(
            "POST",
            "/v1/models/unload",
            Some(json!({ "model": RERANK_MODEL })),
        )
        .await;
    assert_eq!(status, 200, "{body}");

    // MET-6: a load with no room is refused and counted. A streamed answer
    // keeps the chat model in flight, so the one loaded model is not idle
    // and the embedding model has no room.
    let mut streaming = running.connect().await;
    let answer = streaming
        .open_request(
            "POST",
            "/v1/chat/completions",
            Some(json!({
                "model": CHAT_MODEL,
                "messages": [{ "role": "user", "content": "Write the numbers from 1 to 400, one per line." }],
                "max_tokens": 1024,
                "stream": true
            })),
        )
        .await;
    assert_eq!(answer.status().as_u16(), 200);
    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(json!({ "model": EMBEDDING_MODEL, "input": "pump" })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "no_idle_model", "{body}");
    drop(answer);
    drop(streaming);

    let shown = page(&mut client).await;
    assert_eq!(loads(&shown, CHAT_MODEL, "loaded"), Some(2), "{shown}");
    assert_eq!(loads(&shown, EMBEDDING_MODEL, "loaded"), Some(1), "{shown}");
    assert_eq!(
        loads(&shown, EMBEDDING_MODEL, "refused"),
        Some(1),
        "{shown}"
    );
    assert_eq!(loads(&shown, RERANK_MODEL, "loaded"), Some(1), "{shown}");
    assert_eq!(loads(&shown, CHAT_MODEL, "refused"), None, "{shown}");
    assert_eq!(unloads(&shown, CHAT_MODEL, "making_room"), Some(1));
    assert_eq!(unloads(&shown, EMBEDDING_MODEL, "making_room"), Some(1));
    assert_eq!(unloads(&shown, RERANK_MODEL, "requested"), Some(1));
    let unloads_recorded = events_named(&site, &running.log, "model_unloaded");
    assert_eq!(unloads_recorded.len(), 3, "{unloads_recorded:?}");

    // MET-4: the refused request added nothing to the tokens counted.
    assert_eq!(
        prompt_tokens(&shown, EMBEDDING_MODEL),
        Some(embedded_tokens)
    );
    assert_eq!(prompt_tokens(&shown, RERANK_MODEL), Some(ranked_tokens));
    assert_eq!(
        sample(
            &shown,
            "anet_requests_total{route=\"/v1/embeddings\",status=\"503\"}"
        ),
        Some(1),
        "{shown}"
    );
    assert_eq!(
        sample(
            &shown,
            "anet_requests_total{route=\"/metrics\",status=\"403\"}"
        ),
        Some(1),
        "{shown}"
    );
    running.stop().await;
}

/// specs/0162 MST-1: at a new site's settings, the models an application
/// that searches documents uses stay loaded together.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_site_keeps_three_models_loaded() {
    let site = site_with_three_models(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    for model in [EMBEDDING_MODEL, RERANK_MODEL, CHAT_MODEL] {
        load(&mut client, "/v1/models/load", model).await;
    }
    let (status, body) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{body}");
    let loaded = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|model| model["loaded"] == true)
        .count();
    assert_eq!(loaded, 3, "{body}");
    drop(client);
    running.stop().await;
}

/// Which models are loaded at `budget`, and the bytes they hold of it, once
/// `models` were loaded in turn.
async fn state_after_loading(site: &Site, budget: u64, models: &[&str]) -> (Vec<String>, u64) {
    let running = Running::start(config(site, budget)).await;
    let mut client = running.connect().await;
    for model in models {
        load(&mut client, "/v1/models/load", model).await;
    }
    let (status, state) = client.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    let (status, listed) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{listed}");
    drop(client);
    running.stop().await;
    let loaded = listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|model| model["loaded"] == true)
        .map(|model| model["id"].as_str().unwrap().to_string())
        .collect();
    (loaded, state["reserved_bytes"].as_u64().unwrap())
}

/// specs/0162 MST-2: a model whose weights fit beside an idle one, but not
/// together with its context, makes room as well.
#[tokio::test(flavor = "multi_thread")]
async fn room_is_made_for_the_context_and_not_only_for_the_weights() {
    let site = site_with_three_models(|serve| serve.prefix_store_megabytes = Some(16));
    let models = [RERANK_MODEL, CHAT_MODEL];
    let (loaded, held_together) = state_after_loading(&site, 16 << 30, &models).await;
    assert_eq!(loaded.len(), 2, "{loaded:?}");
    let (loaded, _) = state_after_loading(&site, held_together, &models).await;
    assert_eq!(loaded.len(), 2, "{loaded:?}");
    let (loaded, _) = state_after_loading(&site, held_together - 1, &models).await;
    assert_eq!(loaded, [CHAT_MODEL]);
}
