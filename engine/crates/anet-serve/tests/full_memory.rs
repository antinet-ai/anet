//! A site whose memory a loaded model fills (specs/0191, MSR-9): a second
//! model is listed without figures and may still be pulled, its load makes
//! room for the measurement as for itself, and nothing else unloads a model.
//! The measuring process is this program itself, started again, so it has a
//! `main` of its own. Needs `TEST_MODEL` and `ANET_TEST_EMBEDDING_MODEL`.

mod common;

use anet_client::{Client, ConnectOptions, FileHeader, ModelImport, ModelQuestion};
use anet_serve::MeasuringProgram;
use anet_serve::measuring::{MEASURE_COMMAND, run_measuring_process};
use anet_test_support::{PERSON_PASSWORD, SIGNED_MODEL_NAME, SignedModelSite as Site};
use common::{Connection, Running};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const EMBEDDING_MODEL: &str = "bge-small";
const LEFT_BYTES: u64 = 40 << 20;
const LEAST_TO_MEASURE_IN: u64 = 128 << 20;

fn main() -> ExitCode {
    if std::env::args().any(|argument| argument == MEASURE_COMMAND) {
        return run_measuring_process();
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(a_full_memory_costs_a_figure_and_no_model());
    println!("test result: ok. 1 passed");
    ExitCode::SUCCESS
}

/// Without anything that a load would take or give back later.
fn site() -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.exact_limits = true;
        settings.serve.prefix_store_megabytes = Some(0);
        settings.serve.draft_tokens = 0;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

async fn start(site: &Site, budget_bytes: u64) -> Running {
    let mut config = common::config(site, budget_bytes);
    config.measuring = Some(MeasuringProgram::this_one().unwrap());
    Running::start(config).await
}

async fn listed(person: &mut Connection, model: &str) -> Value {
    let (status, listed) = person.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{listed}");
    listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|listed| listed["id"] == model)
        .unwrap_or_else(|| panic!("{model} is listed in {listed}"))
        .clone()
}

async fn load(person: &mut Connection, model: &str) {
    let body = json!({ "model": model });
    let (status, answer) = person.request("POST", "/v1/models/load", Some(body)).await;
    assert_eq!(status, 200, "{answer}");
}

async fn reserved_bytes(person: &mut Connection) -> u64 {
    let (status, state) = person.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    state["reserved_bytes"].as_u64().unwrap()
}

fn embedding_model() -> PathBuf {
    PathBuf::from(
        std::env::var_os("ANET_TEST_EMBEDDING_MODEL")
            .expect("ANET_TEST_EMBEDDING_MODEL names an embedding model"),
    )
}

async fn engineer(site: &Site) -> Client {
    let options = ConnectOptions {
        socket: Some(site.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut client = Client::connect(&options).await.unwrap();
    client.login("engineer", PERSON_PASSWORD).await.unwrap();
    client
}

async fn store_the_embedding_model(site: &Site) {
    engineer(site)
        .await
        .import_model(&ModelImport {
            model: embedding_model(),
            parts: Vec::new(),
            name: EMBEDDING_MODEL.to_string(),
            version: None,
            role: Some("embedding".to_string()),
            projector: None,
            drafter: None,
            for_board: false,
            ports: None,
            source: None,
        })
        .await
        .unwrap();
}

fn question() -> ModelQuestion {
    let header = anet_gguf::read(&embedding_model()).unwrap();
    let file = &header.files[0];
    ModelQuestion {
        name: "not-stored-yet".to_string(),
        files: vec![FileHeader {
            bytes: file.bytes().to_vec(),
            file_bytes: file.file_bytes(),
        }],
        ..ModelQuestion::default()
    }
}

async fn a_full_memory_costs_a_figure_and_no_model() {
    let site = site();
    let running = start(&site, 16 << 30).await;
    let mut person = running.connect().await;
    let chat = person.listed_with_figures(SIGNED_MODEL_NAME).await;
    load(&mut person, SIGNED_MODEL_NAME).await;
    let kept_bytes = reserved_bytes(&mut person).await;
    running.stop().await;

    let peak_bytes = chat["estimated_bytes"].as_u64().unwrap();
    println!("the chat model takes {peak_bytes} bytes and keeps {kept_bytes}");
    let budget_bytes = peak_bytes.max(kept_bytes) + LEFT_BYTES;
    assert!(budget_bytes - kept_bytes < LEAST_TO_MEASURE_IN);

    let running = start(&site, budget_bytes).await;
    let mut person = running.connect().await;
    load(&mut person, SIGNED_MODEL_NAME).await;
    store_the_embedding_model(&site).await;

    // A listing does not wait for room, and takes none.
    for _ in 0..3 {
        let started = Instant::now();
        let embedding = listed(&mut person, EMBEDDING_MODEL).await;
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(embedding["estimated_bytes"], Value::Null, "{embedding}");
        assert_eq!(embedding["family"], "bert");
    }
    let answer = engineer(&site).await.judge_model(&question()).await;
    let model = answer.unwrap()["model"].clone();
    assert_eq!(model["fits"], Value::Null, "{model}");
    assert!(
        model["reason"].as_str().unwrap().contains("no room"),
        "{model}"
    );
    assert_eq!(listed(&mut person, SIGNED_MODEL_NAME).await["loaded"], true);

    // Its own load makes the room, and the one queue goes on by itself.
    load(&mut person, EMBEDDING_MODEL).await;
    assert_eq!(
        listed(&mut person, SIGNED_MODEL_NAME).await["loaded"],
        false
    );
    let embedding = person.listed_with_figures(EMBEDDING_MODEL).await;
    assert_eq!(embedding["loaded"], true);
    assert!(reserved_bytes(&mut person).await < kept_bytes);
    running.stop().await;
}
