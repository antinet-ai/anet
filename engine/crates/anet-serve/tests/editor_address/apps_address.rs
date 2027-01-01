//! What the address for local apps gives and what it keeps back (specs/0196,
//! LAM-6, LAM-9 to LAM-11).
#![cfg(any(target_os = "linux", target_os = "macos", windows))]

use crate::common::scripted_engine::{MODEL, ScriptedEngine, Written};
use crate::common::{Connection, Running};
use crate::site::{Editor, Site, free_port};
use anet_connections::HelperProgram;
use anet_serve::ConnectionsConfig;
use serde_json::{Value, json};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::sync::Arc;

const SETTINGS: &str = "/v1/settings";
const CONTEXT: u32 = 8192;
const FLAT: &str = "The deposit is 900.\n";

fn on(port: u16) -> Option<SocketAddrV4> {
    Some(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))
}

fn chat(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "What is the deposit?" }] })
}

fn no_helpers() -> ConnectionsConfig {
    let missing = HelperProgram {
        executable: "/no/helper".into(),
        arguments: Vec::new(),
    };
    ConnectionsConfig {
        database_reader: missing.clone(),
        document_reader: missing.clone(),
        program_keeper: missing,
        program_cap: None,
        site_files: Vec::new(),
    }
}

async fn asked_by_an_app(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    Editor::connect(port)
        .await
        .send(method, path, &[], body)
        .await
}

#[tokio::test(flavor = "multi_thread")]
async fn apps_get_the_models_and_nothing_else_of_the_owners() {
    let site = Site::personal();
    let port = free_port();
    let answers = vec![vec![Written::Text("900.")]];
    let running = site.start_with(on(port), answers).await;
    let mut owner = running.connect().await;
    let (status, settings) = owner.request("GET", SETTINGS, None).await;
    assert_eq!(status, 200, "{settings}");

    for (method, path, body) in [
        ("GET", SETTINGS, None),
        ("PUT", SETTINGS, Some(settings)),
        ("GET", "/v1/status", None),
        ("GET", "/v1/records", None),
        ("GET", "/v1/connections", None),
        ("GET", "/metrics", None),
        ("GET", "/v1/people", None),
        ("POST", "/v1/models/unload", Some(json!({ "model": MODEL }))),
        ("DELETE", "/v1/models/scripted", None),
        ("POST", "/v1/service/stop", None),
    ] {
        let (status, answer) = asked_by_an_app(port, method, path, body).await;
        assert_eq!(status, 403, "{method} {path}: {answer}");
        assert_eq!(
            answer["error"]["type"], "only_models_on_local_address",
            "{method} {path}: {answer}"
        );
    }
    let remove = Some(json!({ "model": MODEL }));
    let (status, answer) = asked_by_an_app(port, "DELETE", "/api/delete", remove).await;
    assert_eq!(status, 403, "{answer}");
    assert!(answer["error"].is_string(), "{answer}");

    let (status, answer) = asked_by_an_app(port, "GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{answer}");
    let (status, answer) =
        asked_by_an_app(port, "POST", "/v1/chat/completions", Some(chat(MODEL))).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["message"]["content"], "900.");
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_name_with_a_colon_is_the_stores_name_on_every_route_that_chats() {
    let site = Site::personal();
    let port = free_port();
    let answers = vec![vec![Written::Text("900.")]; 3];
    let running = site.start_with(on(port), answers).await;
    let named = format!("{MODEL}:latest");
    for (path, body) in [
        ("/v1/chat/completions", chat(&named)),
        ("/v1/messages", {
            let mut body = chat(&named);
            body["max_tokens"] = json!(16);
            body
        }),
        (
            "/v1/responses",
            json!({ "model": named, "input": "What is the deposit?" }),
        ),
    ] {
        let (status, answer) = asked_by_an_app(port, "POST", path, Some(body)).await;
        assert_eq!(status, 200, "{path}: {answer}");
    }
    running.stop().await;
}

async fn owners_status(running: &Running) -> Value {
    let (status, answer) = running
        .connect()
        .await
        .request("GET", "/v1/status", None)
        .await;
    assert_eq!(status, 200, "{answer}");
    answer
}

#[tokio::test(flavor = "multi_thread")]
async fn the_status_says_whether_apps_reach_this_service() {
    let site = Site::personal();
    let port = free_port();
    let address = format!("http://127.0.0.1:{port}");

    let other_program = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
    let running = site.start_with(on(port), Vec::new()).await;
    let apps = &owners_status(&running).await["apps"];
    assert_eq!(apps["address"], address, "{apps}");
    assert_eq!(apps["open"], false, "{apps}");
    running.stop().await;

    drop(other_program);
    let running = site.start_with(on(port), Vec::new()).await;
    let apps = &owners_status(&running).await["apps"];
    assert_eq!(apps["open"], true, "{apps}");
    assert_eq!(apps["read_connections"], false, "{apps}");
    running.stop().await;

    let running = site.start().await;
    assert_eq!(owners_status(&running).await["apps"], Value::Null);
    running.stop().await;
}

async fn let_apps_read(owner: &mut Connection, may_read: bool) {
    let (_, mut settings) = owner.request("GET", SETTINGS, None).await;
    settings["serve"]["apps_read_connections"] = json!(may_read);
    let (status, answer) = owner.request("PUT", SETTINGS, Some(settings)).await;
    assert_eq!(status, 200, "{answer}");
}

#[tokio::test(flavor = "multi_thread")]
async fn apps_read_what_is_connected_only_once_the_owner_says_so() {
    let site = Site::personal();
    let port = free_port();
    let engine = ScriptedEngine::new(Some(true), CONTEXT, Vec::new());
    let service = site
        .service_on(Arc::clone(&engine), on(port))
        .with_connections(no_helpers())
        .unwrap();
    let running = site.run(service).await;
    let place = anet_test_support::private_temp_dir();
    std::fs::write(place.path().join("flat.txt"), FLAT).unwrap();
    let mut owner = running.connect().await;
    let wanted = json!({ "path": place.path() });
    let (status, answer) = owner
        .request("PUT", "/v1/connections/notes", Some(wanted))
        .await;
    assert_eq!(status, 200, "{answer}");

    let reads_and_answers = || {
        vec![
            vec![Written::Call("notes_read", json!({ "file": "flat.txt" }))],
            vec![Written::Text("900.")],
        ]
    };
    let answers_only = || vec![vec![Written::Text("I do not know.")]];
    let question = || Some(chat(MODEL));
    const CHAT: &str = "/v1/chat/completions";

    engine.answer_with(reads_and_answers());
    let (status, answer) = owner.request("POST", CHAT, question()).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["evidence"][0]["connection"], "notes", "{answer}");

    for may_read in [false, true, false] {
        let_apps_read(&mut owner, may_read).await;
        engine.answer_with(if may_read {
            reads_and_answers()
        } else {
            answers_only()
        });
        let (status, answer) = asked_by_an_app(port, "POST", CHAT, question()).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["evidence"].is_array(), may_read, "{answer}");
        let offered: Vec<bool> = engine
            .prompts()
            .iter()
            .map(|prompt| prompt.tools.is_some())
            .collect();
        assert_eq!(offered.contains(&true), may_read, "{offered:?}");
    }
    running.stop().await;
}
