//! Text completions on the signed test model, in process and through the
//! worker (specs/0172). The model's vocabulary holds fill-in-the-middle
//! marks and its file does not say that it was trained with them, so the
//! site states it. Needs `TEST_MODEL`.

mod common;

use anet_serve::WorkerConfig;
use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use common::{Connection, Running, import_bundle, site_directory, sse_chunks};
use serde_json::{Value, json};
use std::path::PathBuf;

const MEMORY_BYTES: u64 = 16 << 30;
const COMPLETIONS: &str = "/v1/completions";
const GENERATE: &str = "/api/generate";
const FORMAT: &str = "qwen-coder";
const BEFORE: &str = "/* Adds two numbers and returns their sum to the caller. */\n\
    int add(int first, int second) {\n    int sum = first + second;\n    ";
const AFTER: &str = "\n}\n\nint main(void) {\n    return add(1, 2);\n}\n";
/// The most that a warm completion reads beside the typed text and the
/// suffix (FIM-35).
const WARM_EXTRA_TOKENS: u64 = 16;

fn worker_or_not(in_a_worker: bool) -> Option<WorkerConfig> {
    in_a_worker.then(|| WorkerConfig {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-worker")),
        cgroup_directory: None,
    })
}

async fn started(site: &Site, in_a_worker: bool) -> Running {
    let mut config = common::config(site, MEMORY_BYTES);
    config.worker = worker_or_not(in_a_worker);
    Running::start(config).await
}

fn site_that_states_the_format() -> Site {
    Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings
            .serve
            .infill_formats
            .insert(MODEL_NAME.to_string(), FORMAT.to_string());
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    })
}

async fn completed(client: &mut Connection, body: Value) -> Value {
    let (status, answer) = client.request("POST", COMPLETIONS, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    answer
}

fn text(answer: &Value) -> &str {
    answer["choices"][0]["text"].as_str().unwrap()
}

fn prompt_tokens(answer: &Value) -> (u64, u64) {
    let usage = &answer["usage"];
    (
        usage["prompt_tokens"].as_u64().unwrap(),
        usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap(),
    )
}

/// FIM-1, FIM-2, FIM-6, FIM-13 and FIM-14: the two routes, whole and
/// streamed, and a suffix sent apart or written with the marks, give one
/// answer.
#[tokio::test]
async fn every_way_to_ask_gives_the_same_completion() {
    let site = site_that_states_the_format();
    for in_a_worker in [false, true] {
        let running = started(&site, in_a_worker).await;
        let mut client = running.connect().await;
        let apart =
            json!({ "model": MODEL_NAME, "prompt": BEFORE, "suffix": AFTER, "max_tokens": 24 });
        let whole = completed(&mut client, apart.clone()).await;
        let written = text(&whole).to_string();
        assert!(!written.is_empty(), "{whole}");
        assert!(!written.contains("<|"), "{whole}");

        let marked = format!("<|fim_prefix|>{BEFORE}<|fim_suffix|>{AFTER}<|fim_middle|>");
        let raw = completed(
            &mut client,
            json!({ "model": MODEL_NAME, "prompt": marked, "max_tokens": 24 }),
        )
        .await;
        assert_eq!(text(&raw), written, "in a worker: {in_a_worker}");
        assert_eq!(prompt_tokens(&raw).0, prompt_tokens(&whole).0);

        let mut streaming = apart;
        streaming["stream"] = json!(true);
        let (status, _, bytes) = client.raw("POST", COMPLETIONS, Some(streaming)).await;
        assert_eq!(status, 200);
        let streamed: String = sse_chunks(std::str::from_utf8(&bytes).unwrap())
            .iter()
            .map(|event| event["choices"][0]["text"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(streamed, written);

        for asked in [
            json!({ "prompt": BEFORE, "suffix": AFTER }),
            json!({ "prompt": marked, "raw": true }),
            json!({ "prompt": marked, "template": "{{ .Prompt }}" }),
        ] {
            let mut body = json!({
                "model": MODEL_NAME, "stream": false, "options": { "num_predict": 24 }
            });
            body.as_object_mut()
                .unwrap()
                .extend(asked.as_object().unwrap().clone());
            let (status, answer) = client.request("POST", GENERATE, Some(body)).await;
            assert_eq!(status, 200, "{answer}");
            assert_eq!(answer["response"], written.as_str());
        }
        running.stop().await;
    }
}

/// FIM-11, FIM-12, FIM-28 and FIM-35, over the routes: what was read for one
/// completion is not read again for the next.
#[tokio::test]
async fn a_warm_completion_reads_little_more_than_what_was_typed() {
    let site = site_that_states_the_format();
    for in_a_worker in [false, true] {
        let running = started(&site, in_a_worker).await;
        let mut client = running.connect().await;
        let (status, loaded) = client
            .request(
                "POST",
                GENERATE,
                Some(json!({ "model": MODEL_NAME, "stream": false })),
            )
            .await;
        assert_eq!((status, &loaded["done_reason"]), (200, &json!("load")));

        let before = BEFORE.repeat(4);
        let asking = |typed: &str, max_tokens: u32| {
            json!({
                "model": MODEL_NAME, "prompt": format!("{before}{typed}"),
                "suffix": AFTER, "max_tokens": max_tokens
            })
        };
        let first = completed(&mut client, asking("", 0)).await;
        assert_eq!(text(&first), "");
        assert_eq!(first["choices"][0]["finish_reason"], "length");
        let (first_tokens, cached) = prompt_tokens(&first);
        assert_eq!(cached, 0);

        let warm = completed(&mut client, asking("return", 8)).await;
        let (warm_tokens, cached) = prompt_tokens(&warm);
        let suffix_tokens = {
            let suffix = json!({ "model": MODEL_NAME, "prompt": AFTER, "max_tokens": 0 });
            prompt_tokens(&completed(&mut client, suffix).await).0
        };
        let typed = warm_tokens.saturating_sub(first_tokens);
        assert!(
            warm_tokens - cached <= typed + suffix_tokens + WARM_EXTRA_TOKENS,
            "in a worker: {in_a_worker}, read {} of {warm_tokens} tokens",
            warm_tokens - cached
        );
        running.stop().await;
    }
}

/// FIM-20 and FIM-21, with the real file's marks.
#[tokio::test]
async fn a_format_nobody_states_is_not_guessed() {
    let site = Site::prepare(|_| {});
    let running = started(&site, false).await;
    let mut client = running.connect().await;
    let body = json!({ "model": MODEL_NAME, "prompt": BEFORE, "suffix": AFTER });
    let (status, refusal) = client.request("POST", COMPLETIONS, Some(body)).await;
    assert_eq!(status, 400, "{refusal}");
    assert_eq!(refusal["error"]["type"], "model_cannot_fill_in");

    client.login("configure-admin").await;
    let (_, mut settings) = client.request("GET", "/v1/settings", None).await;
    settings["serve"]["infill_formats"] = json!({ MODEL_NAME: "no-such-format" });
    let (status, refusal) = client
        .request("PUT", "/v1/settings", Some(settings.clone()))
        .await;
    assert_eq!(status, 400, "{refusal}");
    let message = refusal["error"]["message"].as_str().unwrap();
    assert!(message.contains(FORMAT), "{message}");

    settings["serve"]["infill_formats"] = json!({ MODEL_NAME: FORMAT });
    let (status, answer) = client.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{answer}");
    let (_, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(
        models["data"][0]["text_completion"]["infill_format"], FORMAT,
        "{models}"
    );
    running.stop().await;
}

/// FIM-18: the figures are in the refusal, and nothing is cut.
#[tokio::test]
async fn a_prompt_longer_than_the_context_is_refused_with_the_figures() {
    let site = Site::prepare(|_| {});
    for in_a_worker in [false, true] {
        let running = started(&site, in_a_worker).await;
        let mut client = running.connect().await;
        let (_, settings) = {
            client.login("configure-admin").await;
            client.request("GET", "/v1/settings", None).await
        };
        let context = settings["serve"]["context_tokens"].as_u64().unwrap();
        let mut client = running.connect().await;
        let prompt = "one two three ".repeat(context as usize);
        let body = json!({ "model": MODEL_NAME, "prompt": prompt });
        let (status, refusal) = client.request("POST", COMPLETIONS, Some(body)).await;
        assert_eq!(status, 400, "{refusal}");
        let message = refusal["error"]["message"].as_str().unwrap();
        assert!(message.contains(&context.to_string()), "{message}");
        running.stop().await;
    }
}

const WITHOUT_TEMPLATE: &str = "no-template";

/// The test model with the name of its chat template changed, so that its
/// file has none.
fn import_model_without_template(site: &Site) {
    const KEY: &[u8] = b"tokenizer.chat_template";
    let mut model = std::fs::read(std::env::var("TEST_MODEL").unwrap()).unwrap();
    let place = model
        .windows(KEY.len())
        .position(|bytes| bytes == KEY)
        .expect("the test model has a chat template");
    model[place + KEY.len() - 1] = b'X';
    let source = site_directory(site, "no-template-source");
    let entry = format!("{WITHOUT_TEMPLATE}.gguf");
    std::fs::write(source.join(&entry), model).unwrap();
    import_bundle(
        site,
        &source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 2,
            base_bundle: None,
            entry,
        },
    );
}

/// FIM-23 and FIM-24.
#[tokio::test]
async fn a_model_without_a_chat_template_completes_and_refuses_a_chat() {
    let site = Site::prepare(|_| {});
    import_model_without_template(&site);
    for in_a_worker in [false, true] {
        let running = started(&site, in_a_worker).await;
        let mut client = running.connect().await;
        let body = json!({
            "model": WITHOUT_TEMPLATE, "prompt": "The capital of France is", "max_tokens": 8
        });
        let answer = completed(&mut client, body).await;
        assert!(text(&answer).contains("Paris"), "{answer}");

        let chat = json!({
            "model": WITHOUT_TEMPLATE, "messages": [{ "role": "user", "content": "Hello" }]
        });
        let (status, refusal) = client
            .request("POST", "/v1/chat/completions", Some(chat))
            .await;
        assert_eq!(status, 400, "{refusal}");
        assert_eq!(refusal["error"]["type"], "no_chat_template");

        let (_, models) = client.request("GET", "/v1/models", None).await;
        let listed = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == WITHOUT_TEMPLATE)
            .unwrap();
        assert_eq!(listed["text_completion"]["completion_only"], true);
        running.stop().await;
    }
}
