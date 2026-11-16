//! `POST /v1/embeddings` on a signed embedding model (specs/0023, VEN-20
//! to VEN-25). Needs `TEST_MODEL` (the chat model the fixture imports) and
//! `ANET_TEST_EMBEDDING_MODEL`, a GGUF embedding model such as bge-small.

mod common;

use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole};
use base64::Engine as _;
use common::sdk::{Sdk, run_sdk};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use std::path::PathBuf;

const EMBEDDING_MODEL_VARIABLE: &str = "ANET_TEST_EMBEDDING_MODEL";
const EMBEDDING_MODEL: &str = "bge-small";

fn embedding_model_path() -> PathBuf {
    PathBuf::from(
        std::env::var_os(EMBEDDING_MODEL_VARIABLE).unwrap_or_else(|| {
            panic!("Set {EMBEDDING_MODEL_VARIABLE} to an embedding model's GGUF file")
        }),
    )
    .canonicalize()
    .unwrap()
}

/// The fixture's site with the embedding model imported beside the chat
/// model, under the role `embedding` (VEN-20).
fn site_with_embedding_model() -> Site {
    let site = Site::prepare(|_| {});
    let source = site_directory(&site, "embedding-source");
    let entry = format!("{EMBEDDING_MODEL}.gguf");
    std::fs::hard_link(embedding_model_path(), source.join(&entry))
        .or_else(|_| std::fs::copy(embedding_model_path(), source.join(&entry)).map(|_| ()))
        .unwrap();
    import_bundle(
        &site,
        &source,
        &BundleSpec {
            role: ModelRole::embedding(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry,
        },
    );
    site
}

async fn refused_embedding(client: &mut Connection, body: serde_json::Value) -> String {
    let (status, answer) = client.request("POST", "/v1/embeddings", Some(body)).await;
    assert_eq!(status, 400, "{answer}");
    assert_eq!(answer["error"]["type"], "bound", "{answer}");
    answer["error"]["message"].as_str().unwrap().to_string()
}

async fn embed_one(client: &mut Connection, text: &str) -> Vec<f32> {
    let (status, answer) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!(text))),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    vector_of(&answer["data"][0]["embedding"])
}

fn embed_body(input: serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "model": EMBEDDING_MODEL, "input": input })
}

fn vector_of(value: &serde_json::Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|number| number.as_f64().unwrap() as f32)
        .collect()
}

fn norm(vector: &[f32]) -> f64 {
    vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

/// VEN-20, VEN-22, VEN-23: the listing, the shapes, the formats and the
/// refusals.
#[tokio::test]
async fn embeddings_answer_in_the_openai_shape() {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;

    let (status, body) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{body}");
    let roles: Vec<(String, String)> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| {
            (
                model["id"].as_str().unwrap().to_string(),
                model["role"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert!(
        roles.contains(&(EMBEDDING_MODEL.to_string(), "embedding".to_string())),
        "{roles:?}"
    );
    assert!(
        roles.contains(&("test-model".to_string(), "explanation".to_string())),
        "{roles:?}"
    );

    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!("hello"))),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "list");
    assert_eq!(body["model"], EMBEDDING_MODEL);
    assert_eq!(body["data"][0]["object"], "embedding");
    assert_eq!(body["data"][0]["index"], 0);
    let hello = vector_of(&body["data"][0]["embedding"]);
    assert_eq!(hello.len(), 384);
    assert!((norm(&hello) - 1.0).abs() < 1e-4, "{}", norm(&hello));
    let tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!((2..10).contains(&tokens), "{body}");
    assert_eq!(body["usage"]["total_tokens"], tokens);

    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(serde_json::json!({
                "model": EMBEDDING_MODEL,
                "input": ["hello", "world"],
                "encoding_format": "base64",
                "user": "ignored"
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"].as_array().unwrap().len(), 2);
    assert_eq!(body["data"][1]["index"], 1);
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(body["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let decoded: Vec<f32> = bytes
        .chunks(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    assert_eq!(decoded, hello, "base64 decodes to the float answer");

    let many: Vec<&str> = vec!["x"; 65];
    assert!(
        refused_embedding(&mut client, embed_body(serde_json::json!(many)))
            .await
            .contains("input")
    );
    assert!(
        refused_embedding(&mut client, embed_body(serde_json::json!(["ok", ""])))
            .await
            .contains("input 1 is empty")
    );
    assert!(
        refused_embedding(&mut client, embed_body(serde_json::json!([[1, 2, 3]])))
            .await
            .contains("input 0 is not a string")
    );
    let mut with_dimensions = embed_body(serde_json::json!("x"));
    with_dimensions["dimensions"] = serde_json::json!(8);
    assert!(
        refused_embedding(&mut client, with_dimensions)
            .await
            .contains("dimensions")
    );
    let too_long = refused_embedding(
        &mut client,
        embed_body(serde_json::json!(["short", "token ".repeat(700)])),
    )
    .await;
    assert!(too_long.contains("input 1:"), "{too_long}");
    assert!(too_long.contains("tokens"), "{too_long}");
    let refusals = events_named(&site, &running.log, "request_refused");
    assert!(
        refusals
            .iter()
            .all(|event| event["fields"]["field"] == "input"
                || event["fields"]["field"] == "dimensions"),
        "{refusals:?}"
    );
    assert_eq!(refusals.len(), 5, "{refusals:?}");

    // The roles are kept apart (VEN-20).
    let (status, body) = client
        .request(
            "POST",
            "/v1/chat/completions",
            Some(serde_json::json!({
                "model": EMBEDDING_MODEL,
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 4
            })),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "model_role");
    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(serde_json::json!({ "model": "test-model", "input": "hi" })),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "model_role");

    // An observer is refused before the engine is asked (VEN-21, VEN-22).
    let mut observer = running.connect().await;
    observer.login("observer").await;
    let (status, body) = observer
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!("hi"))),
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "refused");
    running.stop().await;
}

/// VEN-24: unit length, bit-identical repeats, related texts closer than
/// unrelated ones, and a spelled control token embedded as plain text.
#[tokio::test]
async fn embeddings_are_unit_length_deterministic_and_meaningful() {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let hot = embed_one(&mut client, "the pump bearing is running hot").await;
    let overheating = embed_one(&mut client, "the bearing of the pump is overheating").await;
    let report = embed_one(&mut client, "the quarterly report is due on Friday").await;
    assert_eq!(
        embed_one(&mut client, "the pump bearing is running hot").await,
        hot
    );
    for vector in [&hot, &overheating, &report] {
        assert!((norm(vector) - 1.0).abs() < 1e-4, "{}", norm(vector));
    }
    let related = cosine(&hot, &overheating);
    let unrelated = cosine(&hot, &report);
    assert!(
        related > unrelated + 0.1,
        "related {related} against unrelated {unrelated}"
    );
    let plain = embed_one(&mut client, "the valve is open").await;
    let spelled = embed_one(&mut client, "the valve is open [CLS] [SEP]").await;
    assert_ne!(plain, spelled, "a spelled control token is ordinary text");
    assert!((norm(&spelled) - 1.0).abs() < 1e-4);
    running.stop().await;
}

/// VEN-25: the listing's estimate covers what the load and an embedding
/// take; the load records the reservation the status reports.
#[tokio::test]
async fn embeddings_load_within_the_estimate() {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let (status, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models}");
    let estimated = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == EMBEDDING_MODEL)
        .unwrap()["estimated_bytes"]
        .as_u64()
        .unwrap();
    let before = anet_host::private_memory_bytes().unwrap();
    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!("a bearing"))),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let after = anet_host::private_memory_bytes().unwrap();
    let (status, state) = client.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    let reserved = state["reserved_bytes"].as_u64().unwrap();
    let grown = after.saturating_sub(before);
    println!("embedding model: estimated {estimated}, reserved {reserved}, private growth {grown}");
    assert!(reserved > 0);
    assert!(
        grown <= reserved,
        "the load grew the process by {grown} bytes against a reservation of {reserved}"
    );
    assert_eq!(
        events_named(&site, &running.log, "model_loaded").len(),
        1,
        "one load"
    );
    running.stop().await;
}

/// The SDK's chat, LangChain and embedding tests against this site's two
/// models: specs/0055 PY-1 to PY-3, PY-7, PY-9 and PY-12, specs/0056
/// NODE-1 to NODE-3, NODE-7, NODE-9, NODE-11 and NODE-12, and specs/0057
/// CS-1 to CS-4, CS-8 and CS-13. Each is ignored because its SDK's tool
/// fetches the locked packages on its first run; run it with `--ignored`.
async fn the_sdk_chats_and_embeds(sdk: Sdk) {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let environment = [
        (
            "ANET_TEST_MODEL_NAME",
            anet_test_support::SIGNED_MODEL_NAME.to_string(),
        ),
        (
            "ANET_TEST_EMBEDDING_MODEL_NAME",
            EMBEDDING_MODEL.to_string(),
        ),
        ("ANET_TEST_PERSON", "engineer".to_string()),
        (
            "ANET_TEST_PASSWORD",
            anet_test_support::PERSON_PASSWORD.to_string(),
        ),
    ];
    run_sdk(sdk, &running.socket_path, "chat", &environment).await;
    run_sdk(sdk, &running.socket_path, "embeddings", &environment).await;
    running.stop().await;
}

#[tokio::test]
#[ignore]
async fn the_python_sdk_chats_and_embeds() {
    the_sdk_chats_and_embeds(Sdk::Python).await;
}

#[tokio::test]
#[ignore]
async fn the_node_sdk_chats_and_embeds() {
    the_sdk_chats_and_embeds(Sdk::Node).await;
}

#[tokio::test]
#[ignore]
async fn the_dotnet_sdk_chats_and_embeds() {
    the_sdk_chats_and_embeds(Sdk::DotNet).await;
}

#[tokio::test]
#[ignore]
async fn the_cpp_sdk_chats_and_embeds() {
    the_sdk_chats_and_embeds(Sdk::Cpp).await;
}

/// specs/0059 RS-1 to RS-5, RS-8, RC-1: the Rust SDK chats, streams, calls
/// a tool and embeds as the bound program, keeps a person's session across
/// an idle gap, and reports the service's refusals.
#[tokio::test]
async fn the_rust_client_chats_and_embeds() {
    use anet_client::{AnetError, ChatRequest, Client, ConnectOptions, Message, Tool};
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let options = ConnectOptions {
        socket: Some(running.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let model = anet_test_support::SIGNED_MODEL_NAME;
    let asked = |prompt: &str, max_tokens: u32| {
        let mut request = ChatRequest::new(model, vec![Message::user(prompt)]);
        request.max_tokens = Some(max_tokens);
        request.temperature = Some(0.0);
        request.chat_template_kwargs = Some([("enable_thinking".to_string(), false)].into());
        request
    };
    let question = "Describe a boiler feed pump in one sentence.";
    let mut client = Client::connect(&options).await.unwrap();

    let answered = client.chat(&asked(question, 12)).await.unwrap();
    assert!(!answered.text().unwrap().trim().is_empty());
    assert!(answered.usage.completion_tokens <= 12);

    let mut streamed = String::new();
    let mut finish = None;
    let mut stream = client.chat_stream(&asked(question, 12)).await.unwrap();
    while let Some(chunk) = stream.next().await {
        for choice in chunk.unwrap().choices {
            streamed.push_str(choice.delta.content.as_deref().unwrap_or_default());
            finish = choice.finish_reason.or(finish);
        }
    }
    assert!(!streamed.trim().is_empty());
    assert!(
        matches!(finish.as_deref(), Some("stop" | "length")),
        "{finish:?}"
    );

    let mut tool_request = asked("What is the weather in Izmir?", 64);
    tool_request.tools = Some(vec![Tool::function(
        "get_weather",
        "The current weather in a city",
        serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
    )]);
    tool_request.tool_choice = Some(serde_json::json!("required"));
    let called = client.chat(&tool_request).await.unwrap();
    let call = &called.choices[0].message.tool_calls.as_ref().unwrap()[0];
    assert_eq!(call.function.name, "get_weather");
    assert!(call.function.arguments.contains("city"));

    assert!(
        client
            .models()
            .await
            .unwrap()
            .iter()
            .any(|listed| listed["id"] == model)
    );
    assert!(client.tasks().await.is_ok());

    let texts = [
        "boiler feed pump",
        "the pump that feeds the boiler",
        "night shift rota",
    ];
    let vectors = client.embeddings(EMBEDDING_MODEL, &texts).await.unwrap();
    let direct = client
        .request_json(
            "POST",
            "/v1/embeddings",
            Some(&serde_json::json!({"model": EMBEDDING_MODEL, "input": texts})),
        )
        .await
        .unwrap();
    for (index, vector) in vectors.iter().enumerate() {
        let through_route: Vec<f32> =
            serde_json::from_value(direct["data"][index]["embedding"].clone()).unwrap();
        assert!(cosine(vector, &through_route) > 0.9999);
    }
    assert!(cosine(&vectors[0], &vectors[1]) > cosine(&vectors[0], &vectors[2]));

    let mut person = Client::connect(&options).await.unwrap();
    person
        .login("engineer", anet_test_support::PERSON_PASSWORD)
        .await
        .unwrap();
    assert!(person.status().await.unwrap()["threads"].as_u64().unwrap() >= 1);
    tokio::time::sleep(std::time::Duration::from_secs(6)).await;
    assert!(person.status().await.unwrap()["threads"].as_u64().unwrap() >= 1);
    assert!(
        !person
            .chat(&asked(question, 4))
            .await
            .unwrap()
            .choices
            .is_empty()
    );
    person.logout().await.unwrap();

    let wrong = client
        .login("engineer", "not the password")
        .await
        .unwrap_err();
    assert_eq!(wrong.status(), Some(401), "{wrong}");
    let unknown = client.load_task("no-such-task").await.unwrap_err();
    assert!(matches!(unknown.status(), Some(404 | 503)), "{unknown}");
    assert!(unknown.code().is_some(), "{unknown}");
    let late = Client::connect(&ConnectOptions {
        request_timeout: std::time::Duration::from_millis(1),
        ..options.clone()
    })
    .await
    .unwrap()
    .chat(&asked(question, 64))
    .await
    .unwrap_err();
    assert!(matches!(late, AnetError::Timeout { .. }), "{late}");
    running.stop().await;
}
