//! The local-model API that desktop apps speak, over the service on the
//! signed test model (specs/0147, TWI-7). Needs `TEST_MODEL`.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::{Running, config};
use serde_json::{Value, json};

fn lines(bytes: &[u8]) -> Vec<Value> {
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn chat_and_generate_answer_whole_and_streamed() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut connection = running.connect().await;

    let (status, version) = connection.request("GET", "/api/version", None).await;
    assert_eq!(status, 200);
    assert!(version["version"].is_string(), "{version}");

    let (status, tags) = connection.request("GET", "/api/tags", None).await;
    assert_eq!(status, 200, "{tags}");
    assert!(
        tags["models"]
            .as_array()
            .unwrap()
            .iter()
            .any(|model| model["name"] == MODEL_NAME),
        "{tags}"
    );

    let question = json!([{ "role": "user", "content": "Say hi in one word." }]);
    let (status, whole) = connection
        .request(
            "POST",
            "/api/chat",
            Some(json!({
                "model": MODEL_NAME, "messages": question, "stream": false, "think": false,
                "options": { "temperature": 0, "num_predict": 40, "num_ctx": 4096 }
            })),
        )
        .await;
    assert_eq!(status, 200, "{whole}");
    assert_eq!(whole["done"], true);
    assert_eq!(whole["model"], MODEL_NAME);
    assert!(
        !whole["message"]["content"]
            .as_str()
            .unwrap()
            .trim()
            .is_empty(),
        "{whole}"
    );
    assert!(whole["eval_count"].as_u64().unwrap() > 0, "{whole}");

    let (status, headers, bytes) = connection
        .raw(
            "POST",
            "/api/chat",
            Some(json!({
                "model": MODEL_NAME, "messages": question, "think": false,
                "options": { "temperature": 0, "num_predict": 40 }
            })),
        )
        .await;
    assert_eq!(status, 200);
    assert!(headers.contains("application/x-ndjson"), "{headers}");
    let streamed = lines(&bytes);
    let last = streamed.last().unwrap();
    assert_eq!(last["done"], true, "{last}");
    let text: String = streamed
        .iter()
        .filter_map(|line| line["message"]["content"].as_str())
        .collect();
    assert_eq!(text, whole["message"]["content"].as_str().unwrap());

    let (status, generated) = connection
        .request(
            "POST",
            "/api/generate",
            Some(json!({
                "model": MODEL_NAME, "prompt": "Say hi in one word.", "stream": false, "think": false,
                "options": { "temperature": 0, "num_predict": 40 }
            })),
        )
        .await;
    assert_eq!(status, 200, "{generated}");
    assert!(
        !generated["response"].as_str().unwrap().trim().is_empty(),
        "{generated}"
    );

    let (status, running_models) = connection.request("GET", "/api/ps", None).await;
    assert_eq!(status, 200, "{running_models}");
    assert_eq!(
        running_models["models"][0]["name"], MODEL_NAME,
        "{running_models}"
    );
}

#[tokio::test]
async fn what_cannot_be_honoured_is_refused_in_the_api_shape() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut connection = running.connect().await;
    let (status, refused) = connection
        .request(
            "POST",
            "/api/chat",
            Some(json!({
                "model": MODEL_NAME, "messages": [{ "role": "user", "content": "hi" }],
                "stream": false, "options": { "mirostat": 2 }
            })),
        )
        .await;
    assert_eq!(status, 400, "{refused}");
    assert!(
        refused["error"].as_str().unwrap().contains("mirostat"),
        "{refused}"
    );

    let (status, unknown) = connection
        .request(
            "POST",
            "/api/show",
            Some(json!({ "model": "no-such-model:latest" })),
        )
        .await;
    assert_eq!(status, 404, "{unknown}");
    assert!(unknown["error"].is_string(), "{unknown}");

    let (status, pull) = connection
        .request("POST", "/api/pull", Some(json!({ "model": "qwen3:4b" })))
        .await;
    assert_eq!(status, 501, "{pull}");
    assert!(
        pull["error"].as_str().unwrap().contains("anet pull"),
        "{pull}"
    );
}
