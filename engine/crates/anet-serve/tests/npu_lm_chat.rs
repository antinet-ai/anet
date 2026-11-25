//! Language models in the AMD NPU format on the AMD NPU language worker (specs/0107), answered by
//! the stub worker of `common::card`. Needs `TEST_MODEL` and `ANET_TEST_NPU_CARD_CGROUP`.
#![cfg(target_os = "linux")]

mod common;

use common::card::{self, *};

/// The stub worker, run when `stub_executable` starts this binary; otherwise a test that does
/// nothing.
#[test]
fn stub_card_chat_worker() {
    if std::env::var_os(card::STUB_VARIABLE).is_some() {
        card::stub_worker();
    }
}

fn npu_lm_chat_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": NPU_LM_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

/// NAB-6: the model is listed with twice its weights plus its cache; without `--npu-lm-worker` it
/// is refused naming the option.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn npu_lm_models_are_listed_and_refused_without_the_worker() {
    let site = npu_lm_site();
    let context = u64::from(site.open().access.settings().serve.context_tokens);
    let running = start_npu_lm(&site, None).await;
    let mut connection = running.connect().await;
    let (status, list) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{list}");
    let model = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == NPU_LM_MODEL)
        .unwrap_or_else(|| panic!("{NPU_LM_MODEL} is not listed: {list}"))
        .clone();
    // Two layers, two key-value heads of 16 values, a key and a value, four bytes each.
    let cache = 2 * 2 * 16 * 2 * context * 4;
    assert_eq!(
        model["estimated_bytes"],
        2 * INTEL_WEIGHTS_BYTES as u64 + cache
    );

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(npu_lm_chat_body("Which valve?")),
        )
        .await;
    assert_ne!(status, 200, "{body}");
    let message = error_message(&body);
    assert!(message.contains("--npu-lm-worker"), "{message}");
    assert!(message.contains("the AMD NPU format"), "{message}");
    running.stop().await;
}

/// NAB-5 and NAB-6: the worker is handed every file of the bundle as a sealed copy, on the NPU at
/// the site's context size; its pieces answer the chat route; the load is recorded on `npu` with
/// the worker's SHA-256; tools and counts are refused naming the worker before it is asked.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_npu_lm_worker_answers_on_the_npu() {
    let site = npu_lm_site();
    let context = u64::from(site.open().access.settings().serve.context_tokens);
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start_npu_lm(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(npu_lm_chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(body["usage"]["prompt_tokens"], PROMPT_TOKENS_PER_MESSAGE);

    let load = &asked(&asked_path)[0];
    assert_eq!(load["entry"], format!("{NPU_LM_MODEL}.q4nx"));
    assert_eq!(load["device"], "NPU");
    assert_eq!(load["context_tokens"], context);
    assert_eq!(load["descriptors"], 5, "{load}");
    let loads = common::events_named(&site, &running.log, "model_loaded");
    let load_event = loads
        .iter()
        .find(|event| event["fields"]["device"] == "npu")
        .unwrap_or_else(|| panic!("no load on npu: {loads:?}"));
    assert!(
        load_event["fields"]["runtime"].as_str().is_some(),
        "{loads:?}"
    );

    let mut with_tools = npu_lm_chat_body(READ_TAG);
    with_tools["tools"] = read_tag_tool();
    let (status, answer) = connection
        .request("POST", "/v1/chat/completions", Some(with_tools))
        .await;
    assert_eq!(status, 400, "{answer}");
    let message = error_message(&answer);
    assert!(message.contains("the AMD NPU language worker"), "{message}");
    assert!(message.contains("call tools"), "{message}");
    let (status, answer) = connection
        .request(
            "POST",
            "/v1/messages/count_tokens",
            Some(serde_json::json!({
                "model": NPU_LM_MODEL,
                "messages": [{ "role": "user", "content": "Which valve?" }],
            })),
        )
        .await;
    assert_ne!(status, 200, "{answer}");
    assert!(
        error_message(&answer).contains("the AMD NPU language worker"),
        "{answer}"
    );
    let asked_records = asked(&asked_path);
    assert_eq!(asked_records.len(), 2, "{asked_records:?}");
    running.stop().await;
}
