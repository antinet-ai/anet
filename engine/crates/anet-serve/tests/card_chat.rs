//! Language models on the NPU card behind the chat routes (specs/0094). Every test needs
//! `TEST_MODEL` (the signed site's GGUF model, listed beside the card's) and a cgroup directory
//! delegated to the test's account, named by `ANET_TEST_NPU_CARD_CGROUP`, because each card worker
//! is capped in a group of its own. The answers come from the stub worker of `common::card`; the
//! test of the real worker also needs `ANET_TEST_NPU_CARD_WORKER` (the line-5 `anet-npu-card`) and
//! `ANET_TEST_NPU_CARD_LANGUAGE_MODEL`, and the machine has no card.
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

/// CCR-1 and CCR-2: a card model is listed beside the GGUF model with twice its size and no
/// media; a bundle whose GGUF cannot be read leaves the others listed; without
/// `--npu-card-worker` the card model is refused naming it.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn card_models_are_listed_and_refused_without_the_worker() {
    let site = card_site();
    import_language_model(&site, "broken-model.gguf", 3, b"not a GGUF file");
    let running = start(&site, None).await;
    let mut connection = running.connect().await;
    let (status, list) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{list}");
    let names: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap())
        .collect();
    assert_eq!(names, [CARD_MODEL, anet_test_support::SIGNED_MODEL_NAME]);
    let card = &list["data"][0];
    assert_eq!(card["role"], "explanation");
    assert_eq!(card["version"], 2);
    assert_eq!(card["bytes"], STUB_MODEL_BYTES as u64);
    assert_eq!(card["estimated_bytes"], 2 * STUB_MODEL_BYTES as u64);
    assert_eq!(card["media"], serde_json::json!([]));

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(error_message(&body).contains("--npu-card-worker"), "{body}");
    running.stop().await;
}

/// CCR-3: whole and streamed answers on the three routes carry the worker's pieces and counts,
/// and the worker is sent the conversation, the owner and the sampling settings.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_answers_on_every_chat_route() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], PROMPT_TOKENS_PER_MESSAGE);
    assert_eq!(body["usage"]["completion_tokens"], PIECES.len());

    let first = &asked(&asked_path)[0];
    assert!(!first["owner"].as_str().unwrap().is_empty(), "{first}");
    let sent: Vec<serde_json::Value> = first["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| serde_json::from_str(message.as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(
        sent,
        [serde_json::json!({ "role": "user", "content": "Which valve?" })]
    );
    assert_eq!(first["settings"]["max_tokens"], 16);
    assert_eq!(first["settings"]["temperature"], 0.0);
    assert_eq!(first["settings"]["seed"], serde_json::Value::Null);

    let text = streamed(
        &mut connection,
        "/v1/chat/completions",
        chat_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_chunks(&text)
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request("POST", "/v1/messages", Some(messages_body("Which valve?")))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], ANSWER);
    assert_eq!(body["usage"]["input_tokens"], PROMPT_TOKENS_PER_MESSAGE);
    assert_eq!(body["usage"]["output_tokens"], PIECES.len());

    let text = streamed(
        &mut connection,
        "/v1/messages",
        messages_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_events(&text)
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
        .map(|(_, data)| data["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/responses",
            Some(responses_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], ANSWER);
    assert_eq!(body["usage"]["input_tokens"], PROMPT_TOKENS_PER_MESSAGE);

    let text = streamed(
        &mut connection,
        "/v1/responses",
        responses_body("Which valve?"),
    )
    .await;
    let deltas: String = common::sse_events(&text)
        .iter()
        .filter(|(name, _)| name == "response.output_text.delta")
        .map(|(_, data)| data["delta"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(deltas, ANSWER);

    // One caller: the worker may continue its conversation on the card (CCR-4).
    let all = asked(&asked_path);
    assert_eq!(all.len(), 6);
    assert!(all.iter().all(|record| record["owner"] == first["owner"]));
    running.stop().await;
}

/// CCR-5: a response format and a count are refused naming the card before the worker is asked
/// to generate.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn what_the_card_cannot_do_is_refused_before_the_worker_is_asked() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let mut with_format = chat_body("Name the valve.");
    with_format["response_format"] = serde_json::json!({ "type": "json_object" });
    let (status, answer) = connection
        .request("POST", "/v1/chat/completions", Some(with_format))
        .await;
    assert_eq!(status, 400, "{answer}");
    assert!(error_message(&answer).contains("NPU card"), "{answer}");
    let (status, answer) = connection
        .request(
            "POST",
            "/v1/messages/count_tokens",
            Some(serde_json::json!({
                "model": CARD_MODEL,
                "messages": [{ "role": "user", "content": "Which valve?" }],
            })),
        )
        .await;
    assert_eq!(status, 400, "{answer}");
    assert!(error_message(&answer).contains("NPU card"), "{answer}");
    assert!(asked(&asked_path).is_empty());
    running.stop().await;
}

/// CCR-6: a worker that exits during an answer ends it naming the worker, and the next request
/// loads the model again.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn a_worker_that_dies_mid_answer_is_started_again() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat_body(DIE)))
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(error_message(&body).contains("NPU card worker"), "{body}");

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(asked(&asked_path).len(), 2);
    running.stop().await;
}

/// CCR-2 with the real line-5 worker: the machine has no card, so the chat route answers 503
/// naming the card's refusal.
#[tokio::test]
#[ignore = "needs TEST_MODEL, ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_NPU_CARD_WORKER and ANET_TEST_NPU_CARD_LANGUAGE_MODEL"]
async fn the_real_worker_without_a_card_is_answered_503() {
    let site = Site::prepare(|_| {});
    let source = common::site_directory(&site, "source-real");
    let entry = format!("{CARD_MODEL}.hef");
    std::fs::hard_link(variable(LANGUAGE_MODEL_VARIABLE), source.join(&entry))
        .expect("the language model is hard-linked; keep it on the same file system as TEST_MODEL");
    import_source(&site, &source, &entry, 2);
    let running = start(&site, Some(variable(WORKER_VARIABLE))).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "card_refused", "{body}");
    running.stop().await;
}

/// specs/0202, SMP-23 and SMP-24.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn values_the_worker_cannot_apply_are_left_out_and_named() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    answers_without_the_values_it_cannot_apply(&site, &running, CARD_MODEL).await;
    let sent = &asked(&asked_path).pop().unwrap()["settings"];
    assert_eq!(sent["temperature"], 0.25, "{sent}");
    running.stop().await;
}
