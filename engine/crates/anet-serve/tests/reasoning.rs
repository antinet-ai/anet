//! A model's reasoning apart from its answer over the APIs, on the signed
//! test model, which thinks in `<think>` blocks (specs/0139, RSN-5 to
//! RSN-7, RSN-10 and RSN-11). Needs `TEST_MODEL`.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::{Running, config, sse_chunks, sse_events};
use serde_json::{Value, json};

const QUESTION: &str = "Say hi in one word.";

fn thinking_chat(messages: Value, stream: bool) -> Value {
    json!({
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 600,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": { "enable_thinking": true }
    })
}

fn thinking_messages(messages: Value, stream: bool) -> Value {
    json!({
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 600,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": { "enable_thinking": true }
    })
}

fn assert_no_markers(text: &str) {
    assert!(
        !text.contains("<think>") && !text.contains("</think>"),
        "{text:?}"
    );
}

#[tokio::test]
async fn chat_completions_return_the_reasoning_apart_whole_and_streamed() {
    // No stored prefix, so the streamed request reads its prompt in the
    // same steps as the whole one: a prompt read in other step shapes gives
    // logits that differ in the last bits, and greedy answers then part at
    // near ties (measured 2026-12-09, specs/0063 PCH-5).
    let site = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.prefix_store_megabytes = Some(0);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut connection = running.connect().await;
    let question = json!([{ "role": "user", "content": QUESTION }]);

    let (status, whole) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(thinking_chat(question.clone(), false)),
        )
        .await;
    assert_eq!(status, 200, "{whole}");
    let message = &whole["choices"][0]["message"];
    let reasoning = message["reasoning_content"].as_str().expect("reasoning");
    let content = message["content"].as_str().expect("content");
    assert!(!reasoning.trim().is_empty() && !content.trim().is_empty());
    assert_no_markers(reasoning);
    assert_no_markers(content);
    let reasoning_tokens = whole["usage"]["completion_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap();
    assert!(reasoning_tokens > 2, "{whole}");

    let (status, _, bytes) = connection
        .raw(
            "POST",
            "/v1/chat/completions",
            Some(thinking_chat(question.clone(), true)),
        )
        .await;
    assert_eq!(status, 200);
    let chunks = sse_chunks(&String::from_utf8_lossy(&bytes));
    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut content_started = false;
    for chunk in &chunks {
        let delta = &chunk["choices"][0]["delta"];
        if let Some(piece) = delta["reasoning_content"].as_str() {
            assert!(!content_started, "reasoning after the answer: {chunks:?}");
            streamed_reasoning.push_str(piece);
        }
        if let Some(piece) = delta["content"].as_str() {
            content_started = true;
            streamed_content.push_str(piece);
        }
    }
    assert_eq!(streamed_reasoning, reasoning);
    assert_eq!(streamed_content, content);

    // RSN-7: the answer sent back with its reasoning reads as the next
    // turn's history.
    let next = json!([
        { "role": "user", "content": QUESTION },
        { "role": "assistant", "content": content, "reasoning_content": reasoning },
        { "role": "user", "content": "Again." }
    ]);
    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(thinking_chat(next, false)),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    running.stop().await;
}

#[tokio::test]
async fn messages_return_a_thinking_block_before_the_text_whole_and_streamed() {
    // No stored prefix, so the streamed request reads its prompt in the
    // same steps as the whole one: a prompt read in other step shapes gives
    // logits that differ in the last bits, and greedy answers then part at
    // near ties (measured 2026-12-09, specs/0063 PCH-5).
    let site = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.prefix_store_megabytes = Some(0);
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut connection = running.connect().await;
    let question = json!([{ "role": "user", "content": QUESTION }]);

    let (status, whole) = connection
        .request(
            "POST",
            "/v1/messages",
            Some(thinking_messages(question.clone(), false)),
        )
        .await;
    assert_eq!(status, 200, "{whole}");
    let blocks = whole["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 2, "{whole}");
    assert_eq!(blocks[0]["type"], "thinking");
    assert!(blocks[0].get("signature").is_none());
    assert_eq!(blocks[1]["type"], "text");
    let thinking = blocks[0]["thinking"].as_str().unwrap();
    let text = blocks[1]["text"].as_str().unwrap();
    assert_no_markers(thinking);
    assert_no_markers(text);

    let (status, _, bytes) = connection
        .raw(
            "POST",
            "/v1/messages",
            Some(thinking_messages(question.clone(), true)),
        )
        .await;
    assert_eq!(status, 200);
    let events = sse_events(&String::from_utf8_lossy(&bytes));
    let starts: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| name == "content_block_start")
        .map(|(_, data)| data)
        .collect();
    assert_eq!(starts.len(), 2, "{events:?}");
    assert_eq!(starts[0]["content_block"]["type"], "thinking");
    assert_eq!(starts[0]["index"], 0);
    assert_eq!(starts[1]["content_block"]["type"], "text");
    assert_eq!(starts[1]["index"], 1);
    let mut streamed_thinking = String::new();
    let mut streamed_text = String::new();
    for (name, data) in &events {
        if name != "content_block_delta" {
            continue;
        }
        match data["delta"]["type"].as_str() {
            Some("thinking_delta") => {
                assert_eq!(data["index"], 0);
                streamed_thinking.push_str(data["delta"]["thinking"].as_str().unwrap());
            }
            Some("text_delta") => {
                assert_eq!(data["index"], 1);
                streamed_text.push_str(data["delta"]["text"].as_str().unwrap());
            }
            other => panic!("unexpected delta {other:?}"),
        }
    }
    assert_eq!(
        (streamed_thinking.as_str(), streamed_text.as_str()),
        (thinking, text)
    );
    let stops = events
        .iter()
        .filter(|(name, _)| name == "content_block_stop")
        .count();
    assert_eq!(stops, 2);

    // RSN-7: the thinking block sent back in history is read, its
    // signature ignored.
    let next = json!([
        { "role": "user", "content": QUESTION },
        { "role": "assistant", "content": [
            { "type": "thinking", "thinking": thinking, "signature": "unchecked" },
            { "type": "text", "text": text }
        ] },
        { "role": "user", "content": "Again." }
    ]);
    let (status, body) = connection
        .request("POST", "/v1/messages", Some(thinking_messages(next, false)))
        .await;
    assert_eq!(status, 200, "{body}");
    running.stop().await;
}

#[tokio::test]
async fn a_json_answer_after_thinking_carries_its_reasoning() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut connection = running.connect().await;
    let mut body = thinking_chat(
        json!([{ "role": "user", "content": "Give one word for hello, as JSON with a field named word." }]),
        false,
    );
    body["response_format"] = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": { "word": { "type": "string" } },
                "required": ["word"]
            }
        }
    });
    let (status, whole) = connection
        .request("POST", "/v1/chat/completions", Some(body))
        .await;
    assert_eq!(status, 200, "{whole}");
    let message = &whole["choices"][0]["message"];
    let content: Value = serde_json::from_str(message["content"].as_str().unwrap()).unwrap();
    assert!(content["word"].is_string());
    let reasoning = message["reasoning_content"].as_str().expect("reasoning");
    assert!(!reasoning.trim().is_empty());
    assert_no_markers(reasoning);
    running.stop().await;
}
