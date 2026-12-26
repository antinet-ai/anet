//! `/v1/messages` with the requests a coding agent was seen to send
//! (specs/0171, CDA-18 to CDA-21). Needs `TEST_MODEL`.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use base64::Engine as _;
use common::{Connection, Running, config};
use serde_json::{Value, json};

const BUDGET: u64 = 16 << 30;

async fn as_engineer(running: &Running) -> Connection {
    let mut connection = running.connect().await;
    connection.login("engineer").await;
    connection
}

fn call(id: &str) -> Value {
    json!([
        { "type": "thinking", "thinking": format!("I need file {id}."), "signature": "" },
        { "type": "tool_use", "id": id, "name": "Read", "input": { "file_path": id } },
    ])
}

fn result(id: &str, content: Value) -> Value {
    json!([{ "type": "tool_result", "tool_use_id": id, "content": content }])
}

fn image() -> Value {
    let source = json!({ "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=" });
    json!({ "type": "image", "source": source })
}

fn document() -> Value {
    let source = json!({ "type": "base64", "media_type": "application/pdf", "data": "JVBERi0=" });
    json!({ "type": "document", "source": source })
}

/// A request as it stands after three steps of a task.
fn third_step() -> Value {
    json!({
        "model": MODEL_NAME,
        "temperature": 0,
        "max_tokens": 24,
        "system": [{ "type": "text", "text": "You help with code.", "cache_control": { "type": "ephemeral" } }],
        "thinking": { "type": "adaptive", "display": "omitted" },
        "output_config": { "effort": "high" },
        "tools": [{
            "name": "Read",
            "description": "Reads a file. ".repeat(300),
            "input_schema": {
                "type": "object",
                "properties": { "file_path": { "type": "string" } },
                "required": ["file_path"],
            },
        }],
        "messages": [
            { "role": "user", "content": [{ "type": "text", "text": "Context." }, { "type": "text", "text": "Fix the sum." }] },
            { "role": "system", "content": [{ "type": "text", "text": "Dates are in UTC." }] },
            { "role": "assistant", "content": call("a.png") },
            { "role": "user", "content": result("a.png", json!([image()])) },
            { "role": "system", "content": "Keep to the task." },
            { "role": "assistant", "content": call("b.pdf") },
            { "role": "user", "content": result("b.pdf", json!([{ "type": "text", "text": "PDF read" }, document()])) },
            { "role": "system", "content": "Keep to the task." },
        ],
    })
}

/// The text of the same conversation with every left-out part spelled as
/// the service is to spell it, which must count the same tokens.
fn third_step_in_plain_text() -> Value {
    let mut request = third_step();
    let left_out = "was left out here, and you cannot see it.]\n";
    request["messages"] = json!([
        { "role": "user", "content": "Context.Fix the sum.\n\nDates are in UTC." },
        { "role": "assistant", "content": call("a.png") },
        { "role": "user", "content": result("a.png", json!(format!(
            "[An image (image/png) {left_out}\n\nKeep to the task."
        ))) },
        { "role": "assistant", "content": call("b.pdf") },
        { "role": "user", "content": result("b.pdf", json!(format!(
            "PDF read\n[A document (application/pdf) {left_out}\n\nKeep to the task."
        ))) },
    ]);
    request
}

async fn count(connection: &mut Connection, mut request: Value) -> u64 {
    request.as_object_mut().unwrap().remove("max_tokens");
    let (status, body) = connection
        .request("POST", "/v1/messages/count_tokens", Some(request))
        .await;
    assert_eq!(status, 200, "{body}");
    body["input_tokens"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_step_of_an_agents_task_is_answered_whole_and_streamed() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_engineer(&running).await;
    assert_eq!(
        count(&mut engineer, third_step()).await,
        count(&mut engineer, third_step_in_plain_text()).await
    );
    // The model reads what it thought before each of its calls, the first too.
    let mut forgetful = third_step();
    forgetful["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .remove(0);
    assert!(count(&mut engineer, forgetful).await < count(&mut engineer, third_step()).await);
    let (status, body) = engineer
        .request("POST", "/v1/messages", Some(third_step()))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["type"], "thinking", "{body}");

    let mut streamed = third_step();
    streamed["stream"] = json!(true);
    let (status, _, events) = engineer.raw("POST", "/v1/messages", Some(streamed)).await;
    let events = String::from_utf8(events.to_vec()).unwrap();
    assert_eq!(status, 200, "{events}");
    assert!(events.contains("thinking_delta"), "{events}");
    assert!(events.contains("event: message_stop"), "{events}");
    running.stop().await;
}

/// CDA-21, on a model without eyes: more images than the site allows, one
/// of a format the service does not take, one it would have to fetch.
#[tokio::test(flavor = "multi_thread")]
async fn a_users_images_and_documents_do_not_end_the_conversation() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_engineer(&running).await;
    let webp = base64::engine::general_purpose::STANDARD.encode("RIFF");
    let mut blocks = vec![image(); 12];
    blocks.extend([
        json!({ "type": "image", "source": { "type": "base64", "media_type": "image/webp", "data": webp } }),
        json!({ "type": "image", "source": { "type": "url", "url": "https://example.invalid/a.png" } }),
        document(),
        json!({ "type": "text", "text": "What is on them?" }),
    ]);
    let request = json!({
        "model": MODEL_NAME,
        "max_tokens": 8,
        "messages": [{ "role": "user", "content": blocks }],
    });
    // The model is not loaded for the first request and is for the second.
    for _ in 0..2 {
        let (status, body) = engineer
            .request("POST", "/v1/messages", Some(request.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
    }
    let tokens = count(&mut engineer, request).await;
    let as_text = json!({
        "model": MODEL_NAME,
        "messages": [{ "role": "user", "content": format!(
            "{}[An image (image/webp) was left out here, and you cannot see it.]\n[An image was left out here, and you cannot see it.]\n[A document (application/pdf) was left out here, and you cannot see it.]\nWhat is on them?",
            "[An image was left out here, and you cannot see it.]\n".repeat(12),
        ) }],
    });
    assert_eq!(tokens, count(&mut engineer, as_text).await);
    running.stop().await;
}
