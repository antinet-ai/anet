//! `/v1/messages` for a caller that shortens its own conversations
//! (specs/0171, CDA-22). Needs `TEST_MODEL`, whose format has tools.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::{Connection, Running, config};
use serde_json::{Value, json};

const BUDGET: u64 = 16 << 30;
const CONTEXT: u32 = 512;
const HEADER: &str = "anet-long-conversation";

/// Six exchanges, of which specs/0052 may drop those in the middle.
fn conversation(with_tools: bool) -> Value {
    let mut messages: Vec<Value> = (0..6)
        .flat_map(|_| {
            [
                json!({ "role": "user", "content": "The meter reads four. ".repeat(8) }),
                json!({ "role": "assistant", "content": "Noted, it reads four. ".repeat(8) }),
            ]
        })
        .collect();
    messages.push(json!({ "role": "user", "content": "And now?" }));
    let mut request = json!({ "model": MODEL_NAME, "max_tokens": 4, "messages": messages });
    if with_tools {
        request["tools"] = json!([{
            "name": "read_meter",
            "input_schema": { "type": "object", "properties": {} },
        }]);
    }
    request
}

async fn asked(connection: &mut Connection, header: Option<&str>, request: &Value) -> (u16, Value) {
    let mut headers = vec![("content-type", "application/json".to_string())];
    headers.extend(header.map(|value| (HEADER, value.to_string())));
    let (status, _, body) = connection
        .bytes(
            "POST",
            "/v1/messages",
            &headers,
            serde_json::to_vec(request).unwrap(),
        )
        .await;
    (status, body)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_conversation_that_keeps_its_turns_is_refused_and_any_other_is_shortened() {
    let site = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.context_tokens = CONTEXT;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    for with_tools in [false, true] {
        let request = conversation(with_tools);
        let (status, body) = asked(&mut engineer, None, &request).await;
        assert_eq!(status, 200, "{body}");

        let mut counted = request.clone();
        counted.as_object_mut().unwrap().remove("max_tokens");
        let (status, body) = engineer
            .request("POST", "/v1/messages/count_tokens", Some(counted))
            .await;
        assert_eq!(status, 200, "{body}");
        let tokens = body["input_tokens"].as_u64().unwrap() + 1;
        for stream in [false, true] {
            let mut request = request.clone();
            request["stream"] = json!(stream);
            let (status, body) = asked(&mut engineer, Some("refuse"), &request).await;
            assert_eq!(status, 400, "{body}");
            assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
            assert_eq!(
                body["error"]["message"],
                format!("prompt is too long: {tokens} tokens > {CONTEXT} maximum")
            );
        }
    }

    let short = json!({
        "model": MODEL_NAME,
        "max_tokens": 4,
        "messages": [{ "role": "user", "content": "Say OK." }],
    });
    let (status, body) = asked(&mut engineer, Some("refuse"), &short).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = asked(&mut engineer, Some("shorten"), &short).await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"].as_str().unwrap().contains(HEADER),
        "{body}"
    );
    running.stop().await;
}
