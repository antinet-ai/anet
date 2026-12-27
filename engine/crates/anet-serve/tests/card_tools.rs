//! Tool calls on the NPU card through the model's own chat template (specs/0095), answered by the
//! stub worker of `common::card`. Needs `TEST_MODEL` and `ANET_TEST_NPU_CARD_CGROUP`.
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

/// specs/0095 CTC-2 and CTC-3: the card's call comes back in each route's shape; the next request
/// carries the call and its result to the worker in the template's shape, with the tools.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_calls_tools_on_every_route() {
    let site = card_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let mut ask = chat_body(READ_TAG);
    ask["tools"] = read_tag_tool();
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(ask))
        .await;
    assert_eq!(status, 200, "{body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "read_tag");
    let arguments: serde_json::Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments, serde_json::json!({ "tag": "PT-101" }));
    assert_eq!(body["usage"]["completion_tokens"], 9);
    let asked_first = asked(&asked_path).pop().unwrap();
    assert_eq!(
        asked_first["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| serde_json::from_str::<serde_json::Value>(tool.as_str().unwrap()).unwrap())
            .collect::<Vec<_>>(),
        read_tag_tool().as_array().unwrap().clone()
    );

    let mut follow_up = chat_body(READ_TAG);
    follow_up["tools"] = read_tag_tool();
    follow_up["messages"] = serde_json::json!([
        { "role": "user", "content": READ_TAG },
        { "role": "assistant", "content": null, "tool_calls": [call] },
        { "role": "tool", "tool_call_id": call["id"], "content": "4.2 bar" }
    ]);
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(follow_up))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    let sent: Vec<serde_json::Value> = asked(&asked_path).pop().unwrap()["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| serde_json::from_str(message.as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(sent.len(), 3, "{sent:?}");
    assert_eq!(sent[1]["tool_calls"][0]["function"]["name"], "read_tag");
    assert_eq!(
        sent[1]["tool_calls"][0]["function"]["arguments"],
        serde_json::json!({ "tag": "PT-101" })
    );
    assert_eq!(sent[2]["role"], "tool");
    assert_eq!(sent[2]["tool_call_id"], call["id"]);
    assert_eq!(sent[2]["content"], "4.2 bar");

    let mut messages = messages_body(READ_TAG);
    messages["tools"] = serde_json::json!([{
        "name": "read_tag",
        "description": "The current value of a plant tag",
        "input_schema": read_tag_tool()[0]["function"]["parameters"]
    }]);
    let (status, body) = connection
        .request("POST", "/v1/messages", Some(messages))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["stop_reason"], "tool_use", "{body}");
    let block = &body["content"][0];
    assert_eq!(block["type"], "tool_use");
    assert_eq!(block["name"], "read_tag");
    assert_eq!(block["input"], serde_json::json!({ "tag": "PT-101" }));

    let mut responses = responses_body(READ_TAG);
    responses["tools"] = serde_json::json!([{
        "type": "function",
        "name": "read_tag",
        "description": "The current value of a plant tag",
        "parameters": read_tag_tool()[0]["function"]["parameters"]
    }]);
    let (status, body) = connection
        .request("POST", "/v1/responses", Some(responses))
        .await;
    assert_eq!(status, 200, "{body}");
    let item = &body["output"][0];
    assert_eq!(item["type"], "function_call", "{body}");
    assert_eq!(item["name"], "read_tag");

    // Calls beyond the limit are left out, and the rest is the answer (specs/0180, CAR-9).
    let most_calls = anet_trust::ServeSettings::default().max_tool_calls as usize;
    assert!(CALLS_AT_ONCE > most_calls);
    for (allows, wanted) in [
        (None, most_calls),
        (Some(true), most_calls),
        (Some(false), 1),
    ] {
        let mut often = chat_body(READ_TAG_OFTEN);
        often["tools"] = read_tag_tool();
        if let Some(allows) = allows {
            often["parallel_tool_calls"] = allows.into();
        }
        let (status, body) = connection
            .request("POST", "/v1/chat/completions", Some(often.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
        let choice = &body["choices"][0];
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), wanted, "{allows:?}");
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(body["usage"]["completion_tokens"], 9);

        let chunks =
            common::sse_chunks(&streamed(&mut connection, "/v1/chat/completions", often).await);
        let choices = || chunks.iter().filter_map(|chunk| chunk["choices"].get(0));
        let streamed_calls: usize = choices()
            .filter_map(|choice| choice["delta"]["tool_calls"].as_array())
            .flatten()
            .filter(|call| call["id"].is_string())
            .count();
        assert_eq!(streamed_calls, wanted, "{allows:?}");
        assert!(choices().any(|choice| choice["finish_reason"] == "tool_calls"));
    }

    // A call to a tool the request did not give is refused, never passed on (CTC-3).
    let mut stranger = chat_body(CALL_A_STRANGER);
    stranger["tools"] = read_tag_tool();
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(stranger))
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(
        error_message(&body).contains("does not match its schema"),
        "{body}"
    );
    running.stop().await;
}
