//! `/v1/responses` with the requests a coding agent was seen to send
//! (specs/0171, CDA-28 to CDA-31). Needs `TEST_MODEL`, a model that thinks
//! and has a tool format of its own.

mod common;

use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::{Connection, Running, config, sse_events};
use serde_json::{Value, json};

const BUDGET: u64 = 16 << 30;
const ANSWER: u32 = 160;

async fn as_engineer(running: &Running) -> Connection {
    let mut connection = running.connect().await;
    connection.login("engineer").await;
    connection
}

fn text(role: &str, text: &str) -> Value {
    json!({ "type": "message", "role": role, "content": [{ "type": "input_text", "text": text }] })
}

/// The third request of a task whose first steps looked at a file and a
/// picture.
fn third_step() -> Value {
    json!({
        "model": MODEL_NAME,
        "temperature": 0,
        "instructions": "You are a careful assistant.",
        "input": [
            text("developer", "Work in this folder."),
            text("user", "What is the goal?"),
            reasoning("I look at the notes first."),
            { "type": "function_call", "call_id": "call_1", "name": "look", "arguments": "{\"path\":\"notes\"}" },
            { "type": "function_call_output", "call_id": "call_1", "output": [
                { "type": "input_text", "text": "See the goal." },
                { "type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high" },
            ] },
            text("developer", "The goal is kept by a tool."),
        ],
        "tools": [
            { "type": "function", "name": "look", "strict": false, "parameters": {
                "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] } },
            { "type": "namespace", "name": "goals", "description": "The goal.", "tools": [
                { "type": "function", "name": "get_goal", "description": "Reads the goal.", "strict": false,
                  "parameters": { "type": "object", "properties": {}, "additionalProperties": false } },
            ] },
        ],
        "tool_choice": { "type": "function", "name": "goals__get_goal" },
        "parallel_tool_calls": false,
        "reasoning": { "effort": "low", "summary": "auto" },
        "include": ["reasoning.encrypted_content"],
        "store": false,
        "max_output_tokens": ANSWER,
    })
}

fn reasoning(text: &str) -> Value {
    json!({
        "type": "reasoning",
        "summary": [],
        "content": [{ "type": "reasoning_text", "text": text }],
        "encrypted_content": null,
    })
}

async fn count(engineer: &mut Connection, mut request: Value) -> u64 {
    for left_out in ["max_output_tokens", "store"] {
        request.as_object_mut().unwrap().remove(left_out);
    }
    let (status, body) = engineer
        .request("POST", "/v1/responses/input_tokens", Some(request))
        .await;
    assert_eq!(status, 200, "{body}");
    body["input_tokens"].as_u64().unwrap()
}

fn kinds(output: &Value) -> Vec<&str> {
    output
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_step_of_an_agents_task_comes_with_its_reasoning_and_goes_back_with_it() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_engineer(&running).await;

    let request = third_step();
    let (status, answered) = engineer
        .request("POST", "/v1/responses", Some(request.clone()))
        .await;
    assert_eq!(status, 200, "{answered}");
    let output = &answered["output"];
    assert_eq!(kinds(output), ["reasoning", "function_call"], "{answered}");
    let thought = &output[0]["content"][0];
    assert_eq!(thought["type"], "reasoning_text");
    assert!(!thought["text"].as_str().unwrap().is_empty());
    assert_eq!(output[0]["summary"], json!([]));
    assert!(output[0].get("encrypted_content").is_none());
    assert_eq!(output[1]["namespace"], "goals");
    assert_eq!(output[1]["name"], "get_goal");
    assert_eq!(answered["tools"][1], request["tools"][1]);
    assert_eq!(answered["reasoning"], request["reasoning"]);

    let mut next = request.clone();
    let items = next["input"].as_array_mut().unwrap();
    items.extend(output.as_array().unwrap().iter().cloned());
    items.push(json!({ "type": "function_call_output", "call_id": output[1]["call_id"], "output": "Four." }));
    let with_reasoning = count(&mut engineer, next.clone()).await;
    let place = request["input"].as_array().unwrap().len();
    next["input"].as_array_mut().unwrap().remove(place);
    assert!(count(&mut engineer, next).await < with_reasoning);

    let mut unasked = request.clone();
    unasked.as_object_mut().unwrap().remove("reasoning");
    unasked["reasoning"] = Value::Null;
    unasked["chat_template_kwargs"] = json!({ "enable_thinking": false });
    let (status, answered) = engineer
        .request("POST", "/v1/responses", Some(unasked))
        .await;
    assert_eq!(status, 200, "{answered}");
    assert_eq!(kinds(&answered["output"]), ["function_call"], "{answered}");
    assert_eq!(answered["reasoning"], Value::Null);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn streamed_reasoning_is_an_item_before_what_it_led_to() {
    let site = Site::prepare(|_| {});
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_engineer(&running).await;
    let mut with_tools = third_step();
    with_tools["stream"] = json!(true);
    let mut plain = with_tools.clone();
    for field in ["tools", "tool_choice"] {
        plain.as_object_mut().unwrap().remove(field);
    }
    plain["max_output_tokens"] = json!(12);
    for (request, last) in [(with_tools, "function_call"), (plain, "message")] {
        let mut whole = request.clone();
        let (status, _, bytes) = engineer.raw("POST", "/v1/responses", Some(request)).await;
        let sent = String::from_utf8(bytes.to_vec()).unwrap();
        assert_eq!(status, 200, "{sent}");
        let events = sse_events(&sent);
        for (number, (kind, data)) in events.iter().enumerate() {
            assert_eq!(data["sequence_number"], number);
            assert_eq!(data["type"], json!(kind));
        }
        let of_first: Vec<&str> = events
            .iter()
            .filter(|(_, data)| data["output_index"] == 0)
            .map(|(kind, _)| kind.as_str())
            .collect();
        assert_eq!(of_first[0], "response.output_item.added");
        assert_eq!(of_first[1], "response.content_part.added");
        let (deltas, end) = of_first[2..].split_at(of_first.len() - 5);
        assert!(!deltas.is_empty(), "{sent}");
        assert!(
            deltas
                .iter()
                .all(|kind| *kind == "response.reasoning_text.delta")
        );
        assert_eq!(
            end,
            [
                "response.reasoning_text.done",
                "response.content_part.done",
                "response.output_item.done"
            ]
        );
        let (_, ended) = events.last().unwrap();
        let output = &ended["response"]["output"];
        assert_eq!(kinds(output), ["reasoning", last], "{sent}");
        let streamed: String = events
            .iter()
            .filter(|(kind, _)| kind == "response.reasoning_text.delta")
            .map(|(_, data)| data["delta"].as_str().unwrap())
            .collect();
        assert_eq!(output[0]["content"][0]["text"], json!(streamed));
        let done: Vec<&Value> = events
            .iter()
            .filter(|(kind, _)| kind == "response.output_item.done")
            .map(|(_, data)| &data["item"])
            .collect();
        assert_eq!(json!(done), *output);

        // Whole, the same answer has items of the same kinds and endings.
        whole["stream"] = json!(false);
        let (status, answered) = engineer.request("POST", "/v1/responses", Some(whole)).await;
        assert_eq!(status, 200, "{answered}");
        let endings = |output: &Value| -> Vec<(Value, Value)> {
            let items = output.as_array().unwrap().iter();
            items
                .map(|item| (item["type"].clone(), item["status"].clone()))
                .collect()
        };
        assert_eq!(endings(&answered["output"]), endings(output), "{answered}");
    }
    running.stop().await;
}

/// The agent's own code for a conversation it has to shorten, with the room
/// for a whole answer in the count.
#[tokio::test(flavor = "multi_thread")]
async fn a_conversation_without_room_for_the_whole_answer_is_refused_on_request() {
    const CONTEXT: u32 = 512;
    let site = Site::prepare(|fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.context_tokens = CONTEXT;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(config(&site, BUDGET)).await;
    let mut engineer = as_engineer(&running).await;
    let request = |answer: u64| {
        json!({
            "model": MODEL_NAME,
            "input": "The meter reads four. ".repeat(20),
            "max_output_tokens": answer,
        })
    };
    let prompt = count(
        &mut engineer,
        json!({ "model": MODEL_NAME, "input": request(1)["input"] }),
    )
    .await;
    let room = u64::from(CONTEXT) - prompt;
    for (answer, header, expected) in [
        (room + 1, Some("refuse"), 400),
        (room + 1, None, 200),
        (8, Some("refuse"), 200),
        (8, Some("drop"), 400),
    ] {
        let mut headers = vec![("content-type", "application/json".to_string())];
        headers.extend(header.map(|value| ("anet-long-conversation", value.to_string())));
        let mut asked = request(answer);
        if expected == 200 && answer > 8 {
            asked["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        let (status, _, body) = engineer
            .bytes(
                "POST",
                "/v1/responses",
                &headers,
                serde_json::to_vec(&asked).unwrap(),
            )
            .await;
        assert_eq!(status, expected, "{answer} {header:?} {body}");
        if header == Some("refuse") && expected == 400 {
            assert_eq!(body["error"]["code"], "context_length_exceeded", "{body}");
            assert_eq!(
                body["error"]["message"],
                format!(
                    "prompt is too long: {} tokens > {CONTEXT} maximum",
                    prompt + answer
                )
            );
        }
    }
    running.stop().await;
}
