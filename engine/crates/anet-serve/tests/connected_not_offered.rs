//! An answer names the connections its model was not offered, and why (specs/0201, WIC-4), on
//! an engine whose rounds each test writes out. Needs `TEST_MODEL`.

mod common;

use common::connected_site::{CONTEXT, FLAT, Lab, QUESTION, chat, read_flat, with};
use common::scripted_engine::{MODEL, Written};
use common::{sse_chunks, sse_events};
use serde_json::{Value, json};

const FIELD: &str = "connections_not_offered";
/// A context that holds the question and no tool beside it.
const SMALL_CONTEXT: u32 = 700;

/// The models that are not offered the folder, and the reason an answer gives.
const NOT_OFFERING: [(Option<bool>, u32, &str); 3] = [
    (Some(false), CONTEXT, "no_tool_format"),
    (None, CONTEXT, "no_tool_format"),
    (Some(true), SMALL_CONTEXT, "no_room"),
];

async fn lab_with_notes(has_own_tool_format: Option<bool>, context_tokens: u32) -> Lab {
    let lab = Lab::new(has_own_tool_format, context_tokens).await;
    lab.write("flat.txt", FLAT);
    lab.connect_notes().await;
    lab
}

fn notes_for(reason: &str) -> Value {
    json!([{ "connection": "notes", "reason": reason }])
}

fn plain() -> Vec<Vec<Written>> {
    vec![vec![Written::Text("I do not know.")]]
}

#[tokio::test(flavor = "multi_thread")]
async fn every_whole_answer_names_the_connection_its_model_was_not_offered() {
    for (has_own_tool_format, context_tokens, reason) in NOT_OFFERING {
        let lab = lab_with_notes(has_own_tool_format, context_tokens).await;
        let mut operator = lab.operator().await;
        let bodies = [
            ("/v1/chat/completions", chat(QUESTION)),
            (
                "/v1/messages",
                with(chat(QUESTION), "max_tokens", json!(64)),
            ),
            (
                "/v1/responses",
                json!({ "model": MODEL, "input": QUESTION }),
            ),
            ("/api/chat", with(chat(QUESTION), "stream", json!(false))),
        ];
        for (route, body) in bodies {
            lab.engine.answer_with(plain());
            let (status, answer) = operator.request("POST", route, Some(body)).await;
            assert_eq!(status, 200, "{route} {reason}: {answer}");
            assert_eq!(answer[FIELD], notes_for(reason), "{route}: {answer}");
            assert!(answer.get("evidence").is_none(), "{route}: {answer}");
        }
        for prompt in lab.engine.prompts() {
            assert!(prompt.tools.is_none());
        }
        lab.running.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_stream_names_it_where_the_answer_ends() {
    let text_of = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
    for (has_own_tool_format, context_tokens, reason) in NOT_OFFERING {
        let lab = lab_with_notes(has_own_tool_format, context_tokens).await;
        let mut operator = lab.operator().await;
        let streamed = with(chat(QUESTION), "stream", json!(true));

        lab.engine.answer_with(plain());
        let (_, _, body) = operator
            .raw("POST", "/v1/chat/completions", Some(streamed.clone()))
            .await;
        let chunks = sse_chunks(&text_of(&body));
        let (last, earlier) = chunks.split_last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "stop", "{last}");
        assert_eq!(last[FIELD], notes_for(reason), "{last}");
        assert!(earlier.iter().all(|chunk| chunk.get(FIELD).is_none()));

        lab.engine.answer_with(plain());
        let body = with(streamed.clone(), "max_tokens", json!(64));
        let (_, _, body) = operator.raw("POST", "/v1/messages", Some(body)).await;
        let events = sse_events(&text_of(&body));
        let (_, delta) = events
            .iter()
            .find(|(name, _)| name == "message_delta")
            .unwrap();
        assert_eq!(delta[FIELD], notes_for(reason), "{delta}");

        lab.engine.answer_with(plain());
        let body = json!({ "model": MODEL, "input": QUESTION, "stream": true });
        let (_, _, body) = operator.raw("POST", "/v1/responses", Some(body)).await;
        let events = sse_events(&text_of(&body));
        let (_, completed) = events
            .iter()
            .find(|(name, _)| name == "response.completed")
            .unwrap();
        assert_eq!(
            completed["response"][FIELD],
            notes_for(reason),
            "{completed}"
        );

        lab.engine.answer_with(plain());
        let (_, _, body) = operator.raw("POST", "/api/chat", Some(streamed)).await;
        let body = text_of(&body);
        let last: Value = serde_json::from_str(body.lines().last().unwrap()).unwrap();
        assert_eq!(last["done"], true, "{last}");
        assert_eq!(last[FIELD], notes_for(reason), "{last}");
        lab.running.stop().await;
    }
}

/// CNX-3, CNX-14, CNX-17: nothing is named where the caller may use no connection, where the
/// caller asked for an answer without them, and where the model was offered them.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_names_no_connection_that_was_not_the_models_to_read() {
    let route = "/v1/chat/completions";
    for has_own_tool_format in [Some(false), Some(true)] {
        let lab = Lab::new(has_own_tool_format, CONTEXT).await;
        lab.write("flat.txt", FLAT);
        let mut operator = lab.operator().await;

        // A site with no connection.
        lab.engine.answer_with(plain());
        let (status, answer) = operator.request("POST", route, Some(chat(QUESTION))).await;
        assert_eq!(status, 200, "{answer}");
        assert!(answer.get(FIELD).is_none(), "{answer}");

        lab.connect_notes().await;
        // An engineer is not among those the connection is for.
        let mut engineer = lab.running.connect().await;
        engineer.login("engineer").await;
        lab.engine.answer_with(plain());
        let (_, answer) = engineer.request("POST", route, Some(chat(QUESTION))).await;
        assert!(answer.get(FIELD).is_none(), "{answer}");

        // The caller's own tools, and an answer asked for without a call or in a shape.
        let own_tool = json!([{ "type": "function", "function": { "name": "look" } }]);
        for body in [
            with(chat(QUESTION), "tools", own_tool),
            with(chat(QUESTION), "tool_choice", json!("none")),
            with(
                chat(QUESTION),
                "response_format",
                json!({ "type": "json_object" }),
            ),
        ] {
            lab.engine.answer_with(plain());
            let (status, answer) = operator.request("POST", route, Some(body)).await;
            assert_eq!(status, 200, "{answer}");
            assert!(answer.get(FIELD).is_none(), "{answer}");
        }
        lab.running.stop().await;
    }

    let lab = lab_with_notes(Some(true), CONTEXT).await;
    lab.engine
        .answer_with(vec![vec![read_flat()], vec![Written::Text("It is 900.")]]);
    let (status, answer) = lab
        .operator()
        .await
        .request("POST", route, Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert!(answer.get(FIELD).is_none(), "{answer}");
    assert_eq!(answer["evidence"][0]["connection"], "notes");
    lab.running.stop().await;
}
