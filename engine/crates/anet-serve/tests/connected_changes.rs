//! Changes that answers prepare to a connected folder and that their person decides on
//! (specs/0177), on an engine whose rounds each test writes out. Needs `TEST_MODEL`.

mod common;

use common::connected_site::{CONTEXT, Lab, chat, with};
use common::scripted_engine::{MARKER, MODEL, Written};
use common::{Connection, records, sse_chunks, sse_events};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::SystemTime;

const LIST: &str = "eggs\nmilk\nbread\n";
const NEW_LIST: &str = "eggs\noat milk\nbread\n";
const REQUEST: &str = "Put oat milk on my shopping list instead of milk.";
const CHAT: &str = "/v1/chat/completions";
const WAITS: &str =
    "[A change to \"notes\" is waiting for your yes. See it and decide with: anet changes]";
const NOTHING: &str = "[Nothing was changed in \"notes\".]";

async fn with_list() -> Lab {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("shopping.txt", LIST);
    lab.connect_to_change(&["operator"]).await;
    lab
}

fn edit(old_text: &str, new_text: &str) -> Written {
    let arguments = json!({ "file": "shopping.txt", "old_text": old_text, "new_text": new_text });
    Written::Call("notes_edit", arguments)
}

fn read_list() -> Written {
    Written::Call("notes_read", json!({ "file": "shopping.txt" }))
}

fn one_edit() -> Vec<Vec<Written>> {
    vec![
        vec![read_list()],
        vec![edit("milk", "oat milk")],
        vec![Written::Text("I prepared it.")],
    ]
}

/// Everything of a folder that a change could leave a trace in.
fn everything_in(folder: &Path) -> BTreeMap<String, (Vec<u8>, SystemTime, bool)> {
    std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            let metadata = entry.metadata().unwrap();
            let contents = if metadata.is_file() {
                std::fs::read(entry.path()).unwrap()
            } else {
                Vec::new()
            };
            let name = entry.file_name().into_string().unwrap();
            let modified = metadata.modified().unwrap();
            (
                name,
                (contents, modified, metadata.permissions().readonly()),
            )
        })
        .collect()
}

async fn ask(lab: &Lab, person: &mut Connection, rounds: Vec<Vec<Written>>) -> Value {
    lab.engine.answer_with(rounds);
    let (status, answer) = person.request("POST", CHAT, Some(chat(REQUEST))).await;
    assert_eq!(status, 200, "{answer}");
    answer
}

fn text_of(answer: &Value) -> &str {
    answer["choices"][0]["message"]["content"].as_str().unwrap()
}

async fn listed(person: &mut Connection) -> Vec<Value> {
    let (status, listed) = person.request("GET", "/v1/changes", None).await;
    assert_eq!(status, 200, "{listed}");
    listed["data"].as_array().unwrap().clone()
}

async fn states(person: &mut Connection) -> Vec<String> {
    listed(person)
        .await
        .iter()
        .map(|change| change["state"].as_str().unwrap().to_string())
        .collect()
}

/// Reads the change as it is shown and answers it.
async fn decide(person: &mut Connection, shown_at: &str, decision: &str) -> (u16, Value) {
    let (status, shown) = person.request("GET", shown_at, None).await;
    assert_eq!(status, 200, "{shown}");
    let digest = json!({ "digest": shown["digest"] });
    person.request("POST", decision, Some(digest)).await
}

async fn say_yes(person: &mut Connection, number: u64) -> (u16, Value) {
    let shown_at = format!("/v1/changes/{number}");
    decide(person, &shown_at, &format!("{shown_at}/approve")).await
}

fn is_waiting(evidence: &Value, number: u64) {
    let calls = evidence.as_array().unwrap();
    assert_eq!(calls.len(), 2, "{evidence}");
    assert!(calls[0].get("change").is_none(), "{evidence}");
    assert_eq!(calls[1]["connection"], "notes");
    let expected = json!({ "number": number, "state": "waiting" });
    assert_eq!(calls[1]["change"], expected, "{evidence}");
}

/// CHG-3, CHG-12: on every route the answer ends with the engine's own line, the evidence
/// names the change, and nothing in the folder is different.
#[tokio::test(flavor = "multi_thread")]
async fn every_whole_answer_that_prepares_a_change_says_that_it_waits() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let before = everything_in(&lab.folder());
    let whole = format!("I prepared it.\n\n{WAITS}");

    let answer = ask(&lab, &mut operator, one_edit()).await;
    assert_eq!(text_of(&answer), whole);
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    is_waiting(&answer["evidence"], 1);

    lab.engine.answer_with(one_edit());
    let body = with(chat(REQUEST), "max_tokens", json!(64));
    let (_, answer) = operator.request("POST", "/v1/messages", Some(body)).await;
    assert_eq!(answer["content"][0]["text"], whole, "{answer}");
    is_waiting(&answer["evidence"], 2);

    lab.engine.answer_with(one_edit());
    let body = json!({ "model": MODEL, "input": REQUEST });
    let (_, answer) = operator.request("POST", "/v1/responses", Some(body)).await;
    assert_eq!(answer["output"][0]["content"][0]["text"], whole, "{answer}");
    is_waiting(&answer["evidence"], 3);

    lab.engine.answer_with(one_edit());
    let body = with(chat(REQUEST), "stream", json!(false));
    let (_, answer) = operator.request("POST", "/api/chat", Some(body)).await;
    assert_eq!(answer["message"]["content"], whole, "{answer}");
    is_waiting(&answer["evidence"], 4);

    assert_eq!(everything_in(&lab.folder()), before);
    assert_eq!(states(&mut operator).await, ["waiting"; 4]);
    lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_stream_that_prepares_a_change_ends_with_the_line() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let before = everything_in(&lab.folder());
    let streamed = with(chat(REQUEST), "stream", json!(true));
    let read = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
    let whole = format!("I prepared it.\n\n{WAITS}");

    lab.engine.answer_with(one_edit());
    let (_, _, body) = operator.raw("POST", CHAT, Some(streamed.clone())).await;
    let chunks = sse_chunks(&read(&body));
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, whole);
    is_waiting(&chunks.last().unwrap()["evidence"], 1);

    lab.engine.answer_with(one_edit());
    let body = with(streamed.clone(), "max_tokens", json!(64));
    let (_, _, body) = operator.raw("POST", "/v1/messages", Some(body)).await;
    let events = sse_events(&read(&body));
    let text: String = events
        .iter()
        .filter_map(|(_, event)| event["delta"]["text"].as_str())
        .collect();
    assert_eq!(text, whole);
    let delta = events.iter().find(|(name, _)| name == "message_delta");
    is_waiting(&delta.unwrap().1["evidence"], 2);

    lab.engine.answer_with(one_edit());
    let body = json!({ "model": MODEL, "input": REQUEST, "stream": true });
    let (_, _, body) = operator.raw("POST", "/v1/responses", Some(body)).await;
    let events = sse_events(&read(&body));
    let completed = events.iter().find(|(name, _)| name == "response.completed");
    let response = &completed.unwrap().1["response"];
    assert_eq!(response["output"][0]["content"][0]["text"], whole);
    is_waiting(&response["evidence"], 3);

    lab.engine.answer_with(one_edit());
    let (_, _, body) = operator.raw("POST", "/api/chat", Some(streamed)).await;
    let body = read(&body);
    let lines: Vec<Value> = body
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let text: String = lines
        .iter()
        .filter_map(|line| line["message"]["content"].as_str())
        .collect();
    assert_eq!(text, whole);
    is_waiting(&lines.last().unwrap()["evidence"], 4);

    assert_eq!(everything_in(&lab.folder()), before);
    lab.running.stop().await;
}

/// CHG-14, CHG-15, CHG-17, CHG-21, CHG-25, CHG-28.
#[tokio::test(flavor = "multi_thread")]
async fn a_change_is_made_on_a_yes_to_what_was_shown_and_can_be_taken_back() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let list = lab.folder().join("shopping.txt");
    ask(&lab, &mut operator, one_edit()).await;

    let (_, shown) = operator.request("GET", "/v1/changes/1", None).await;
    let text = shown["text"].as_str().unwrap();
    for part in [
        "Prepared for operator",
        "-     2  milk",
        "+     2  oat milk",
        "lines 1 to 3",
    ] {
        assert!(text.contains(part), "{part}\n{text}");
    }
    let other = json!({ "digest": "0".repeat(64) });
    let approve = "/v1/changes/1/approve";
    let (status, answer) = operator.request("POST", approve, Some(other)).await;
    assert_eq!(status, 409, "{answer}");
    let (status, _) = operator.request("POST", approve, Some(json!({}))).await;
    assert_eq!(status, 400);
    assert_eq!(std::fs::read_to_string(&list).unwrap(), LIST);

    let (status, made) = say_yes(&mut operator, 1).await;
    assert_eq!((status, &made["state"]), (200, &json!("made")), "{made}");
    assert_eq!(std::fs::read_to_string(&list).unwrap(), NEW_LIST);
    let digest = json!({ "digest": shown["digest"] });
    let (status, _) = operator.request("POST", approve, Some(digest)).await;
    assert_eq!(status, 409);

    let undo = "/v1/changes/1/undo";
    let (status, back) = decide(&mut operator, undo, undo).await;
    assert_eq!(
        (status, &back["state"]),
        (200, &json!("taken_back")),
        "{back}"
    );
    assert_eq!(std::fs::read_to_string(&list).unwrap(), LIST);

    let mut seen = Vec::new();
    for record in records(&lab.site, &lab.running.log) {
        let event = record["event"].as_str().unwrap().to_string();
        if event.starts_with("change_") {
            assert_eq!(record["fields"]["connection"], "notes", "{record}");
            assert_eq!(record["fields"]["change"], "1", "{record}");
            assert_eq!(record["fields"]["count"], "1", "{record}");
            seen.push(event);
        }
    }
    let expected = [
        "change_prepared",
        "change_approved",
        "change_made",
        "change_taken_back",
    ];
    assert_eq!(seen, expected);
    let log_text = json!(records(&lab.site, &lab.running.log)).to_string();
    for private in ["shopping", "milk", lab.folder().to_str().unwrap()] {
        assert!(!log_text.contains(private), "the log holds {private:?}");
    }
    lab.running.stop().await;
}

/// CHG-7, CHG-8, CHG-20.
#[tokio::test(flavor = "multi_thread")]
async fn one_answer_makes_one_change_and_a_yes_ends_what_touches_the_same_file() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let rounds = vec![
        vec![edit("milk", "oat milk"), edit("no such line", "x")],
        vec![read_list(), edit("bread", "rye bread")],
        vec![Written::Text("Both are prepared.")],
    ];
    let answer = ask(&lab, &mut operator, rounds).await;
    let evidence = answer["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 4, "{answer}");
    assert_eq!(evidence[0]["change"]["number"], 1);
    assert_eq!(evidence[1]["change"], json!({ "state": "not_kept" }));
    assert!(evidence[1]["error"].is_string());
    assert_eq!(evidence[2]["sees_prepared_change"], true);
    assert_eq!(evidence[3]["change"]["number"], 1);
    let prompts = lab.engine.tool_prompts();
    let read = prompts[2].messages[5]["content"].as_str().unwrap();
    assert!(read.contains("oat milk"), "{read}");
    let prepared = prompts[1].messages[2]["content"].as_str().unwrap();
    assert!(prepared.contains("not made yet"), "{prepared}");

    ask(&lab, &mut operator, one_edit()).await;
    let (_, shown) = operator.request("GET", "/v1/changes/2", None).await;
    assert!(shown["text"].as_str().unwrap().contains("waiting change 1"));
    assert_eq!(say_yes(&mut operator, 1).await.0, 200);
    let list = std::fs::read_to_string(lab.folder().join("shopping.txt")).unwrap();
    assert_eq!(list, "eggs\noat milk\nrye bread\n");
    assert_eq!(states(&mut operator).await, ["made", "out_of_date"]);
    lab.running.stop().await;
}

/// CHG-7, CHG-13: what was asked for and did not come about is said by the engine.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_that_changed_nothing_says_so_and_keeps_nothing() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let claims = || vec![Written::Text("Done, I changed it.")];
    let create_marked = json!({ "file": MARKER, "text": "x" });
    for calls in [
        vec![edit("no such line", "x")],
        vec![edit("milk", "oat milk"), edit("oat milk", "milk")],
        vec![Written::Call("notes_create", create_marked)],
    ] {
        let answer = ask(&lab, &mut operator, vec![calls, claims()]).await;
        assert_eq!(
            text_of(&answer),
            format!("Done, I changed it.\n\n{NOTHING}")
        );
        for call in answer["evidence"].as_array().unwrap() {
            assert_eq!(call["change"], json!({ "state": "not_kept" }), "{call}");
        }
    }

    // Only a look at the list asks for no change, so the engine adds nothing.
    let answer = ask(&lab, &mut operator, vec![vec![read_list()], claims()]).await;
    assert_eq!(text_of(&answer), "Done, I changed it.");

    // An answer that ends in an error leaves nothing.
    let mut rounds = vec![vec![edit("milk", "oat milk")]];
    rounds.extend(vec![vec![read_list()]; 8]);
    lab.engine.answer_with(rounds);
    let (status, _) = operator.request("POST", CHAT, Some(chat(REQUEST))).await;
    assert_eq!(status, 500);
    assert!(listed(&mut operator).await.is_empty());
    lab.running.stop().await;
}

/// CHG-7: a client that leaves while the answer is written.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_takes_its_change_along() {
    let lab = with_list().await;
    lab.engine.answer_with(vec![
        vec![edit("milk", "oat milk")],
        vec![Written::Text("I pre"), Written::Waits],
    ]);
    let mut leaving = lab.operator().await;
    let body = with(chat(REQUEST), "stream", json!(true));
    let mut stream = leaving
        .open_request("POST", CHAT, Some(body))
        .await
        .into_body();
    // The text is written after the call has run.
    let mut seen = String::new();
    while !seen.contains("I pre") {
        let frame = stream.frame().await.unwrap().unwrap();
        seen.push_str(&String::from_utf8_lossy(&frame.into_data().unwrap()));
    }
    drop(stream);
    drop(leaving);
    let mut operator = lab.operator().await;
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(listed(&mut operator).await.is_empty());
    lab.running.stop().await;
}

/// CHG-13: the engine's own lines do not come back to the model, and the rest does.
#[tokio::test(flavor = "multi_thread")]
async fn the_engines_lines_are_taken_out_of_earlier_answers() {
    let lab = with_list().await;
    let mut operator = lab.operator().await;
    let body = json!({ "model": MODEL, "messages": [
        { "role": "user", "content": REQUEST },
        { "role": "assistant", "content": format!("I prepared it.\n\n{WAITS}") },
        { "role": "user", "content": format!("What does this mean? {WAITS}") },
    ]});
    lab.engine
        .answer_with(vec![vec![Written::Text("Have a look.")]]);
    let (status, answer) = operator.request("POST", CHAT, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    let messages = &lab.engine.tool_prompts()[0].messages;
    assert_eq!(messages[1]["content"], "I prepared it.");
    assert!(messages[2]["content"].as_str().unwrap().ends_with(WAITS));
    lab.running.stop().await;
}

/// CHG-18, CHG-30.
#[tokio::test(flavor = "multi_thread")]
async fn only_the_person_who_asked_sees_a_change_and_only_while_it_is_theirs() {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("shopping.txt", LIST);
    lab.connect_to_change(&["operator", "engineer"]).await;
    let mut operator = lab.operator().await;
    let mut engineer = lab.running.connect().await;
    engineer.login("engineer").await;
    ask(&lab, &mut operator, one_edit()).await;

    assert!(listed(&mut engineer).await.is_empty());
    let (status, theirs) = engineer.request("GET", "/v1/changes/1", None).await;
    let (missing_status, missing) = engineer.request("GET", "/v1/changes/7", None).await;
    assert_eq!((status, missing_status), (404, 404));
    let as_missing = theirs.to_string().replace("change 1", "change 7");
    assert_eq!(as_missing, missing.to_string());
    let (_, shown) = operator.request("GET", "/v1/changes/1", None).await;
    let digest = json!({ "digest": shown["digest"] });
    for decision in ["approve", "decline", "undo"] {
        let route = format!("/v1/changes/1/{decision}");
        let (status, _) = engineer.request("POST", &route, Some(digest.clone())).await;
        assert_eq!(status, 404, "{decision}");
    }

    // The connection is for the operator no more, so the change is gone.
    lab.connect_to_change(&["engineer"]).await;
    assert_eq!(states(&mut operator).await, ["dropped"]);
    let (status, _) = operator
        .request("POST", "/v1/changes/1/approve", Some(digest))
        .await;
    assert_eq!(status, 409);

    // It is no more to change, and then no more connected.
    lab.connect_to_change(&["operator"]).await;
    ask(&lab, &mut operator, one_edit()).await;
    lab.connect("notes", lab.folder()).await;
    assert_eq!(states(&mut operator).await, ["dropped"; 2]);
    lab.connect_to_change(&["operator"]).await;
    ask(&lab, &mut operator, one_edit()).await;
    ask(&lab, &mut operator, one_edit()).await;
    assert_eq!(say_yes(&mut operator, 3).await.0, 200);
    lab.write("shopping.txt", LIST);
    let (status, answer) = lab.manage("DELETE", "notes", None).await;
    assert_eq!(status, 200, "{answer}");
    let (status, refused) = operator.request("GET", "/v1/changes/3/undo", None).await;
    assert_eq!(status, 403, "{refused}");
    let list = std::fs::read_to_string(lab.folder().join("shopping.txt")).unwrap();
    assert_eq!(list, LIST);
    lab.running.stop().await;
}

/// CHG-1, CHG-2, CHG-31.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_changes_nothing_unless_it_is_connected_so() {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("shopping.txt", LIST);
    lab.connect_notes().await;
    let mut operator = lab.operator().await;
    let answer = ask(&lab, &mut operator, one_edit()).await;
    assert_eq!(text_of(&answer), "I prepared it.");
    let names = |lab: &Lab| -> Vec<Value> {
        let prompts = lab.engine.tool_prompts();
        prompts[0]
            .tools
            .iter()
            .map(|tool| tool["function"]["name"].clone())
            .collect()
    };
    assert_eq!(names(&lab), ["notes_search", "notes_read"]);
    lab.connect_to_change(&["operator"]).await;
    ask(&lab, &mut operator, one_edit()).await;
    let all = ["notes_search", "notes_read", "notes_create", "notes_edit"];
    assert_eq!(names(&lab), all);

    let home = std::env::home_dir().unwrap();
    for (path, reason) in [
        (home.as_path(), "Documents"),
        (Path::new("/usr/share"), "system"),
    ] {
        let wanted = json!({ "path": path, "may_change": true });
        let (status, refused) = lab.manage("PUT", "other", Some(wanted)).await;
        assert_eq!(status, 400, "{refused}");
        assert!(refused.to_string().contains(reason), "{refused}");
    }
    let wanted = json!({ "command": ["/bin/cat"], "may_change": true });
    let (status, refused) = lab.manage("PUT", "other", Some(wanted)).await;
    assert_eq!(status, 400, "{refused}");
    assert!(refused.to_string().contains("a folder only"), "{refused}");
    lab.running.stop().await;
}
