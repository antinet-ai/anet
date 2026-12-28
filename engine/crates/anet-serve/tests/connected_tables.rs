//! Questions over a table in the conversation (specs/0186), on an engine whose rounds each test
//! writes out and with a reader that gives a fixed answer. Needs `TEST_MODEL`.
#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use anet_connections::HelperProgram;
use anet_explain::tool_conversation::ToolChoice;
use anet_serve::ConnectionsConfig;
use anet_trust::Sha256Digest;
use common::connected_site::{CONTEXT, FLAT, Lab, chat, no_helpers, read_flat, with};
use common::scripted_engine::{MARKER, MODEL, Written};
use common::{events_named, records, sse_chunks, sse_events};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const TABLE: &str = "City;State;Count\nIzmir;open;3\nAnkara;open;4\nBursa;closed;5\nVan;open;6\n\
    Mus;open;7\nTotal;;25";
const QUESTION: &str = "How many are there?";
const STATEMENT: &str = "SELECT sum(count) FROM table_1";
const RESULT: &str = "sum(count)\n25\n1 row";
/// Answers as the reader does: refuses a statement about `missing` and one
/// `FROM table`, waits for ever on one about `endless`, and gives
/// [`RESULT`] to any other.
const FIXED_READER: &str = r#"
    IFS= read -r -d '' request
    case "$request" in
        *endless*) while :; do :; done ;;
        *missing*) printf '%s' '{"Err":{"database":"no such column: missing"}}' ;;
        *'FROM table"'*) printf '%s' '{"Err":{"database":"near \"table\": syntax error"}}' ;;
        *) printf '%s' '{"Ok":{"text":"sum(count)\n25\n1 row","sources":[{"kind":"query","statement":"SELECT sum(count) FROM table_1","row_count":1}],"was_cut":false}}' ;;
    esac
"#;

async fn lab_with(has_own_tool_format: Option<bool>, context_tokens: u32) -> Lab {
    let reader = HelperProgram {
        executable: "/bin/bash".into(),
        arguments: vec!["-c".into(), FIXED_READER.into()],
    };
    let helpers = ConnectionsConfig {
        database_reader: reader,
        ..no_helpers()
    };
    Lab::with_helpers(has_own_tool_format, context_tokens, helpers).await
}

async fn lab() -> Lab {
    lab_with(Some(true), CONTEXT).await
}

fn asked() -> Value {
    chat(&format!("{TABLE}\n\n{QUESTION}"))
}

fn query(statement: &str) -> Written {
    Written::Call("query_table", json!({ "sql": statement }))
}

fn not_about_the_table() -> Written {
    Written::Call("answer_without_table", json!({}))
}

fn queried_and_answered() -> Vec<Vec<Written>> {
    vec![vec![query(STATEMENT)], vec![Written::Text("There are 25.")]]
}

fn names_of(tools: &[Value]) -> Vec<&str> {
    tools
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect()
}

/// What the model was told of the calls of its last round.
fn last_result(lab: &Lab) -> String {
    let prompts = lab.engine.tool_prompts();
    let last = prompts.last().unwrap().messages.last().unwrap();
    last["content"].as_str().unwrap().to_string()
}

fn is_the_query(evidence: &Value) {
    assert_eq!(evidence.as_array().map(Vec::len), Some(1), "{evidence}");
    let read = &evidence[0];
    assert_eq!(read["connection"], "this conversation");
    assert_eq!(read["tool"], "query_table");
    assert_eq!(read["arguments"], json!({ "sql": STATEMENT }));
    assert_eq!(read["sources"][0]["row_count"], 1);
    assert_eq!(read["totals_left_out"], json!(["table_1"]));
    assert_eq!(
        read["result_sha256"],
        json!(Sha256Digest::of_bytes(RESULT.as_bytes()))
    );
}

/// TQA-2, TQA-3, TQA-7, TQA-11, TQA-15. The engineer may use no connection.
#[tokio::test(flavor = "multi_thread")]
async fn every_route_answers_from_a_query_for_every_caller() {
    let lab = lab().await;
    let mut engineer = lab.running.connect().await;
    engineer.login("engineer").await;
    let text = format!("{TABLE}\n\n{QUESTION}");
    let responses = json!({ "model": MODEL, "input": text });
    for (route, body) in [
        (CHAT, asked()),
        ("/v1/messages", with(asked(), "max_tokens", json!(128))),
        ("/v1/responses", responses),
        ("/api/chat", with(asked(), "stream", json!(false))),
    ] {
        lab.engine.answer_with(queried_and_answered());
        let (status, answer) = engineer.request("POST", route, Some(body)).await;
        assert_eq!(status, 200, "{route}: {answer}");
        assert!(answer.to_string().contains("There are 25."), "{answer}");
        assert!(!answer.to_string().contains("answer_without_table"));
        is_the_query(&answer["evidence"]);

        let prompts = lab.engine.tool_prompts();
        assert_eq!(prompts.len(), 2);
        assert_eq!(
            names_of(&prompts[0].tools),
            ["query_table", "answer_without_table"]
        );
        assert_eq!(prompts[0].choice, ToolChoice::Required);
        assert_eq!(prompts[1].choice, ToolChoice::Auto);
        assert_eq!(
            prompts[0].tools, prompts[1].tools,
            "the prompt's head stays"
        );
        assert_eq!(prompts[0].messages[0]["content"], text);
        let description = &prompts[0].tools[0]["function"]["description"];
        let description = description.as_str().unwrap();
        assert!(
            description.contains("Table table_1, 5 rows"),
            "{description}"
        );
        assert_eq!(last_result(&lab), RESULT);
    }
    lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_stream_ends_with_the_query_as_evidence() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    let streamed = with(asked(), "stream", json!(true));
    let input = format!("{TABLE}\n\n{QUESTION}");
    let responses = json!({ "model": MODEL, "input": input, "stream": true });
    for (route, body) in [
        (CHAT, streamed.clone()),
        (
            "/v1/messages",
            with(streamed.clone(), "max_tokens", json!(128)),
        ),
        ("/v1/responses", responses),
        ("/api/chat", streamed),
    ] {
        lab.engine.answer_with(queried_and_answered());
        let (_, _, bytes) = operator.raw("POST", route, Some(body)).await;
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("There are 25."), "{route}: {text}");
        let event = |wanted: &str| {
            let events = sse_events(&text);
            let (_, event) = events.iter().find(|(name, _)| name == wanted).unwrap();
            event.clone()
        };
        let evidence = match route {
            CHAT => sse_chunks(&text).last().unwrap()["evidence"].clone(),
            "/v1/messages" => event("message_delta")["evidence"].clone(),
            "/v1/responses" => event("response.completed")["response"]["evidence"].clone(),
            _ => {
                let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
                last["evidence"].clone()
            }
        };
        is_the_query(&evidence);
    }
    lab.running.stop().await;
}

/// TQA-2, TQA-12, TQA-13.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_is_offered_where_the_request_or_the_site_says_so() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    let shape = json!({ "type": "json_object" });
    let broken = TABLE.replace("Van;open;6", "Van;open;6;1");
    let lines = "one\ntwo\nthree\nfour\nfive\nsix\nseven";
    for body in [
        with(asked(), "tool_choice", json!("none")),
        with(asked(), "response_format", shape),
        // A call would use up so short an answer.
        with(asked(), "max_tokens", json!(127)),
        chat(QUESTION),
        chat(lines),
        chat(&broken),
    ] {
        lab.engine.answer_with(vec![vec![Written::Text("Hello.")]]);
        let (status, answer) = operator.request("POST", CHAT, Some(body)).await;
        assert_eq!(status, 200, "{answer}");
        assert!(lab.engine.prompts()[0].tools.is_none());
        assert!(answer.get("evidence").is_none());
    }

    let own_tool = json!([{ "type": "function", "function": { "name": "query_table" } }]);
    let own_call = Written::Call("query_table", json!({}));
    lab.engine.answer_with(vec![vec![own_call]]);
    let body = with(asked(), "tools", own_tool);
    let (_, answer) = operator.request("POST", CHAT, Some(body)).await;
    assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(lab.engine.tool_prompts()[0].tools.len(), 1);

    let mut admin = lab.running.connect().await;
    admin.login("configure-admin").await;
    let (_, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(settings["serve"]["query_tables"], true, "{settings}");
    settings["serve"]["query_tables"] = json!(false);
    let (status, answer) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{answer}");
    lab.engine.answer_with(vec![vec![Written::Text("Hello.")]]);
    operator.request("POST", CHAT, Some(asked())).await;
    assert!(lab.engine.prompts()[0].tools.is_none());
    lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_without_a_format_or_without_room_reads_the_text() {
    for (has_own_tool_format, context_tokens) in
        [(Some(false), CONTEXT), (None, CONTEXT), (Some(true), 800)]
    {
        let lab = lab_with(has_own_tool_format, context_tokens).await;
        lab.engine.answer_with(vec![vec![Written::Text("25.")]]);
        let mut operator = lab.operator().await;
        let (status, answer) = operator.request("POST", CHAT, Some(asked())).await;
        assert_eq!(status, 200, "{answer}");
        assert!(lab.engine.prompts()[0].tools.is_none());
        lab.running.stop().await;
    }
}

/// TQA-15.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_is_not_about_the_table_is_answered_and_leaves_no_trace() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    for stream in [false, true] {
        lab.engine.answer_with(vec![
            vec![not_about_the_table()],
            vec![Written::Text("Hello.")],
        ]);
        let body = with(asked(), "stream", json!(stream));
        let (_, _, bytes) = operator.raw("POST", CHAT, Some(body)).await;
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("Hello."), "{text}");
        for trace in ["evidence", "answer_without_table", "tool_calls"] {
            assert!(!text.contains(trace), "{trace}: {text}");
        }
        assert_eq!(last_result(&lab), "Answer the request now.");
    }
    assert!(events_named(&lab.site, &lab.running.log, "connection_used").is_empty());

    // Beside a query it does nothing, and in a later round it is refused.
    lab.engine.answer_with(vec![
        vec![query(STATEMENT), not_about_the_table()],
        vec![not_about_the_table()],
        vec![Written::Text("There are 25.")],
    ]);
    let (_, answer) = operator.request("POST", CHAT, Some(asked())).await;
    is_the_query(&answer["evidence"]);
    let messages = lab.engine.tool_prompts()[1].messages.clone();
    let beside = messages[3]["content"].as_str().unwrap();
    assert!(beside.contains("a query was made beside it"), "{beside}");
    assert!(last_result(&lab).contains("for the first call only"));
    lab.running.stop().await;
}

/// TQA-15, for a runtime that cannot be held to a call.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_cannot_be_held_to_a_call_is_offered_the_query_freely() {
    let lab = lab().await;
    lab.engine.cannot_be_held_to_a_call();
    let mut operator = lab.operator().await;
    for stream in [false, true] {
        lab.engine.answer_with(queried_and_answered());
        let body = with(asked(), "stream", json!(stream));
        let (status, _, bytes) = operator.raw("POST", CHAT, Some(body)).await;
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert_eq!(status, 200, "{text}");
        assert!(
            text.contains("There are 25.") && text.contains("evidence"),
            "{text}"
        );
        let prompts = lab.engine.tool_prompts();
        assert_eq!(prompts[0].choice, ToolChoice::Auto);
        assert_eq!(
            names_of(&prompts[0].tools),
            ["query_table", "answer_without_table"]
        );
    }
    lab.running.stop().await;
}

/// TQA-9, TQA-11.
#[tokio::test(flavor = "multi_thread")]
async fn a_statement_that_failed_is_explained_and_not_run_again() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![query("SELECT missing FROM table_1")],
        vec![query("SELECT  missing\nFROM table_1;")],
        vec![query(STATEMENT)],
        vec![Written::Text("There are 25.")],
    ]);
    let (status, answer) = operator.request("POST", CHAT, Some(asked())).await;
    assert_eq!(status, 200, "{answer}");
    let evidence = answer["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 2, "the second was not run: {answer}");
    let why = "The call failed: the database refused the statement: no such column: missing";
    assert_eq!(evidence[0]["error"], why);
    let prompts = lab.engine.tool_prompts();
    let told = prompts[1].messages.last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        told.contains("no such column: missing. Nothing was read"),
        "{told}"
    );
    assert!(
        told.contains("does not hold it. There is table_1"),
        "{told}"
    );
    let second = &prompts[2];
    let result = second.messages.last().unwrap()["content"].as_str().unwrap();
    assert!(result.contains("failed before"), "{result}");

    let used = events_named(&lab.site, &lab.running.log, "connection_used");
    let outcomes: Vec<&Value> = used
        .iter()
        .map(|event| &event["fields"]["outcome"])
        .collect();
    assert_eq!(outcomes, ["failed", "answered"]);
    assert_eq!(used[1]["fields"]["connection"], "this conversation");
    let log_text = json!(records(&lab.site, &lab.running.log)).to_string();
    for private in ["Izmir", "SELECT", "missing", QUESTION] {
        assert!(!log_text.contains(private), "the log holds {private:?}");
    }
    lab.running.stop().await;
}

/// TQA-9: a statement may be wrong in more than one name.
#[tokio::test(flavor = "multi_thread")]
async fn every_wrong_name_of_a_statement_is_told_at_once() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![query("SELECT Water Cut FROM table")],
        vec![Written::Text("I do not know.")],
    ]);
    let table = "Well;Water cut\nA;1\nB;2\nC;3\nD;4\nE;5\n\nWhich is the wettest?";
    let (status, answer) = operator.request("POST", CHAT, Some(chat(table))).await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let told = prompts[1].messages.last().unwrap()["content"]
        .as_str()
        .unwrap();
    assert!(
        told.contains(
            ". The table's name is table_1: write FROM table_1. Write water_cut for \
             'Water cut'. Nothing was read; call query_table again now with that corrected. \
             There is table_1 with the columns well, water_cut."
        ),
        "{told}"
    );
    lab.running.stop().await;
}

/// TQA-2, TQA-15: beside connections, whose number the query does not change.
#[tokio::test(flavor = "multi_thread")]
async fn a_query_stands_beside_the_connections() {
    let lab = lab().await;
    lab.write("flat.txt", FLAT);
    lab.connect_notes().await;
    let mut admin = lab.running.connect().await;
    admin.login("configure-admin").await;
    let (_, mut settings) = admin.request("GET", "/v1/settings", None).await;
    settings["serve"]["max_offered_tools"] = json!(2);
    let (status, answer) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{answer}");
    std::fs::create_dir(lab.place.path().join("more")).unwrap();
    lab.connect("more", lab.place.path().join("more")).await;

    let mut operator = lab.operator().await;
    lab.engine.answer_with(vec![
        vec![query(STATEMENT), read_flat()],
        vec![Written::Text("25 and 900.")],
    ]);
    let (status, answer) = operator.request("POST", CHAT, Some(asked())).await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let names = names_of(&prompts[0].tools);
    assert_eq!(names.len(), 4, "{names:?}");
    assert_eq!(
        names[1..],
        ["find-tools", "query_table", "answer_without_table"]
    );
    assert_eq!(prompts[0].choice, ToolChoice::Required);
    let connections: Vec<&Value> = answer["evidence"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| &call["connection"])
        .collect();
    assert_eq!(connections[0], "this conversation", "{answer}");
    lab.running.stop().await;
}

/// TQA-7: text the model may not be shown in a tool.
#[tokio::test(flavor = "multi_thread")]
async fn text_that_only_the_engine_may_write_is_left_out_of_the_description() {
    let lab = lab().await;
    let mut operator = lab.operator().await;
    lab.engine.answer_with(queried_and_answered());
    let table = TABLE.replace("closed", MARKER);
    let (status, answer) = operator.request("POST", CHAT, Some(chat(&table))).await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let description = prompts[0].tools[0]["function"]["description"]
        .as_str()
        .unwrap();
    assert!(!description.contains(MARKER), "{description}");
    assert!(description.contains("state TEXT, NULL") || description.contains("state TEXT; count"));
    assert!(description.contains("'Izmir'"), "{description}");
    lab.running.stop().await;
}

/// CNX-11, with a caller who leaves while a query runs.
#[tokio::test(flavor = "multi_thread")]
async fn a_query_ends_when_its_caller_leaves() {
    let lab = lab().await;
    lab.engine
        .answer_with(vec![vec![query("SELECT endless FROM table_1")]]);
    let mut operator = lab.operator().await;
    let call = operator.raw("POST", CHAT, Some(asked()));
    let answered = tokio::time::timeout(std::time::Duration::from_secs(2), call).await;
    assert!(answered.is_err(), "the call was answered");
    drop(operator);
    let left = std::time::Instant::now();
    loop {
        let used = events_named(&lab.site, &lab.running.log, "connection_used");
        if let Some(event) = used.first() {
            assert_eq!(event["fields"]["outcome"], "stopped");
            break;
        }
        assert!(left.elapsed().as_secs() < 10, "it still runs");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    lab.running.stop().await;
}
