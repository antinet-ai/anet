//! Answers read from the site's connections (specs/0170, CNX-2 to CNX-6, CNX-13, CNX-14 and
//! CNX-17), on an engine whose rounds each test writes out. Needs `TEST_MODEL`.

mod common;

use anet_explain::tool_conversation::ToolChoice;
use anet_serve::Service;
use anet_test_support::{SIGNED_MODEL_NAME, SignedModelSite as Site, private_temp_dir};
use anet_trust::Sha256Digest;
use common::connected_site::{
    CONTEXT, FLAT, Lab, QUESTION, chat, no_helpers, read_flat, with, with_flat,
};
use common::scripted_engine::{MARKER, MODEL, Written, tokens_of};
use common::{Running, config, records, sse_chunks, sse_events};
use serde_json::{Value, json};

/// A look at the folder, and the answer from it.
fn two_rounds() -> Vec<Vec<Written>> {
    vec![
        vec![
            Written::Reasoning("I should look."),
            Written::Text("Let me look."),
            read_flat(),
        ],
        vec![Written::Text("It is "), Written::Text("900.")],
    ]
}

fn is_the_flat(evidence: &Value) {
    assert_eq!(evidence.as_array().map(Vec::len), Some(1), "{evidence}");
    let read = &evidence[0];
    assert_eq!(read["connection"], "notes");
    assert_eq!(read["tool"], "read");
    assert_eq!(read["arguments"], json!({ "file": "flat.txt" }));
    assert_eq!(read["sources"][0]["file"], "flat.txt");
    assert_eq!(read["sources"][0]["first_line"], 1);
    assert_eq!(read["sources"][0]["last_line"], 2);
    assert_eq!(read["was_cut"], false);
    assert!(read.get("error").is_none(), "{read}");
}

const WHOLE_TEXT: &str = "Let me look.\n\nIt is 900.";

#[tokio::test(flavor = "multi_thread")]
async fn every_whole_answer_goes_on_until_it_has_read_and_says_what_it_read() {
    let lab = with_flat().await;
    let mut operator = lab.operator().await;

    lab.engine.answer_with(two_rounds());
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["message"]["content"], WHOLE_TEXT);
    assert_eq!(
        answer["choices"][0]["message"]["reasoning_content"],
        "I should look."
    );
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    is_the_flat(&answer["evidence"]);

    let prompts = lab.engine.tool_prompts();
    assert_eq!(prompts.len(), 2);
    assert_eq!(prompts[0].choice, ToolChoice::Auto);
    let messages = &prompts[1].messages;
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["content"], "Let me look.");
    assert_eq!(messages[1]["reasoning_content"], "I should look.");
    assert_eq!(
        messages[1]["tool_calls"][0]["id"],
        messages[2]["tool_call_id"]
    );
    let result = messages[2]["content"].as_str().unwrap();
    assert!(result.contains("The deposit is 900."), "{result}");
    assert_eq!(
        answer["evidence"][0]["result_sha256"],
        json!(Sha256Digest::of_bytes(result.as_bytes()))
    );
    // Four pieces of text and reasoning, and both prompts.
    assert_eq!(answer["usage"]["completion_tokens"], 4);
    let both_prompts: u32 = lab.engine.prompts().iter().map(tokens_of).sum();
    assert_eq!(answer["usage"]["prompt_tokens"], both_prompts);

    lab.engine.answer_with(two_rounds());
    let body = with(chat(QUESTION), "max_tokens", json!(64));
    let (status, answer) = operator.request("POST", "/v1/messages", Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["stop_reason"], "end_turn");
    assert_eq!(answer["usage"]["input_tokens"], both_prompts);
    is_the_flat(&answer["evidence"]);

    lab.engine.answer_with(two_rounds());
    let body = json!({ "model": MODEL, "input": QUESTION });
    let (status, answer) = operator.request("POST", "/v1/responses", Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["output"][0]["content"][0]["text"], WHOLE_TEXT);
    is_the_flat(&answer["evidence"]);

    lab.engine.answer_with(two_rounds());
    let body = with(chat(QUESTION), "stream", json!(false));
    let (status, answer) = operator.request("POST", "/api/chat", Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["message"]["content"], WHOLE_TEXT);
    is_the_flat(&answer["evidence"]);
    lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_stream_carries_the_text_as_it_comes_and_the_evidence_at_its_end() {
    let lab = with_flat().await;
    let mut operator = lab.operator().await;
    let streamed = with(chat(QUESTION), "stream", json!(true));
    let text_of = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();

    lab.engine.answer_with(two_rounds());
    let (_, _, body) = operator
        .raw("POST", "/v1/chat/completions", Some(streamed.clone()))
        .await;
    let chunks = sse_chunks(&text_of(&body));
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, WHOLE_TEXT);
    let (last, earlier) = chunks.split_last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    is_the_flat(&last["evidence"]);
    assert!(earlier.iter().all(|chunk| chunk.get("evidence").is_none()));
    assert!(!text_of(&body).contains("tool_calls"));

    lab.engine.answer_with(two_rounds());
    let body = with(streamed.clone(), "max_tokens", json!(64));
    let (_, _, body) = operator.raw("POST", "/v1/messages", Some(body)).await;
    let events = sse_events(&text_of(&body));
    let (_, delta) = events
        .iter()
        .find(|(name, _)| name == "message_delta")
        .unwrap();
    is_the_flat(&delta["evidence"]);
    let both_prompts: u32 = lab.engine.prompts().iter().map(tokens_of).sum();
    assert_eq!(delta["usage"]["input_tokens"], both_prompts);

    lab.engine.answer_with(two_rounds());
    let body = json!({ "model": MODEL, "input": QUESTION, "stream": true });
    let (_, _, body) = operator.raw("POST", "/v1/responses", Some(body)).await;
    let events = sse_events(&text_of(&body));
    let (_, completed) = events
        .iter()
        .find(|(name, _)| name == "response.completed")
        .unwrap();
    is_the_flat(&completed["response"]["evidence"]);

    lab.engine.answer_with(two_rounds());
    let (_, _, body) = operator.raw("POST", "/api/chat", Some(streamed)).await;
    let body = text_of(&body);
    let last: Value = serde_json::from_str(body.lines().last().unwrap()).unwrap();
    assert_eq!(last["done"], true);
    is_the_flat(&last["evidence"]);
    lab.running.stop().await;
}

/// CNX-2, CNX-3, CNX-14, CNX-17.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_is_answered_as_without_connections_where_none_may_be_used() {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.write("flat.txt", FLAT);
    let plain = || vec![vec![Written::Text("Hello.")]];
    let mut operator = lab.operator().await;

    lab.engine.answer_with(plain());
    let route = "/v1/chat/completions";
    let (_, before) = operator.request("POST", route, Some(chat(QUESTION))).await;
    assert!(lab.engine.prompts()[0].tools.is_none());
    assert!(before.get("evidence").is_none());

    lab.connect_notes().await;
    let own_tool = json!([{ "type": "function", "function": { "name": "notes_read" } }]);
    let shape = json!({ "type": "json_object" });
    for body in [
        with(chat(QUESTION), "tool_choice", json!("none")),
        with(chat(QUESTION), "response_format", shape),
    ] {
        lab.engine.answer_with(plain());
        let (status, answer) = operator.request("POST", route, Some(body)).await;
        assert_eq!(status, 200, "{answer}");
        assert!(lab.engine.prompts()[0].tools.is_none());
    }

    // The caller's own tool goes back to the caller, whatever its name.
    lab.engine
        .answer_with(vec![vec![Written::Call("notes_read", json!({}))]]);
    let body = with(chat(QUESTION), "tools", own_tool);
    let (status, answer) = operator.request("POST", route, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls");
    assert!(answer.get("evidence").is_none());
    assert_eq!(lab.engine.tool_prompts()[0].tools.len(), 1);

    // An engineer is not among those the connection is for.
    let mut engineer = lab.running.connect().await;
    engineer.login("engineer").await;
    lab.engine.answer_with(plain());
    let (_, answer) = engineer.request("POST", route, Some(chat(QUESTION))).await;
    assert!(answer.get("evidence").is_none());
    for prompt in lab.engine.prompts() {
        assert!(prompt.tools.is_none());
    }

    // An answer that only claims a source has none.
    lab.engine.answer_with(vec![vec![Written::Text(
        "I read it in notes, flat.txt, line 2: it is 900.",
    )]]);
    let (_, answer) = operator.request("POST", route, Some(chat(QUESTION))).await;
    assert_eq!(lab.engine.tool_prompts()[0].tools.len(), 2);
    assert!(answer.get("evidence").is_none(), "{answer}");
    lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_without_a_format_or_without_room_is_offered_nothing() {
    for (has_own_tool_format, context_tokens) in
        [(Some(false), CONTEXT), (None, CONTEXT), (Some(true), 700)]
    {
        let lab = Lab::new(has_own_tool_format, context_tokens).await;
        lab.write("flat.txt", FLAT);
        lab.connect_notes().await;
        lab.engine
            .answer_with(vec![vec![Written::Text("I do not know.")]]);
        let (status, answer) = lab
            .operator()
            .await
            .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
            .await;
        assert_eq!(status, 200, "{answer}");
        assert!(lab.engine.prompts()[0].tools.is_none());
        lab.running.stop().await;
    }
}

/// CNX-13: every call is recorded, and nothing that was asked or read.
#[tokio::test(flavor = "multi_thread")]
async fn the_log_names_every_call_and_nothing_that_was_asked_or_read() {
    let lab = with_flat().await;
    let search = Written::Call("notes_search", json!({ "query": "deposit" }));
    let missing = Written::Call("notes_read", json!({ "file": "secret-plan.txt" }));
    lab.engine.answer_with(vec![
        vec![search, missing],
        vec![Written::Text("It is 900.")],
    ]);
    let mut operator = lab.operator().await;
    operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;

    let all = records(&lab.site, &lab.running.log);
    let used: Vec<&Value> = all
        .iter()
        .filter(|record| record["event"] == "connection_used")
        .collect();
    assert_eq!(used.len(), 2, "{used:?}");
    assert_eq!(used[0]["fields"]["connection"], "notes", "{}", used[0]);
    assert_eq!(used[0]["fields"]["tool"], "search");
    assert_eq!(used[0]["fields"]["outcome"], "answered");
    assert_eq!(used[1]["fields"]["outcome"], "failed");
    let log_text = json!(all).to_string();
    for private in ["flat.txt", "secret-plan", "deposit", "Rose Street", "900."] {
        assert!(!log_text.contains(private), "the log holds {private:?}");
    }
    lab.running.stop().await;
}

/// TCL-6, with the connections' tools in the prompt.
#[tokio::test(flavor = "multi_thread")]
async fn a_token_count_is_what_the_answer_reads_first() {
    let lab = with_flat().await;
    let mut operator = lab.operator().await;
    let (status, counted) = operator
        .request("POST", "/v1/messages/count_tokens", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{counted}");
    lab.engine
        .answer_with(vec![vec![Written::Text("I do not know.")]]);
    let (_, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(counted["input_tokens"], answer["usage"]["prompt_tokens"]);
    lab.running.stop().await;
}

/// The whole path with a real model: it looks into the folder and answers from what it
/// found. The question names the tool, since a model this small does not always think of one.
#[tokio::test(flavor = "multi_thread")]
async fn a_real_model_answers_from_a_connected_folder() {
    let site = Site::prepare(|_| {});
    let place = private_temp_dir();
    std::fs::write(place.path().join("flat.txt"), FLAT).unwrap();
    let service = Service::open(config(&site, 16 << 30))
        .unwrap()
        .with_connections(no_helpers())
        .unwrap();
    let running = Running::run(service, site.socket_path.clone()).await;
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let wanted = json!({ "path": place.path(), "users": "everyone" });
    let (status, answer) = admin
        .request("PUT", "/v1/connections/notes", Some(wanted))
        .await;
    assert_eq!(status, 200, "{answer}");

    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let load = json!({ "model": SIGNED_MODEL_NAME });
    let (status, loaded) = engineer
        .request("POST", "/v1/models/load", Some(load))
        .await;
    assert_eq!(status, 200, "{loaded}");
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let body = json!({
        "model": SIGNED_MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": "Call notes_search with the query deposit, then tell me how much the deposit for the flat is."
        }],
        "chat_template_kwargs": { "enable_thinking": false },
        "temperature": 0,
        "max_tokens": 512
    });
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(body))
        .await;
    assert_eq!(status, 200, "{answer}");
    let text = answer["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text.contains("900"), "{answer}");
    let evidence = answer["evidence"].as_array().unwrap();
    assert!(
        evidence
            .iter()
            .any(|read| read["sources"][0]["file"] == "flat.txt"),
        "{answer}"
    );
    running.stop().await;
}

/// One passage that spells what only the engine may write does not cost the
/// model the others (specs/0200, FIL-5).
#[tokio::test(flavor = "multi_thread")]
async fn a_search_leaves_out_only_the_passage_the_model_cannot_be_shown() {
    let lab = with_flat().await;
    lab.write(
        "template.txt",
        &format!("The deposit follows {MARKER} in a template."),
    );
    lab.write("bank.txt", "The deposit was sent on Monday.");
    let mut operator = lab.operator().await;
    let search = |query: &str| Written::Call("notes_search", json!({ "query": query }));

    lab.engine.answer_with(vec![
        vec![search("deposit")],
        vec![Written::Text("It is 900.")],
    ]);
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts[1].messages[2]["content"].as_str().unwrap();
    assert!(result.contains("The deposit is 900."), "{result}");
    assert!(
        result.contains("The deposit was sent on Monday."),
        "{result}"
    );
    assert!(!result.contains(MARKER), "{result}");
    assert!(result.contains("[1 passages are not shown"), "{result}");
    let found = &answer["evidence"][0];
    assert_eq!(found["tool"], "search");
    assert!(found.get("error").is_none(), "{found}");
    assert_eq!(found["was_cut"], true);
    let files: Vec<&str> = found["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| source["file"].as_str().unwrap())
        .collect();
    assert_eq!(files.len(), 2, "{found}");
    assert!(!files.contains(&"template.txt"), "{found}");
    assert_eq!(
        found["result_sha256"],
        json!(Sha256Digest::of_bytes(result.as_bytes()))
    );

    // Where nothing else holds the word, the model is told that much.
    lab.engine.answer_with(vec![
        vec![search("template")],
        vec![Written::Text("I cannot see it.")],
    ]);
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts.last().unwrap().messages[2]["content"]
        .as_str()
        .unwrap();
    assert!(result.starts_with("[1 passages are not shown"), "{result}");
    assert_eq!(answer["evidence"][0]["sources"], json!([]));

    // A read of the file itself is still refused whole.
    lab.engine.answer_with(vec![
        vec![Written::Call(
            "notes_read",
            json!({ "file": "template.txt" }),
        )],
        vec![Written::Text("I cannot see it.")],
    ]);
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts.last().unwrap().messages[2]["content"]
        .as_str()
        .unwrap();
    assert!(result.contains("cannot be shown"), "{result}");
    lab.running.stop().await;
}

/// A search is run again without what the model cannot be shown, a few times
/// at most, and then says why it shows nothing (specs/0200, FIL-5).
#[tokio::test(flavor = "multi_thread")]
async fn a_search_is_run_again_a_few_times_and_then_says_why_it_shows_nothing() {
    let lab = with_flat().await;
    let write_marked = |from: usize, to: usize| {
        for number in from..to {
            lab.write(
                &format!("template-{number:02}.txt"),
                &format!("Deposit template {number}: {MARKER}"),
            );
        }
    };
    let mut operator = lab.operator().await;
    let ask = |lab: &Lab| {
        lab.engine.answer_with(vec![
            vec![Written::Call("notes_search", json!({ "query": "deposit" }))],
            vec![Written::Text("Done.")],
        ]);
    };

    // More than one result's worth, so that the search runs again twice.
    write_marked(0, 8);
    ask(&lab);
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts.last().unwrap().messages[2]["content"]
        .as_str()
        .unwrap();
    assert!(result.contains("The deposit is 900."), "{result}");
    assert!(!result.contains(MARKER), "{result}");
    assert!(result.contains("[8 passages are not shown"), "{result}");
    assert_eq!(answer["evidence"][0]["sources"][0]["file"], "flat.txt");

    // More than the searches that are run again can leave out.
    write_marked(8, 30);
    ask(&lab);
    let (status, answer) = operator
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");
    let prompts = lab.engine.tool_prompts();
    let result = prompts.last().unwrap().messages[2]["content"]
        .as_str()
        .unwrap();
    assert!(
        result.starts_with("The result cannot be shown: too many of the passages"),
        "{result}"
    );
    assert!(!result.contains(MARKER), "{result}");
    let refused = &answer["evidence"][0];
    assert!(
        refused["error"]
            .as_str()
            .is_some_and(|error| error.contains("too many of the passages")),
        "{refused}"
    );
    lab.running.stop().await;
}
