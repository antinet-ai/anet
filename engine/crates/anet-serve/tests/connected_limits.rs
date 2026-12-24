//! What bounds an answer read from the site's connections (specs/0170, CNX-11 and CNX-12).
//! Needs `TEST_MODEL`.

mod common;

use anet_explain::tool_conversation::ToolChoice;
use common::connected_site::{Lab, QUESTION, chat, read_flat, with, with_flat};
use common::scripted_engine::{MARKER, Written, tokens_of};
use serde_json::json;

/// CNX-11: after eight rounds of calls the model is asked for its answer, with the tools still
/// in its prompt.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_keeps_calling_is_asked_for_its_answer_after_eight_rounds() {
    let lab = with_flat().await;
    let mut operator = lab.operator().await;
    let route = "/v1/chat/completions";
    let eight_calls = || vec![vec![read_flat()]; 8];

    let mut rounds = eight_calls();
    rounds.push(vec![Written::Text("It is 900.")]);
    lab.engine.answer_with(rounds);
    let (status, answer) = operator.request("POST", route, Some(chat(QUESTION))).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["message"]["content"], "It is 900.");
    assert_eq!(answer["evidence"].as_array().unwrap().len(), 8);
    let prompts = lab.engine.tool_prompts();
    assert_eq!(prompts[7].choice, ToolChoice::Auto);
    assert_eq!(prompts[8].choice, ToolChoice::NoCall);
    assert_eq!(prompts[8].tools, prompts[0].tools);
    let last = prompts[8].messages.last().unwrap()["content"].as_str();
    assert!(last.unwrap().contains("No more calls"), "{last:?}");

    // A model whose format cannot be held to it gives an error, never an
    // empty answer.
    lab.engine.answer_with(vec![vec![read_flat()]; 9]);
    let (status, answer) = operator.request("POST", route, Some(chat(QUESTION))).await;
    assert_eq!(status, 500, "{answer}");
    lab.running.stop().await;
}

/// CNX-11, CNX-12.
#[tokio::test(flavor = "multi_thread")]
async fn calls_that_fail_or_are_not_run_are_told_to_the_model_and_the_answer_goes_on() {
    let lab = with_flat().await;
    lab.write("strange.txt", &format!("before {MARKER} after"));
    let calls = vec![
        Written::Call("notes_read", json!({ "file": "../outside.txt" })),
        Written::Call("notes_read", json!({ "file": "strange.txt" })),
        Written::Call("notes_write", json!({ "file": "flat.txt" })),
        read_flat(),
        read_flat(),
    ];
    lab.engine
        .answer_with(vec![calls, vec![Written::Text("It is 900.")]]);
    let (status, answer) = lab
        .operator()
        .await
        .request("POST", "/v1/chat/completions", Some(chat(QUESTION)))
        .await;
    assert_eq!(status, 200, "{answer}");

    let messages = &lab.engine.tool_prompts()[1].messages;
    let results = &messages[2..];
    assert_eq!(results.len(), 5);
    let failed: Vec<bool> = results
        .iter()
        .map(|result| result["is_error"] == true)
        .collect();
    assert_eq!(failed, [true, true, true, false, true]);
    assert!(!json!(messages).to_string().contains(MARKER));
    let last = results[4]["content"].as_str().unwrap();
    assert!(last.contains("Too many calls"), "{last}");

    // The unknown tool and the fifth call never ran, so they are no
    // evidence.
    let evidence = answer["evidence"].as_array().unwrap();
    assert_eq!(evidence.len(), 3, "{evidence:?}");
    assert!(evidence[0]["error"].is_string());
    assert!(evidence[1]["error"].is_string());
    assert_eq!(evidence[1]["sources"], json!([]));
    assert!(evidence[2].get("error").is_none());
    lab.running.stop().await;
}

/// CNX-11: results are cut to the room there is, the prompt never outgrows the context, and the
/// model is asked for its answer once there is no room for more.
#[tokio::test(flavor = "multi_thread")]
async fn results_never_outgrow_the_context() {
    let context_tokens = 4096;
    let lab = Lab::new(Some(true), context_tokens).await;
    // Each quotation mark takes twice its bytes in the prompt, so the first
    // guess at how much text fits is too high and the file is read again.
    lab.write("long.txt", &format!("{}\n", "\"".repeat(30)).repeat(4000));
    lab.connect_notes().await;
    let read_long = || vec![Written::Call("notes_read", json!({ "file": "long.txt" }))];
    lab.engine.answer_with(vec![
        read_long(),
        read_long(),
        vec![Written::Text("Too long to read whole.")],
    ]);
    let body = with(chat(QUESTION), "max_tokens", json!(512));
    let (status, answer) = lab
        .operator()
        .await
        .request("POST", "/v1/chat/completions", Some(body))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["evidence"][0]["was_cut"], true);
    let prompts = lab.engine.prompts();
    for prompt in &prompts {
        let tokens = tokens_of(prompt);
        assert!(tokens + 512 <= context_tokens, "{tokens}");
    }
    let last = prompts[2].tools.as_ref().unwrap();
    assert_eq!(last.choice, ToolChoice::NoCall);
    lab.running.stop().await;
}

/// Names no table and then never answers a query.
#[cfg(unix)]
const HANGING_READER: &str = r#"read -r request
case "$request" in
  *'"tool":"tables"'*) echo '{"Ok":{"text":"none","sources":[],"was_cut":false}}' ;;
  *) while :; do :; done ;;
esac"#;

/// CNX-11: the caller's leaving ends the running call, and no further round starts.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_caller_that_leaves_stops_the_running_call() {
    use anet_connections::HelperProgram;
    use anet_serve::ConnectionsConfig;
    use common::connected_site::{CONTEXT, no_helpers};
    use common::events_named;
    use std::time::{Duration, Instant};

    let reader = HelperProgram {
        executable: "/bin/bash".into(),
        arguments: vec!["-c".into(), HANGING_READER.into()],
    };
    let lab = Lab::with_helpers(
        Some(true),
        CONTEXT,
        ConnectionsConfig {
            database_reader: reader,
            ..no_helpers()
        },
    )
    .await;
    let shop = lab.place.path().join("shop.db");
    std::fs::write(&shop, b"SQLite format 3\0").unwrap();
    lab.connect("shop", shop).await;

    for (calls_before, stream) in [false, true].into_iter().enumerate() {
        let query = json!({ "statement": "SELECT 1" });
        lab.engine
            .answer_with(vec![vec![Written::Call("shop_query", query)]]);
        let mut operator = lab.operator().await;
        let body = with(chat(QUESTION), "stream", json!(stream));
        let asked = operator.raw("POST", "/v1/chat/completions", Some(body));
        let answered = tokio::time::timeout(Duration::from_secs(2), asked).await;
        assert!(answered.is_err(), "the call was answered");
        drop(operator);

        let left = Instant::now();
        loop {
            let used = events_named(&lab.site, &lab.running.log, "connection_used");
            if used.len() > calls_before {
                assert_eq!(used[calls_before]["fields"]["outcome"], "stopped");
                break;
            }
            assert!(left.elapsed() < Duration::from_secs(10), "it still runs");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(lab.engine.prompts().len(), 1);
    }
    lab.running.stop().await;
}
