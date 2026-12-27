//! Tool answers of both kinds of model, piece by piece (specs/0170, TCL-3 to TCL-5 and TCL-8).

use anet_explain::llm::WriteOutput;
use anet_explain::tool_conversation::ToolCall;
use anet_trust::ServeSettings;
use serde_json::json;

use super::super::stream::generation_still_writing;
use super::super::tools::bound_tools;
use super::*;

fn most_calls() -> usize {
    ServeSettings::default().max_tool_calls as usize
}

fn plan(choice: Option<Value>, several_calls: impl Into<Option<bool>>) -> ToolPlan {
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "find_invoice",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "item": { "type": "string", "pattern": "^[a-z]+$" },
                        "note": { "type": "string", "maxLength": 5000 }
                    },
                    "required": ["item"],
                    "additionalProperties": false
                }
            }
        },
        { "type": "function", "function": { "name": "list_shops" } }
    ]);
    bound_tools(
        Some(&tools),
        choice.as_ref(),
        several_calls.into(),
        &ServeSettings::default(),
    )
    .expect("the tools are within their bounds")
    .expect("the tools are in effect")
}

fn token(text: &str) -> WriteOutput {
    WriteOutput::Token(text.to_string())
}

fn call(name: &str, arguments: Value) -> WriteOutput {
    WriteOutput::ToolCall(ToolCall {
        name: name.to_string(),
        arguments,
    })
}

fn bike() -> WriteOutput {
    call("find_invoice", json!({ "item": "bike" }))
}

fn done() -> WriteOutput {
    WriteOutput::Done(String::new())
}

/// The pieces as `r:` reasoning, `t:` text and `c:` a call, and how the
/// answer ended.
async fn read(
    outputs: Vec<WriteOutput>,
    plan: ToolPlan,
    stops: &[&str],
) -> (Vec<String>, Result<FinishReason, String>) {
    let stops = stops.iter().map(|stop| stop.to_string()).collect();
    let (generation, _runtime) = generation_still_writing(outputs, true, stops).await;
    let mut answer = ToolAnswerStream::new(generation, plan, "call_");
    let mut pieces = Vec::new();
    loop {
        match answer.next().await {
            Ok(Some(ToolAnswerPiece::Reasoning(text))) => pieces.push(format!("r:{text}")),
            Ok(Some(ToolAnswerPiece::Text(text))) => pieces.push(format!("t:{text}")),
            Ok(Some(ToolAnswerPiece::Call(call))) => {
                assert!(call.id.starts_with("call_"));
                pieces.push(format!(
                    "c:{}{}",
                    call.function.name, call.function.arguments
                ));
            }
            Ok(None) => return (pieces, Ok(answer.finish_reason())),
            Err(error) => return (pieces, Err(error.to_string())),
        }
    }
}

#[tokio::test]
async fn text_goes_out_as_it_comes_and_the_answer_ends_in_calls() {
    let outputs = vec![
        WriteOutput::Reasoning("hm".to_string()),
        token("Let me"),
        token(" look."),
        token(""),
        bike(),
        call("list_shops", json!({})),
        done(),
    ];
    let (pieces, ended) = read(outputs, plan(None, true), &[]).await;
    assert_eq!(
        pieces,
        [
            "r:hm",
            "t:Let me",
            "t: look.",
            r#"c:find_invoice{"item":"bike"}"#,
            "c:list_shops{}"
        ]
    );
    assert_eq!(ended, Ok(FinishReason::ToolCalls));
}

#[tokio::test]
async fn a_call_the_request_does_not_allow_ends_the_answer_with_an_error_that_quotes_nothing() {
    let named = Some(json!({ "type": "function", "function": { "name": "list_shops" } }));
    for (outputs, plan, reason) in [
        (
            vec![call("delete_secret", json!({}))],
            plan(None, true),
            "names a tool the request does not allow",
        ),
        (
            vec![bike()],
            plan(named, false),
            "names a tool the request does not allow",
        ),
        (
            vec![call("find_invoice", json!({ "item": "SECRET 7" }))],
            plan(None, true),
            "has arguments its tool's parameters do not allow",
        ),
        (
            vec![call("find_invoice", json!({}))],
            plan(None, true),
            "has arguments its tool's parameters do not allow",
        ),
        (
            vec![call("list_shops", json!("secret"))],
            plan(None, true),
            "has arguments that are not an object",
        ),
    ] {
        let (pieces, ended) = read(outputs, plan, &[]).await;
        let error = ended.expect_err("the call reached the caller");
        assert!(pieces.is_empty(), "{pieces:?}");
        assert!(error.contains(reason), "{error}");
        assert!(!error.to_lowercase().contains("secret"), "{error}");
    }
}

/// specs/0180, CAR-8 and CAR-9.
#[tokio::test]
async fn an_answer_ends_well_with_the_last_call_the_request_allows() {
    let written = || {
        let mut outputs = vec![token("Let me look."), bike()];
        for _ in 0..5 {
            outputs.push(call("delete_secret", json!({})));
        }
        outputs
    };
    let unreadable =
        WriteOutput::Failed(anet_explain::errors::GenerationFailure::UnreadableToolCall);
    for close in [done(), unreadable] {
        let mut outputs = written();
        outputs.push(token("more"));
        outputs.push(WriteOutput::ReasoningTokens(1));
        outputs.push(close);
        let (generation, _runtime) = generation_still_writing(outputs, true, Vec::new()).await;
        let mut answer = ToolAnswerStream::new(generation, plan(None, false), "call_");
        let outcome = answer.collect().await.unwrap();
        assert_eq!(outcome.finish_reason, FinishReason::ToolCalls);
        assert_eq!(outcome.content.as_deref(), Some("Let me look."));
        assert_eq!(outcome.tool_calls.len(), 1);
        assert_eq!(outcome.tool_calls[0].function.name, "find_invoice");
        let usage = answer.generation().usage();
        assert_eq!(usage.completion_tokens, 2);
        assert_eq!(usage.completion_tokens_details.reasoning_tokens, 1);
        assert!(answer.next().await.unwrap().is_none());
    }

    // A request that does not say allows as many calls as the site does.
    let most = most_calls();
    let outputs = || (0..most + 2).map(|_| bike()).chain([done()]).collect();
    for (allows, wanted) in [(None, most), (Some(true), most), (Some(false), 1)] {
        let (pieces, ended) = read(outputs(), plan(None, allows), &[]).await;
        assert_eq!(pieces.len(), wanted, "{allows:?}");
        assert_eq!(ended, Ok(FinishReason::ToolCalls));
    }
}

/// specs/0180, CAR-8 and CAR-9: a model on a card writes its own format and
/// hands its calls over in the engine's JSON, all at once.
#[tokio::test]
async fn a_cards_calls_beyond_the_limit_are_left_out() {
    let most = most_calls();
    let two_too_many = || {
        let allowed = json!({ "name": "find_invoice", "arguments": { "item": "bike" } });
        let mut calls = vec![allowed; most];
        calls.push(json!({ "name": "delete_secret", "arguments": {} }));
        calls.push(json!({ "name": "list_shops", "arguments": {} }));
        vec![token(&json!({ "tool_calls": calls }).to_string()), done()]
    };
    let named = json!({ "type": "function", "function": { "name": "find_invoice" } });
    for (choice, allows, wanted) in [
        (None, None, most),
        (None, Some(true), most),
        (None, Some(false), 1),
        (Some(json!("required")), None, most),
        (Some(named), None, 1),
    ] {
        let (generation, _runtime) =
            generation_still_writing(two_too_many(), false, Vec::new()).await;
        let mut answer = ToolAnswerStream::new(generation, plan(choice, allows), "call_");
        let outcome = answer.collect().await.unwrap();
        assert_eq!(outcome.tool_calls.len(), wanted, "{allows:?}");
        assert_eq!(outcome.finish_reason, FinishReason::ToolCalls);
    }
}

#[tokio::test]
async fn a_stop_string_ends_text_and_never_a_call() {
    let in_text = || vec![token("a EN"), token("D b"), bike(), done()];
    let (pieces, ended) = read(in_text(), plan(None, false), &["END"]).await;
    assert_eq!(pieces.concat(), "t:a ");
    assert_eq!(ended, Ok(FinishReason::Stop));

    // An answer that must call still does, without the text after the stop string.
    let (pieces, ended) = read(in_text(), plan(Some(json!("required")), false), &["END"]).await;
    assert_eq!(
        pieces.concat(),
        r#"t:a c:find_invoice{"item":"bike"}"#,
        "{pieces:?}"
    );
    assert_eq!(ended, Ok(FinishReason::ToolCalls));

    let in_the_call = vec![token("ok"), bike(), done()];
    let (pieces, ended) = read(in_the_call, plan(None, false), &["bike", "}"]).await;
    let text: String = pieces[..pieces.len() - 1]
        .iter()
        .map(|piece| piece.trim_start_matches("t:"))
        .collect();
    assert_eq!(text, "ok");
    assert_eq!(pieces.last().unwrap(), r#"c:find_invoice{"item":"bike"}"#);
    assert_eq!(ended, Ok(FinishReason::ToolCalls));
}

#[tokio::test]
async fn an_answer_cut_at_its_limit_says_so_and_its_held_text_counts_no_token() {
    let mut outputs: Vec<WriteOutput> = (0..16).map(|_| token("x")).collect();
    outputs.push(WriteOutput::HeldText(" <tool".to_string()));
    outputs.push(done());
    let (generation, _runtime) = generation_still_writing(outputs, true, Vec::new()).await;
    let mut answer = ToolAnswerStream::new(generation, plan(None, false), "call_");
    let outcome = answer.collect().await.unwrap();
    assert_eq!(outcome.finish_reason, FinishReason::Length);
    assert_eq!(outcome.content, Some(format!("{} <tool", "x".repeat(16))));
    assert_eq!(answer.generation().usage().completion_tokens, 16);
}

#[tokio::test]
async fn an_answer_that_had_to_call_and_did_not_is_an_error() {
    let (_, ended) = read(
        vec![token("Hello"), done()],
        plan(Some(json!("required")), false),
        &[],
    )
    .await;
    assert!(
        ended
            .expect_err("no call")
            .contains("without the tool call")
    );
}

/// specs/0144, LCF-19, for both kinds of model.
#[tokio::test]
async fn a_tool_answer_stops_once_its_client_has_left() {
    for reads_tool_calls in [true, false] {
        let (generation, _runtime) =
            generation_still_writing(Vec::new(), reads_tool_calls, Vec::new()).await;
        let mut answer = ToolAnswerStream::new(generation, plan(None, false), "call_");
        let (client, client_reader) = tokio::sync::mpsc::unbounded_channel::<()>();
        drop(client_reader);
        let next =
            tokio::time::timeout(std::time::Duration::from_secs(5), answer.next_for(&client))
                .await
                .expect("the answer ends once the client has left");
        assert!(next.is_none());
        assert_eq!(
            answer.generation().finish_reason(),
            FinishReason::Stop,
            "the generation is stopped"
        );
    }
}

/// specs/0170, TCL-8.
#[tokio::test]
async fn an_answer_in_the_engines_own_json_is_read_whole() {
    let json_answer = |text: &str| vec![token(text), done()];
    for (outputs, stops, content, calls, reason) in [
        (
            json_answer(r#"{"response":"It cost {420} END euros"}"#),
            vec!["}", "END"],
            Some("It cost {420"),
            0,
            FinishReason::Stop,
        ),
        (
            json_answer(r#"{"tool_calls":[{"name":"list_shops","arguments":{}}]}"#),
            vec!["}"],
            None,
            1,
            FinishReason::ToolCalls,
        ),
    ] {
        let stops = stops.into_iter().map(str::to_string).collect();
        let (generation, _runtime) = generation_still_writing(outputs, false, stops).await;
        let mut answer = ToolAnswerStream::new(generation, plan(None, false), "call_");
        let outcome = answer.collect().await.unwrap();
        assert_eq!(outcome.content.as_deref(), content);
        assert_eq!(outcome.tool_calls.len(), calls);
        assert_eq!(outcome.finish_reason, reason);
    }
    let not_allowed = json_answer(r#"{"tool_calls":[{"name":"SECRET","arguments":{}}]}"#);
    let (generation, _runtime) = generation_still_writing(not_allowed, false, Vec::new()).await;
    let mut answer = ToolAnswerStream::new(generation, plan(None, false), "call_");
    let error = answer.collect().await.map(|_| ()).unwrap_err().to_string();
    assert!(error.contains("schema"), "{error}");
    assert!(!error.contains("SECRET"), "{error}");
}

#[test]
fn a_reply_is_cut_at_the_stop_string_that_comes_first() {
    let stops = ["b".to_string(), "zz".to_string()];
    assert_eq!(cut_at_first_stop("xzzab".to_string(), &stops), "x");
    assert_eq!(cut_at_first_stop("plain".to_string(), &stops), "plain");
    assert_eq!(cut_at_first_stop("plain".to_string(), &[]), "plain");
}
