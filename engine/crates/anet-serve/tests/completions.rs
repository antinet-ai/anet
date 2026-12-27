//! `POST /v1/completions` and the raw side of `/api/generate`, over the
//! running service on an engine whose answers each test writes out
//! (specs/0172, FIM-1 to FIM-13, FIM-19, FIM-21 and FIM-24).

mod common;

use anet_explain::infill::{CannotFillIn, InfillFormat};
use anet_explain::text_prompt::TextPrompt;
use anet_serve::text_completion::TextCompletionFacts;
use common::connected_site::{CONTEXT, Lab, with};
use common::scripted_engine::{MODEL, PROMPT_TOKENS, Written};
use common::{Connection, records, sse_chunks};
use serde_json::{Value, json};

const COMPLETIONS: &str = "/v1/completions";
const GENERATE: &str = "/api/generate";

async fn lab_of(facts: TextCompletionFacts, rounds: Vec<Vec<Written>>) -> Lab {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.engine.completes_text(facts);
    lab.engine.answer_with(rounds);
    lab
}

fn fills_in() -> TextCompletionFacts {
    TextCompletionFacts {
        infill: Ok(InfillFormat::named("qwen-coder").unwrap()),
        is_completion_only: false,
    }
}

fn sum() -> Vec<Written> {
    vec![Written::Text("first"), Written::Text(" + second")]
}

fn asking(prompt: &str) -> Value {
    json!({ "model": MODEL, "prompt": prompt })
}

async fn refused(client: &mut Connection, path: &str, body: Value) -> (u16, String, String) {
    let (status, answer) = client.request("POST", path, Some(body)).await;
    assert!(status >= 400, "{answer}");
    let error = &answer["error"];
    (
        status,
        error["type"].as_str().unwrap_or_default().to_string(),
        error["message"]
            .as_str()
            .or(error.as_str())
            .unwrap()
            .to_string(),
    )
}

#[tokio::test]
async fn a_completion_is_answered_whole_in_the_shape_clients_read() {
    let lab = lab_of(fills_in(), vec![sum()]).await;
    let mut client = lab.operator().await;
    let body = with(asking("return "), "max_tokens", json!(64));
    let (status, answer) = client.request("POST", COMPLETIONS, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert!(answer["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(answer["object"], "text_completion");
    assert!(answer["created"].as_i64().unwrap() > 0);
    assert_eq!(answer["model"], MODEL);
    assert_eq!(
        answer["choices"],
        json!([{ "text": "first + second", "index": 0, "finish_reason": "stop" }])
    );
    let usage = &answer["usage"];
    assert_eq!(usage["prompt_tokens"], PROMPT_TOKENS);
    assert_eq!(usage["completion_tokens"], 2);
    assert_eq!(usage["total_tokens"], PROMPT_TOKENS + 2);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);

    let given = lab.engine.completions();
    assert!(
        matches!(&given[0].prompt, TextPrompt::Raw { text } if text == "return "),
        "{given:?}"
    );
    assert_eq!(given[0].max_tokens, 64);
    assert!(lab.engine.prompts().is_empty(), "no chat was made of it");
}

#[tokio::test]
async fn a_streamed_completion_ends_with_its_reason_and_its_usage_if_asked() {
    let lab = lab_of(fills_in(), vec![sum(), sum()]).await;
    let mut client = lab.operator().await;
    for include_usage in [false, true] {
        let mut body = with(asking("return "), "stream", json!(true));
        body["stream_options"] = json!({ "include_usage": include_usage });
        let (status, content_type, bytes) = client.raw("POST", COMPLETIONS, Some(body)).await;
        assert_eq!((status, content_type.as_str()), (200, "text/event-stream"));
        let events = sse_chunks(std::str::from_utf8(&bytes).unwrap());
        let texts: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(texts, "first + second");
        for event in &events {
            assert_eq!(event["object"], "text_completion");
            assert_eq!(event["id"], events[0]["id"]);
        }
        let reasons: Vec<&Value> = events
            .iter()
            .filter(|event| event["choices"] != json!([]))
            .map(|event| &event["choices"][0]["finish_reason"])
            .collect();
        assert_eq!(*reasons[reasons.len() - 1], "stop");
        assert!(
            reasons[..reasons.len() - 1]
                .iter()
                .all(|reason| reason.is_null())
        );
        let last = events.last().unwrap();
        if include_usage {
            assert_eq!(last["choices"], json!([]));
            assert_eq!(last["usage"]["completion_tokens"], 2);
        } else {
            assert!(last.get("usage").is_none(), "{last}");
        }
    }
}

#[tokio::test]
async fn a_suffix_reaches_the_engine_as_the_text_after_the_cursor() {
    let lab = lab_of(fills_in(), vec![sum(), sum(), sum()]).await;
    let mut client = lab.operator().await;
    for (path, suffix) in [(COMPLETIONS, ";\n}"), (COMPLETIONS, ""), (GENERATE, ";\n}")] {
        let mut body = with(asking("return "), "suffix", json!(suffix));
        body["stream"] = json!(false);
        let (status, answer) = client.request("POST", path, Some(body)).await;
        assert_eq!(status, 200, "{answer}");
        let given = lab.engine.completions().pop().unwrap();
        let TextPrompt::Around {
            before,
            after,
            format,
        } = given.prompt
        else {
            panic!("{given:?}");
        };
        assert_eq!((before.as_str(), after.as_str()), ("return ", suffix));
        assert_eq!(format.name(), "qwen-coder");
    }
}

#[tokio::test]
async fn a_model_that_cannot_fill_in_says_why_and_still_completes() {
    for (reason, says) in [
        (CannotFillIn::MarksMissing, "marks"),
        (CannotFillIn::NotStated, "trained"),
    ] {
        let facts = TextCompletionFacts {
            infill: Err(reason),
            is_completion_only: false,
        };
        let lab = lab_of(facts, vec![sum()]).await;
        let mut client = lab.operator().await;
        for path in [COMPLETIONS, GENERATE] {
            let body = with(asking("return "), "suffix", json!(";"));
            let (status, _, message) = refused(&mut client, path, body).await;
            assert_eq!(status, 400, "{message}");
            assert!(message.contains(says), "{message}");
        }
        let body = with(asking("a"), "suffix", json!(";"));
        let (_, kind, _) = refused(&mut client, COMPLETIONS, body).await;
        assert_eq!(kind, "model_cannot_fill_in");
        let (status, _) = client
            .request("POST", COMPLETIONS, Some(asking("return ")))
            .await;
        assert_eq!(status, 200);
        let (_, models) = client.request("GET", "/v1/models", None).await;
        let fields = &models["data"][0]["text_completion"];
        assert_eq!(fields["infill_format"], Value::Null, "{models}");
        assert!(fields["cannot_fill_in"].as_str().unwrap().contains(says));
        let (_, shown) = client
            .request("POST", "/api/show", Some(json!({ "model": MODEL })))
            .await;
        assert_eq!(shown["capabilities"], json!(["completion", "tools"]));
    }
}

#[tokio::test]
async fn listings_say_what_a_model_is_for() {
    let facts = TextCompletionFacts {
        is_completion_only: true,
        ..fills_in()
    };
    let lab = lab_of(facts, Vec::new()).await;
    let mut client = lab.operator().await;
    let (_, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(
        models["data"][0]["text_completion"],
        json!({ "infill_format": "qwen-coder", "completion_only": true })
    );
    let (_, tags) = client.request("GET", "/api/tags", None).await;
    assert_eq!(
        tags["models"][0]["capabilities"],
        json!(["completion", "insert"])
    );
}

#[tokio::test]
async fn a_request_without_a_text_loads_the_model_and_writes_nothing() {
    let lab = lab_of(fills_in(), Vec::new()).await;
    let mut client = lab.operator().await;
    let (status, answer) = client.request("POST", COMPLETIONS, Some(asking(""))).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["text"], "");
    assert_eq!(answer["usage"]["completion_tokens"], 0);

    let body = json!({ "model": MODEL, "keep_alive": 1800 });
    let (status, answer) = client.request("POST", GENERATE, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        (&answer["response"], &answer["done"], &answer["done_reason"]),
        (&json!(""), &json!(true), &json!("load"))
    );
    assert_eq!(lab.engine.warmed(), [None, Some(1800)]);
    assert!(lab.engine.completions().is_empty());
}

#[tokio::test]
async fn a_raw_prompt_is_answered_in_the_local_shape() {
    let lab = lab_of(fills_in(), vec![sum(), sum()]).await;
    let mut client = lab.operator().await;
    let mut body = with(asking("return "), "raw", json!(true));
    body["options"] = json!({ "stop": ["\n"], "mirostat": 0, "repeat_penalty": 1, "top_k": null });
    let (status, content_type, bytes) = client.raw("POST", GENERATE, Some(body.clone())).await;
    assert_eq!(
        (status, content_type.as_str()),
        (200, "application/x-ndjson")
    );
    let lines: Vec<Value> = std::str::from_utf8(&bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let text: String = lines
        .iter()
        .map(|line| line["response"].as_str().unwrap())
        .collect();
    assert_eq!(text, "first + second");
    assert_eq!(lines.last().unwrap()["done_reason"], "stop");

    body["stream"] = json!(false);
    let (_, answer) = client.request("POST", GENERATE, Some(body)).await;
    assert_eq!(answer["response"], "first + second");
    let given = lab.engine.completions();
    // The model's limit holds where the request names none (FIM-10).
    let (_, listed) = client.request("GET", "/v1/models", None).await;
    let limit = &listed["data"][0]["limits"]["max_response_tokens"];
    assert_eq!(*limit, given[0].max_tokens, "{listed}");
}

/// FIM-9: the stop string, however it is cut into pieces, is never shown.
#[tokio::test]
async fn an_answer_ends_before_its_stop_string() {
    let round = vec![
        Written::Text("a;"),
        Written::Text("\n"),
        Written::Text("\nb"),
    ];
    let lab = lab_of(fills_in(), vec![round]).await;
    let mut client = lab.operator().await;
    let body = with(asking("x = "), "stop", json!(["zz", "\n\n"]));
    let (_, answer) = client.request("POST", COMPLETIONS, Some(body)).await;
    assert_eq!(answer["choices"][0]["text"], "a;", "{answer}");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
}

/// FIM-12: with a limit of 0 nothing is written, whatever the engine sends.
#[tokio::test]
async fn a_limit_of_zero_answers_with_length() {
    let lab = lab_of(fills_in(), vec![Vec::new()]).await;
    let mut client = lab.operator().await;
    let body = with(asking("return "), "max_tokens", json!(0));
    let (status, answer) = client.request("POST", COMPLETIONS, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["choices"][0]["text"], "");
    assert_eq!(answer["choices"][0]["finish_reason"], "length");
    assert_eq!(answer["usage"]["prompt_tokens"], PROMPT_TOKENS);
}

/// FIM-48: a completion has no record, and the record of a refused one
/// names the field and none of the text.
#[tokio::test]
async fn completions_leave_no_record_and_no_text_in_the_log() {
    const ASKED: usize = 5;
    let lab = lab_of(fills_in(), vec![sum(); ASKED]).await;
    let mut client = lab.operator().await;
    let before = records(&lab.site, &lab.running.log).len();
    let body = with(asking("PROMPT-MARKER"), "suffix", json!("SUFFIX-MARKER"));
    for _ in 0..ASKED {
        let (status, answer) = client
            .request("POST", COMPLETIONS, Some(body.clone()))
            .await;
        assert_eq!(status, 200, "{answer}");
    }
    assert_eq!(records(&lab.site, &lab.running.log).len(), before);
    let body = with(body, "echo", json!(true));
    let (_, _, said) = refused(&mut client, COMPLETIONS, body).await;
    assert!(!said.contains("MARKER"), "{said}");

    let all = records(&lab.site, &lab.running.log);
    assert_eq!(all.len(), before + 1);
    assert_eq!(all[before]["event"], "request_refused");
    assert_eq!(all[before]["fields"]["field"], "echo");
    let written = json!(all).to_string();
    for text in ["PROMPT-MARKER", "SUFFIX-MARKER", "first + second"] {
        assert!(!written.contains(text), "the log holds {text}");
    }
}

/// FIM-26: completing text needs the right to chat.
#[tokio::test]
async fn a_role_that_may_not_chat_may_not_complete() {
    let lab = lab_of(fills_in(), Vec::new()).await;
    let mut observer = lab.running.connect().await;
    observer.login("observer").await;
    let local = with(asking("return "), "raw", json!(true));
    for (path, body) in [(COMPLETIONS, asking("return ")), (GENERATE, local)] {
        let (status, answer) = observer.request("POST", path, Some(body)).await;
        assert_eq!(status, 403, "{path}: {answer}");
    }
    assert!(lab.engine.completions().is_empty());
}
