//! What the client does when an answer goes wrong (specs/0120, LCS-18,
//! LCS-19 and LCS-21), against a scripted service.

use crate::scripted_service::{ScriptedService, answer, answer_cut_after};
use crate::{AntinetError, ChatRequest, Client, ConnectOptions, Message};

const CHUNK: &str = r#"{"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#;

async fn connected(service: &ScriptedService) -> Client {
    let options = ConnectOptions {
        socket: Some(service.socket.clone()),
        ..ConnectOptions::default()
    };
    Client::connect(&options)
        .await
        .expect("the client connects")
}

fn question() -> ChatRequest {
    ChatRequest::new("m", vec![Message::user("hello")])
}

#[tokio::test]
async fn a_stream_that_is_cut_ends_after_its_error() {
    let service = ScriptedService::start(vec![answer_cut_after(&format!("data: {CHUNK}\n\n"))]);
    let mut client = connected(&service).await;
    let mut stream = client.chat_stream(&question()).await.unwrap();

    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(matches!(stream.next().await, Some(Err(_))));
    assert!(stream.next().await.is_none());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn a_stream_finished_after_a_bad_chunk_leaves_the_connection_usable() {
    let stream_body = format!("data: {{not a chunk}}\n\ndata: {CHUNK}\n\ndata: [DONE]\n\n");
    let service = ScriptedService::start(vec![
        answer("200 OK", "text/event-stream", &stream_body),
        answer("200 OK", "application/json", r#"{"state":"serving"}"#),
    ]);
    let mut client = connected(&service).await;

    let mut stream = client.chat_stream(&question()).await.unwrap();
    assert!(matches!(
        stream.next().await,
        Some(Err(AntinetError::Answer(_)))
    ));
    stream.finish().await.unwrap();
    assert!(stream.next().await.is_none());

    let status = client
        .request_json("GET", "/v1/status", None)
        .await
        .expect("the connection outlived the stream");
    assert_eq!(status["state"], "serving");
    assert_eq!(service.request_heads().len(), 2);
}

#[tokio::test]
async fn a_logout_refused_because_the_session_ended_forgets_the_token() {
    let service = ScriptedService::start(vec![
        answer("200 OK", "application/json", r#"{"token":"first"}"#),
        answer(
            "401 Unauthorized",
            "application/json",
            r#"{"error":{"message":"the session has ended","type":"session_ended","code":401}}"#,
        ),
        answer("200 OK", "application/json", r#"{"state":"serving"}"#),
    ]);
    let mut client = connected(&service).await;
    client.login("operator", "a password").await.unwrap();

    let refused = client.logout().await.unwrap_err();
    assert_eq!(refused.code(), Some("session_ended"));
    client
        .request_json("GET", "/v1/status", None)
        .await
        .unwrap();

    let heads = service.request_heads();
    assert!(heads[1].contains("authorization: Bearer first"));
    assert!(!heads[2].contains("authorization"));
}

#[tokio::test]
async fn a_logout_that_failed_for_another_reason_keeps_the_token() {
    let service = ScriptedService::start(vec![
        answer("200 OK", "application/json", r#"{"token":"first"}"#),
        answer(
            "500 Internal Server Error",
            "application/json",
            r#"{"error":{"message":"the log is full","type":"engine_error","code":500}}"#,
        ),
        answer("200 OK", "application/json", r#"{"state":"serving"}"#),
    ]);
    let mut client = connected(&service).await;
    client.login("operator", "a password").await.unwrap();

    assert!(client.logout().await.is_err());
    client
        .request_json("GET", "/v1/status", None)
        .await
        .unwrap();

    assert!(service.request_heads()[2].contains("authorization: Bearer first"));
}
