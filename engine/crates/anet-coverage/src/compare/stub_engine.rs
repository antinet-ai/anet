//! A stand-in engine for the comparison's tests: it answers every chat
//! request with three tokens after a known wait and says the answer ended
//! at its limit, and every rerank with the seal document best.

use super::target::Target;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub const WAIT_BEFORE_THE_FIRST_TOKEN: Duration = Duration::from_millis(40);
const TOKENS_IN_AN_ANSWER: usize = 3;
pub const REQUESTS_AT_ONCE: usize = 3;

/// What a stub engine saw of the load generator.
#[derive(Default)]
pub struct Seen {
    pub user_texts: Mutex<Vec<String>>,
    open_requests: AtomicUsize,
    pub most_open_requests: AtomicUsize,
}

pub struct StubEngine {
    pub target: Target,
    pub seen: Arc<Seen>,
}

/// An engine that answers every chat request with three tokens after a
/// known wait, and reports usage only when told to.
pub async fn start_stub_engine(reports_usage: bool) -> StubEngine {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target = Target::Loopback(listener.local_addr().unwrap());
    let seen = Arc::new(Seen::default());
    let seen_by_the_stub = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            tokio::spawn(answer(stream, Arc::clone(&seen_by_the_stub), reports_usage));
        }
    });
    StubEngine { target, seen }
}

async fn read_request_body(stream: &mut TcpStream) -> serde_json::Value {
    let mut received = Vec::new();
    loop {
        let mut chunk = [0_u8; 4096];
        let count = stream.read(&mut chunk).await.unwrap();
        assert!(count > 0, "the request ended before its body");
        received.extend_from_slice(&chunk[..count]);
        let Some(head_end) = received.windows(4).position(|bytes| bytes == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&received[..head_end]).to_ascii_lowercase();
        let body_length: usize = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let body = &received[head_end + 4..];
        if body.len() >= body_length {
            return serde_json::from_slice(&body[..body_length]).unwrap();
        }
    }
}

/// A rerank answer in which the document about the leaking seal scores
/// best, as a reranker would score the comparison's documents.
async fn answer_rerank(mut stream: TcpStream, request: &serde_json::Value) {
    let results: Vec<serde_json::Value> = request["documents"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(index, document)| {
            let relevant = document.as_str().unwrap().contains("leaking mechanical seal");
            serde_json::json!({ "index": index, "relevance_score": if relevant { 0.9 } else { 0.1 } })
        })
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "results": results,
        "usage": { "prompt_tokens": 7 },
    }))
    .unwrap();
    let head = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(&body).await.unwrap();
}

async fn answer(mut stream: TcpStream, seen: Arc<Seen>, reports_usage: bool) {
    let request = read_request_body(&mut stream).await;
    if request.get("query").is_some() {
        answer_rerank(stream, &request).await;
        return;
    }
    let user_text = request["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_string();
    seen.user_texts.lock().unwrap().push(user_text);
    let open_now = seen.open_requests.fetch_add(1, Ordering::SeqCst) + 1;
    seen.most_open_requests
        .fetch_max(open_now, Ordering::SeqCst);

    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
        )
        .await
        .unwrap();
    for _ in 0..TOKENS_IN_AN_ANSWER {
        tokio::time::sleep(WAIT_BEFORE_THE_FIRST_TOKEN).await;
        stream
            .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"{} \"}}]}\n\n")
            .await
            .unwrap();
    }
    stream
        .write_all(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n")
        .await
        .unwrap();
    if reports_usage {
        stream
            .write_all(
                b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3}}\n\n",
            )
            .await
            .unwrap();
    }
    stream.write_all(b"data: [DONE]\n\n").await.unwrap();
    seen.open_requests.fetch_sub(1, Ordering::SeqCst);
}
