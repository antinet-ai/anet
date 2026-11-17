use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const WAIT_BEFORE_THE_FIRST_TOKEN: Duration = Duration::from_millis(40);
const TOKENS_IN_AN_ANSWER: usize = 3;
const REQUESTS_AT_ONCE: usize = 3;

/// What a stub engine saw of the load generator.
#[derive(Default)]
struct Seen {
    user_texts: Mutex<Vec<String>>,
    open_requests: AtomicUsize,
    most_open_requests: AtomicUsize,
}

struct StubEngine {
    target: Target,
    seen: Arc<Seen>,
}

/// An engine that answers every chat request with three tokens after a
/// known wait, and reports usage only when told to.
async fn start_stub_engine(reports_usage: bool) -> StubEngine {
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

async fn answer(mut stream: TcpStream, seen: Arc<Seen>, reports_usage: bool) {
    let request = read_request_body(&mut stream).await;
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

fn settings() -> WorkloadSettings {
    WorkloadSettings {
        model: "stub".to_string(),
        recorded_passes: 2,
        output_token_limit: 8,
        concurrency_levels: vec![REQUESTS_AT_ONCE],
    }
}

/// The texts sent one at a time, in order, and those sent together as a
/// sorted list: requests sent together may arrive in any order.
fn in_order_and_together(seen: &Seen) -> (Vec<String>, Vec<String>) {
    let texts = seen.user_texts.lock().unwrap().clone();
    let (mut together, in_order): (Vec<String>, Vec<String>) = texts
        .into_iter()
        .partition(|text| text.starts_with("Task at_once"));
    together.sort();
    (in_order, together)
}

#[tokio::test(flavor = "multi_thread")]
async fn two_engines_get_the_same_requests_in_the_same_order_at_the_same_concurrency() {
    let first = start_stub_engine(true).await;
    let second = start_stub_engine(true).await;

    run_all(&first.target, &settings(), || {}).await.unwrap();
    run_all(&second.target, &settings(), || {}).await.unwrap();

    let (first_in_order, first_together) = in_order_and_together(&first.seen);
    let (second_in_order, second_together) = in_order_and_together(&second.seen);
    assert!(!first_in_order.is_empty() && !first_together.is_empty());
    assert_eq!(first_in_order, second_in_order);
    assert_eq!(first_together, second_together);
    for stub in [&first, &second] {
        assert_eq!(
            stub.seen.most_open_requests.load(Ordering::SeqCst),
            REQUESTS_AT_ONCE
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn times_are_taken_on_the_load_generators_clock_and_tokens_from_the_engines_usage() {
    let stub = start_stub_engine(true).await;

    let results = run_all(&stub.target, &settings(), || {}).await.unwrap();

    let Cell::Measured { lowest, .. } = &results.cells["short_prompt.first_token"] else {
        panic!("the first token was not timed");
    };
    assert!(*lowest >= WAIT_BEFORE_THE_FIRST_TOKEN.as_secs_f64());
    // Three tokens reported, the last two one wait apart each: 25 a second,
    // with room for the jitter of two arrivals.
    let Cell::Measured { highest, unit, .. } = &results.cells["short_prompt.output_rate"] else {
        panic!("the output was not timed");
    };
    assert_eq!(unit, "tokens/s");
    assert!(*highest <= 1.5 / WAIT_BEFORE_THE_FIRST_TOKEN.as_secs_f64());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_engine_that_reports_no_usage_gets_no_rate_and_the_cell_says_why() {
    let stub = start_stub_engine(false).await;

    let results = run_all(&stub.target, &settings(), || {}).await.unwrap();

    assert!(matches!(
        results.cells["short_prompt.first_token"],
        Cell::Measured { .. }
    ));
    for row in ["short_prompt.output_rate", "at_once_3.total_output_rate"] {
        let Cell::Unavailable { reason } = &results.cells[row] else {
            panic!("{row} carries a figure without a usage report");
        };
        assert!(reason.contains("reported no usage"), "{reason}");
    }
}
