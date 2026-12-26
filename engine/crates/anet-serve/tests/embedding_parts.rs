//! An embeddings request larger than one part, on an engine the tests write
//! (specs/0180, CAR-5, CAR-11, CAR-12).

mod common;

use anet_serve::ServeError;
use anet_serve::engine::{EmbeddingBatch, EmbeddingPart};
use anet_trust::Sha256Digest;
use base64::Engine as _;
use common::Connection;
use common::connected_site::{CONTEXT, Lab};
use common::scripted_engine::MODEL;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

const INPUTS_IN_A_PART: usize = 64;
const PATIENCE: Duration = Duration::from_secs(10);

/// A vector that says which input it belongs to, in digits that a detour
/// over another number format would round.
fn vector_of(input: &str) -> Vec<f32> {
    let number: f32 = input.parse().unwrap();
    vec![number, (number + 0.1).sqrt(), -1.0 / (number + 3.0), 1e-40]
}

fn batch(part: EmbeddingPart<'_>, bundle: &[u8]) -> EmbeddingBatch {
    EmbeddingBatch {
        vectors: part.inputs.iter().map(|input| vector_of(input)).collect(),
        prompt_tokens: part.inputs.len() as u32,
        bundle: Sha256Digest::of_bytes(bundle),
    }
}

fn inputs(count: usize) -> Vec<String> {
    (0..count).map(|index| index.to_string()).collect()
}

async fn embed(client: &mut Connection, wanted: Value) -> (u16, Value) {
    client.request("POST", "/v1/embeddings", Some(wanted)).await
}

fn numbers(vector: &Value) -> Vec<f32> {
    vector
        .as_array()
        .unwrap()
        .iter()
        .map(|number| number.as_f64().unwrap() as f32)
        .collect()
}

#[tokio::test]
async fn the_most_inputs_are_answered_in_order_and_one_more_is_refused() {
    let lab = Lab::new(None, CONTEXT).await;
    let parts = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&parts);
    lab.engine.embed_with(move |part| {
        seen.lock()
            .unwrap()
            .push((part.inputs_before, part.inputs.len()));
        Ok(batch(part, b"one"))
    });
    let mut operator = lab.operator().await;
    let most = inputs(2048);

    let (status, answer) = embed(&mut operator, json!({ "model": MODEL, "input": most })).await;
    assert_eq!(status, 200, "{answer}");
    let data = answer["data"].as_array().unwrap();
    assert_eq!(data.len(), most.len());
    for (index, (object, input)) in data.iter().zip(&most).enumerate() {
        assert_eq!(object["index"], index);
        assert_eq!(numbers(&object["embedding"]), vector_of(input));
    }
    assert_eq!(answer["usage"]["prompt_tokens"], 2048);
    let expected: Vec<(usize, usize)> = (0..32)
        .map(|part| (part * INPUTS_IN_A_PART, INPUTS_IN_A_PART))
        .collect();
    assert_eq!(*parts.lock().unwrap(), expected);

    let (status, answer) = embed(
        &mut operator,
        json!({ "model": MODEL, "input": inputs(100), "encoding_format": "base64" }),
    )
    .await;
    assert_eq!(status, 200, "{answer}");
    let last = base64::engine::general_purpose::STANDARD
        .decode(answer["data"][99]["embedding"].as_str().unwrap())
        .unwrap();
    let last: Vec<f32> = last
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    assert_eq!(last, vector_of("99"));

    let (status, answer) = operator
        .request(
            "POST",
            "/api/embed",
            Some(json!({ "model": MODEL, "input": inputs(100) })),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["embeddings"].as_array().unwrap().len(), 100);
    assert_eq!(numbers(&answer["embeddings"][99]), vector_of("99"));
    assert_eq!(answer["prompt_eval_count"], 100);

    let (status, answer) = operator
        .request(
            "POST",
            "/api/embeddings",
            Some(json!({ "model": MODEL, "prompt": "7" })),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(numbers(&answer["embedding"]), vector_of("7"));

    parts.lock().unwrap().clear();
    let (status, answer) = embed(
        &mut operator,
        json!({ "model": MODEL, "input": inputs(2049) }),
    )
    .await;
    assert_eq!(status, 400, "{answer}");
    assert!(answer.to_string().contains("at most 2048"), "{answer}");
    assert!(parts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_faulty_input_and_another_version_of_the_model_end_the_request() {
    let lab = Lab::new(None, CONTEXT).await;
    let mut operator = lab.operator().await;
    lab.engine.embed_with(|part| {
        if part.inputs.iter().any(|input| input == "70") {
            return Err(ServeError::Bound {
                field: "input",
                reason: format!("input {}: is too long", part.inputs_before + 6),
            });
        }
        Ok(batch(part, b"one"))
    });
    let (status, answer) = embed(
        &mut operator,
        json!({ "model": MODEL, "input": inputs(200) }),
    )
    .await;
    assert_eq!(status, 400, "{answer}");
    assert!(answer.to_string().contains("input 70"), "{answer}");
    assert!(answer.get("data").is_none(), "{answer}");

    lab.engine.embed_with(|part| {
        let bundle: &[u8] = if part.inputs_before < 128 {
            b"one"
        } else {
            b"two"
        };
        Ok(batch(part, bundle))
    });
    let (status, answer) = embed(
        &mut operator,
        json!({ "model": MODEL, "input": inputs(200) }),
    )
    .await;
    assert_eq!(status, 500, "{answer}");
    assert!(answer.to_string().contains("another version"), "{answer}");
    assert!(answer.get("data").is_none(), "{answer}");
}

/// Another caller waits for one part, not for the whole request.
#[tokio::test(flavor = "multi_thread")]
async fn another_caller_is_answered_between_two_parts() {
    let lab = Lab::new(None, CONTEXT).await;
    let order = Arc::new(Mutex::new(Vec::new()));
    let written = Arc::clone(&order);
    let (part_began, mut a_part_began) = mpsc::unbounded_channel();
    let go_on = Arc::new(AtomicBool::new(false));
    let may_go_on = Arc::clone(&go_on);
    lab.engine.embed_with(move |part| {
        written.lock().unwrap().push(part.inputs.len());
        part_began.send(()).unwrap();
        while !may_go_on.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(batch(part, b"one"))
    });
    let mut many = lab.operator().await;
    let mut one = lab.operator().await;
    let long = tokio::spawn(async move {
        embed(&mut many, json!({ "model": MODEL, "input": inputs(192) })).await
    });
    tokio::time::timeout(PATIENCE, a_part_began.recv())
        .await
        .unwrap();
    let short =
        tokio::spawn(async move { embed(&mut one, json!({ "model": MODEL, "input": "5" })).await });
    // The second request has to be waiting before the first part ends.
    tokio::time::sleep(Duration::from_millis(500)).await;
    go_on.store(true, Ordering::SeqCst);

    let (status, answer) = short.await.unwrap();
    assert_eq!(status, 200, "{answer}");
    let (status, answer) = long.await.unwrap();
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["data"].as_array().unwrap().len(), 192);
    assert_eq!(*order.lock().unwrap(), [64, 1, 64, 64]);
}

#[tokio::test(flavor = "multi_thread")]
async fn no_part_starts_once_the_caller_has_left() {
    let lab = Lab::new(None, CONTEXT).await;
    let begun = Arc::new(AtomicUsize::new(0));
    let ended = Arc::new(AtomicUsize::new(0));
    let (counted, finished) = (Arc::clone(&begun), Arc::clone(&ended));
    lab.engine.embed_with(move |part| {
        counted.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(300));
        finished.fetch_add(1, Ordering::SeqCst);
        Ok(batch(part, b"one"))
    });
    let mut leaving = lab.operator().await;
    let asked = tokio::spawn(async move {
        embed(
            &mut leaving,
            json!({ "model": MODEL, "input": inputs(2048) }),
        )
        .await
    });
    let deadline = tokio::time::Instant::now() + PATIENCE;
    while begun.load(Ordering::SeqCst) == 0 {
        assert!(tokio::time::Instant::now() < deadline, "no part began");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    asked.abort();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(begun.load(Ordering::SeqCst), 1, "a part ran for nobody");
    assert_eq!(ended.load(Ordering::SeqCst), 1);
}
