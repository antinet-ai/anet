//! specs/0149 RRK-10's batching in a test binary of its own, as the
//! embedding model's is (`embedding_timing.rs`): 32 documents ranked in one
//! call take less time than 32 calls of one, because the pairs of a call
//! are decoded several at a time, and a pair's score does not depend on
//! the pairs decoded beside it. Needs `TEST_MODEL` and
//! `ANET_TEST_RERANK_MODEL`.

mod common;

use common::rerank_site::{rerank_body, site_with_reranker};
use common::{Running, config};
use std::time::Instant;

#[tokio::test]
async fn documents_ranked_together_take_less_time_than_alone() {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let query = "Which pump failed its inspection?";
    let documents: Vec<String> = (0..32)
        .map(|index| {
            format!(
                "Pump P-{index} was inspected on day {} and found in good order.",
                index * 3
            )
        })
        .collect();
    // The first call loads the model, so neither timing holds the load.
    let (status, body) = client
        .request(
            "POST",
            "/v1/rerank",
            Some(rerank_body(query, serde_json::json!(["warm up"]))),
        )
        .await;
    assert_eq!(status, 200, "{body}");

    let alone_started_at = Instant::now();
    let mut alone_scores = Vec::with_capacity(documents.len());
    for document in &documents {
        let (status, body) = client
            .request(
                "POST",
                "/v1/rerank",
                Some(rerank_body(query, serde_json::json!([document]))),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        alone_scores.push(body["results"][0]["relevance_score"].as_f64().unwrap());
    }
    let alone_seconds = alone_started_at.elapsed().as_secs_f64();

    let together_started_at = Instant::now();
    let (status, body) = client
        .request(
            "POST",
            "/v1/rerank",
            Some(rerank_body(query, serde_json::json!(documents))),
        )
        .await;
    let together_seconds = together_started_at.elapsed().as_secs_f64();
    assert_eq!(status, 200, "{body}");
    let results = body["results"].as_array().unwrap();
    assert_eq!(results.len(), documents.len());
    // The matrix multiply takes another kernel for several sequences than
    // for one, which moved a score by 0.0014 at worst when this was
    // measured; the bound is a quarter of the reference bound of RRK-11.
    for result in results {
        let index = result["index"].as_u64().unwrap() as usize;
        let together = result["relevance_score"].as_f64().unwrap();
        assert!(
            (together - alone_scores[index]).abs() < 0.005,
            "document {index}: {together} together, {} alone",
            alone_scores[index]
        );
    }
    println!("together {together_seconds:.3} s, alone {alone_seconds:.3} s");
    assert!(
        together_seconds < alone_seconds,
        "together {together_seconds:.3} s, alone {alone_seconds:.3} s"
    );
    running.stop().await;
}

/// A pair's score does not depend on what it is decoded beside: among
/// copies of itself or among unrelated long documents, in groups of the
/// same size, it is the same score, so no sequence reads another's tokens.
#[tokio::test]
async fn a_score_does_not_depend_on_its_companions() {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let query = "Which pump failed its inspection?";
    let subject = "Pump P-7 failed its inspection on day 21.";
    let unrelated = "Unrelated text about medieval poetry, gardens, rivers and the long history of bread making in mountain villages. ".repeat(3);
    let beside_copies = vec![subject.to_string(); 8];
    let mut beside_unrelated = vec![unrelated; 8];
    beside_unrelated[0] = subject.to_string();
    let mut scores = Vec::new();
    for documents in [beside_copies, beside_unrelated] {
        let (status, body) = client
            .request(
                "POST",
                "/v1/rerank",
                Some(rerank_body(query, serde_json::json!(documents))),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        let subject_result = body["results"]
            .as_array()
            .unwrap()
            .iter()
            .find(|result| result["index"] == 0)
            .unwrap();
        scores.push(subject_result["relevance_score"].as_f64().unwrap());
    }
    assert!((scores[0] - scores[1]).abs() <= 1e-5, "{scores:?}");
    running.stop().await;
}
