//! specs/0149 RRK-10's batching in a test binary of its own, beside the
//! embedding model's (`embedding_timing.rs`): the pairs of one call are
//! decoded several at a time in separate sequences, and a pair's score does
//! not depend on the pairs decoded beside it. Needs `TEST_MODEL` and
//! `ANET_TEST_RERANK_MODEL`.

mod common;

use common::rerank_site::{rerank_body, site_with_reranker};
use common::{Running, config};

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
