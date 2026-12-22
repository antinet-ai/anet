//! specs/0149 RRK-10's memory check in a test binary of its own, as the
//! embedding model's is (`embedding_memory.rs`): the growth of the whole
//! test process is compared with one model's reservation, so no other test
//! may run beside it. Needs `TEST_MODEL` and `ANET_TEST_RERANK_MODEL`.

mod common;

use common::rerank_site::{RERANK_MODEL, rerank_body, site_with_reranker};
use common::{Running, config, events_named};

/// RRK-10: a reranker loads under the same budget as an embedding model,
/// grows the process by no more than its reservation, and the load records
/// it.
#[tokio::test]
async fn a_reranker_loads_within_its_reservation() {
    let site = site_with_reranker();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let (status, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models}");
    let listed = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == RERANK_MODEL)
        .unwrap();
    assert_eq!(listed["role"], "reranking", "{listed}");
    let estimated = listed["estimated_bytes"].as_u64().unwrap();
    let before = anet_host::private_memory_bytes().unwrap();
    let (status, body) = client
        .request(
            "POST",
            "/v1/rerank",
            Some(rerank_body(
                "a bearing",
                serde_json::json!(["the bearing runs hot", "night shift rota"]),
            )),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    // Eight long documents fill the whole context in one batch, which is
    // the most a pooled context ever computes at once (specs/0160, POL-4).
    let long = "the bearing of pump four runs hot when the seal wears ".repeat(38);
    let documents = (0..8)
        .map(|index| format!("{index} {long}"))
        .collect::<Vec<_>>();
    let started = std::time::Instant::now();
    let (status, body) = client
        .request(
            "POST",
            "/v1/rerank",
            Some(rerank_body("a bearing", serde_json::json!(documents))),
        )
        .await;
    println!("full batch: {:?}", started.elapsed());
    assert_eq!(status, 200, "{body}");
    println!("usage: {}", body["usage"]);
    let after = anet_host::private_memory_bytes().unwrap();
    let (status, state) = client.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    let reserved = state["reserved_bytes"].as_u64().unwrap();
    let grown = after.saturating_sub(before);
    println!("reranker: estimated {estimated}, reserved {reserved}, private growth {grown}");
    assert!(reserved > 0);
    // POL-6: the listing promises what the load then keeps.
    assert_eq!(estimated, reserved, "the listing and the load disagree");
    assert!(
        grown <= reserved,
        "the load grew the process by {grown} bytes against a reservation of {reserved}"
    );
    assert_eq!(
        events_named(&site, &running.log, "model_loaded").len(),
        1,
        "one load"
    );
    running.stop().await;
}
