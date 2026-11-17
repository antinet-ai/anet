//! specs/0023 VEN-25 in a test binary of its own. The check compares the
//! growth of the whole test process with one model's reservation, so any
//! other test running in the same process can land in the figure; it failed
//! that way once inside the embeddings suite (197.6 MB against 164.6 MB)
//! and passed alone. Needs `TEST_MODEL` and `ANET_TEST_EMBEDDING_MODEL`.

mod common;

use common::embedding_site::{EMBEDDING_MODEL, embed_body, site_with_embedding_model};
use common::{Running, config, events_named};

/// VEN-25: the listing's estimate covers what the load and an embedding
/// take; the load records the reservation the status reports.
#[tokio::test]
async fn embeddings_load_within_the_estimate() {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let (status, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models}");
    let estimated = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == EMBEDDING_MODEL)
        .unwrap()["estimated_bytes"]
        .as_u64()
        .unwrap();
    let before = anet_host::private_memory_bytes().unwrap();
    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!("a bearing"))),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let after = anet_host::private_memory_bytes().unwrap();
    let (status, state) = client.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    let reserved = state["reserved_bytes"].as_u64().unwrap();
    let grown = after.saturating_sub(before);
    println!("embedding model: estimated {estimated}, reserved {reserved}, private growth {grown}");
    assert!(reserved > 0);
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
