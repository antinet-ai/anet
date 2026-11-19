//! specs/0063 KVM-1's timing in a test binary of its own: 32 inputs in one
//! embedding call take less time than 32 calls of one. Inside the
//! `anet-explain` library suite the two timings shared the cores with other
//! tests and the check failed once (specs/0077 finding). Needs `TEST_MODEL`
//! and `ANET_TEST_EMBEDDING_MODEL`.

mod common;

use common::embedding_site::{embed_body, site_with_embedding_model};
use common::{Running, config};
use std::time::Instant;

#[tokio::test]
async fn inputs_embedded_together_take_less_time_than_alone() {
    let site = site_with_embedding_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let inputs: Vec<String> = (0..32)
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
            "/v1/embeddings",
            Some(embed_body(serde_json::json!("warm up"))),
        )
        .await;
    assert_eq!(status, 200, "{body}");

    let alone_started_at = Instant::now();
    for input in &inputs {
        let (status, body) = client
            .request(
                "POST",
                "/v1/embeddings",
                Some(embed_body(serde_json::json!(input))),
            )
            .await;
        assert_eq!(status, 200, "{body}");
    }
    let alone_seconds = alone_started_at.elapsed().as_secs_f64();

    let together_started_at = Instant::now();
    let (status, body) = client
        .request(
            "POST",
            "/v1/embeddings",
            Some(embed_body(serde_json::json!(inputs))),
        )
        .await;
    let together_seconds = together_started_at.elapsed().as_secs_f64();
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"].as_array().unwrap().len(), inputs.len());
    println!("together {together_seconds:.3} s, alone {alone_seconds:.3} s");
    assert!(
        together_seconds < alone_seconds,
        "together {together_seconds:.3} s, alone {alone_seconds:.3} s"
    );
    running.stop().await;
}
