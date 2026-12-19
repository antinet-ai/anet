//! Pulls a real model from the hub (specs/0147, TWI-4, TWI-16, TWI-17).
//! Needs the network, so it runs only with `--ignored` and
//! `ANET_TEST_PULL_REFERENCE` naming a small public model, for example
//! `hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M`.

use anet_pull::{DigestSource, HttpsClient, ModelReference, Progress, download, resolve};

struct Counted {
    calls: u64,
    last: u64,
}

impl Progress for Counted {
    fn advanced(&mut self, received: u64, _total: u64) {
        self.calls += 1;
        self.last = received;
    }
}

#[tokio::test]
#[ignore = "needs the network and ANET_TEST_PULL_REFERENCE"]
async fn a_real_model_is_pulled_and_checked() {
    let text = std::env::var("ANET_TEST_PULL_REFERENCE").expect("ANET_TEST_PULL_REFERENCE");
    let reference = ModelReference::parse(&text).unwrap();
    let client = HttpsClient::new().unwrap();
    let pinned = resolve(&reference, &client).await.unwrap();
    assert_eq!(pinned.digest_source, DigestSource::Publisher);

    let staging = tempfile::tempdir().unwrap();
    let mut progress = Counted { calls: 0, last: 0 };
    let started = std::time::Instant::now();
    let path = download(&client, &pinned, staging.path(), &mut progress)
        .await
        .unwrap();
    eprintln!(
        "pulled {} ({} bytes) in {:?}",
        pinned.file,
        pinned.size,
        started.elapsed()
    );
    assert_eq!(progress.last, pinned.size);
    assert!(progress.calls > 0);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), pinned.size);
    assert_eq!(
        path.file_name().unwrap().to_str().unwrap(),
        format!("{}.gguf", pinned.sha256)
    );

    let mut wrong = pinned.clone();
    wrong.sha256 = "0".repeat(64);
    let error = download(&client, &wrong, staging.path(), &mut progress)
        .await
        .unwrap_err();
    assert!(
        matches!(error, anet_pull::PullError::Digest { .. }),
        "{error}"
    );
}
