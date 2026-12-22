//! Pulls a real model from the hub (specs/0147, TWI-4, TWI-16, TWI-17).
//! Needs the network, so it runs only with `--ignored` and
//! `ANET_TEST_PULL_REFERENCE` naming a small public model, for example
//! `hf.co/unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M`, or a split model to
//! pull every part of it (specs/0154, SPL-9).

use anet_pull::{
    DigestSource, HttpsClient, ModelReference, Progress, PullError, download, resolve,
};

struct Counted {
    calls: u64,
    last: u64,
}

impl Progress for Counted {
    fn advanced(&mut self, received: u64, _total: u64) {
        self.calls += 1;
        self.last = received;
    }

    fn interrupted(&mut self, error: &PullError, wait: std::time::Duration) {
        eprintln!("{error}; again in {wait:?}");
    }
}

#[tokio::test]
#[ignore = "needs the network and ANET_TEST_PULL_REFERENCE"]
async fn a_real_model_is_pulled_and_checked() {
    let text = std::env::var("ANET_TEST_PULL_REFERENCE").expect("ANET_TEST_PULL_REFERENCE");
    let reference = ModelReference::parse(&text).unwrap();
    let client = HttpsClient::new().unwrap();
    let pinned = resolve(&reference, &client).await.unwrap();
    assert!(
        pinned
            .iter()
            .all(|file| file.digest_source == DigestSource::Publisher)
    );
    let total: u64 = pinned.iter().map(|file| file.size).sum();

    let staging = tempfile::tempdir().unwrap();
    let mut progress = Counted { calls: 0, last: 0 };
    let started = std::time::Instant::now();
    let paths = download(
        &client,
        &pinned,
        staging.path(),
        &|_, _| Ok(()),
        &mut progress,
    )
    .await
    .unwrap();
    eprintln!(
        "pulled {} file(s) from {} ({total} bytes) in {:?}",
        pinned.len(),
        pinned[0].repository,
        started.elapsed()
    );
    assert_eq!(progress.last, total);
    assert!(progress.calls > 0);
    assert_eq!(paths.len(), pinned.len());
    for (path, file) in paths.iter().zip(&pinned) {
        assert_eq!(std::fs::metadata(path).unwrap().len(), file.size);
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            format!("{}.gguf", file.sha256)
        );
    }

    let mut wrong = pinned.clone();
    let last = wrong.len() - 1;
    wrong[last].sha256 = "0".repeat(64);
    let error = download(
        &client,
        &wrong,
        staging.path(),
        &|_, _| Ok(()),
        &mut progress,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, anet_pull::PullError::Digest { .. }),
        "{error}"
    );
    for (path, file) in paths.iter().zip(&wrong).take(last) {
        assert!(!path.exists(), "{} was left after a failed pull", file.file);
    }
}
