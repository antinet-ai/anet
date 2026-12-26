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
    let resolved = resolve(&reference, &client).await.unwrap();
    assert!(
        !resolved.are_pieces,
        "name a model that is not in raw pieces"
    );
    let pinned = resolved.files;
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

/// specs/0178, WPM-1: a repository whose listing comes in several parts, and
/// the projector beside a published vision model.
#[tokio::test]
#[ignore = "needs the network"]
async fn long_listings_and_projectors_resolve() {
    let client = HttpsClient::new().unwrap();
    let resolved = async |text: &str| {
        let reference = ModelReference::parse(text).unwrap();
        resolve(&reference, &client).await
    };
    let error = resolved("hf.co/MonsterMMORPG/Wan_GGUF:NO_SUCH_LABEL")
        .await
        .unwrap_err();
    eprintln!("{error}");
    assert!(matches!(error, PullError::NoSuchFile(_)), "{error}");
    let vision = resolved("hf.co/ggml-org/SmolVLM-500M-Instruct-GGUF:Q8_0")
        .await
        .unwrap();
    match vision.projector {
        anet_pull::PublishedProjector::One {
            file,
            has_another_name: false,
        } => assert_eq!(file.file, "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"),
        other => panic!("{other:?}"),
    }
}

/// specs/0154, SPL-13, SPL-14; specs/0178: references to published repositories, one for
/// each layout, resolve to the model's files. Reads the hub's listings and
/// downloads no model.
#[tokio::test]
#[ignore = "needs the network"]
async fn published_layouts_resolve_to_the_model() {
    let client = HttpsClient::new().unwrap();
    for (text, first_file, parts) in [
        (
            "hf.co/ngxson/tinyllama_split_test",
            "stories15M-q8_0-00001-of-00003.gguf",
            3,
        ),
        (
            "hf.co/bartowski/Llama-3.3-70B-Instruct-GGUF:Q5_K_L",
            "Llama-3.3-70B-Instruct-Q5_K_L/Llama-3.3-70B-Instruct-Q5_K_L-00001-of-00002.gguf",
            2,
        ),
        (
            "hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
            "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
            3,
        ),
        (
            "hf.co/unsloth/Qwen3.8-Flash-Next-GGUF:Q8_0",
            "Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
            6,
        ),
        (
            "hf.co/unsloth/Inkling-2-Mini-GGUF:UD-IQ1_M",
            "Inkling-2-Mini-UD-IQ1_M.gguf",
            1,
        ),
        (
            "hf.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF:BF16",
            "unsloth/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            3,
        ),
        (
            "hf.co/ggml-org/models-moved:tinyllamas/split/stories15M-q8_0",
            "tinyllamas/split/stories15M-q8_0-00001-of-00003.gguf",
            3,
        ),
        (
            "hf.co/mradermacher/MiroThinker-1.7-GGUF:Q8_0",
            "MiroThinker-1.7.Q8_0.gguf.part1of6",
            6,
        ),
    ] {
        let reference = ModelReference::parse(text).unwrap();
        let pinned = resolve(&reference, &client).await.unwrap().files;
        eprintln!("{text}: {} file(s), first {}", pinned.len(), pinned[0].file);
        assert_eq!(pinned[0].file, first_file, "{text}");
        assert_eq!(pinned.len(), parts, "{text}");
    }
}
