use anet_typed_registry::ModelName;
use anet_typed_server::Error;
use anet_typed_server::config::ServerConfig;
use anet_typed_server::http::{RunnerLaunch, build, error_body};

#[tokio::test(flavor = "current_thread")]
async fn delete_respects_a_pull_started_with_an_explicit_scheme() {
    for (pulling, deleting) in [
        (
            "https://antinet.ai/library/laya:en",
            "antinet.ai/library/laya:en",
        ),
        (
            "http://localhost:8080/library/laya:en",
            "localhost:8080/library/laya:en",
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().display().to_string();
        let config =
            ServerConfig::from_lookup(|k| (k == "ANET_TYPED_MODELS").then(|| models.clone()))
                .unwrap();
        let state = build(
            config,
            RunnerLaunch {
                exe: std::env::current_exe().unwrap(),
                arg0: None,
                env: vec![],
                llama_dir: None,
                cpu_exe: None,
            },
        )
        .unwrap();
        assert_eq!(
            state
                .anet_typed
                .store
                .manifest_path(&ModelName::parse(pulling).unwrap()),
            state
                .anet_typed
                .store
                .manifest_path(&ModelName::parse(deleting).unwrap()),
        );
        // Claim the pull without yielding to its download task. Deleting an absent name also
        // completes without yielding, so this test needs no registry or listener.
        let _rx = state.anet_typed.pull(pulling).unwrap();
        let result = state.anet_typed.delete(deleting).await;
        assert!(matches!(result, Err(Error::Busy(_))), "{result:?}");
        assert_eq!(error_body(&result.unwrap_err(), false).status(), 409);
    }
}
