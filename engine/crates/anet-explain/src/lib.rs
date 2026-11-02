pub mod chat;
pub mod errors;
pub mod llm;
pub mod memory;
pub mod sampler_config;
pub mod template;
pub mod tokenizer;

pub fn send_llamacpp_logs_to_tracing() {
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(true));
}

#[cfg(test)]
pub mod test_utils {
    use crate::llm::{get_model, ComputeDevice, Model};
    use anet_trust::sign::{sign_bundle_directory, BundleSpec};
    use anet_trust::{BundleKind, ModelRole, ModelStore, SignerKeyPair, TrustAnchor, TrustAnchors};
    use std::sync::{Arc, LazyLock, Once};

    static INIT: Once = Once::new();

    /// Initialize tracing for tests
    pub fn init_test_tracing() {
        INIT.call_once(|| {
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_timer(tracing_subscriber::fmt::time::uptime())
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
                .try_init()
                .ok();
        });
    }

    /// Get path to test model from TEST_MODEL env var or default to "model.gguf"
    pub fn test_model_path() -> String {
        std::env::var("TEST_MODEL").unwrap_or_else(|_| "model.gguf".to_string())
    }

    /// Signs the test model with a throwaway key, imports it into a
    /// throwaway store and loads it from there, so tests use the same
    /// verified path as production. It runs once per test binary because
    /// importing copies the whole model file.
    static TEST_MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
        let path = std::path::PathBuf::from(test_model_path());
        let model_directory = path
            .canonicalize()
            .unwrap_or_else(|e| panic!("Test model {} is not readable: {e}", path.display()));
        let model_directory = model_directory
            .parent()
            .expect("Test model path has no parent directory");
        // Hard links need the same filesystem as the model, so the
        // workspace sits next to it instead of in the system temp folder.
        let workspace = tempfile::tempdir_in(model_directory)
            .expect("Failed to create a test workspace next to the test model");
        let source = workspace.path().join("source");
        let store_root = workspace.path().join("store");
        std::fs::create_dir(&source).expect("Failed to create the test bundle directory");
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&store_root)
                .expect("Failed to create the test store");
        }
        #[cfg(windows)]
        {
            let account = anet_trust::windows_security::current_account_sid()
                .expect("Failed to read the account running the tests");
            anet_trust::windows_security::create_store_root(&store_root, &account)
                .expect("Failed to create the test store");
        }
        std::fs::hard_link(&path, source.join("model.gguf"))
            .expect("Failed to link the test model into the test bundle");

        let signer = SignerKeyPair::generate().expect("Failed to generate a test signing key");
        let spec = BundleSpec {
            role: ModelRole::Explanation,
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
        };
        sign_bundle_directory(&source, &spec, &signer).expect("Failed to sign the test bundle");
        let anchor = TrustAnchor::new(
            "test-vendor",
            signer
                .public_keys()
                .expect("Failed to read the test public keys"),
            [BundleKind::Base],
        )
        .expect("Failed to build the test trust anchor");
        let anchors = TrustAnchors::new(vec![anchor]).expect("Failed to build the test anchors");
        let store = ModelStore::new(&store_root, anchors).expect("Failed to open the test store");
        let digest = store
            .import(&source)
            .expect("Failed to import the test bundle");
        let bundle = store
            .verified_bundle(digest)
            .expect("Failed to verify the imported test bundle");

        let n_threads = std::thread::available_parallelism()
            .ok()
            .and_then(|cores| std::num::NonZeroU32::try_from(cores).ok())
            .expect("Failed to read the CPU core count for tests");
        let model = get_model(bundle, ComputeDevice::Cpu, n_threads).unwrap_or_else(|e| {
            panic!("Failed to load test model from {}: {:?}", path.display(), e)
        });
        // The model is memory-mapped, so on Unix the copied file stays
        // readable after the workspace is deleted here.
        drop(workspace);
        Arc::new(model)
    });

    /// Load the test model on the CPU, using every core
    pub fn load_test_model() -> Arc<Model> {
        Arc::clone(&TEST_MODEL)
    }
}
