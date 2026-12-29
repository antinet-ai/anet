pub mod budget;
pub mod cache_decision;
mod call_constraint;
mod call_reader;
#[cfg(test)]
mod captured_log;
pub mod chat;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod chunk_stream;
#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod chunked_load_tests;
mod context_facts;
#[cfg(test)]
mod context_memory_tests;
mod context_shift;
pub mod drafter;
pub mod drafter_fit;
mod drafter_guard;
pub mod drafter_plan;
pub mod drafter_slot;
pub mod drafting_report;
pub mod embed;
mod engine_keeper;
pub mod engine_loop;
mod engine_request;
mod engine_thread;
pub mod errors;
#[cfg(test)]
mod faulty_value_tests;
#[cfg(fuzzing)]
#[doc(hidden)]
pub mod fuzzing;
pub mod grammar_engine;
pub mod infill;
pub mod llm;
pub mod measure;
pub mod memory;
mod ordinary_drafter;
mod owed_text;
mod own_tool_format;
pub use own_tool_format::has_own_tool_format;
pub mod prefix_park;
mod prefix_store;
pub mod projector_header;
mod prompt_tokens;
mod python_json;
pub mod rank;
mod reasoning_split;
mod refused_calls;
#[cfg(test)]
mod restored_cells_model_tests;
#[cfg(test)]
mod restored_cells_tests;
pub mod sampler_config;
pub mod shared_steps;
#[cfg(test)]
mod step_division_tests;
#[cfg(any(test, fuzzing))]
mod small_model_file;
#[cfg(test)]
mod small_models;
mod stops_on_the_way;
#[cfg(test)]
mod stored_state_layout;
pub mod template;
pub mod template_clock;
mod template_environment;
mod template_markers;
pub mod text_prompt;
mod token_selection;
pub mod tokenizer;
pub mod tool_conversation;
mod tool_schema;
#[cfg(test)]
mod tool_templates;
#[cfg(test)]
mod window_cell_tests;

pub use budget::{ComputePriority, EngineBudget, MemoryReservation};
pub use context_facts::{CacheReport, CellFacts, ContextFacts, PlannedCache};
pub use engine_thread::text_requests::TextCompletionRequest;

pub fn send_runtime_logs_to_tracing() {
    anet_lm::send_logs_to_tracing(anet_lm::LogOptions::default().with_logs_enabled(true));
}

#[cfg(test)]
pub mod test_utils {
    use crate::budget::EngineBudget;
    use crate::llm::{get_model, load_unrecorded, ComputeDevice, LoadRecord, Model};
    use anet_trust::sign::{sign_bundle_directory, BundleSpec};
    use anet_trust::{
        BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, SignerKeyPair,
        TrustAnchor, TrustAnchors,
    };
    use std::sync::{Arc, LazyLock, Once};

    static TEST_LOG: Once = Once::new();

    /// Writes everything the engine logs to the test's output.
    pub fn init_test_tracing() {
        TEST_LOG.call_once(|| {
            let log = tracing_subscriber::fmt().with_max_level(tracing::Level::TRACE);
            // Another log may be set already, which then takes the lines.
            let _ = log.try_init();
        });
    }

    /// Engine settings for one request at a time in a context of
    /// `context_cells`, with no stored prefixes and no drafts.
    pub fn single_request_engine_settings(
        context_cells: u32,
    ) -> crate::engine_loop::EngineSettings {
        crate::engine_loop::EngineSettings {
            context_cells,
            sequence_count: std::num::NonZeroU32::MIN,
            stored_prefixes: 0,
            prefix_store_bytes: 0,
            max_waiting: 4,
            waiting_limit: std::time::Duration::from_secs(30),
            output_reserve_cells: 16,
            prompt_chunk_beside_answers: 256,
            max_draft_tokens: 0,
            cache: crate::memory::CacheChoice::FULL,
            completion_only: false,
        }
    }

    /// The greedy answer to `user_message` with thinking off, read from an
    /// empty context, outside any async runtime.
    pub fn greedy_answer(
        engine: &crate::engine_loop::ModelEngine,
        user_message: &str,
        max_response_tokens: Option<std::num::NonZeroU32>,
    ) -> String {
        let request = crate::chat::CompletionRequest {
            system_prompt: None,
            history: Vec::new(),
            user_message: user_message.to_string(),
            tools: None,
            media: Vec::new(),
            sampler_config: crate::sampler_config::SamplerConfig::greedy(),
            max_response_tokens,
            template_variables: Some(std::collections::HashMap::from([(
                "enable_thinking".to_string(),
                false,
            )])),
            fresh_context: true,
            refuse_without_room_for: None,
            owner: "test".to_string(),
        };
        let mut completion = engine
            .complete(request, crate::engine_loop::RequestClass::Exact)
            .completion;
        completion
            .started
            .blocking_recv()
            .expect("the engine went away")
            .expect("the request was refused");
        completion
            .stream
            .blocking_completed()
            .expect("the answer did not finish")
    }

    /// Get path to test model from TEST_MODEL env var or default to "model.gguf"
    pub fn test_model_path() -> String {
        std::env::var("TEST_MODEL").unwrap_or_else(|_| "model.gguf".to_string())
    }

    /// The parts of the test model written as a split model, in order, from
    /// the directory `TEST_SPLIT_MODEL_DIR` names (specs/0154). Made with
    /// `tools/anet-convert-gguf/split_gguf.py <TEST_MODEL> <directory> --parts 3`.
    pub fn test_split_model_parts() -> Vec<std::path::PathBuf> {
        let directory = std::env::var("TEST_SPLIT_MODEL_DIR").expect(
            "TEST_SPLIT_MODEL_DIR must name the directory of the test model split in 3 parts",
        );
        let mut parts = std::fs::read_dir(&directory)
            .expect("Failed to read TEST_SPLIT_MODEL_DIR")
            .map(|entry| entry.expect("Failed to read a split part's entry").path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "gguf")
            })
            .collect::<Vec<_>>();
        parts.sort();
        assert_eq!(
            parts.len(),
            3,
            "{directory} must hold the 3 parts of the test model"
        );
        parts
    }

    fn test_model_estimate(repack: bool) -> crate::memory::ModelMemory {
        let header = anet_gguf::read(std::path::Path::new(&test_model_path()))
            .expect("Failed to read the test model's header");
        crate::memory::model_memory(&header, &crate::memory::RepackCpu::of_build(), repack)
            .expect("Failed to estimate the test model")
    }

    /// Whether a CPU load reads the test model instead of mapping it: on
    /// Linux the verified model is a sealed copy, read when weights are
    /// repacked (specs/0126, MOE-17).
    fn reads_sealed_copy(estimate: &crate::memory::ModelMemory) -> bool {
        anet_trust::MODEL_FILES_ARE_SEALED_COPIES && estimate.repack > 0
    }

    /// What a CPU load of the test model keeps reserved once loaded
    /// (specs/0022, MEM-6; specs/0126, MOE-19).
    pub fn test_model_reservation(repack: bool) -> u64 {
        test_model_estimate(repack).kept_reservation()
    }

    /// What a CPU load of the test model reserves while it loads: the
    /// sealed copy as well where it reads one (specs/0126, MOE-19).
    pub fn test_model_load_peak(repack: bool) -> u64 {
        let estimate = test_model_estimate(repack);
        if reads_sealed_copy(&estimate) {
            std::fs::metadata(test_model_path())
                .expect("Failed to read the test model's size")
                .len()
                + estimate.kept_reservation()
                + estimate.largest_repacked
        } else {
            estimate.kept_reservation() + estimate.largest_repacked
        }
    }

    /// A throwaway store next to the test model that holds it as a signed
    /// bundle, so tests load it through the same verified path as production.
    pub struct TestStore {
        pub store_root: std::path::PathBuf,
        pub log_directory: std::path::PathBuf,
        pub store: ModelStore,
        pub access: anet_test_support::AccessFixture,
        pub digest: anet_trust::Sha256Digest,
        /// Last, so it is deleted after what holds its files open: Windows
        /// cannot delete a directory while a file in it is pinned.
        pub workspace: anet_test_support::TempWorkspace,
    }

    /// Signs the test model with a throwaway key and imports it into a
    /// throwaway store. Importing copies the whole model file.
    pub fn signed_test_store() -> TestStore {
        signed_store_of(std::path::Path::new(&test_model_path()))
    }

    /// `signed_test_store` for any GGUF file.
    pub fn signed_store_of(path: &std::path::Path) -> TestStore {
        signed_store_with(path, &[])
    }

    /// `signed_store_of` with further files signed into the bundle under
    /// the names given, such as a drafter as `draft.gguf`.
    pub fn signed_store_with(
        path: &std::path::Path,
        companions: &[(&std::path::Path, &str)],
    ) -> TestStore {
        signed_store_of_parts(&[path], companions)
    }

    /// The bundle name of the weight file at `index` of a model's parts.
    pub fn bundle_part_name(index: usize) -> String {
        if index == 0 {
            "model.gguf".to_string()
        } else {
            format!("model-part-{:05}.gguf", index + 1)
        }
    }

    /// `signed_store_with` for a model in one file or in several parts,
    /// given in order and signed as a split model's parts (specs/0154).
    pub fn signed_store_of_parts(
        parts: &[&std::path::Path],
        companions: &[(&std::path::Path, &str)],
    ) -> TestStore {
        let path = parts[0];
        let model_directory = path
            .canonicalize()
            .unwrap_or_else(|e| panic!("Test model {} is not readable: {e}", path.display()));
        let model_directory = model_directory
            .parent()
            .expect("Test model path has no parent directory");
        // Hard links need the same filesystem as the model, so the
        // workspace sits next to it instead of in the system temp folder.
        let workspace = anet_test_support::private_temp_dir_in(model_directory);
        let source = workspace.path().join("source");
        let store_root = workspace.path().join("store");
        let log_directory = workspace.path().join("security-log");
        std::fs::create_dir(&source).expect("Failed to create the test bundle directory");
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            for directory in [&store_root, &log_directory] {
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .create(directory)
                    .expect("Failed to create a private test directory");
            }
        }
        #[cfg(windows)]
        {
            let account = anet_trust::windows_security::current_account_sid()
                .expect("Failed to read the account running the tests");
            for directory in [&store_root, &log_directory] {
                anet_trust::windows_security::create_store_root(directory, &account)
                    .expect("Failed to create a private test directory");
            }
        }
        let (security_log, _initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory))
                .expect("Failed to create the test security log");
        for (index, part) in parts.iter().enumerate() {
            std::fs::hard_link(part, source.join(bundle_part_name(index)))
                .expect("Failed to link the test model into the test bundle");
        }
        for (companion, name) in companions {
            std::fs::hard_link(companion, source.join(name))
                .expect("Failed to link a companion file into the test bundle");
        }

        let signer = SignerKeyPair::generate().expect("Failed to generate a test signing key");
        let spec = BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
        };
        if parts.len() == 1 {
            sign_bundle_directory(&source, &spec, &signer).expect("Failed to sign the test bundle");
        } else {
            let part_names = (0..parts.len()).map(bundle_part_name).collect::<Vec<_>>();
            anet_trust::sign::sign_split_bundle_directory_with_digests(
                &source,
                &spec,
                &part_names,
                &signer,
                &[],
            )
            .expect("Failed to sign the split test bundle");
        }
        let anchor = TrustAnchor::new(
            "test-vendor",
            signer
                .public_keys()
                .expect("Failed to read the test public keys"),
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .expect("Failed to build the test trust anchor");
        let anchors = TrustAnchors::new(vec![anchor]).expect("Failed to build the test anchors");
        let access_log_directory = workspace.path().join("access-log");
        let access_directory = workspace.path().join("access");
        anet_test_support::private_directory(&access_log_directory);
        anet_test_support::private_directory(&access_directory);
        let (access_log, _) = SecurityLog::create(SecurityLogConfig::new(&access_log_directory))
            .expect("Failed to create the access log");
        let access = anet_test_support::AccessFixture::create(
            &access_directory,
            access_log,
            anet_trust::SiteKey::from_bytes([9u8; 32]),
        );
        let store = ModelStore::new(
            &store_root,
            anchors,
            security_log,
            Arc::clone(&access.control),
        )
        .expect("Failed to open the test store");
        let digest = store
            .import(&access.engineer, &source)
            .expect("Failed to import the test bundle");
        TestStore {
            workspace: workspace.into(),
            store_root,
            log_directory,
            store,
            access,
            digest,
        }
    }

    /// `ANET_TEST_THREADS`, or four, and never more than every core but one,
    /// which the engine budget keeps free (specs/0004). The runtime's threads
    /// spin while they wait for each other, so two test runs that each take
    /// nearly every core all but stop.
    pub fn test_thread_count() -> std::num::NonZeroU32 {
        const DEFAULT_THREADS: usize = 4;
        let cores = std::thread::available_parallelism()
            .expect("Failed to read the CPU core count for tests")
            .get();
        let wanted = match std::env::var("ANET_TEST_THREADS") {
            Ok(threads) => threads
                .parse()
                .expect("ANET_TEST_THREADS is a number of threads"),
            Err(std::env::VarError::NotPresent) => DEFAULT_THREADS,
            Err(error) => panic!("ANET_TEST_THREADS: {error}"),
        };
        u32::try_from(wanted.min(cores - 1))
            .ok()
            .and_then(std::num::NonZeroU32::new)
            .expect("The tests need a thread and at least two CPU cores")
    }

    /// A budget wide enough for the test model and its contexts.
    pub fn test_budget() -> Arc<EngineBudget> {
        EngineBudget::new(16 << 30, test_thread_count()).expect("Failed to make the test budget")
    }

    /// Loads the signed test model once per test binary, because importing
    /// copies the whole model file.
    static TEST_MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
        let test_store = signed_test_store();
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .expect("Failed to verify the imported test bundle");
        let model = get_model(
            &test_store.access.product,
            bundle,
            ComputeDevice::Cpu { repack: true },
            test_thread_count(),
            &test_budget(),
        )
        .unwrap_or_else(|e| panic!("Failed to load the test model: {e:?}"));
        // On Unix the model is memory-mapped, so the copied file stays
        // readable after the workspace is deleted here. On Windows the model
        // keeps its stored file pinned, so the workspace cannot be deleted
        // while the test binary runs and is left in place instead.
        #[cfg(not(windows))]
        drop(test_store);
        #[cfg(windows)]
        std::mem::forget(test_store);
        Arc::new(model)
    });

    /// Loads the GGUF file the environment variable `variable` names,
    /// through the same signed and verified path as the test model.
    fn load_model_named_by(variable: &str, what: &str) -> Arc<Model> {
        let path = std::env::var_os(variable)
            .unwrap_or_else(|| panic!("Set {variable} to {what}'s GGUF file"));
        load_model_at(std::path::Path::new(&path), what)
    }

    /// Loads a GGUF file through the same signed and verified path as the
    /// test model.
    pub fn load_model_at(path: &std::path::Path, what: &str) -> Arc<Model> {
        load_model_on(ComputeDevice::Cpu { repack: true }, path, what)
    }

    /// As [`load_model_at`], on the device named.
    pub fn load_model_on(device: ComputeDevice, path: &std::path::Path, what: &str) -> Arc<Model> {
        load_model_with_threads(device, path, what, test_thread_count())
    }

    /// As [`load_model_on`], computed with `threads` threads.
    pub fn load_model_with_threads(
        device: ComputeDevice,
        path: &std::path::Path,
        what: &str,
        threads: std::num::NonZeroU32,
    ) -> Arc<Model> {
        let test_store = signed_store_of(path);
        let bundle = test_store
            .store
            .verified_bundle(test_store.digest)
            .unwrap_or_else(|e| panic!("Failed to verify the imported bundle of {what}: {e:?}"));
        let model = get_model(
            &test_store.access.product,
            bundle,
            device,
            threads,
            &test_budget(),
        )
        .unwrap_or_else(|e| panic!("Failed to load {what}: {e:?}"));
        #[cfg(not(windows))]
        drop(test_store);
        #[cfg(windows)]
        std::mem::forget(test_store);
        Arc::new(model)
    }

    /// The embedding model named by `ANET_TEST_EMBEDDING_MODEL`, loaded once
    /// per test binary.
    static TEST_EMBEDDING_MODEL: LazyLock<Arc<Model>> =
        LazyLock::new(|| load_model_named_by("ANET_TEST_EMBEDDING_MODEL", "an embedding model"));

    /// The language model with sliding-window attention layers named by
    /// `ANET_TEST_SLIDING_WINDOW_MODEL` (specs/0063, PCH-5), loaded once
    /// per test binary.
    static TEST_SLIDING_WINDOW_MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
        load_model_named_by(
            "ANET_TEST_SLIDING_WINDOW_MODEL",
            "a language model with sliding-window layers",
        )
    });

    /// The language model with recurrent layers named by
    /// `ANET_TEST_RECURRENT_MODEL` (specs/0129), loaded once per test
    /// binary.
    static TEST_RECURRENT_MODEL: LazyLock<Arc<Model>> = LazyLock::new(|| {
        load_model_named_by(
            "ANET_TEST_RECURRENT_MODEL",
            "a language model with recurrent layers",
        )
    });

    pub fn load_test_recurrent_model() -> Arc<Model> {
        Arc::clone(&TEST_RECURRENT_MODEL)
    }

    /// Held by every test that loads the mixture-of-experts model: one of
    /// them checks that no sealed copy stays mapped in the process, so the
    /// loads take turns and each test lets its model go.
    pub static EXPERT_MODEL_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The mixture-of-experts language model named by
    /// `ANET_TEST_EXPERT_MODEL` (specs/0130), loaded for one test.
    pub fn load_test_expert_model() -> Arc<Model> {
        load_model_named_by(
            "ANET_TEST_EXPERT_MODEL",
            "a mixture-of-experts language model",
        )
    }

    /// The LFM3 language model named by `ANET_TEST_LFM3_MODEL` (specs/0145),
    /// loaded for one test.
    pub fn load_test_lfm3_model() -> Arc<Model> {
        load_model_named_by("ANET_TEST_LFM3_MODEL", "an LFM3 language model")
    }

    /// The LFM3 model with the block drafter named by
    /// `ANET_TEST_LFM3_DRAFTER` signed into its bundle (specs/0146).
    pub fn load_test_lfm3_model_with_drafter() -> ModelBesideDrafter {
        let model = std::env::var_os("ANET_TEST_LFM3_MODEL")
            .expect("Set ANET_TEST_LFM3_MODEL to an LFM3 GGUF file");
        let drafter = std::env::var_os("ANET_TEST_LFM3_DRAFTER")
            .expect("Set ANET_TEST_LFM3_DRAFTER to its block drafter's GGUF file");
        load_model_beside_drafter(
            std::path::Path::new(&model),
            std::path::Path::new(&drafter),
            test_thread_count(),
        )
    }

    /// A model whose drafter is loaded from its store with the first chat
    /// context, so the store stays as long as the model.
    pub struct ModelBesideDrafter {
        model: Arc<Model>,
        pub record: LoadRecord,
        #[cfg_attr(
            not(any(target_os = "linux", target_os = "android")),
            expect(dead_code)
        )]
        device: ComputeDevice,
        #[cfg_attr(
            not(any(target_os = "linux", target_os = "android")),
            expect(dead_code)
        )]
        threads: std::num::NonZeroU32,
        store: TestStore,
        /// The folder the store lies in, where it is a temporary one.
        _folder: Option<anet_test_support::TempWorkspace>,
    }

    impl ModelBesideDrafter {
        /// Writes over the drafter in the store after it was verified.
        #[cfg(unix)]
        pub fn damage_drafter(&self) {
            use std::os::unix::fs::PermissionsExt;

            let path = self
                .store
                .store_root
                .join("bundles")
                .join(self.store.digest.to_string())
                .join(anet_trust::DRAFTER_FILE_NAME);
            let size = std::fs::metadata(&path).expect("it is in the store").len();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                .expect("the test may change its own file");
            let zeros = vec![0; usize::try_from(size).expect("a small file")];
            std::fs::write(&path, zeros).expect("the store takes the file");
        }

        /// The same model with its files read in verified chunks.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        pub fn read_in_chunks(self) -> Self {
            let bundle = self
                .store
                .store
                .verified_bundle_chunked(self.store.digest)
                .expect("the bundle verifies");
            let (model, record) = load_from(&self.store, bundle, self.device, self.threads);
            Self {
                model,
                record,
                ..self
            }
        }

        /// What the store's security log holds.
        pub fn security_log(&self) -> String {
            std::fs::read_dir(&self.store.log_directory)
                .expect("the log's folder")
                .map(|entry| {
                    std::fs::read_to_string(entry.expect("a log file").path()).unwrap_or_default()
                })
                .collect()
        }

        pub fn in_folder(self, folder: anet_test_support::TempWorkspace) -> Self {
            Self {
                _folder: Some(folder),
                ..self
            }
        }
    }

    impl std::ops::Deref for ModelBesideDrafter {
        type Target = Arc<Model>;

        fn deref(&self) -> &Arc<Model> {
            &self.model
        }
    }

    pub fn load_model_beside_drafter(
        model: &std::path::Path,
        drafter: &std::path::Path,
        threads: std::num::NonZeroU32,
    ) -> ModelBesideDrafter {
        let device = ComputeDevice::Cpu { repack: true };
        load_model_beside_drafter_on(device, model, drafter, threads)
    }

    pub fn load_model_beside_drafter_on(
        device: ComputeDevice,
        model: &std::path::Path,
        drafter: &std::path::Path,
        threads: std::num::NonZeroU32,
    ) -> ModelBesideDrafter {
        let store = signed_store_with(model, &[(drafter, anet_trust::DRAFTER_FILE_NAME)]);
        let bundle = store
            .store
            .verified_bundle(store.digest)
            .unwrap_or_else(|e| panic!("Failed to verify the bundle with a drafter: {e:?}"));
        let (model, record) = load_from(&store, bundle, device, threads);
        ModelBesideDrafter {
            model,
            record,
            device,
            threads,
            store,
            _folder: None,
        }
    }

    fn load_from(
        store: &TestStore,
        bundle: anet_trust::VerifiedBundle,
        device: ComputeDevice,
        threads: std::num::NonZeroU32,
    ) -> (Arc<Model>, LoadRecord) {
        let (model, record) = load_unrecorded(
            &store.access.product,
            bundle,
            device,
            threads,
            &test_budget(),
        )
        .unwrap_or_else(|e| panic!("Failed to load the model with its drafter: {e:?}"));
        (Arc::new(model), record)
    }

    pub fn load_test_sliding_window_model() -> Arc<Model> {
        Arc::clone(&TEST_SLIDING_WINDOW_MODEL)
    }

    pub fn load_test_embedding_model() -> Arc<Model> {
        Arc::clone(&TEST_EMBEDDING_MODEL)
    }

    /// The reranker named by `ANET_TEST_RERANK_MODEL` (specs/0149,
    /// RRK-11), loaded once per test binary.
    static TEST_RERANK_MODEL: LazyLock<Arc<Model>> =
        LazyLock::new(|| load_model_named_by("ANET_TEST_RERANK_MODEL", "a reranker"));

    pub fn load_test_rerank_model() -> Arc<Model> {
        Arc::clone(&TEST_RERANK_MODEL)
    }

    /// Load the test model on the CPU, using every core
    pub fn load_test_model() -> Arc<Model> {
        Arc::clone(&TEST_MODEL)
    }
}
