//! Tests for specs/0005. They need `ANET_TEST_OPENVINO_DIR`, the root of an
//! unpacked OpenVINO 2026.4.1 archive (the directory holding `runtime/`),
//! from which a runtime bundle is built, signed and imported like a vendor
//! would. A process loads one runtime, so every test shares `RUNTIME`.

use crate::errors::{
    DescriptorError, InferError, LoadDecisionModelError, LoadRuntimeError, WorkerSetupError,
};
use crate::{DecisionModel, DecisionRuntime, ElementKind, NamedTensor, TensorValue};
use anet_host::{BudgetError, EngineBudget};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair,
    TrustAnchor, TrustAnchors, VerifiedBundle,
};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};

const OPENVINO_DIR_VARIABLE: &str = "ANET_TEST_OPENVINO_DIR";

fn openvino_dir() -> PathBuf {
    let path = std::env::var_os(OPENVINO_DIR_VARIABLE).unwrap_or_else(|| {
        panic!("Set {OPENVINO_DIR_VARIABLE} to the root of an unpacked OpenVINO 2026.4.1 archive")
    });
    PathBuf::from(path)
}

/// Where a site keeps its files: a directory deleted with the site, or one
/// deleted when the process exits, for the site of the shared runtime,
/// which lives in a static and is never dropped (specs/0017 REV-2).
enum SiteWorkspace {
    DeletedWithTheSite(tempfile::TempDir),
    DeletedAtExit(PathBuf),
}

impl SiteWorkspace {
    fn path(&self) -> &Path {
        match self {
            Self::DeletedWithTheSite(directory) => directory.path(),
            Self::DeletedAtExit(path) => path,
        }
    }
}

/// A throwaway store with its own signing key, trust anchor and security
/// log, into which tests import the bundles they build.
struct Site {
    workspace: SiteWorkspace,
    store_root: PathBuf,
    log_directory: PathBuf,
    store: ModelStore,
    access: anet_test_support::AccessFixture,
    signer: SignerKeyPair,
    next_source: AtomicU32,
}

impl Site {
    fn new() -> Self {
        Self::in_workspace(SiteWorkspace::DeletedWithTheSite(
            tempfile::tempdir().expect("Failed to create a test workspace"),
        ))
    }

    fn for_the_whole_process() -> Self {
        Self::in_workspace(SiteWorkspace::DeletedAtExit(
            anet_test_support::delete_at_exit(
                tempfile::tempdir().expect("Failed to create a test workspace"),
            ),
        ))
    }

    fn in_workspace(workspace: SiteWorkspace) -> Self {
        let store_root = workspace.path().join("store");
        let log_directory = workspace.path().join("security-log");
        create_private_directory(&store_root);
        create_private_directory(&log_directory);
        let (security_log, _initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory))
                .expect("Failed to create the test security log");
        let signer = SignerKeyPair::generate().expect("Failed to generate a test signing key");
        let anchor = TrustAnchor::new(
            "test-vendor",
            signer
                .public_keys()
                .expect("Failed to read the test public keys"),
            [BundleKind::Base],
        )
        .expect("Failed to build the test trust anchor");
        let anchors = TrustAnchors::new(vec![anchor]).expect("Failed to build the test anchors");
        let access_log_directory = workspace.path().join("access-log");
        let access_directory = workspace.path().join("access");
        create_private_directory(&access_log_directory);
        create_private_directory(&access_directory);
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
        Self {
            workspace,
            store_root,
            log_directory,
            store,
            access,
            signer,
            next_source: AtomicU32::new(0),
        }
    }

    /// Builds a bundle directory with `write_files`, signs it and imports it.
    fn import(&self, spec: &BundleSpec, write_files: impl FnOnce(&Path)) -> Sha256Digest {
        let index = self.next_source.fetch_add(1, Ordering::SeqCst);
        let source = self.workspace.path().join(format!("source-{index}"));
        std::fs::create_dir(&source).expect("Failed to create a bundle source directory");
        write_files(&source);
        sign_bundle_directory(&source, spec, &self.signer).expect("Failed to sign the test bundle");
        self.store
            .import(&self.access.engineer, &source)
            .expect("Failed to import the test bundle")
    }

    fn verified(&self, digest: Sha256Digest) -> VerifiedBundle {
        self.store
            .verified_bundle(digest)
            .expect("Failed to verify the test bundle")
    }

    fn stored_file(&self, digest: Sha256Digest, name: &str) -> PathBuf {
        self.store_root
            .join("bundles")
            .join(digest.to_string())
            .join(name)
    }

    /// A directory where the key state's temporary file goes stops the log
    /// from evolving its key, so the next record fails (specs/0003).
    fn block_security_log(&self) {
        std::fs::create_dir(self.log_directory.join("key.state.tmp"))
            .expect("Failed to block the security log");
    }
}

fn create_private_directory(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(path)
            .expect("Failed to create a private test directory");
    }
    #[cfg(windows)]
    {
        let account = anet_trust::windows_security::current_account_sid()
            .expect("Failed to read the account running the tests");
        anet_trust::windows_security::create_store_root(path, &account)
            .expect("Failed to create a private test directory");
    }
}

fn spec(role: ModelRole, version: u64, entry: &str) -> BundleSpec {
    BundleSpec {
        role,
        kind: BundleKind::Base,
        version,
        base_bundle: None,
        entry: entry.to_string(),
    }
}

// --- The runtime bundle, packaged from the archive as the vendor does (specs/0007) ---

/// What the packager wrote, for the tests that check reservations and the
/// load order.
struct RuntimeFiles {
    load_order: Vec<String>,
    total_bytes: u64,
}

fn write_runtime_source(source: &Path, openvino: &Path) -> RuntimeFiles {
    let platform = crate::Platform::host()
        .expect("the decision runtime tests run only on a platform the engine supports");
    // The packager creates the directory itself and the site's source
    // directory already exists, so it writes next to it and the files move.
    let packaged_dir = source.with_extension("packaged");
    let packaged = crate::write_runtime_bundle(openvino, platform, &packaged_dir)
        .expect("Failed to package the runtime bundle from the archive");
    let mut total_bytes = 0;
    for name in &packaged.files {
        let from = packaged_dir.join(name);
        total_bytes += std::fs::metadata(&from).expect("packaged file").len();
        std::fs::rename(&from, source.join(name)).expect("Failed to move a packaged file");
    }
    std::fs::remove_dir(&packaged_dir).expect("Failed to remove the packaging directory");
    RuntimeFiles {
        load_order: packaged
            .layout
            .load_order()
            .iter()
            .map(|name| name.to_string())
            .collect(),
        total_bytes,
    }
}

fn runtime_spec(version: u64) -> BundleSpec {
    spec(ModelRole::inference_runtime(), version, "runtime.json")
}

// --- The decision test model: scores = (left + right) * weights ---

const TEST_MODEL_XML: &str = r#"<?xml version="1.0"?>
<net name="anet_test_decision" version="11">
	<layers>
		<layer id="0" name="left" type="Parameter" version="opset1">
			<data shape="1,4" element_type="f32"/>
			<output>
				<port id="0" precision="FP32" names="left">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</output>
		</layer>
		<layer id="1" name="right" type="Parameter" version="opset1">
			<data shape="1,4" element_type="f32"/>
			<output>
				<port id="0" precision="FP32" names="right">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</output>
		</layer>
		<layer id="2" name="sum" type="Add" version="opset1">
			<data auto_broadcast="numpy"/>
			<input>
				<port id="0">
					<dim>1</dim>
					<dim>4</dim>
				</port>
				<port id="1">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</input>
			<output>
				<port id="2" precision="FP32">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</output>
		</layer>
		<layer id="3" name="weights" type="Const" version="opset1">
			<data element_type="f32" shape="1,4" offset="0" size="16"/>
			<output>
				<port id="0" precision="FP32">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</output>
		</layer>
		<layer id="4" name="scores" type="Multiply" version="opset1">
			<data auto_broadcast="numpy"/>
			<input>
				<port id="0">
					<dim>1</dim>
					<dim>4</dim>
				</port>
				<port id="1">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</input>
			<output>
				<port id="2" precision="FP32" names="scores">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</output>
		</layer>
		<layer id="5" name="scores/sink_port_0" type="Result" version="opset1">
			<input>
				<port id="0">
					<dim>1</dim>
					<dim>4</dim>
				</port>
			</input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>
		<edge from-layer="2" from-port="2" to-layer="4" to-port="0"/>
		<edge from-layer="3" from-port="0" to-layer="4" to-port="1"/>
		<edge from-layer="4" from-port="2" to-layer="5" to-port="0"/>
	</edges>
</net>
"#;

const TEST_WEIGHTS: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

fn test_weights_bytes() -> Vec<u8> {
    TEST_WEIGHTS
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn write_decision_source(source: &Path) {
    std::fs::write(source.join("model.xml"), TEST_MODEL_XML).expect("Failed to write model.xml");
    std::fs::write(source.join("model.bin"), test_weights_bytes())
        .expect("Failed to write model.bin");
}

/// The entry once and the weights twice (specs/0005 design).
fn decision_model_bytes() -> u64 {
    TEST_MODEL_XML.len() as u64 + 2 * test_weights_bytes().len() as u64
}

fn decision_spec(role: ModelRole) -> BundleSpec {
    spec(role, 1, "model.xml")
}

fn big_budget() -> Arc<EngineBudget> {
    EngineBudget::new(16 << 30, test_thread_count()).expect("Failed to make the budget")
}

/// Every core but one, which the engine budget keeps free (specs/0004).
fn test_thread_count() -> NonZeroU32 {
    let cores = std::thread::available_parallelism()
        .expect("Failed to read the CPU core count for tests")
        .get();
    u32::try_from(cores - 1)
        .ok()
        .and_then(NonZeroU32::new)
        .expect("these tests need at least two cores")
}

// --- The one runtime of this process ---

struct LoadedRuntime {
    site: Site,
    digest: Sha256Digest,
    runtime: Arc<DecisionRuntime>,
    budget: Arc<EngineBudget>,
    files: RuntimeFiles,
}

static RUNTIME: LazyLock<LoadedRuntime> = LazyLock::new(|| {
    let openvino = openvino_dir();
    let site = Site::for_the_whole_process();
    let mut files = None;
    let digest = site.import(&runtime_spec(1), |source| {
        files = Some(write_runtime_source(source, &openvino));
    });
    let files = files.expect("the runtime source was not written");
    let budget = big_budget();
    let runtime = DecisionRuntime::load(&site.access.product, site.verified(digest), &budget)
        .expect("Failed to load the OpenVINO runtime from the test bundle");
    LoadedRuntime {
        site,
        digest,
        runtime,
        budget,
        files,
    }
});

/// The shared runtime. Reads the setting first, so a run without it names
/// the setting in every test instead of reporting the poisoned `RUNTIME`
/// the first test left behind (specs/0017 REV-5).
fn shared_runtime() -> &'static LoadedRuntime {
    openvino_dir();
    &RUNTIME
}

/// Room enough for the test model's compiled graph on every platform
/// (specs/0013 SEN-13); the floor is `decision_model_bytes`.
const TEST_ALLOWANCE: u64 = 64 << 20;

fn load_test_model(
    site: &Site,
    role: ModelRole,
    budget: &Arc<EngineBudget>,
) -> Result<DecisionModel, LoadDecisionModelError> {
    load_test_model_with_allowance(site, role, TEST_ALLOWANCE, budget)
}

fn load_test_model_with_allowance(
    site: &Site,
    role: ModelRole,
    allowance: u64,
    budget: &Arc<EngineBudget>,
) -> Result<DecisionModel, LoadDecisionModelError> {
    let digest = site.import(&decision_spec(role), write_decision_source);
    DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        allowance,
        budget,
    )
}

fn inputs(left: [f32; 4], right: [f32; 4]) -> Vec<NamedTensor> {
    vec![
        NamedTensor {
            name: "left".to_string(),
            shape: vec![1, 4],
            value: TensorValue::F32(left.to_vec()),
        },
        NamedTensor {
            name: "right".to_string(),
            shape: vec![1, 4],
            value: TensorValue::F32(right.to_vec()),
        },
    ]
}

// --- DEC-1, DEC-4, DEC-5, DEC-8 (runtime) ---

/// DEC-1: the runtime loads from the verified bundle and answers through
/// the C API; DEC-8: it reserved exactly its file sizes.
#[test]
fn runtime_loads_from_its_bundle_and_reserves_its_files() {
    let loaded = shared_runtime();
    assert_eq!(loaded.runtime.bundle_digest(), loaded.digest);
    assert_eq!(
        loaded.runtime.load_order(),
        loaded.files.load_order.as_slice()
    );
    assert_eq!(loaded.runtime.descriptor().openvino_version, "2026.4.1");
    let build = crate::openvino::version().expect("the C API did not report its version");
    assert!(
        build.starts_with("2026.4.1"),
        "the C API reports build {build}"
    );
    assert!(loaded.budget.reserved_bytes() >= loaded.files.total_bytes);
    assert_eq!(
        DecisionRuntime::attempted_digest(),
        Some(loaded.digest),
        "the attempt was not recorded"
    );
    assert!(DecisionRuntime::loaded().is_some());
}

/// DEC-1: a load order naming a file that is not a library is refused at
/// that file and leaves the process without a runtime. In a child process,
/// because the attempt is final for its process (DEC-2). The child is
/// `helper_runtime_with_a_bad_load_order_is_refused`.
#[test]
fn runtime_with_a_bad_load_order_is_refused() {
    let output = run_helper(
        "tests::helper_runtime_with_a_bad_load_order_is_refused",
        "ANET_TEST_BAD_LOAD_ORDER",
    );
    assert!(
        output.contains("runtime_refused=library"),
        "the child did not report the refusal: {output}"
    );
}

#[test]
fn helper_runtime_with_a_bad_load_order_is_refused() {
    if std::env::var("ANET_TEST_BAD_LOAD_ORDER").is_err() {
        return;
    }
    let site = Site::new();
    let openvino = openvino_dir();
    let digest = site.import(&runtime_spec(1), |source| {
        let files = write_runtime_source(source, &openvino);
        let mut load_order = vec!["plugins.xml".to_string()];
        load_order.extend(files.load_order);
        let descriptor = serde_json::json!({
            "format_version": 1,
            "openvino_version": "2026.4.1",
            "load_order": load_order,
            "plugins_registry": "plugins.xml",
        });
        std::fs::write(
            source.join("runtime.json"),
            serde_json::to_vec(&descriptor).unwrap(),
        )
        .unwrap();
    });
    let result = DecisionRuntime::load(&site.access.product, site.verified(digest), &big_budget());
    assert!(
        matches!(&result, Err(LoadRuntimeError::Library { name, .. }) if name == "plugins.xml"),
        "{result:?}"
    );
    assert!(DecisionRuntime::loaded().is_none());
    assert_eq!(DecisionRuntime::attempted_digest(), Some(digest));
    println!("runtime_refused=library");
}

/// DEC-1: a descriptor whose last library is not the C API is refused
/// before anything is opened.
#[test]
fn runtime_whose_descriptor_does_not_end_with_the_c_api_is_refused() {
    let site = Site::new();
    let openvino = openvino_dir();
    let digest = site.import(&runtime_spec(1), |source| {
        let files = write_runtime_source(source, &openvino);
        let descriptor = serde_json::json!({
            "format_version": 1,
            "openvino_version": "2026.4.1",
            "load_order": [files.load_order[0]],
            "plugins_registry": "plugins.xml",
        });
        std::fs::write(
            source.join("runtime.json"),
            serde_json::to_vec(&descriptor).unwrap(),
        )
        .unwrap();
    });
    let result = DecisionRuntime::load(&site.access.product, site.verified(digest), &big_budget());
    assert!(
        matches!(
            result,
            Err(LoadRuntimeError::Descriptor(DescriptorError::CApiNotLast(
                _
            )))
        ),
        "{result:?}"
    );
}

/// DEC-2: once this process reached the C API, any further attempt is
/// refused with the first digest, whether the bundle is the same or another.
#[test]
fn second_runtime_attempt_is_refused_with_the_first_digest() {
    let loaded = shared_runtime();
    let same = DecisionRuntime::load(
        &loaded.site.access.product,
        loaded.site.verified(loaded.digest),
        &big_budget(),
    );
    assert!(
        matches!(same, Err(LoadRuntimeError::AlreadyAttempted { digest }) if digest == loaded.digest),
        "{same:?}"
    );
    let other_site = Site::new();
    let openvino = openvino_dir();
    let other = other_site.import(&runtime_spec(2), |source| {
        write_runtime_source(source, &openvino);
    });
    assert_ne!(other, loaded.digest);
    let result = DecisionRuntime::load(
        &other_site.access.product,
        other_site.verified(other),
        &big_budget(),
    );
    assert!(
        matches!(result, Err(LoadRuntimeError::AlreadyAttempted { digest }) if digest == loaded.digest),
        "{result:?}"
    );
}

/// DEC-4 and DEC-5: after a model load every runtime image comes from the
/// bundle directory, and the libraries the engine loaded are mapped from
/// the verified files. The load itself would have failed otherwise; this
/// repeats the check from outside.
#[test]
fn runtime_images_come_from_the_bundle() {
    let loaded = shared_runtime();
    let site = Site::new();
    let model = load_test_model(
        &site,
        ModelRole::new("quality-check").unwrap(),
        &big_budget(),
    )
    .expect("Failed to load the test model");
    loaded
        .runtime
        .check_images()
        .expect("a runtime image comes from outside the bundle");
    let store_root = loaded
        .site
        .store_root
        .canonicalize()
        .expect("Failed to resolve the store root");
    let directory = loaded
        .runtime
        .directory()
        .canonicalize()
        .expect("Failed to resolve the runtime directory");
    assert!(
        directory.starts_with(&store_root),
        "the runtime directory {} is not in the store {}",
        directory.display(),
        store_root.display()
    );
    drop(model);
}

/// DEC-8: a budget one byte short of the runtime's files refuses the
/// runtime naming the three sizes, before the process is committed.
#[test]
fn runtime_reservation_is_refused_when_the_budget_is_short() {
    let loaded = shared_runtime();
    let total = loaded.files.total_bytes;
    let budget = EngineBudget::new(total - 1, test_thread_count()).unwrap();
    let result = DecisionRuntime::load(
        &loaded.site.access.product,
        loaded.site.verified(loaded.digest),
        &budget,
    );
    assert!(
        matches!(
            result,
            Err(LoadRuntimeError::Budget(BudgetError::MemoryExceeded {
                purpose: "The decision runtime",
                requested,
                reserved: 0,
                limit,
            })) if requested == total && limit == total - 1
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

// --- DEC-7: wrong bundles ---

#[test]
fn explanation_bundle_is_refused_as_a_runtime() {
    let site = Site::new();
    let digest = site.import(&spec(ModelRole::explanation(), 1, "model.gguf"), |source| {
        std::fs::write(source.join("model.gguf"), b"not a model").unwrap()
    });
    let result = DecisionRuntime::load(&site.access.product, site.verified(digest), &big_budget());
    assert!(
        matches!(
            &result,
            Err(LoadRuntimeError::NotARuntimeBundle {
                role,
                kind: BundleKind::Base
            }) if role.is_explanation()
        ),
        "{result:?}"
    );
}

#[test]
fn runtime_bundle_is_refused_as_a_model() {
    let loaded = shared_runtime();
    let result = DecisionModel::load(
        &loaded.site.access.product,
        &loaded.runtime,
        loaded.site.verified(loaded.digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        &big_budget(),
    );
    assert!(
        matches!(
            &result,
            Err(LoadDecisionModelError::NotADecisionBundle {
                role,
                kind: BundleKind::Base
            }) if role.is_inference_runtime()
        ),
        "{result:?}"
    );
}

#[test]
fn decision_bundle_without_weights_is_refused() {
    let site = Site::new();
    let digest = site.import(
        &decision_spec(ModelRole::new("vision-defects").unwrap()),
        |source| {
            std::fs::write(source.join("model.xml"), TEST_MODEL_XML).unwrap();
        },
    );
    let budget = big_budget();
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        &budget,
    );
    assert!(
        matches!(&result, Err(LoadDecisionModelError::WeightsNotListed { name }) if name == "model.bin"),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

// --- DEC-6: corrupted stored files ---

#[test]
fn corrupted_stored_weights_are_refused() {
    let site = Site::new();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        write_decision_source,
    );
    let weights_path = site.stored_file(digest, "model.bin");
    let mut corrupted = test_weights_bytes();
    corrupted[0] ^= 0xff;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&weights_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    std::fs::write(&weights_path, corrupted).expect("Failed to corrupt the stored weights");
    let result = site.store.verified_bundle(digest);
    assert!(result.is_err(), "a corrupted bundle verified");
}

// --- DEC-8, DEC-10: model reservations and threads ---

/// DEC-8 with the allowance of specs/0013 SEN-13 as the reservation.
#[test]
fn model_reservation_is_taken_refused_and_returned() {
    let site = Site::new();
    let short = EngineBudget::new(TEST_ALLOWANCE - 1, test_thread_count()).unwrap();
    let result = load_test_model(&site, ModelRole::new("quality-check").unwrap(), &short);
    assert!(
        matches!(
            result,
            Err(LoadDecisionModelError::Budget(BudgetError::MemoryExceeded {
                purpose: "A decision model",
                requested: TEST_ALLOWANCE,
                reserved: 0,
                limit,
            })) if limit == TEST_ALLOWANCE - 1
        ),
        "{result:?}"
    );
    assert_eq!(short.reserved_bytes(), 0);

    let exact = EngineBudget::new(TEST_ALLOWANCE, test_thread_count()).unwrap();
    let model = load_test_model(&site, ModelRole::new("vision-defects").unwrap(), &exact)
        .expect("Failed to load the test model under the exact budget");
    assert_eq!(exact.reserved_bytes(), TEST_ALLOWANCE);
    assert_eq!(model.memory_allowance(), TEST_ALLOWANCE);
    assert!(model.memory_measured() <= TEST_ALLOWANCE);
    drop(model);
    assert_eq!(exact.reserved_bytes(), 0);
}

/// SEN-13: an allowance below the entry plus twice the weights is refused
/// before anything is reserved.
#[test]
fn allowance_below_the_floor_is_refused() {
    let site = Site::new();
    let floor = decision_model_bytes();
    let budget = big_budget();
    let result = load_test_model_with_allowance(
        &site,
        ModelRole::new("quality-check").unwrap(),
        floor - 1,
        &budget,
    );
    assert!(
        matches!(
            result,
            Err(LoadDecisionModelError::AllowanceBelowFloor { allowance, floor: reported })
                if allowance == floor - 1 && reported == floor
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

/// SEN-15, in a child process so no other test's allocations or frees move
/// the measurement. The child is `helper_loads_at_the_floor_allowance`.
#[test]
fn growth_above_the_allowance_is_refused_and_recorded() {
    let output = run_helper(
        "tests::helper_loads_at_the_floor_allowance",
        "ANET_TEST_MEASURE_ALLOWANCE",
    );
    assert!(
        output.contains("floor_refused=yes"),
        "the child did not report the refusal: {output}"
    );
    assert!(
        output.contains("recorded=yes"),
        "the child did not find the event's fields: {output}"
    );
}

/// Not a test of its own; see `growth_above_the_allowance_is_refused_and_recorded`.
#[test]
fn helper_loads_at_the_floor_allowance() {
    if std::env::var("ANET_TEST_MEASURE_ALLOWANCE").is_err() {
        return;
    }
    let site = Site::new();
    let floor = decision_model_bytes();
    let budget = big_budget();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        write_decision_source,
    );
    let log = Arc::clone(site.verified(digest).security_log());
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        floor,
        &budget,
    );
    match &result {
        Err(LoadDecisionModelError::Worker(WorkerSetupError::MemoryAboveAllowance {
            measured,
            allowance,
        })) if *allowance == floor && measured > allowance => {
            println!("floor_refused=yes measured={measured} allowance={allowance}");
        }
        other => panic!("the floor allowance was not refused for the measured growth: {other:?}"),
    }
    assert_eq!(
        budget.reserved_bytes(),
        0,
        "the refused model kept its memory"
    );

    let model = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        &budget,
    )
    .expect("Failed to load the test model under a sufficient allowance");
    let head = log.head().unwrap().seq;
    let mut exported = Vec::new();
    anet_trust::security_log::export_records(log.directory(), 1, head, &mut exported).unwrap();
    let records = String::from_utf8(exported).unwrap();
    let wanted_measured = format!("\"memory_measured\":{}", model.memory_measured());
    let wanted_allowance = format!("\"memory_allowance\":{TEST_ALLOWANCE}");
    assert!(
        records.lines().any(|line| line.contains("model_loaded")
            && line.contains(&wanted_measured)
            && line.contains(&wanted_allowance)),
        "no model_loaded record carries {wanted_measured} and {wanted_allowance}: {records}"
    );
    println!("recorded=yes measured={}", model.memory_measured());
}

#[test]
fn threads_above_the_budget_are_refused() {
    let site = Site::new();
    let budget = EngineBudget::new(16 << 30, NonZeroU32::MIN).unwrap();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        write_decision_source,
    );
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        NonZeroU32::new(2).unwrap(),
        TEST_ALLOWANCE,
        &budget,
    );
    assert!(
        matches!(
            result,
            Err(LoadDecisionModelError::Budget(
                BudgetError::ThreadsExceeded {
                    requested: 2,
                    allowed: 1
                }
            ))
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

// --- DEC-11, DEC-12: inference ---

/// DEC-12 and DEC-11 on every platform: the arithmetic of the test model
/// comes back under the output's name, which only happens if the worker
/// entered the idle class and OpenVINO honoured the weights file.
#[test]
fn inference_returns_the_scored_sum() {
    let site = Site::new();
    let model = load_test_model(
        &site,
        ModelRole::new("quality-check").unwrap(),
        &big_budget(),
    )
    .expect("Failed to load the test model");
    assert_eq!(*model.role(), ModelRole::new("quality-check").unwrap());
    let input_names: Vec<&str> = model
        .inputs()
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    assert_eq!(input_names, ["left", "right"]);
    assert_eq!(model.outputs().len(), 1);
    assert_eq!(model.outputs()[0].name, "scores");
    assert_eq!(model.outputs()[0].kind, ElementKind::F32);
    assert_eq!(model.outputs()[0].shape, [1, 4]);

    let outputs = model
        .infer(&inputs([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]))
        .expect("inference failed");
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].name, "scores");
    assert_eq!(outputs[0].shape, [1, 4]);
    assert_eq!(
        outputs[0].value,
        TensorValue::F32(vec![11.0, 44.0, 99.0, 176.0])
    );

    let again = model
        .infer(&inputs([0.0; 4], [1.0; 4]))
        .expect("second inference failed");
    assert_eq!(again[0].value, TensorValue::F32(vec![1.0, 2.0, 3.0, 4.0]));
}

#[test]
fn wrong_inputs_are_refused_before_the_request_runs() {
    let site = Site::new();
    let model = load_test_model(
        &site,
        ModelRole::new("vision-defects").unwrap(),
        &big_budget(),
    )
    .expect("Failed to load the test model");
    let good = inputs([1.0; 4], [1.0; 4]);

    let missing = model.infer(&good[..1]);
    assert!(
        matches!(&missing, Err(InferError::MissingInput { name }) if name == "right"),
        "{missing:?}"
    );

    let mut unknown = good.clone();
    unknown[1].name = "middle".to_string();
    let result = model.infer(&unknown);
    assert!(
        matches!(&result, Err(InferError::UnknownInput { name }) if name == "middle"),
        "{result:?}"
    );

    let mut wrong_type = good.clone();
    wrong_type[0].value = TensorValue::I32(vec![1, 1, 1, 1]);
    let result = model.infer(&wrong_type);
    assert!(
        matches!(
            &result,
            Err(InferError::ElementTypeMismatch {
                name,
                expected: ElementKind::F32,
                found: ElementKind::I32
            }) if name == "left"
        ),
        "{result:?}"
    );

    let mut wrong_shape = good.clone();
    wrong_shape[1].shape = vec![4];
    let result = model.infer(&wrong_shape);
    assert!(
        matches!(
            &result,
            Err(InferError::ShapeMismatch { name, expected, found })
                if name == "right" && *expected == [1, 4] && *found == [4]
        ),
        "{result:?}"
    );

    let mut too_few = good.clone();
    too_few[0].value = TensorValue::F32(vec![1.0, 2.0]);
    let result = model.infer(&too_few);
    assert!(
        matches!(
            &result,
            Err(InferError::ValueCountMismatch { name, expected: 4, found: 2, .. }) if name == "left"
        ),
        "{result:?}"
    );

    let mut twice = good.clone();
    twice.push(good[0].clone());
    let result = model.infer(&twice);
    assert!(
        matches!(&result, Err(InferError::DuplicateInput { name }) if name == "left"),
        "{result:?}"
    );

    model.infer(&good).expect("the correct inputs failed");
}

// --- DEC-13: the security log ---

#[test]
fn model_is_not_handed_out_when_the_load_cannot_be_recorded() {
    let site = Site::new();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        write_decision_source,
    );
    let bundle = site.verified(digest);
    site.block_security_log();
    let budget = big_budget();
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        bundle,
        test_thread_count(),
        TEST_ALLOWANCE,
        &budget,
    );
    assert!(
        matches!(result, Err(LoadDecisionModelError::SecurityLog(_))),
        "{result:?}"
    );
    assert_eq!(
        budget.reserved_bytes(),
        0,
        "the refused model kept its memory"
    );
}

/// A refusal that cannot be recorded reports both.
#[test]
fn refusal_that_cannot_be_recorded_reports_both() {
    let site = Site::new();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        |source| {
            std::fs::write(source.join("model.xml"), TEST_MODEL_XML).unwrap();
        },
    );
    let bundle = site.verified(digest);
    site.block_security_log();
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        bundle,
        test_thread_count(),
        TEST_ALLOWANCE,
        &big_budget(),
    );
    assert!(
        matches!(
            &result,
            Err(LoadDecisionModelError::SecurityLogAfterRefusal { refusal, .. })
                if matches!(**refusal, LoadDecisionModelError::WeightsNotListed { .. })
        ),
        "{result:?}"
    );
}

/// DEC-13 for the runtime, in a child process because a runtime attempt is
/// final for its process (DEC-2). The child is
/// `helper_runtime_is_not_handed_out_when_the_load_cannot_be_recorded`.
#[test]
fn runtime_is_not_handed_out_when_the_load_cannot_be_recorded() {
    let output = run_helper(
        "tests::helper_runtime_is_not_handed_out_when_the_load_cannot_be_recorded",
        "ANET_TEST_BLOCKED_LOG",
    );
    assert!(
        output.contains("runtime_refused=security_log"),
        "the child did not report the refusal: {output}"
    );
}

#[test]
fn helper_runtime_is_not_handed_out_when_the_load_cannot_be_recorded() {
    if std::env::var("ANET_TEST_BLOCKED_LOG").is_err() {
        return;
    }
    let site = Site::new();
    let openvino = openvino_dir();
    let digest = site.import(&runtime_spec(1), |source| {
        write_runtime_source(source, &openvino);
    });
    let bundle = site.verified(digest);
    site.block_security_log();
    let result = DecisionRuntime::load(&site.access.product, bundle, &big_budget());
    assert!(
        matches!(result, Err(LoadRuntimeError::SecurityLog(_))),
        "{result:?}"
    );
    assert!(DecisionRuntime::loaded().is_none());
    assert_eq!(DecisionRuntime::attempted_digest(), Some(digest));
    println!("runtime_refused=security_log");
}

/// Runs one helper test of this binary in a child process with `variable`
/// set and returns its stdout.
fn run_helper(test_name: &str, variable: &str) -> String {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env(variable, "1")
        .output()
        .expect("Failed to run the helper child");
    let output = String::from_utf8_lossy(&child.stdout).into_owned();
    assert!(
        child.status.success(),
        "the helper child failed: {output}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    output
}

// --- DEC-9 and DEC-11 on Linux: memory growth and thread classes ---

#[cfg(target_os = "linux")]
const SCHED_IDLE_POLICY: &str = "5";

/// The thread ids of this process, from `/proc/self/task`.
#[cfg(target_os = "linux")]
fn thread_ids() -> std::collections::BTreeSet<String> {
    std::fs::read_dir("/proc/self/task")
        .expect("Failed to list the threads")
        .map(|entry| {
            entry
                .expect("Failed to read a thread entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

/// The scheduling policy of every thread of this process that did not exist
/// before the runtime loaded, read from `/proc/self/task/*/stat`, where the
/// policy is field 41. The test harness's own threads are excluded that way.
#[cfg(target_os = "linux")]
fn new_thread_policies(before: &std::collections::BTreeSet<String>) -> Vec<String> {
    let mut policies = Vec::new();
    for entry in std::fs::read_dir("/proc/self/task").expect("Failed to list the threads") {
        let entry = entry.expect("Failed to read a thread entry");
        if before.contains(entry.file_name().to_string_lossy().as_ref()) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            // The thread ended between the listing and the read.
            continue;
        };
        let after_name = &stat[stat.rfind(')').expect("stat without a name") + 1..];
        let fields: Vec<&str> = after_name.split_whitespace().collect();
        policies.push(fields[41 - 3].to_string());
    }
    policies
}

#[cfg(target_os = "linux")]
fn resident_bytes() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").expect("Failed to read statm");
    let resident_pages: u64 = statm
        .split_whitespace()
        .nth(1)
        .expect("statm without a resident field")
        .parse()
        .expect("statm resident field is not a number");
    let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    resident_pages * u64::try_from(page_bytes).expect("negative page size")
}

/// DEC-9 and DEC-11, measured in a child process so no other test's memory
/// or threads are counted. The child is `helper_measures_memory_and_threads`.
#[cfg(target_os = "linux")]
#[test]
fn memory_growth_and_runtime_threads_stay_within_the_budget() {
    let output = run_helper(
        "tests::helper_measures_memory_and_threads",
        "ANET_TEST_MEASURE_BUDGET",
    );
    let value = |name: &str| -> u64 {
        output
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{name}=")))
            .unwrap_or_else(|| panic!("the child did not report {name}: {output}"))
            .trim()
            .parse()
            .expect("the child reported a value that is not a number")
    };
    let growth = value("growth_bytes");
    let reserved = value("reserved_bytes");
    assert!(
        growth <= reserved,
        "resident memory grew by {growth} bytes, more than the {reserved} bytes reserved"
    );
    let other_threads = value("other_threads");
    let idle_threads = value("idle_threads");
    assert!(other_threads >= 1, "the runtime created no thread");
    assert_eq!(
        idle_threads, other_threads,
        "{idle_threads} of {other_threads} runtime threads run under SCHED_IDLE"
    );
}

/// Not a test of its own; see
/// `memory_growth_and_runtime_threads_stay_within_the_budget`.
#[cfg(target_os = "linux")]
#[test]
fn helper_measures_memory_and_threads() {
    if std::env::var("ANET_TEST_MEASURE_BUDGET").is_err() {
        return;
    }
    let resident_before = resident_bytes();
    let threads_before = thread_ids();
    let loaded = shared_runtime();
    let site = Site::new();
    let model = load_test_model(
        &site,
        ModelRole::new("quality-check").unwrap(),
        &loaded.budget,
    )
    .expect("Failed to load the test model");
    model
        .infer(&inputs([1.0; 4], [2.0; 4]))
        .expect("inference failed");
    let resident_after = resident_bytes();
    let policies = new_thread_policies(&threads_before);
    let idle_threads = policies
        .iter()
        .filter(|policy| *policy == SCHED_IDLE_POLICY)
        .count();
    println!(
        "growth_bytes={}",
        resident_after.saturating_sub(resident_before)
    );
    println!("reserved_bytes={}", loaded.budget.reserved_bytes());
    println!("other_threads={}", policies.len());
    println!("idle_threads={idle_threads}");
}

// --- Worker failures surface as errors ---

/// A model whose weights are shorter than its XML asks for is refused by
/// OpenVINO through the worker, and the reservation comes back.
#[test]
fn model_openvino_cannot_read_is_refused() {
    let site = Site::new();
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        |source| {
            std::fs::write(source.join("model.xml"), TEST_MODEL_XML).unwrap();
            std::fs::write(source.join("model.bin"), [0u8; 4]).unwrap();
        },
    );
    let budget = big_budget();
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        &budget,
    );
    assert!(
        matches!(
            result,
            Err(LoadDecisionModelError::Worker(WorkerSetupError::ReadModel(
                _
            )))
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}
