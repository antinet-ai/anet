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

mod families;
mod npu_card;
mod trees;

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
    DeletedWithTheSite(anet_test_support::TempWorkspace),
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
    store_root: PathBuf,
    log_directory: PathBuf,
    store: ModelStore,
    access: anet_test_support::AccessFixture,
    signer: SignerKeyPair,
    next_source: AtomicU32,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    workspace: SiteWorkspace,
}

impl Site {
    fn new() -> Self {
        Self::in_workspace(SiteWorkspace::DeletedWithTheSite(
            anet_test_support::private_temp_dir().into(),
        ))
    }

    fn for_the_whole_process() -> Self {
        Self::in_workspace(SiteWorkspace::DeletedAtExit(
            anet_test_support::delete_at_exit(anet_test_support::private_temp_dir()),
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
            anet_trust::RolePatterns::every_role(),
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
    let packaged = crate::write_runtime_bundle(
        openvino,
        platform,
        crate::DeviceSet::CPU_ONLY,
        &packaged_dir,
    )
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

/// The most threads that both the physical cores (specs/0194, OCS-5) and
/// the budget (OCS-1) allow.
fn test_thread_count() -> NonZeroU32 {
    let cores = anet_host::cores_of_this_process().expect("Failed to read the cores");
    anet_host::cpu_inference_thread_cap()
        .expect("Failed to read the physical cores")
        .min(anet_host::most_threads_of(cores))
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
        &[],
        crate::Device::Cpu,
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
    assert!(
        matches!(DecisionRuntime::attempt(), crate::RuntimeAttempt::Loaded { digest, .. } if digest == loaded.digest),
        "the attempt was not recorded as loaded"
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
    assert!(matches!(
        DecisionRuntime::attempt(),
        crate::RuntimeAttempt::Failed { digest: failed } if failed == digest
    ));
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
        matches!(same, Err(LoadRuntimeError::AlreadyLoaded { digest }) if digest == loaded.digest),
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
        matches!(result, Err(LoadRuntimeError::AlreadyLoaded { digest }) if digest == loaded.digest),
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
        &[],
        crate::Device::Cpu,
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
        &[],
        crate::Device::Cpu,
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
    // The store marks its files read-only on Windows, which blocks the write.
    #[cfg(windows)]
    {
        let mut permissions = std::fs::metadata(&weights_path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        std::fs::set_permissions(&weights_path, permissions).unwrap();
    }
    std::fs::write(&weights_path, corrupted).expect("Failed to corrupt the stored weights");
    let result = site.store.verified_bundle(digest);
    assert!(result.is_err(), "a corrupted bundle verified");
}

// --- DEC-8, OCS-6: model reservations and threads ---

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
        &[],
        crate::Device::Cpu,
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
        &[],
        crate::Device::Cpu,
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
        &[],
        crate::Device::Cpu,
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

/// specs/0194, OCS-5 and OCS-6: a CPU request above what the physical cores
/// allow is refused naming the counts, and the callers' limit is the smaller
/// of the budget's and that cap.
#[test]
fn threads_above_the_physical_cores_are_refused() {
    use crate::model::check_physical_cores;
    let six = NonZeroU32::new(6).unwrap();
    assert!(check_physical_cores(NonZeroU32::new(5).unwrap(), six).is_ok());
    assert!(matches!(
        check_physical_cores(NonZeroU32::new(11).unwrap(), six),
        Err(LoadDecisionModelError::ThreadsAbovePhysicalCores {
            requested: 11,
            cap: 5,
            physical: 6
        })
    ));
    for physical in [1, 2] {
        let physical = NonZeroU32::new(physical).unwrap();
        assert!(check_physical_cores(NonZeroU32::MIN, physical).is_ok());
        assert!(matches!(
            check_physical_cores(NonZeroU32::new(2).unwrap(), physical),
            Err(LoadDecisionModelError::ThreadsAbovePhysicalCores {
                requested: 2,
                cap: 1,
                ..
            })
        ));
    }

    let cap = anet_host::cpu_inference_thread_cap().unwrap();
    let logical = anet_host::cores_of_this_process().unwrap();
    let budget = EngineBudget::new(16 << 30, anet_host::most_threads_of(logical)).unwrap();
    assert_eq!(
        crate::cpu_thread_limit(&budget).unwrap(),
        cap.min(budget.threads())
    );
    let small = EngineBudget::new(16 << 30, NonZeroU32::MIN).unwrap();
    assert_eq!(crate::cpu_thread_limit(&small).unwrap(), NonZeroU32::MIN);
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
        &[],
        crate::Device::Cpu,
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
        &[],
        crate::Device::Cpu,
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
    assert!(matches!(
        DecisionRuntime::attempt(),
        crate::RuntimeAttempt::Failed { digest: failed } if failed == digest
    ));
    println!("runtime_refused=security_log");
}

/// Runs one helper test of this binary in a child process with `variable`
/// set and returns its stdout.
fn run_helper(test_name: &str, variable: &str) -> String {
    run_helper_in(
        test_name,
        variable,
        &std::env::current_dir().expect("Failed to read the working directory"),
    )
}

/// Runs a helper test in a child process with the given working directory.
fn run_helper_in(test_name: &str, variable: &str, working_directory: &Path) -> String {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env(variable, "1")
        .current_dir(working_directory)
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
    // With one test thread the harness leaves the test's name on this line.
    println!();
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
        &[],
        crate::Device::Cpu,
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

// --- specs/0024: ONNX entries, the guard, the single-file floor and declared shapes ---

const ADD_ABC_ONNX: &[u8] = include_bytes!("../tests/fixtures/onnx/add_abc.onnx");
const EXTERNAL_DATA_ONNX: &[u8] = include_bytes!("../tests/fixtures/onnx/external_data.onnx");
const EXTERNAL_TENSOR_DATA: &[u8] = include_bytes!("../tests/fixtures/onnx/data/tensor.data");
const MORE_FIELDS_ONNX: &[u8] = include_bytes!("../tests/fixtures/onnx/more_fields.onnx");
const NO_GRAPH_ONNX: &[u8] = include_bytes!("../tests/fixtures/onnx/no_graph_field.onnx");

fn onnx_spec(role: &str) -> BundleSpec {
    spec(ModelRole::new(role).unwrap(), 1, "model.onnx")
}

fn load_onnx(
    site: &Site,
    role: &str,
    bytes: &'static [u8],
    allowance: u64,
    shapes: &[crate::InputShape],
    budget: &Arc<EngineBudget>,
) -> Result<DecisionModel, LoadDecisionModelError> {
    let digest = site.import(&onnx_spec(role), |source| {
        std::fs::write(source.join("model.onnx"), bytes).unwrap();
    });
    DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        allowance,
        shapes,
        crate::Device::Cpu,
        budget,
    )
}

/// Every record line of the site's security log, for the field checks of
/// FMT-8.
fn security_log_lines(site: &Site) -> Vec<String> {
    let mut lines = Vec::new();
    for entry in std::fs::read_dir(&site.log_directory).expect("Failed to list the log") {
        let path = entry.expect("Failed to read a log entry").path();
        // The lock file holds no records, and Windows refuses to read the
        // byte range the open log keeps locked.
        let is_lock = path
            .extension()
            .is_some_and(|extension| extension == "lock");
        if path.is_file() && !is_lock {
            let text = std::fs::read_to_string(&path).expect("Failed to read a log file");
            lines.extend(text.lines().map(str::to_string));
        }
    }
    lines
}

fn scalar(name: &str, value: f32) -> NamedTensor {
    NamedTensor {
        name: name.to_string(),
        shape: vec![1],
        value: TensorValue::F32(vec![value]),
    }
}

/// FMT-1, FMT-8: a single-file entry loads through the verified bundle with
/// no weights tensor, answers, and is logged with its format and header.
#[test]
fn onnx_model_loads_and_adds_its_inputs() {
    let site = Site::new();
    let budget = big_budget();
    let model = load_onnx(
        &site,
        "quality-check",
        ADD_ABC_ONNX,
        TEST_ALLOWANCE,
        &[],
        &budget,
    )
    .expect("Failed to load the ONNX test model");
    assert_eq!(model.format(), crate::EntryFormat::Onnx);
    let header = model
        .onnx_header()
        .expect("an ONNX model carries its header");
    assert!(header.ir_version.is_some(), "{header:?}");
    let input_names: Vec<&str> = model
        .inputs()
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    assert_eq!(input_names, ["A", "B", "C"]);
    assert!(
        model
            .inputs()
            .iter()
            .all(|port| port.kind == ElementKind::F32 && port.shape == [1]),
        "{:?}",
        model.inputs()
    );
    assert_eq!(model.outputs().len(), 1);
    assert_eq!(model.outputs()[0].name, "Y");
    let outputs = model
        .infer(&[scalar("A", 1.0), scalar("B", 2.0), scalar("C", 3.0)])
        .expect("Failed to infer");
    assert_eq!(outputs[0].value, TensorValue::F32(vec![6.0]));

    let lines = security_log_lines(&site);
    let loaded = lines
        .iter()
        .find(|line| {
            line.contains("\"event\":\"model_loaded\"") && line.contains("\"format\":\"onnx\"")
        })
        .unwrap_or_else(|| panic!("no ONNX load in the log: {lines:?}"));
    assert!(loaded.contains("\"ir_version\":\""), "{loaded}");
    assert!(loaded.contains("\"opset\":\""), "{loaded}");
}

/// FMT-2: an entry of neither format is refused before OpenVINO sees it,
/// with nothing reserved.
#[test]
fn entry_of_another_format_is_refused() {
    let site = Site::new();
    let digest = site.import(
        &spec(ModelRole::new("quality-check").unwrap(), 1, "model.bin"),
        |source| {
            std::fs::write(source.join("model.bin"), test_weights_bytes()).unwrap();
        },
    );
    let budget = big_budget();
    let result = DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        &[],
        crate::Device::Cpu,
        &budget,
    );
    assert!(
        matches!(&result, Err(LoadDecisionModelError::EntryFormatNotSupported { entry }) if entry == "model.bin"),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

/// FMT-3: a file naming external data is refused by the guard, logged as a
/// refusal with its format, and the reservation comes back.
#[test]
fn onnx_naming_external_data_is_refused_by_the_guard() {
    let site = Site::new();
    let budget = big_budget();
    let result = load_onnx(
        &site,
        "quality-check",
        EXTERNAL_DATA_ONNX,
        TEST_ALLOWANCE,
        &[],
        &budget,
    );
    assert!(
        matches!(
            &result,
            Err(LoadDecisionModelError::Guard(anet_onnx::OnnxError::ExternalData { location: Some(location) }))
                if location == "data/tensor.data"
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
    let lines = security_log_lines(&site);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("\"event\":\"model_load_refused\"")
                && line.contains("\"format\":\"onnx\"")
                && line.contains("data/tensor.data")),
        "{lines:?}"
    );
}

/// The measurement of specs/0024 Context, kept as a test so the guard's
/// reason stays on record: given bytes, the reader resolves an external
/// data location against the process's working directory and reads the
/// file there, which is why the guard runs first (FMT-3). The read runs in
/// a child whose working directory is a private temporary directory with
/// the data file planted in it.
#[test]
fn reader_resolves_external_data_against_the_working_directory() {
    let planted = anet_test_support::private_temp_dir();
    std::fs::create_dir(planted.path().join("data")).expect("Failed to plant the data directory");
    std::fs::write(
        planted.path().join("data/tensor.data"),
        EXTERNAL_TENSOR_DATA,
    )
    .expect("Failed to plant the external data");
    let output = run_helper_in(
        "tests::helper_reader_reads_external_data_from_the_working_directory",
        "ANET_TEST_EXTERNAL_DATA",
        planted.path(),
    );
    assert!(
        output.contains("external_data_from_working_directory=read"),
        "the child did not report the read: {output}"
    );
}

#[test]
fn helper_reader_reads_external_data_from_the_working_directory() {
    if std::env::var("ANET_TEST_EXTERNAL_DATA").is_err() {
        return;
    }
    let loaded = shared_runtime();
    let core = crate::openvino::Core::with_registry(loaded.runtime.registry_path())
        .expect("Failed to create a core");
    let planted = std::env::current_dir()
        .expect("Failed to read the working directory")
        .join("data/tensor.data");
    assert!(planted.is_file(), "{} was not planted", planted.display());
    let with_file = core.read_model_from_memory(EXTERNAL_DATA_ONNX, None);
    assert!(
        with_file.is_ok(),
        "the reader no longer reads external data from the working directory; the guard is still right, but update the spec's Context: {with_file:?}",
        with_file = with_file.err()
    );
    std::fs::remove_file(&planted).expect("Failed to remove the planted file");
    let without_file = core.read_model_from_memory(EXTERNAL_DATA_ONNX, None);
    assert!(
        without_file.is_err(),
        "the reader accepted external data with no file to read"
    );
    println!("external_data_from_working_directory=read");
}

/// `more_fields.onnx` with its one node's operator (`Cosh`) renamed to one
/// no opset defines: well-formed, so the guard passes it, and unreadable
/// for OpenVINO.
fn unknown_operator_onnx() -> &'static [u8] {
    static BYTES: LazyLock<Vec<u8>> = LazyLock::new(|| {
        let op_type_tag: &[u8] = b"\x22\x04Cosh";
        let at = MORE_FIELDS_ONNX
            .windows(op_type_tag.len())
            .position(|window| window == op_type_tag)
            .expect("the fixture names its operator");
        let mut bytes = MORE_FIELDS_ONNX.to_vec();
        bytes[at + 2..at + 6].copy_from_slice(b"Nope");
        bytes
    });
    &BYTES
}

/// FMT-5: a well-formed file the guard passes but the reader cannot turn
/// into a model is refused through the worker, and the reservation comes
/// back.
#[test]
fn onnx_the_reader_cannot_read_is_refused() {
    assert!(
        anet_onnx::inspect(unknown_operator_onnx()).is_ok(),
        "the guard refused the file the reader is meant to refuse"
    );
    let site = Site::new();
    let budget = big_budget();
    let result = load_onnx(
        &site,
        "quality-check",
        unknown_operator_onnx(),
        TEST_ALLOWANCE,
        &[],
        &budget,
    );
    assert!(
        matches!(
            &result,
            Err(LoadDecisionModelError::Worker(WorkerSetupError::ReadModel(
                _
            )))
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

/// FMT-3: bytes that are not an ONNX message are refused by the guard.
#[test]
fn onnx_without_a_graph_is_refused_by_the_guard() {
    let site = Site::new();
    let budget = big_budget();
    let result = load_onnx(
        &site,
        "quality-check",
        NO_GRAPH_ONNX,
        TEST_ALLOWANCE,
        &[],
        &budget,
    );
    assert!(
        matches!(&result, Err(LoadDecisionModelError::Guard(_))),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
}

/// FMT-6: a single-file entry's floor is three times its size.
#[test]
fn allowance_below_three_times_a_single_file_entry_is_refused() {
    let site = Site::new();
    let budget = big_budget();
    let floor = 3 * ADD_ABC_ONNX.len() as u64;
    let result = load_onnx(
        &site,
        "quality-check",
        ADD_ABC_ONNX,
        floor - 1,
        &[],
        &budget,
    );
    assert!(
        matches!(
            &result,
            Err(LoadDecisionModelError::AllowanceBelowFloor { allowance, floor: reported })
                if *allowance == floor - 1 && *reported == floor
        ),
        "{result:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);
    let second_site = Site::new();
    let at_the_floor = load_onnx(
        &second_site,
        "quality-check",
        ADD_ABC_ONNX,
        floor,
        &[],
        &budget,
    );
    // At the floor the floor rule passes; the load then succeeds or the
    // worker refuses a measured growth above 492 bytes, which depends on
    // what the allocator already holds in this process (SEN-15).
    assert!(
        !matches!(
            &at_the_floor,
            Err(LoadDecisionModelError::AllowanceBelowFloor { .. })
        ),
        "{at_the_floor:?}"
    );
    drop(at_the_floor);
    assert_eq!(budget.reserved_bytes(), 0);
}

/// The IR test model with both parameters' batch dimension left dynamic.
fn dynamic_test_model_xml() -> String {
    let static_parameter = r#"<data shape="1,4" element_type="f32"/>
			<output>
				<port id="0" precision="FP32" names="left">
					<dim>1</dim>"#;
    let dynamic_parameter = r#"<data shape="?,4" element_type="f32"/>
			<output>
				<port id="0" precision="FP32" names="left">
					<dim>-1</dim>"#;
    assert!(TEST_MODEL_XML.contains(static_parameter));
    TEST_MODEL_XML
        .replace(static_parameter, dynamic_parameter)
        .replace(
            &static_parameter.replace("left", "right"),
            &dynamic_parameter.replace("left", "right"),
        )
}

fn write_dynamic_decision_source(source: &Path) {
    std::fs::write(source.join("model.xml"), dynamic_test_model_xml()).unwrap();
    std::fs::write(source.join("model.bin"), test_weights_bytes()).unwrap();
}

fn load_dynamic_test_model(
    site: &Site,
    shapes: &[crate::InputShape],
    budget: &Arc<EngineBudget>,
) -> Result<DecisionModel, LoadDecisionModelError> {
    let digest = site.import(
        &decision_spec(ModelRole::new("quality-check").unwrap()),
        write_dynamic_decision_source,
    );
    DecisionModel::load(
        &site.access.product,
        &shared_runtime().runtime,
        site.verified(digest),
        test_thread_count(),
        TEST_ALLOWANCE,
        shapes,
        crate::Device::Cpu,
        budget,
    )
}

fn declared(name: &str, shape: &[usize]) -> crate::InputShape {
    crate::InputShape {
        name: name.to_string(),
        shape: shape.to_vec(),
    }
}

/// FMT-7: a model with a dynamic dimension is refused naming the port,
/// loads once its inputs are declared, and a declared name that is not an
/// input is refused naming it.
#[test]
fn dynamic_ports_are_refused_unless_their_shapes_are_declared() {
    let budget = big_budget();
    let undeclared = load_dynamic_test_model(&Site::new(), &[], &budget);
    assert!(
        matches!(
            &undeclared,
            Err(LoadDecisionModelError::Worker(WorkerSetupError::DynamicShape { name })) if name == "left"
        ),
        "{undeclared:?}"
    );
    assert_eq!(budget.reserved_bytes(), 0);

    let half_declared =
        load_dynamic_test_model(&Site::new(), &[declared("left", &[1, 4])], &budget);
    assert!(
        matches!(
            &half_declared,
            Err(LoadDecisionModelError::Worker(WorkerSetupError::DynamicShape { name })) if name == "right"
        ),
        "{half_declared:?}"
    );

    let unknown = load_dynamic_test_model(
        &Site::new(),
        &[
            declared("left", &[1, 4]),
            declared("right", &[1, 4]),
            declared("nope", &[1, 4]),
        ],
        &budget,
    );
    assert!(
        matches!(
            &unknown,
            Err(LoadDecisionModelError::Worker(WorkerSetupError::DeclaredShapeRefused { name, .. })) if name == "nope"
        ),
        "{unknown:?}"
    );

    let model = load_dynamic_test_model(
        &Site::new(),
        &[declared("left", &[1, 4]), declared("right", &[1, 4])],
        &budget,
    )
    .expect("Failed to load the model with its shapes declared");
    assert!(
        model.inputs().iter().all(|port| port.shape == [1, 4]),
        "{:?}",
        model.inputs()
    );
    assert_eq!(model.outputs()[0].shape, [1, 4]);
    let outputs = model
        .infer(&inputs([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]))
        .expect("Failed to infer on the reshaped model");
    assert_eq!(
        outputs[0].value,
        TensorValue::F32(vec![2.0, 6.0, 12.0, 20.0])
    );
}

/// FMT-10: after an ONNX load the lazily loaded ONNX frontend is among the
/// runtime images, and the image check still passes.
#[test]
fn onnx_frontend_image_comes_from_the_bundle() {
    let loaded = shared_runtime();
    let site = Site::new();
    let model = load_onnx(
        &site,
        "quality-check",
        ADD_ABC_ONNX,
        TEST_ALLOWANCE,
        &[],
        &big_budget(),
    )
    .expect("Failed to load the ONNX test model");
    loaded
        .runtime
        .check_images()
        .expect("a runtime image comes from outside the bundle");
    let images = loaded_image_paths();
    let frontend = images
        .iter()
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("openvino_onnx_frontend"))
        })
        .unwrap_or_else(|| panic!("the ONNX frontend is not loaded: {images:?}"));
    let directory = loaded.runtime.directory().canonicalize().unwrap();
    assert!(
        frontend.canonicalize().unwrap().starts_with(&directory),
        "{} is outside {}",
        frontend.display(),
        directory.display()
    );
    drop(model);
}

#[cfg(target_os = "macos")]
fn loaded_image_paths() -> Vec<PathBuf> {
    unsafe extern "C" {
        fn _dyld_image_count() -> u32;
        fn _dyld_get_image_name(image_index: u32) -> *const std::ffi::c_char;
    }
    (0..unsafe { _dyld_image_count() })
        .filter_map(|index| {
            let name = unsafe { _dyld_get_image_name(index) };
            if name.is_null() {
                return None;
            }
            Some(PathBuf::from(
                unsafe { std::ffi::CStr::from_ptr(name) }
                    .to_string_lossy()
                    .into_owned(),
            ))
        })
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn loaded_image_paths() -> Vec<PathBuf> {
    std::fs::read_to_string("/proc/self/maps")
        .expect("Failed to read the process's maps")
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| path.starts_with('/'))
        .map(PathBuf::from)
        .collect()
}

#[cfg(windows)]
fn loaded_image_paths() -> Vec<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::ProcessStatus::{
        K32EnumProcessModules, K32GetModuleFileNameExW,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 1024];
    let mut needed_bytes = 0u32;
    let listed = unsafe {
        K32EnumProcessModules(
            process,
            modules.as_mut_ptr(),
            (modules.len() * std::mem::size_of::<HMODULE>()) as u32,
            &mut needed_bytes,
        )
    };
    assert_ne!(listed, 0, "{}", std::io::Error::last_os_error());
    let count = needed_bytes as usize / std::mem::size_of::<HMODULE>();
    assert!(
        count <= modules.len(),
        "more than {} modules",
        modules.len()
    );
    modules.truncate(count);
    modules
        .into_iter()
        .map(|module| {
            let mut buffer = vec![0u16; 32_768];
            let length = unsafe {
                K32GetModuleFileNameExW(process, module, buffer.as_mut_ptr(), buffer.len() as u32)
            };
            assert_ne!(length, 0, "{}", std::io::Error::last_os_error());
            buffer.truncate(length as usize);
            PathBuf::from(std::ffi::OsString::from_wide(&buffer))
        })
        .collect()
}

// --- specs/0025: the device a model compiles for ---

/// DEV-2, DEV-4: a device the runtime does not find is refused naming it
/// and the ones available, before the model is read, with nothing kept
/// reserved and the refusal logged with its device.
#[test]
fn a_device_the_runtime_does_not_have_is_refused_naming_the_available_ones() {
    let budget = big_budget();
    for device in [crate::Device::Gpu, crate::Device::Npu] {
        let site = Site::new();
        let digest = site.import(
            &decision_spec(ModelRole::new("quality-check").unwrap()),
            write_decision_source,
        );
        let result = DecisionModel::load(
            &site.access.product,
            &shared_runtime().runtime,
            site.verified(digest),
            test_thread_count(),
            TEST_ALLOWANCE,
            &[],
            device,
            &budget,
        );
        assert!(
            matches!(
                &result,
                Err(LoadDecisionModelError::Worker(WorkerSetupError::DeviceNotAvailable {
                    device: refused,
                    available,
                })) if *refused == device && available.iter().any(|name| name == "CPU")
                    && !device.is_among(available)
            ),
            "{result:?}"
        );
        assert_eq!(budget.reserved_bytes(), 0);
        let lines = security_log_lines(&site);
        assert!(
            lines
                .iter()
                .any(|line| line.contains("\"event\":\"model_load_refused\"")
                    && line.contains(&format!("\"device\":\"{}\"", device.as_str()))),
            "{lines:?}"
        );
    }
}

/// DEV-2: a machine with two GPUs lists `GPU.0` and `GPU.1` and no bare
/// `GPU` (read on the Windows box, which has an Intel UHD and an NVIDIA GPU), and the
/// device is still found there; a name that only starts the same is not.
#[test]
fn numbered_devices_count_as_the_device() {
    let listed = |names: &[&str]| {
        names
            .iter()
            .map(|name| name.to_string())
            .collect::<Vec<_>>()
    };
    let two_gpus = listed(&["CPU", "GPU.0", "GPU.1"]);
    assert!(crate::Device::Gpu.is_among(&two_gpus));
    assert!(crate::Device::Cpu.is_among(&two_gpus));
    assert!(!crate::Device::Npu.is_among(&two_gpus));
    assert!(crate::Device::Gpu.is_among(&listed(&["CPU", "GPU"])));
    for not_a_gpu in [
        &["CPU", "GPU."][..],
        &["CPU", "GPUX"],
        &["CPU", "GPU.a"],
        &["CPU", "HETERO"],
    ] {
        assert!(
            !crate::Device::Gpu.is_among(&listed(not_a_gpu)),
            "{not_a_gpu:?}"
        );
    }
}

/// DEV-3, DEV-4: a CPU load reports its device and the f32 precision in
/// the model and in the log.
#[test]
fn a_cpu_load_reports_its_device_and_precision() {
    let site = Site::new();
    let model = load_test_model(
        &site,
        ModelRole::new("quality-check").unwrap(),
        &big_budget(),
    )
    .expect("Failed to load the test model");
    assert_eq!(model.device(), crate::Device::Cpu);
    assert_eq!(model.precision(), "f32");
    let lines = security_log_lines(&site);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("\"event\":\"model_loaded\"")
                && line.contains("\"device\":\"cpu\"")
                && line.contains("\"precision\":\"f32\"")),
        "{lines:?}"
    );
}
