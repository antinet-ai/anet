//! A store for the tests of one program, in which every small model is
//! signed and from which it is loaded as a site loads a model: verified, by
//! a program that may, with the load recorded.

use anet_explain::EngineBudget;
use anet_explain::errors::LoadModelError;
use anet_explain::llm::{ComputeDevice, Model, get_model};
use anet_test_support::{AccessFixture, delete_at_exit, private_directory, private_temp_dir};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, ModelRole, ModelStore, RolePatterns, SecurityLog, SecurityLogConfig, SignerKeyPair,
    SiteKey, TrustAnchor, TrustAnchors,
};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

const ENTRY: &str = "model.gguf";
/// Far more than any small model takes, so that no load is refused for
/// room.
const BUDGET_BYTES: u64 = 8 << 30;
/// The graphs of a small model are so short that more threads only wait for
/// each other.
const THREADS: NonZeroU32 = NonZeroU32::MIN;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("the small model could not be signed: {0}")]
    Sign(String),
    #[error("the store refused the small model: {0}")]
    Store(#[from] anet_trust::errors::StoreError),
    #[error("the small model was not loaded: {0}")]
    Load(#[from] LoadModelError),
}

/// The store, its signer and whoever may use it.
pub struct SignedModels {
    store: ModelStore,
    signer: SignerKeyPair,
    access: AccessFixture,
    budget: Arc<EngineBudget>,
    /// The version of the model that was imported last.
    last_version: Mutex<u64>,
    /// Deleted when the process ends, since tests hold the store in a
    /// `static`, which is never dropped.
    workspace: PathBuf,
}

impl SignedModels {
    /// A new store in a folder of its own, which goes with the process.
    ///
    /// # Panics
    ///
    /// Where the fixture cannot be made; a test has nothing to go on with
    /// then.
    pub fn create() -> Self {
        let workspace = delete_at_exit(private_temp_dir());
        let place = |name: &str| {
            let path = workspace.join(name);
            private_directory(&path);
            path
        };
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(place("log")))
            .expect("the security log is created");
        let access = AccessFixture::create(
            &place("access"),
            Arc::clone(&log),
            SiteKey::from_bytes([7; 32]),
        );
        let signer = SignerKeyPair::generate().expect("a signer's keys are generated");
        let anchor = TrustAnchor::new(
            "small-models",
            signer.public_keys().expect("the signer has public keys"),
            [BundleKind::Base],
            RolePatterns::every_role(),
        )
        .expect("the signer is an anchor");
        let store = ModelStore::new(
            place("store"),
            TrustAnchors::new(vec![anchor]).expect("one anchor is a set"),
            log,
            Arc::clone(&access.control),
        )
        .expect("the store is opened");
        Self {
            store,
            signer,
            budget: EngineBudget::new(BUDGET_BYTES, THREADS).expect("the budget is made"),
            access,
            last_version: Mutex::new(0),
            workspace,
        }
    }

    /// Signs the model file, imports it and loads it on `device`.
    pub fn load(&self, file: &Path, device: ComputeDevice) -> Result<Model, StoreError> {
        // Each model is a version of its own, since a store takes one
        // content for a signer's version, and only rising versions.
        let mut last_version = self
            .last_version
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *last_version += 1;
        let version = *last_version;
        let source = self.workspace.join(format!("source-{version}"));
        let failed = |action: &'static str, path: &Path| {
            let path = path.display().to_string();
            move |source| StoreError::Io {
                action,
                path,
                source,
            }
        };
        std::fs::create_dir(&source).map_err(failed("create", &source))?;
        std::fs::copy(file, source.join(ENTRY)).map_err(failed("copy", file))?;
        sign_bundle_directory(
            &source,
            &BundleSpec {
                role: ModelRole::explanation(),
                kind: BundleKind::Base,
                version,
                base_bundle: None,
                entry: ENTRY.to_string(),
            },
            &self.signer,
        )
        .map_err(|error| StoreError::Sign(error.to_string()))?;
        let digest = self.store.import(&self.access.engineer, &source)?;
        drop(last_version);
        std::fs::remove_dir_all(&source).map_err(failed("remove", &source))?;
        let bundle = self.store.verified_bundle(digest)?;
        Ok(get_model(
            &self.access.product,
            bundle,
            device,
            THREADS,
            &self.budget,
        )?)
    }

    /// A folder for files that go with the store.
    pub fn folder(&self) -> &Path {
        &self.workspace
    }
}
