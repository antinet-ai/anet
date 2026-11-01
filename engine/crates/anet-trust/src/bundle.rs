use crate::digest::Sha256Digest;
use crate::manifest::{BundleKind, Manifest, ModelRole};
use std::path::{Path, PathBuf};

/// A bundle in the model store whose signatures, signer permissions and file
/// digests were all checked. Only the store can create one, so any code that
/// takes a `VerifiedBundle` cannot be handed an unchecked model.
///
/// It is deliberately not `Clone`: a model load consumes it, so one
/// verification can never be reused for a later load.
///
/// ```compile_fail
/// fn requires_clone<T: Clone>() {}
/// requires_clone::<anet_trust::VerifiedBundle>();
/// ```
#[derive(Debug)]
pub struct VerifiedBundle {
    digest: Sha256Digest,
    manifest: Manifest,
    signer: String,
    directory: PathBuf,
}

impl VerifiedBundle {
    pub(crate) fn new(
        digest: Sha256Digest,
        manifest: Manifest,
        signer: String,
        directory: PathBuf,
    ) -> Self {
        Self {
            digest,
            manifest,
            signer,
            directory,
        }
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    pub fn role(&self) -> ModelRole {
        self.manifest.role
    }

    pub fn kind(&self) -> BundleKind {
        self.manifest.kind
    }

    pub fn version(&self) -> u64 {
        self.manifest.version
    }

    pub fn base_bundle(&self) -> Option<Sha256Digest> {
        self.manifest.base_bundle
    }

    pub fn signer(&self) -> &str {
        &self.signer
    }

    pub fn entry_path(&self) -> PathBuf {
        self.directory.join(&self.manifest.entry)
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }
}
