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
    entry_file: VerifiedEntryFile,
}

#[derive(Debug)]
pub(crate) struct VerifiedEntryFile {
    path: PathBuf,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    _sealed_copy: std::fs::File,
}

impl VerifiedEntryFile {
    /// An in-memory copy that was sealed against every change before it
    /// was hashed, so the bytes the loader reads are the bytes that were
    /// checked, whatever happens to the stored file afterwards. The path
    /// reaches it through /proc/self/fd, so the copy is held open for as
    /// long as the path is handed out.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn sealed_copy(sealed_copy: std::fs::File) -> Self {
        use std::os::fd::AsRawFd;
        Self {
            path: PathBuf::from(format!("/proc/self/fd/{}", sealed_copy.as_raw_fd())),
            _sealed_copy: sealed_copy,
        }
    }

    /// Only Linux can seal a file, so elsewhere the loader reopens the
    /// stored file, and only the store directory being private to the
    /// engine's account keeps it unchanged between verification and load.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub(crate) fn stored_file(path: PathBuf) -> Self {
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl VerifiedBundle {
    pub(crate) fn new(
        digest: Sha256Digest,
        manifest: Manifest,
        signer: String,
        entry_file: VerifiedEntryFile,
    ) -> Self {
        Self {
            digest,
            manifest,
            signer,
            entry_file,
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

    /// Borrowed from the bundle because on Linux it names an open in-memory
    /// file, and once the bundle is dropped the same path can name another
    /// file. The loader must open it while the bundle is alive.
    pub fn entry_path(&self) -> &Path {
        self.entry_file.path()
    }
}
