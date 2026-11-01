use crate::digest::Sha256Digest;
use crate::errors::ManifestError;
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
    files: Vec<VerifiedFile>,
    entry_index: usize,
}

#[derive(Debug)]
pub(crate) struct VerifiedFile {
    name: String,
    path: PathBuf,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    _sealed_copy: std::fs::File,
}

impl VerifiedFile {
    /// An in-memory copy that was sealed against every change before it
    /// was hashed, so the bytes the loader reads are the bytes that were
    /// checked, whatever happens to the stored file afterwards. The path
    /// reaches it through /proc/self/fd, so the copy is held open for as
    /// long as the path is handed out.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn sealed_copy(name: String, sealed_copy: std::fs::File) -> Self {
        use std::os::fd::AsRawFd;
        Self {
            name,
            path: PathBuf::from(format!("/proc/self/fd/{}", sealed_copy.as_raw_fd())),
            _sealed_copy: sealed_copy,
        }
    }

    /// Only Linux can seal a file, so elsewhere the loader reopens the
    /// stored file, and only the store directory being private to the
    /// engine's account keeps it unchanged between verification and load.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub(crate) fn stored_file(name: String, path: PathBuf) -> Self {
        Self { name, path }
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
        files: Vec<VerifiedFile>,
    ) -> Result<Self, ManifestError> {
        let entry_index = files
            .iter()
            .position(|file| file.name == manifest.entry)
            .ok_or_else(|| ManifestError::EntryNotListed(manifest.entry.clone()))?;
        Ok(Self {
            digest,
            manifest,
            signer,
            files,
            entry_index,
        })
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
        self.files[self.entry_index].path()
    }

    /// Every listed file is protected the same way as the entry, so a loader
    /// that needs more than the entry must take each path from here, never
    /// from the store directory.
    pub fn file_path(&self, name: &str) -> Option<&Path> {
        self.files
            .iter()
            .find(|file| file.name == name)
            .map(VerifiedFile::path)
    }

    /// Whether the files are sealed in-memory copies. The kernel cannot
    /// reclaim their memory, and it stays in use for as long as any part of
    /// a copy is open or mapped, so a loader should not keep them mapped
    /// when it does not need to.
    pub fn is_sealed_in_memory(&self) -> bool {
        cfg!(any(target_os = "linux", target_os = "android"))
    }
}
