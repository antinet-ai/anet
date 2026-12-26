use crate::access::AccessControl;
use crate::digest::Sha256Digest;
use crate::errors::{ManifestError, StoreError};
use crate::manifest::{BundleKind, FileEntry, Manifest, ModelRole};
use crate::security_log::SecurityLog;
use crate::store::{DRAFTER_FILE_NAME, check_file_contents, io_error};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    /// The drafter's file, apart from the others because it is loaded after
    /// they are let go (specs/0174, DRM-23).
    drafter: Option<VerifiedDrafter>,
    entry_index: usize,
    /// Indices into `files` of the model's weight files in order: the
    /// entry alone, or every part of a split model (specs/0154).
    part_indices: Vec<usize>,
    security_log: Arc<SecurityLog>,
    access: Arc<AccessControl>,
}

/// The drafter's file of a bundle, protected as the bundle's other files
/// are for as long as this value lives.
#[derive(Debug)]
pub struct VerifiedDrafter {
    file: VerifiedFile,
    digest: Sha256Digest,
    bytes: u64,
}

impl VerifiedDrafter {
    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// The size of the file.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Valid only while `self` is alive, as a bundle's entry path is.
    pub fn path(&self) -> &Path {
        self.file.path()
    }

    /// The handle the file was verified through, which the loader must read
    /// it through (specs/0002, WIN-10).
    #[cfg(windows)]
    pub fn handle(&self) -> &std::fs::File {
        self.file.handle()
    }

    /// The file in the chunk-verified form, where it was verified in that
    /// form.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn chunks(&self) -> Option<&crate::verified_chunks::VerifiedChunks> {
        self.file.chunks()
    }

    pub fn is_sealed_in_memory(&self) -> bool {
        self.file.is_sealed_copy()
    }
}

#[derive(Debug)]
pub(crate) struct VerifiedFile {
    name: String,
    path: PathBuf,
    guard: FileGuard,
}

/// What keeps the verified bytes reachable after verification, which differs
/// by platform and by the kind of bundle (specs/0002 and specs/0005).
#[derive(Debug)]
enum FileGuard {
    /// An in-memory copy that was sealed against every change before it
    /// was hashed, so the bytes the loader reads are the bytes that were
    /// checked, whatever happens to the stored file afterwards. The path
    /// reaches it through /proc/self/fd, so the copy is held open for as
    /// long as the path is handed out.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    SealedCopy(std::fs::File),
    /// The stored file, hashed through this descriptor and kept open. Used
    /// for runtime bundles, whose libraries the dynamic loader must find in
    /// a real directory; the descriptor's device and inode let the loader's
    /// mappings be checked against the file that was hashed.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    StoredDescriptor(std::fs::File),
    /// The stored file, open read-only, with the digest of every chunk
    /// recorded in the pass that checked its signed digest; a loader reads
    /// it only through `VerifiedChunks`, which serves no byte of a chunk
    /// that changed (specs/0137, CVL-1, CVL-2).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    ChunkVerified(crate::verified_chunks::VerifiedChunks),
    /// The stored file, hashed through a handle that lets nobody else write,
    /// delete or rename it, or rename any directory above it. The loader
    /// must read through the handle, because a second open by path could
    /// be redirected by a junction (specs/0002).
    #[cfg(windows)]
    PinnedFile(std::fs::File),
    /// Only Linux can seal a file and only Windows can pin one, so elsewhere
    /// the loader reopens the stored file, and only the store directory
    /// being private to the engine's account keeps it unchanged between
    /// verification and load.
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    StoredPath,
}

impl VerifiedFile {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn sealed_copy(name: String, sealed_copy: std::fs::File) -> Self {
        use std::os::fd::AsRawFd;
        Self {
            name,
            path: PathBuf::from(format!("/proc/self/fd/{}", sealed_copy.as_raw_fd())),
            guard: FileGuard::SealedCopy(sealed_copy),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn stored_descriptor(
        name: String,
        path: PathBuf,
        stored_file: std::fs::File,
    ) -> Self {
        Self {
            name,
            path,
            guard: FileGuard::StoredDescriptor(stored_file),
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn chunk_verified(
        name: String,
        path: PathBuf,
        chunks: crate::verified_chunks::VerifiedChunks,
    ) -> Self {
        Self {
            name,
            path,
            guard: FileGuard::ChunkVerified(chunks),
        }
    }

    #[cfg(windows)]
    pub(crate) fn pinned_file(name: String, path: PathBuf, pinned_file: std::fs::File) -> Self {
        Self {
            name,
            path,
            guard: FileGuard::PinnedFile(pinned_file),
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    pub(crate) fn stored_file(name: String, path: PathBuf) -> Self {
        Self {
            name,
            path,
            guard: FileGuard::StoredPath,
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn is_sealed_copy(&self) -> bool {
        match self.guard {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            FileGuard::SealedCopy(_) => true,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            FileGuard::StoredDescriptor(_) => false,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            FileGuard::ChunkVerified(_) => false,
            #[cfg(windows)]
            FileGuard::PinnedFile(_) => false,
            #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
            FileGuard::StoredPath => false,
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn chunks(&self) -> Option<&crate::verified_chunks::VerifiedChunks> {
        match &self.guard {
            FileGuard::ChunkVerified(chunks) => Some(chunks),
            _ => None,
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android", windows))]
    fn handle(&self) -> &std::fs::File {
        match &self.guard {
            #[cfg(any(target_os = "linux", target_os = "android"))]
            FileGuard::SealedCopy(file) | FileGuard::StoredDescriptor(file) => file,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            FileGuard::ChunkVerified(chunks) => chunks.file(),
            #[cfg(windows)]
            FileGuard::PinnedFile(file) => file,
        }
    }

    /// The whole file, read through the guard where there is one and hashed
    /// as it is read, so the bytes returned are the bytes the manifest
    /// signs even where the stored file could have changed since
    /// verification.
    fn read_checked(&self, expected: &FileEntry) -> Result<Vec<u8>, StoreError> {
        #[cfg(any(target_os = "linux", target_os = "android", windows))]
        let reader = PositionalReader {
            file: self.handle(),
            offset: 0,
        };
        #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
        let reader = std::fs::File::open(&self.path).map_err(io_error("open", &self.path))?;
        read_checked(reader, expected).map_err(io_error("read", &self.path))?
    }
}

/// Reads up to one byte more than the manifest states, hashing on the way,
/// then checks the size and the digest.
fn read_checked(
    reader: impl Read,
    expected: &FileEntry,
) -> std::io::Result<Result<Vec<u8>, StoreError>> {
    let mut reader = reader;
    let mut bytes = Vec::with_capacity(usize::try_from(expected.size).unwrap_or(0));
    let (digest, byte_count) =
        crate::digest::copy_and_hash(&mut reader, &mut bytes, expected.size + 1)?;
    Ok(check_file_contents(expected, digest, byte_count).map(|()| bytes))
}

/// Reads a file through its handle from a fixed offset without moving the
/// handle's own position, so a guard that is read more than once always
/// starts at the beginning.
#[cfg(any(target_os = "linux", target_os = "android", windows))]
struct PositionalReader<'file> {
    file: &'file std::fs::File,
    offset: u64,
}

#[cfg(any(target_os = "linux", target_os = "android", windows))]
impl Read for PositionalReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(unix)]
        let count = std::os::unix::fs::FileExt::read_at(self.file, buffer, self.offset)?;
        #[cfg(windows)]
        let count = std::os::windows::fs::FileExt::seek_read(self.file, buffer, self.offset)?;
        self.offset += count as u64;
        Ok(count)
    }
}

impl VerifiedBundle {
    pub(crate) fn new(
        digest: Sha256Digest,
        manifest: Manifest,
        signer: String,
        files: Vec<VerifiedFile>,
        security_log: Arc<SecurityLog>,
        access: Arc<AccessControl>,
    ) -> Result<Self, ManifestError> {
        let mut files = files;
        let listed_drafter = manifest
            .files
            .iter()
            .find(|file| file.name == DRAFTER_FILE_NAME && file.name != manifest.entry);
        let drafter_index = files.iter().position(|file| file.name == DRAFTER_FILE_NAME);
        let drafter = listed_drafter
            .zip(drafter_index)
            .map(|(listed, index)| VerifiedDrafter {
                file: files.remove(index),
                digest: listed.sha256,
                bytes: listed.size,
            });
        let entry_index = files
            .iter()
            .position(|file| file.name == manifest.entry)
            .ok_or_else(|| ManifestError::EntryNotListed(manifest.entry.clone()))?;
        let part_indices = manifest
            .model_part_names()
            .into_iter()
            .map(|name| {
                files
                    .iter()
                    .position(|file| file.name == name)
                    .ok_or_else(|| ManifestError::PartNotListed(name.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            digest,
            manifest,
            signer,
            files,
            drafter,
            entry_index,
            part_indices,
            security_log,
            access,
        })
    }

    pub fn digest(&self) -> Sha256Digest {
        self.digest
    }

    /// The log of the store this bundle came from, so whatever loads the
    /// bundle records the load in the same chain as its verification.
    pub fn security_log(&self) -> &Arc<SecurityLog> {
        &self.security_log
    }

    /// The access control of the store this bundle came from, so whatever
    /// loads the bundle checks the caller's permit (specs/0014, ACC-23).
    pub fn access(&self) -> &Arc<AccessControl> {
        &self.access
    }

    pub fn role(&self) -> ModelRole {
        self.manifest.role.clone()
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

    /// The signed file list, with each file's name, size and digest.
    pub fn files(&self) -> &[FileEntry] {
        &self.manifest.files
    }

    pub fn entry_name(&self) -> &str {
        &self.manifest.entry
    }

    /// Borrowed from the bundle because on Linux it names an open in-memory
    /// file, and once the bundle is dropped the same path can name another
    /// file. The loader must open it while the bundle is alive.
    pub fn entry_path(&self) -> &Path {
        self.files[self.entry_index].path()
    }

    /// The pinned handle the entry file was verified through. The loader
    /// must read the model through it and keep the bundle alive for as long
    /// as the model is in use, so the file stays pinned (specs/0002).
    #[cfg(windows)]
    pub fn entry_file(&self) -> &std::fs::File {
        self.files[self.entry_index].handle()
    }

    /// Every listed file is protected the same way as the entry, so a loader
    /// that needs more than the entry must take each path from here, never
    /// from the store directory.
    pub fn file_path(&self, name: &str) -> Option<&Path> {
        self.verified_file(name).map(VerifiedFile::path)
    }

    /// The open handle a listed file was hashed through: the sealed copy or
    /// the stored file's descriptor on Linux and Android, the pinned handle
    /// on Windows.
    #[cfg(any(target_os = "linux", target_os = "android", windows))]
    pub fn file_handle(&self, name: &str) -> Option<&std::fs::File> {
        self.verified_file(name).map(VerifiedFile::handle)
    }

    /// A listed file read whole into memory and checked against its signed
    /// size and digest as it is read, on every platform (specs/0005).
    pub fn read_file(&self, name: &str) -> Result<Vec<u8>, StoreError> {
        let expected = self
            .manifest
            .files
            .iter()
            .find(|file| file.name == name)
            .ok_or_else(|| StoreError::FileNotListed(name.to_string()))?;
        let file = self
            .verified_file(name)
            .ok_or_else(|| StoreError::FileNotListed(name.to_string()))?;
        file.read_checked(expected)
    }

    /// Whether the files are sealed in-memory copies. The kernel cannot
    /// reclaim their memory, and it stays in use for as long as any part of
    /// a copy is open or mapped, so a loader should not keep them mapped
    /// when it does not need to.
    pub fn is_sealed_in_memory(&self) -> bool {
        self.files[self.entry_index].is_sealed_copy()
    }

    /// The entry file in the chunk-verified form, where the bundle was
    /// verified in that form (specs/0137, CVL-2).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn entry_chunks(&self) -> Option<&crate::verified_chunks::VerifiedChunks> {
        self.files[self.entry_index].chunks()
    }

    /// The bundle's `draft.gguf`, if it lists one and nobody took it.
    pub fn drafter(&self) -> Option<&VerifiedDrafter> {
        self.drafter.as_ref()
    }

    /// Takes the drafter's file out, so it outlives the bundle.
    pub fn take_drafter(&mut self) -> Option<VerifiedDrafter> {
        self.drafter.take()
    }

    /// The model's weight files in order (specs/0154): the entry alone, or
    /// every part of a split model. Each is protected as the entry is.
    pub fn model_part_names(&self) -> Vec<&str> {
        self.manifest.model_part_names()
    }

    /// The paths of the model's weight files in order, borrowed from the
    /// bundle for the same reason as `entry_path`.
    pub fn model_part_paths(&self) -> Vec<&Path> {
        self.part_indices
            .iter()
            .map(|index| self.files[*index].path())
            .collect()
    }

    /// The handles the model's weight files were verified through, in order.
    #[cfg(any(target_os = "linux", target_os = "android", windows))]
    pub fn model_part_files(&self) -> Vec<&std::fs::File> {
        self.part_indices
            .iter()
            .map(|index| self.files[*index].handle())
            .collect()
    }

    /// The model's weight files in the chunk-verified form, in order, where
    /// the bundle was verified in that form.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn model_part_chunks(&self) -> Option<Vec<&crate::verified_chunks::VerifiedChunks>> {
        self.part_indices
            .iter()
            .map(|index| self.files[*index].chunks())
            .collect()
    }

    /// The directory the files are loaded from when they are not sealed
    /// copies, which is the bundle's directory in the store.
    pub fn stored_directory(&self) -> Option<&Path> {
        if self.is_sealed_in_memory() {
            return None;
        }
        self.entry_path().parent()
    }

    fn verified_file(&self, name: &str) -> Option<&VerifiedFile> {
        self.files
            .iter()
            .chain(self.drafter.as_ref().map(|drafter| &drafter.file))
            .find(|file| file.name == name)
    }
}
