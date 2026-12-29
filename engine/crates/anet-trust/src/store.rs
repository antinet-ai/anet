use crate::ENVELOPE_FILE_NAME;
use crate::access::{AccessControl, Action, Resource, Session};
use crate::bundle::{VerifiedBundle, VerifiedFile};
use crate::digest::{Sha256Digest, copy_and_hash, hash_reader};
use crate::envelope::{MAX_ENVELOPE_BYTES, verify_envelope};
use crate::errors::{StoreError, VerifyError};
use crate::keys::{SignerKeyIds, TrustAnchor, TrustAnchors};
use crate::manifest::{BundleKind, FileEntry, MANIFEST_PAYLOAD_TYPE, Manifest, ModelRole};
use crate::security_log::{SecurityEvent, SecurityEventKind, SecurityLog};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const TEMPORARY_SUFFIX: &str = ".tmp";
const SECURITY_EVENT_SOURCE: &str = env!("CARGO_PKG_NAME");

const BUNDLES_DIRECTORY: &str = "bundles";
const STAGING_DIRECTORY: &str = "staging";
const STATE_FILE: &str = "state.json";
const STATE_TEMPORARY_FILE: &str = "state.json.tmp";
const LOCK_FILE: &str = "store.lock";
const STATE_FORMAT_VERSION: u32 = 2;

/// The engine's private copy of every imported bundle. Bundles are verified
/// when imported and again every time they are opened. A bundle leaves the
/// store only when a person permitted to change it removes it (specs/0144,
/// LCF-4), so any earlier version stays available for rollback until then.
#[derive(Debug)]
pub struct ModelStore {
    root: PathBuf,
    anchors: TrustAnchors,
    security_log: Arc<SecurityLog>,
    access: Arc<AccessControl>,
}

/// The highest version ever imported for each role, kind and signer. It is
/// what stops an older, still validly signed bundle from being imported
/// again. Keeping one history per signer means a signer can only ever block
/// its own later releases, never another signer's.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoreState {
    format_version: u32,
    highest_imported: Vec<HighestImported>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HighestImported {
    role: ModelRole,
    kind: BundleKind,
    signer: SignerKeyIds,
    version: u64,
    bundle: Sha256Digest,
}

impl StoreState {
    fn empty() -> Self {
        Self {
            format_version: STATE_FORMAT_VERSION,
            highest_imported: Vec::new(),
        }
    }

    fn highest(
        &self,
        role: &ModelRole,
        kind: BundleKind,
        signer: &SignerKeyIds,
    ) -> Option<&HighestImported> {
        self.highest_imported
            .iter()
            .find(|entry| entry.role == *role && entry.kind == kind && entry.signer == *signer)
    }

    fn record(&mut self, checked: &CheckedEnvelope<'_>) {
        let signer = checked.signer.keys().key_ids();
        let manifest = &checked.manifest;
        self.highest_imported.retain(|entry| {
            !(entry.role == manifest.role && entry.kind == manifest.kind && entry.signer == signer)
        });
        self.highest_imported.push(HighestImported {
            role: manifest.role.clone(),
            kind: manifest.kind,
            signer,
            version: manifest.version,
            bundle: checked.digest,
        });
    }
}

/// The projector file a language-model bundle may list beside its entry
/// (specs/0026).
pub const PROJECTOR_FILE_NAME: &str = "mmproj.gguf";

/// The block-drafter file a language-model bundle may list beside its entry
/// (specs/0146, BDS-3).
pub const DRAFTER_FILE_NAME: &str = "draft.gguf";

/// One stored bundle as `ModelStore::list` describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleSummary {
    pub digest: Sha256Digest,
    pub role: ModelRole,
    pub kind: BundleKind,
    pub version: u64,
    pub signer: String,
    pub entry: String,
    /// The entry file in the store, for readers of its header that need no
    /// verified load, such as the memory estimate of a listing
    /// (specs/0022, MEM-10). A load still goes through `verified_bundle`.
    pub entry_path: PathBuf,
    /// The bundle's `mmproj.gguf`, when it lists one (specs/0026, VIS-8),
    /// for the listing's reader of its header.
    pub projector_path: Option<PathBuf>,
    /// The SHA-256 of the bundle's `draft.gguf`, when it lists one
    /// (specs/0146, BDS-3).
    pub drafter_digest: Option<Sha256Digest>,
    /// Every weight file of the model in the store, in order: the entry
    /// alone, or each part of a split model (specs/0154, SPL-6).
    pub part_paths: Vec<PathBuf>,
    /// The SHA-256 of each of those files, as the signed manifest states it.
    pub part_digests: Vec<Sha256Digest>,
    pub bytes: u64,
}

/// A verified envelope's manifest, as `check_envelope_bytes` returns it.
#[derive(Debug, Clone)]
pub struct CheckedManifest {
    pub digest: Sha256Digest,
    pub signer: String,
    pub manifest: Manifest,
}

struct CheckedEnvelope<'store> {
    signer: &'store TrustAnchor,
    manifest: Manifest,
    digest: Sha256Digest,
}

impl ModelStore {
    /// Opens the store at `root`, which must already exist, belong to the
    /// engine's account and be accessible to nobody else. Every security
    /// event the store produces goes to `security_log` (specs/0003), and
    /// every import is checked against `access` (specs/0014).
    pub fn new(
        root: impl Into<PathBuf>,
        anchors: TrustAnchors,
        security_log: Arc<SecurityLog>,
        access: Arc<AccessControl>,
    ) -> Result<Self, StoreError> {
        let root = root.into();
        match open_private_root(&root) {
            Ok(canonical_root) => Ok(Self {
                root: canonical_root,
                anchors,
                security_log,
                access,
            }),
            Err(error) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::StoreOpenRefused, SECURITY_EVENT_SOURCE)
                        .display_field("store", root.display())
                        .display_field("error", &error);
                Err(record_failure(&security_log, event, error))
            }
        }
    }

    /// Verifies the bundle in `source_directory`, copies it into the store
    /// and returns its digest. The files are hashed while they are copied,
    /// so what lands in the store is exactly what the signer listed. The
    /// import is recorded once it is durable, and a record that cannot be
    /// written fails the call (LOG-6); the bundle is then in the store, and
    /// its first verification will be recorded. The caller must be
    /// permitted `ImportBundle` (specs/0014, ACC-23).
    pub fn import(
        &self,
        session: &Session,
        source_directory: &Path,
    ) -> Result<Sha256Digest, StoreError> {
        self.import_beside(session, source_directory, None)
    }

    /// `import` for a next version of the stored bundle `held`, signed by
    /// `sign_next_version`: the files the two have in common are copied from
    /// the store, and `source_directory` holds the others (specs/0174,
    /// DRM-22). The held bundle stays.
    pub fn import_next_version(
        &self,
        session: &Session,
        source_directory: &Path,
        held: Sha256Digest,
    ) -> Result<Sha256Digest, StoreError> {
        self.import_beside(session, source_directory, Some(held))
    }

    fn import_beside(
        &self,
        session: &Session,
        source_directory: &Path,
        held: Option<Sha256Digest>,
    ) -> Result<Sha256Digest, StoreError> {
        self.access
            .authorize(session, Action::ImportBundle, Resource::Engine)?;
        let importer = self.access.pseudonym(session.principal())?;
        match self.copy_into_store(source_directory, held) {
            Ok(imported) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::BundleImported, SECURITY_EVENT_SOURCE)
                        .field("principal", importer)
                        .field("bundle", imported.digest)
                        .field("role", imported.manifest.role.as_str())
                        .display_field("kind", format_args!("{:?}", imported.manifest.kind))
                        .field("version", imported.manifest.version)
                        .field("signer", imported.signer.name())
                        .display_field("source", source_directory.display());
                let event = match held {
                    Some(held) => event.field("next_version_of", held),
                    None => event,
                };
                self.security_log.record(event)?;
                Ok(imported.digest)
            }
            Err(error) => {
                let event = SecurityEvent::new(
                    SecurityEventKind::BundleImportRefused,
                    SECURITY_EVENT_SOURCE,
                )
                .field("principal", importer)
                .display_field("source", source_directory.display())
                .display_field("error", &error);
                Err(record_failure(&self.security_log, event, error))
            }
        }
    }

    /// The version an import signed by `signer` takes when the importer names none: one past the
    /// highest that signer ever imported for `role` and `kind`, which the store keeps after the
    /// bundle itself is removed, or 1 (specs/0147, TWI-13). The caller must be permitted
    /// `ImportBundle`, and must keep other imports out until its own is done.
    pub fn next_version(
        &self,
        session: &Session,
        role: &ModelRole,
        kind: BundleKind,
        signer: &SignerKeyIds,
    ) -> Result<u64, StoreError> {
        self.access
            .authorize(session, Action::ImportBundle, Resource::Engine)?;
        let _store_lock = self.lock()?;
        let state = self.read_state()?;
        Ok(state
            .highest(role, kind, signer)
            .map_or(1, |highest| highest.version.saturating_add(1)))
    }

    pub fn folder(&self) -> &Path {
        &self.root
    }

    /// Every bundle in the store whose envelope verifies under the anchors,
    /// for a caller permitted `ReadModels` (specs/0015, SRV-14). Signatures
    /// are checked here; the files are re-hashed by `verified_bundle` at
    /// load. A bundle whose envelope no longer verifies is left out and
    /// recorded as a failed verification naming it, so one broken bundle
    /// cannot hide every other model; it stays in the store until it is
    /// removed (specs/0144, LCF-3).
    pub fn list(&self, session: &Session) -> Result<Vec<BundleSummary>, StoreError> {
        self.access
            .authorize(session, Action::ReadModels, Resource::Engine)?;
        self.stored_bundles()
    }

    /// The same for the engine's own upkeep, such as measuring what the
    /// stored models take (specs/0191, MSR-11). What it returns is shown to
    /// nobody.
    pub fn stored_bundles(&self) -> Result<Vec<BundleSummary>, StoreError> {
        let bundles_directory = self.root.join(BUNDLES_DIRECTORY);
        let entries = match fs::read_dir(&bundles_directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => {
                return Err(StoreError::Io {
                    action: "list",
                    path: bundles_directory,
                    source,
                });
            }
        };
        let mut summaries = Vec::new();
        for entry in entries {
            let entry = entry.map_err(io_error("list", &bundles_directory))?;
            let file_type = entry
                .file_type()
                .map_err(io_error("inspect", &entry.path()))?;
            if !file_type.is_dir() {
                continue;
            }
            let checked = match self.check_listed_bundle(&entry) {
                Ok(checked) => checked,
                Err(error) => {
                    let event = SecurityEvent::new(
                        SecurityEventKind::BundleVerificationFailed,
                        SECURITY_EVENT_SOURCE,
                    )
                    .display_field("bundle", entry.file_name().to_string_lossy())
                    .display_field("error", &error);
                    self.security_log.record(event)?;
                    continue;
                }
            };
            let bytes = checked.manifest.files.iter().map(|file| file.size).sum();
            let part_names = checked.manifest.model_part_names();
            let part_digests = part_names
                .iter()
                .filter_map(|name| {
                    let listed = checked
                        .manifest
                        .files
                        .iter()
                        .find(|file| file.name == *name)?;
                    Some(listed.sha256)
                })
                .collect();
            summaries.push(BundleSummary {
                digest: checked.digest,
                role: checked.manifest.role.clone(),
                kind: checked.manifest.kind,
                version: checked.manifest.version,
                signer: checked.signer.name().to_string(),
                entry_path: entry.path().join(&checked.manifest.entry),
                projector_path: listed_file_path(
                    &entry.path(),
                    &checked.manifest,
                    PROJECTOR_FILE_NAME,
                ),
                drafter_digest: checked
                    .manifest
                    .files
                    .iter()
                    .find(|file| file.name == DRAFTER_FILE_NAME)
                    .map(|file| file.sha256),
                part_digests,
                part_paths: part_names
                    .into_iter()
                    .map(|name| entry.path().join(name))
                    .collect(),
                entry: checked.manifest.entry.clone(),
                bytes,
            });
        }
        summaries.sort_by(|a, b| {
            (a.role.as_str(), a.version, a.digest.to_string()).cmp(&(
                b.role.as_str(),
                b.version,
                b.digest.to_string(),
            ))
        });
        Ok(summaries)
    }

    /// The envelope of one bundle directory the listing found, once it
    /// verifies and signs the bundle the directory is named after.
    fn check_listed_bundle(&self, entry: &fs::DirEntry) -> Result<CheckedEnvelope<'_>, StoreError> {
        let envelope_bytes = read_envelope(&entry.path().join(ENVELOPE_FILE_NAME))?;
        let checked = self.check_envelope(&envelope_bytes)?;
        if entry.file_name().to_str() != Some(checked.digest.to_string().as_str()) {
            return Err(StoreError::BundleDirectoryMismatch {
                directory: entry.path(),
                found: checked.digest,
            });
        }
        Ok(checked)
    }

    /// Removes the stored bundle `digest` for a caller permitted
    /// `ImportBundle`, the permission that changes the store (specs/0144,
    /// LCF-4). `loaded_bundles` are the bundles the caller has in use; one
    /// of them, or the base of an adapter still in the store, is refused.
    /// A bundle that no longer verifies can be removed, since that is how
    /// a listing that leaves it out is cleared. The highest version
    /// recorded for its signer is kept, so removing a bundle never lets an
    /// older one back in. The removal is recorded once it is durable, and
    /// a record that cannot be written fails the call (LOG-6).
    pub fn remove(
        &self,
        session: &Session,
        digest: Sha256Digest,
        loaded_bundles: &BTreeSet<Sha256Digest>,
    ) -> Result<(), StoreError> {
        self.access
            .authorize(session, Action::ImportBundle, Resource::Engine)?;
        let remover = self.access.pseudonym(session.principal())?;
        match self.remove_from_store(digest, loaded_bundles) {
            Ok(removed) => {
                let mut event =
                    SecurityEvent::new(SecurityEventKind::BundleRemoved, SECURITY_EVENT_SOURCE)
                        .field("principal", remover)
                        .field("bundle", digest);
                match removed {
                    Ok(manifest) => {
                        event = event
                            .field("role", manifest.manifest.role.as_str())
                            .display_field("kind", format_args!("{:?}", manifest.manifest.kind))
                            .field("version", manifest.manifest.version)
                            .field("signer", manifest.signer);
                    }
                    Err(unverified) => {
                        event = event.display_field("unverified", &unverified);
                    }
                }
                self.security_log.record(event)?;
                Ok(())
            }
            Err(error) => {
                let event = SecurityEvent::new(
                    SecurityEventKind::BundleRemovalRefused,
                    SECURITY_EVENT_SOURCE,
                )
                .field("principal", remover)
                .field("bundle", digest)
                .display_field("error", &error);
                Err(record_failure(&self.security_log, event, error))
            }
        }
    }

    /// Takes the bundle out of `bundles` in one rename, so no listing or
    /// load sees it half removed, then deletes its files. Returns its
    /// manifest, or why its envelope no longer verifies, for the record.
    fn remove_from_store(
        &self,
        digest: Sha256Digest,
        loaded_bundles: &BTreeSet<Sha256Digest>,
    ) -> Result<Result<CheckedManifest, StoreError>, StoreError> {
        let _store_lock = self.lock()?;
        let directory = self.existing_bundle_directory(digest)?;
        if loaded_bundles.contains(&digest) {
            return Err(StoreError::BundleLoaded(digest));
        }
        if let Some(adapter) = self.adapter_on(digest)? {
            return Err(StoreError::BundleIsBase {
                base: digest,
                adapter,
            });
        }
        let removed = read_envelope(&directory.join(ENVELOPE_FILE_NAME))
            .and_then(|envelope| self.check_envelope_bytes(&envelope))
            .and_then(|checked| {
                if checked.digest == digest {
                    Ok(checked)
                } else {
                    Err(StoreError::BundleDigestMismatch {
                        expected: digest,
                        found: checked.digest,
                    })
                }
            });
        let removing = self
            .root
            .join(STAGING_DIRECTORY)
            .join(format!("removing-{digest}"));
        // A directory left here can only come from a removal that was cut
        // off after its rename; removals hold the store lock.
        if path_exists(&removing)? {
            fs::remove_dir_all(&removing).map_err(io_error("remove", &removing))?;
        }
        fs::rename(&directory, &removing).map_err(io_error("move out of the store", &directory))?;
        sync_directory(&self.root.join(BUNDLES_DIRECTORY))?;
        fs::remove_dir_all(&removing).map_err(io_error("remove", &removing))?;
        Ok(removed)
    }

    /// An adapter in the store whose verified envelope names `base` as its
    /// base. An adapter whose envelope no longer verifies cannot load, so
    /// it does not hold its base.
    fn adapter_on(&self, base: Sha256Digest) -> Result<Option<Sha256Digest>, StoreError> {
        let bundles_directory = self.root.join(BUNDLES_DIRECTORY);
        for entry in
            fs::read_dir(&bundles_directory).map_err(io_error("list", &bundles_directory))?
        {
            let entry = entry.map_err(io_error("list", &bundles_directory))?;
            let checked = match self.check_listed_bundle(&entry) {
                Ok(checked) => checked,
                Err(unverified) => {
                    tracing::warn!(bundle = ?entry.file_name(), %unverified, "an unverifiable bundle holds no base");
                    continue;
                }
            };
            if checked.manifest.base_bundle == Some(base) {
                return Ok(Some(checked.digest));
            }
        }
        Ok(None)
    }

    /// Opens a stored bundle, checking its signatures and re-hashing every
    /// file. Any byte changed since import makes this fail. The returned
    /// handle is consumed by the model load it is passed to, so every load
    /// needs a fresh call here.
    pub fn verified_bundle(&self, digest: Sha256Digest) -> Result<VerifiedBundle, StoreError> {
        self.verified_bundle_in(digest, None)
    }

    /// `verified_bundle` with the model's weight files (the entry, or every
    /// part of a split model, specs/0154 SPL-3, and the drafter beside them,
    /// specs/0174 DRM-23) in the chunk-verified form
    /// where the platform makes sealed copies, so a loader that reads the
    /// model once can read the stored file without a second copy of it in
    /// memory (specs/0137, CVL-1, CVL-2). Elsewhere it is `verified_bundle`.
    pub fn verified_bundle_chunked(
        &self,
        digest: Sha256Digest,
    ) -> Result<VerifiedBundle, StoreError> {
        let entry_guard = MODEL_FILES_ARE_SEALED_COPIES.then_some(FileGuardKind::ChunkVerified);
        self.verified_bundle_in(digest, entry_guard)
    }

    fn verified_bundle_in(
        &self,
        digest: Sha256Digest,
        entry_guard: Option<FileGuardKind>,
    ) -> Result<VerifiedBundle, StoreError> {
        match self.verify_stored_bundle(digest, entry_guard) {
            Ok(bundle) => {
                let event =
                    SecurityEvent::new(SecurityEventKind::BundleVerified, SECURITY_EVENT_SOURCE)
                        .field("bundle", digest)
                        .field("role", bundle.role().as_str())
                        .display_field("kind", format_args!("{:?}", bundle.kind()))
                        .field("version", bundle.version())
                        .field("signer", bundle.signer());
                let parts = bundle.model_part_names().len();
                let event = if parts > 1 {
                    event.field("parts", parts as u64)
                } else {
                    event
                };
                self.security_log.record(event)?;
                Ok(bundle)
            }
            Err(error) => {
                let event = SecurityEvent::new(
                    SecurityEventKind::BundleVerificationFailed,
                    SECURITY_EVENT_SOURCE,
                )
                .field("bundle", digest)
                .display_field("error", &error);
                Err(record_failure(&self.security_log, event, error))
            }
        }
    }

    fn copy_into_store(
        &self,
        source_directory: &Path,
        held: Option<Sha256Digest>,
    ) -> Result<CheckedEnvelope<'_>, StoreError> {
        let _store_lock = self.lock()?;
        let held = held
            .map(|digest| self.checked_stored_bundle(digest))
            .transpose()?;

        let envelope_bytes = read_envelope(&source_directory.join(ENVELOPE_FILE_NAME))?;
        let checked = self.check_envelope(&envelope_bytes)?;
        let final_directory = self.bundle_directory(checked.digest);
        if path_exists(&final_directory)? {
            return Err(StoreError::AlreadyImported(checked.digest));
        }
        if let Some(base) = checked.manifest.base_bundle {
            self.check_base_bundle(base, &checked.manifest.role)?;
        }
        ensure_only_listed_files(source_directory, &checked.manifest)?;

        let mut state = self.read_state()?;
        check_version_is_newer(&state, &checked)?;

        let staging_directory = self
            .root
            .join(STAGING_DIRECTORY)
            .join(checked.digest.to_string());
        // A directory left here can only come from an import that was cut
        // off; imports hold the store lock, so nothing else is writing it.
        if path_exists(&staging_directory)? {
            fs::remove_dir_all(&staging_directory)
                .map_err(io_error("remove", &staging_directory))?;
        }
        create_private_directory(&staging_directory)?;

        let published = (|| -> Result<(), StoreError> {
            for file in &checked.manifest.files {
                let holds_file = |(_, held): &&(PathBuf, CheckedEnvelope<'_>)| {
                    held.manifest.files.contains(file)
                };
                let directory = match held.as_ref().filter(holds_file) {
                    Some((held_directory, _)) => held_directory,
                    None => source_directory,
                };
                copy_verified_file(
                    &directory.join(&file.name),
                    &staging_directory.join(&file.name),
                    file,
                )?;
            }
            write_new_file(&staging_directory.join(ENVELOPE_FILE_NAME), &envelope_bytes)?;
            sync_directory(&staging_directory)?;

            // The version is recorded before the bundle becomes visible. If
            // the import is cut off between the two steps, retrying the same
            // bundle is still accepted because its digest matches the
            // recorded one.
            state.record(&checked);
            self.write_state(&state)?;

            fs::rename(&staging_directory, &final_directory)
                .map_err(io_error("move into place", &final_directory))?;
            sync_directory(&self.root.join(BUNDLES_DIRECTORY))
        })();
        if let Err(refusal) = published {
            // A copy that stopped part-way can be as large as the model, and
            // nothing else removes it until the same bundle is imported
            // again (specs/0120, LCS-36). The refusal is what is reported.
            if let Err(error) = fs::remove_dir_all(&staging_directory)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                tracing::error!(%error, "a refused import's staging directory could not be removed");
            }
            return Err(refusal);
        }

        Ok(checked)
    }

    /// An envelope checked against the anchors, the signer's kinds and
    /// roles, with no bundle file at hand, so an import over a connection
    /// refuses an unsigned bundle before it accepts a file byte
    /// (specs/0032, VMT-5).
    pub fn check_envelope_bytes(&self, envelope: &[u8]) -> Result<CheckedManifest, StoreError> {
        if envelope.len() as u64 > MAX_ENVELOPE_BYTES {
            return Err(VerifyError::EnvelopeTooLarge {
                bytes: envelope.len() as u64,
                limit: MAX_ENVELOPE_BYTES,
            }
            .into());
        }
        let checked = self.check_envelope(envelope)?;
        Ok(CheckedManifest {
            digest: checked.digest,
            signer: checked.signer.name().to_string(),
            manifest: checked.manifest,
        })
    }

    pub fn contains(&self, digest: Sha256Digest) -> Result<bool, StoreError> {
        match self.existing_bundle_directory(digest) {
            Ok(_) => Ok(true),
            Err(StoreError::BundleNotFound(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// One listed file of a stored bundle, read whole after its envelope is
    /// verified and checked against its signed size and digest, without
    /// hashing the bundle's other files: for small files such as a change
    /// report that a listing shows (specs/0032, VMT-7).
    pub fn read_verified_file(
        &self,
        digest: Sha256Digest,
        name: &str,
    ) -> Result<Vec<u8>, StoreError> {
        let (directory, checked) = self.checked_stored_bundle(digest)?;
        let expected = checked
            .manifest
            .files
            .iter()
            .find(|file| file.name == name)
            .ok_or_else(|| StoreError::FileNotListed(name.to_string()))?;
        let path = directory.join(name);
        regular_file_metadata(&path)?;
        let mut file = fs::File::open(&path).map_err(io_error("open", &path))?;
        let mut bytes = Vec::new();
        let (found, byte_count) = copy_and_hash(&mut file, &mut bytes, expected.size + 1)
            .map_err(io_error("read", &path))?;
        check_file_contents(expected, found, byte_count)?;
        Ok(bytes)
    }

    /// The signed manifest of a stored bundle. Its files are not hashed.
    pub fn stored_manifest(&self, digest: Sha256Digest) -> Result<Manifest, StoreError> {
        let (_, checked) = self.checked_stored_bundle(digest)?;
        Ok(checked.manifest)
    }

    fn checked_stored_bundle(
        &self,
        digest: Sha256Digest,
    ) -> Result<(PathBuf, CheckedEnvelope<'_>), StoreError> {
        let directory = self.existing_bundle_directory(digest)?;
        let checked = self.check_envelope(&read_envelope(&directory.join(ENVELOPE_FILE_NAME))?)?;
        if checked.digest != digest {
            return Err(StoreError::BundleDigestMismatch {
                expected: digest,
                found: checked.digest,
            });
        }
        Ok((directory, checked))
    }

    fn verify_stored_bundle(
        &self,
        digest: Sha256Digest,
        entry_guard: Option<FileGuardKind>,
    ) -> Result<VerifiedBundle, StoreError> {
        let (directory, checked) = self.checked_stored_bundle(digest)?;
        ensure_only_listed_files(&directory, &checked.manifest)?;
        if let Some(base) = checked.manifest.base_bundle {
            self.check_base_bundle(base, &checked.manifest.role)?;
        }
        let guard = FileGuardKind::for_role(&checked.manifest.role);
        let files = checked
            .manifest
            .files
            .iter()
            .map(|file| {
                let file_guard = match entry_guard {
                    Some(entry_guard)
                        if checked.manifest.is_model_part(&file.name)
                            || file.name == DRAFTER_FILE_NAME =>
                    {
                        entry_guard
                    }
                    _ => guard,
                };
                verify_bundle_file(&directory.join(&file.name), file, file_guard)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(VerifiedBundle::new(
            digest,
            checked.manifest,
            checked.signer.name().to_string(),
            files,
            Arc::clone(&self.security_log),
            Arc::clone(&self.access),
        )?)
    }

    fn check_envelope(&self, envelope_bytes: &[u8]) -> Result<CheckedEnvelope<'_>, StoreError> {
        let verified = verify_envelope(envelope_bytes, MANIFEST_PAYLOAD_TYPE, &self.anchors)?;
        let manifest = Manifest::from_json(&verified.payload)?;
        if !verified.signer.may_sign(manifest.kind) {
            return Err(StoreError::SignerNotAllowed {
                signer: verified.signer.name().to_string(),
                kind: manifest.kind,
            });
        }
        if !verified.signer.may_sign_role(&manifest.role) {
            return Err(StoreError::SignerRoleNotAllowed {
                signer: verified.signer.name().to_string(),
                role: manifest.role,
            });
        }
        Ok(CheckedEnvelope {
            signer: verified.signer,
            digest: Sha256Digest::of_bytes(&verified.payload),
            manifest,
        })
    }

    /// An adapter is only accepted on top of a base of the same role that is
    /// already in the store and still carries a valid vendor signature.
    fn check_base_bundle(&self, base: Sha256Digest, role: &ModelRole) -> Result<(), StoreError> {
        let directory = self
            .existing_bundle_directory(base)
            .map_err(|error| match error {
                StoreError::BundleNotFound(missing) => StoreError::BaseBundleMissing(missing),
                other => other,
            })?;
        let checked = self.check_envelope(&read_envelope(&directory.join(ENVELOPE_FILE_NAME))?)?;
        if checked.digest != base {
            return Err(StoreError::BundleDigestMismatch {
                expected: base,
                found: checked.digest,
            });
        }
        if checked.manifest.kind != BundleKind::Base || checked.manifest.role != *role {
            return Err(StoreError::BaseBundleMismatch {
                base,
                expected_role: role.clone(),
                found_role: checked.manifest.role,
                found_kind: checked.manifest.kind,
            });
        }
        Ok(())
    }

    fn bundle_directory(&self, digest: Sha256Digest) -> PathBuf {
        self.root.join(BUNDLES_DIRECTORY).join(digest.to_string())
    }

    fn existing_bundle_directory(&self, digest: Sha256Digest) -> Result<PathBuf, StoreError> {
        let directory = self.bundle_directory(digest);
        match fs::symlink_metadata(&directory) {
            Ok(metadata) if metadata.is_dir() => Ok(directory),
            Ok(_) => Err(StoreError::NotARegularFile(directory)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Err(StoreError::BundleNotFound(digest))
            }
            Err(source) => Err(StoreError::Io {
                action: "inspect",
                path: directory,
                source,
            }),
        }
    }

    fn lock(&self) -> Result<fs::File, StoreError> {
        let path = self.root.join(LOCK_FILE);
        let lock_file = open_or_create_private_file(&path)?;
        let metadata = lock_file.metadata().map_err(io_error("inspect", &path))?;
        ensure_private_file(&path, &metadata)?;
        lock_file.lock().map_err(io_error("lock", &path))?;
        Ok(lock_file)
    }

    fn read_state(&self) -> Result<StoreState, StoreError> {
        let path = self.root.join(STATE_FILE);
        match fs::File::open(&path) {
            Ok(mut file) => {
                let metadata = file.metadata().map_err(io_error("inspect", &path))?;
                ensure_private_file(&path, &metadata)?;
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes)
                    .map_err(io_error("read", &path))?;
                let state: StoreState =
                    serde_json::from_slice(&bytes).map_err(StoreError::MalformedState)?;
                if state.format_version != STATE_FORMAT_VERSION {
                    return Err(StoreError::UnsupportedStateVersion(state.format_version));
                }
                Ok(state)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                // Without the state file the rollback check has nothing to
                // compare against, so it may only be missing in an empty store.
                let bundles = self.root.join(BUNDLES_DIRECTORY);
                let mut entries = fs::read_dir(&bundles).map_err(io_error("list", &bundles))?;
                if entries.next().is_some() {
                    return Err(StoreError::StateFileMissing(path));
                }
                Ok(StoreState::empty())
            }
            Err(source) => Err(StoreError::Io {
                action: "read",
                path,
                source,
            }),
        }
    }

    fn write_state(&self, state: &StoreState) -> Result<(), StoreError> {
        let bytes = serde_json::to_vec_pretty(state).map_err(StoreError::MalformedState)?;
        let temporary_path = self.root.join(STATE_TEMPORARY_FILE);
        let final_path = self.root.join(STATE_FILE);
        // A temporary file left here can only come from a write that was cut
        // off; imports hold the store lock, so nothing else is writing it.
        // It is removed rather than reused so the new file gets private
        // permissions from creation.
        if path_exists(&temporary_path)? {
            fs::remove_file(&temporary_path).map_err(io_error("remove", &temporary_path))?;
        }
        let mut file = create_private_file(&temporary_path)?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(io_error("write", &temporary_path))?;
        fs::rename(&temporary_path, &final_path).map_err(io_error("replace", &final_path))?;
        sync_directory(&self.root)
    }
}

/// Where a stored bundle keeps a file its manifest lists by `name`.
fn listed_file_path(bundle_directory: &Path, manifest: &Manifest, name: &str) -> Option<PathBuf> {
    manifest
        .files
        .iter()
        .find(|file| file.name == name)
        .map(|file| bundle_directory.join(&file.name))
}

/// A refusal is recorded before it is returned. If the record cannot be
/// written either, the caller gets both failures (LOG-6).
fn record_failure(
    security_log: &SecurityLog,
    event: SecurityEvent,
    error: StoreError,
) -> StoreError {
    match security_log.record(event) {
        Ok(_) => error,
        Err(log) => StoreError::SecurityLogAfterFailure {
            operation: Box::new(error),
            log,
        },
    }
}

fn check_version_is_newer(
    state: &StoreState,
    checked: &CheckedEnvelope<'_>,
) -> Result<(), StoreError> {
    let manifest = &checked.manifest;
    let signer_key_ids = checked.signer.keys().key_ids();
    let Some(highest) = state.highest(&manifest.role, manifest.kind, &signer_key_ids) else {
        return Ok(());
    };
    if manifest.version > highest.version {
        return Ok(());
    }
    if manifest.version == highest.version {
        if highest.bundle == checked.digest {
            return Ok(());
        }
        return Err(StoreError::VersionReusedWithDifferentContents {
            role: manifest.role.clone(),
            kind: manifest.kind,
            signer: checked.signer.name().to_string(),
            version: manifest.version,
        });
    }
    Err(StoreError::VersionNotNewer {
        role: manifest.role.clone(),
        kind: manifest.kind,
        signer: checked.signer.name().to_string(),
        version: manifest.version,
        highest: highest.version,
    })
}

fn read_envelope(path: &Path) -> Result<Vec<u8>, StoreError> {
    let metadata = regular_file_metadata(path)?;
    if metadata.len() > MAX_ENVELOPE_BYTES {
        return Err(VerifyError::EnvelopeTooLarge {
            bytes: metadata.len(),
            limit: MAX_ENVELOPE_BYTES,
        }
        .into());
    }
    let file = fs::File::open(path).map_err(io_error("open", path))?;
    let mut bytes = Vec::new();
    file.take(MAX_ENVELOPE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error("read", path))?;
    Ok(bytes)
}

fn ensure_only_listed_files(directory: &Path, manifest: &Manifest) -> Result<(), StoreError> {
    let listed: BTreeSet<&str> = manifest
        .files
        .iter()
        .map(|file| file.name.as_str())
        .chain([ENVELOPE_FILE_NAME])
        .collect();
    for entry in fs::read_dir(directory).map_err(io_error("list", directory))? {
        let entry = entry.map_err(io_error("list", directory))?;
        let file_name = entry.file_name();
        let name = file_name.to_str();
        if name.is_some_and(|name| listed.contains(name)) {
            continue;
        }
        // Still refused, because only signed files may enter the store, but
        // named as macOS metadata so a bundle copied with a Mac does not
        // turn into an unexplained support call at the factory.
        if name.is_some_and(is_macos_metadata_file) {
            return Err(StoreError::MacosMetadataFile(entry.path()));
        }
        return Err(StoreError::UnlistedFile(entry.path()));
    }
    Ok(())
}

/// `.DS_Store` is written by Finder into folders it shows, and `._` files
/// carry extended attributes when macOS copies to FAT32, exFAT or network
/// drives.
fn is_macos_metadata_file(name: &str) -> bool {
    name == ".DS_Store" || name.starts_with("._")
}

fn copy_verified_file(
    source: &Path,
    destination: &Path,
    expected: &FileEntry,
) -> Result<(), StoreError> {
    regular_file_metadata(source)?;
    let mut source_file = fs::File::open(source).map_err(io_error("open", source))?;
    let mut destination_file = create_private_file(destination)?;

    let (digest, bytes_copied) =
        copy_and_hash(&mut source_file, &mut destination_file, expected.size + 1)
            .map_err(io_error("copy", source))?;
    check_file_contents(expected, digest, bytes_copied)?;

    destination_file
        .sync_all()
        .map_err(io_error("sync", destination))?;
    make_read_only(destination)
}

/// Whether a verified model's files reach the loader as sealed in-memory
/// copies, which only the platforms of the sealing `verify_bundle_file`
/// make; a loader that repacks reads such a copy instead of mapping it,
/// and the listing estimates what it keeps from this (specs/0134, FLR-1).
pub const MODEL_FILES_ARE_SEALED_COPIES: bool =
    cfg!(any(target_os = "linux", target_os = "android"));

/// How a verified file's bytes are kept reachable after verification. Model
/// files get sealed in-memory copies where the platform can make them; the
/// files of a runtime bundle must stay in their directory, because the
/// dynamic loader finds a library's dependencies, plugins and frontends next
/// to it (specs/0005), so they are hashed in place through a descriptor
/// that stays open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileGuardKind {
    SealedCopy,
    InPlace,
    /// Verified in place with a digest per chunk (specs/0137, CVL-1); asked
    /// for only for a model's weight files and its drafter.
    ChunkVerified,
}

impl FileGuardKind {
    fn for_role(role: &ModelRole) -> Self {
        if role.is_inference_runtime() {
            Self::InPlace
        } else {
            Self::SealedCopy
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn verify_bundle_file(
    path: &Path,
    expected: &FileEntry,
    guard: FileGuardKind,
) -> Result<VerifiedFile, StoreError> {
    use rustix::fs::{SealFlags, fcntl_add_seals};
    use std::io::{Seek, SeekFrom};

    regular_file_metadata(path)?;
    let mut stored_file = fs::File::open(path).map_err(io_error("open", path))?;
    if guard == FileGuardKind::ChunkVerified {
        let chunks = crate::verified_chunks::VerifiedChunks::verify(path, stored_file, expected)?;
        return Ok(VerifiedFile::chunk_verified(
            expected.name.clone(),
            path.to_path_buf(),
            chunks,
        ));
    }
    if guard == FileGuardKind::InPlace {
        let (digest, byte_count) =
            hash_reader(&mut stored_file, expected.size + 1).map_err(io_error("read", path))?;
        check_file_contents(expected, digest, byte_count)?;
        return Ok(VerifiedFile::stored_descriptor(
            expected.name.clone(),
            path.to_path_buf(),
            stored_file,
        ));
    }
    let mut sealed_copy = fs::File::from(
        create_sealable_memory_file().map_err(io_error("create an in-memory copy of", path))?,
    );
    std::io::copy(&mut stored_file.take(expected.size + 1), &mut sealed_copy)
        .map_err(io_error("copy", path))?;
    let seals = SealFlags::SHRINK | SealFlags::GROW | SealFlags::WRITE | SealFlags::SEAL;
    fcntl_add_seals(&sealed_copy, seals)
        .map_err(std::io::Error::from)
        .map_err(io_error("seal the in-memory copy of", path))?;

    sealed_copy
        .seek(SeekFrom::Start(0))
        .map_err(io_error("read the in-memory copy of", path))?;
    let (digest, byte_count) = hash_reader(&mut sealed_copy, expected.size + 1)
        .map_err(io_error("read the in-memory copy of", path))?;
    check_file_contents(expected, digest, byte_count)?;

    let verified_file = VerifiedFile::sealed_copy(expected.name.clone(), sealed_copy);
    // The loader can only open the copy through /proc, so a missing /proc
    // is reported here instead of later as an unreadable model.
    fs::metadata(verified_file.path()).map_err(io_error(
        "reach the in-memory copy through",
        verified_file.path(),
    ))?;
    Ok(verified_file)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn create_sealable_memory_file() -> std::io::Result<std::os::fd::OwnedFd> {
    use rustix::fs::{MemfdFlags, memfd_create};
    const NAME: &str = "anet-bundle-file";
    let flags = MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING;
    // Kernels before 6.3 refuse MFD_NOEXEC_SEAL with EINVAL, and kernels
    // with vm.memfd_noexec=2 refuse any memory file created without it, so
    // it is asked for first and dropped only when the kernel does not know it.
    match memfd_create(NAME, flags | MemfdFlags::NOEXEC_SEAL) {
        Err(errno) if errno == rustix::io::Errno::INVAL => memfd_create(NAME, flags),
        result => result,
    }
    .map_err(std::io::Error::from)
}

/// The handle shares only reading, so while it is open nobody can write,
/// truncate, delete, rename or replace the file, or rename a directory above
/// it, and the open itself fails if a writer or a writable mapping already
/// exists (specs/0002).
#[cfg(windows)]
fn verify_bundle_file(
    path: &Path,
    expected: &FileEntry,
    _guard: FileGuardKind,
) -> Result<VerifiedFile, StoreError> {
    use crate::windows_security::{is_reparse_point, link_count};
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ};

    regular_file_metadata(path)?;
    let mut pinned_file = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|source| {
            if source.raw_os_error() == Some(ERROR_SHARING_VIOLATION as i32) {
                StoreError::FileInUse(path.to_path_buf())
            } else {
                io_error("open", path)(source)
            }
        })?;
    if is_reparse_point(&pinned_file).map_err(io_error("inspect", path))? {
        return Err(StoreError::ReparsePoint(path.to_path_buf()));
    }
    let links = link_count(&pinned_file).map_err(io_error("inspect", path))?;
    if links != 1 {
        return Err(StoreError::MultipleLinks {
            path: path.to_path_buf(),
            links,
        });
    }
    let (digest, bytes_read) =
        hash_reader(&mut pinned_file, expected.size + 1).map_err(io_error("read", path))?;
    check_file_contents(expected, digest, bytes_read)?;
    Ok(VerifiedFile::pinned_file(
        expected.name.clone(),
        path.to_path_buf(),
        pinned_file,
    ))
}

#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
fn verify_bundle_file(
    path: &Path,
    expected: &FileEntry,
    _guard: FileGuardKind,
) -> Result<VerifiedFile, StoreError> {
    regular_file_metadata(path)?;
    let mut file = fs::File::open(path).map_err(io_error("open", path))?;
    let (digest, bytes_read) =
        hash_reader(&mut file, expected.size + 1).map_err(io_error("read", path))?;
    check_file_contents(expected, digest, bytes_read)?;
    Ok(VerifiedFile::stored_file(
        expected.name.clone(),
        path.to_path_buf(),
    ))
}

pub(crate) fn check_file_contents(
    expected: &FileEntry,
    digest: Sha256Digest,
    byte_count: u64,
) -> Result<(), StoreError> {
    if byte_count != expected.size {
        return Err(StoreError::FileSizeMismatch {
            name: expected.name.clone(),
            expected: expected.size,
            found: byte_count,
        });
    }
    if digest != expected.sha256 {
        return Err(StoreError::FileDigestMismatch {
            name: expected.name.clone(),
        });
    }
    Ok(())
}

/// Uses `symlink_metadata` so a symlink planted in a bundle directory is
/// refused instead of followed to a file outside the store.
fn regular_file_metadata(path: &Path) -> Result<fs::Metadata, StoreError> {
    let metadata = fs::symlink_metadata(path).map_err(io_error("inspect", path))?;
    if !metadata.is_file() {
        return Err(StoreError::NotARegularFile(path.to_path_buf()));
    }
    Ok(metadata)
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let mut file = create_private_file(path)?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", path))?;
    make_read_only(path)
}

fn path_exists(path: &Path) -> Result<bool, StoreError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(StoreError::Io {
            action: "inspect",
            path: path.to_path_buf(),
            source,
        }),
    }
}

/// Creates one folder that the engine's account alone can use, for a tool
/// that lays out a site (specs/0049). The folder above it must exist.
pub fn create_private_folder(path: &Path) -> Result<(), StoreError> {
    create_private_directory(path)
}

/// As [`create_private_folder`], where it may be there already.
pub fn create_private_directory_if_missing(path: &Path) -> Result<(), StoreError> {
    if path_exists(path)? {
        return Ok(());
    }
    create_private_directory(path)
}

#[cfg(not(windows))]
fn create_private_directory(path: &Path) -> Result<(), StoreError> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(io_error("create", path))
}

#[cfg(not(windows))]
pub fn create_private_file(path: &Path) -> Result<fs::File, StoreError> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    set_private_file_mode(&mut options);
    options.open(path).map_err(io_error("create", path))
}

#[cfg(not(windows))]
pub(crate) fn open_or_create_private_file(path: &Path) -> Result<fs::File, StoreError> {
    let mut options = fs::OpenOptions::new();
    options.create(true).truncate(false).write(true);
    set_private_file_mode(&mut options);
    options.open(path).map_err(io_error("open", path))
}

/// Writes a file of a private directory whole: a private temporary file,
/// synced, then renamed over the old one.
pub fn write_private_file(directory: &Path, name: &str, bytes: &[u8]) -> Result<(), StoreError> {
    let path = directory.join(name);
    let temporary = directory.join(format!("{name}{TEMPORARY_SUFFIX}"));
    // A temporary file left by a cut-off write is ours to replace.
    match fs::remove_file(&temporary) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(io_error("remove", &temporary)(source)),
    }
    let mut file = create_private_file(&temporary)?;
    std::io::Write::write_all(&mut file, bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", &temporary))?;
    drop(file);
    fs::rename(&temporary, &path).map_err(io_error("rename into place", &path))?;
    sync_directory(directory)
}

#[cfg(windows)]
fn create_private_directory(path: &Path) -> Result<(), StoreError> {
    let engine_sid = engine_account_sid()?;
    crate::windows_security::create_directory_for_accounts(
        path,
        &crate::windows_acl::store_account_sids(&engine_sid),
    )
    .map_err(io_error("create", path))
}

#[cfg(windows)]
pub fn create_private_file(path: &Path) -> Result<fs::File, StoreError> {
    let engine_sid = engine_account_sid()?;
    crate::windows_security::create_new_file_for_accounts(
        path,
        &crate::windows_acl::store_account_sids(&engine_sid),
    )
    .map_err(io_error("create", path))
}

#[cfg(windows)]
pub(crate) fn open_or_create_private_file(path: &Path) -> Result<fs::File, StoreError> {
    let engine_sid = engine_account_sid()?;
    crate::windows_security::open_or_create_file_for_accounts(
        path,
        &crate::windows_acl::store_account_sids(&engine_sid),
    )
    .map_err(io_error("open", path))
}

fn make_read_only(path: &Path) -> Result<(), StoreError> {
    let mut permissions = fs::metadata(path)
        .map_err(io_error("inspect", path))?
        .permissions();
    permissions.set_readonly(true);
    fs::set_permissions(path, permissions).map_err(io_error("protect", path))
}

/// Resolves a directory that must belong to the engine's account alone,
/// and checks it and every directory above it (specs/0002). The model
/// store root, the security log and the access store all go through it.
pub fn open_private_directory(directory: &Path) -> Result<PathBuf, StoreError> {
    let (directory, metadata) = resolve_protected_directory(directory)?;
    ensure_private_root(&directory, &metadata)?;
    Ok(directory)
}

/// Resolves the directory of a socket opened to one group (specs/0053,
/// SVC-9): it belongs to the engine's account, gives others nothing, and
/// gives the socket's own group search permission and nothing more, since
/// without it the group could not reach the socket. The directories above
/// it are checked as for a private directory.
#[cfg(unix)]
pub fn open_socket_directory_for_group(
    directory: &Path,
    socket_group: u32,
) -> Result<PathBuf, StoreError> {
    use std::os::unix::fs::MetadataExt;
    let (directory, metadata) = resolve_protected_directory(directory)?;
    check_socket_directory(
        &directory,
        metadata.uid(),
        metadata.gid(),
        metadata.mode(),
        engine_account(),
        socket_group,
    )?;
    Ok(directory)
}

#[cfg(unix)]
fn check_socket_directory(
    path: &Path,
    owner: u32,
    group: u32,
    mode: u32,
    engine_account: u32,
    socket_group: u32,
) -> Result<(), StoreError> {
    const GROUP_SEARCH_ONLY: u32 = 0o010;
    let group_searches_only = mode & 0o070 == GROUP_SEARCH_ONLY && group == socket_group;
    if mode & 0o007 != 0 || !group_searches_only {
        return Err(StoreError::SocketDirectoryNotShared {
            path: path.to_path_buf(),
            group,
            mode: mode & 0o777,
            socket_group,
        });
    }
    check_private_owner_and_mode(path, owner, mode & 0o700, engine_account)
}

fn resolve_protected_directory(directory: &Path) -> Result<(PathBuf, fs::Metadata), StoreError> {
    let directory = match fs::canonicalize(directory) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(StoreError::StoreRootMissing(directory.to_path_buf()));
        }
        Err(source) => {
            return Err(StoreError::Io {
                action: "resolve",
                path: directory.to_path_buf(),
                source,
            });
        }
    };
    let metadata = fs::symlink_metadata(&directory).map_err(io_error("inspect", &directory))?;
    if !metadata.is_dir() {
        return Err(StoreError::StoreRootMissing(directory));
    }
    ensure_ancestors_protected(&directory)?;
    Ok((directory, metadata))
}

/// Resolves the store root and checks it, every directory above it and
/// its subdirectories, so that only the engine's account can change what
/// the store holds.
fn open_private_root(root: &Path) -> Result<PathBuf, StoreError> {
    let root = open_private_directory(root)?;

    for subdirectory in [BUNDLES_DIRECTORY, STAGING_DIRECTORY] {
        let path = root.join(subdirectory);
        create_private_directory_if_missing(&path)?;
        let metadata = fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
        if !metadata.is_dir() {
            return Err(StoreError::StoreRootMissing(path));
        }
        ensure_private(&path, &metadata)?;
    }
    Ok(root)
}

/// Checks that a file outside the store, such as the site key file an
/// administration tool reads, belongs to the engine's account alone.
pub fn ensure_private_path(path: &Path) -> Result<(), StoreError> {
    let metadata = fs::symlink_metadata(path).map_err(io_error("inspect", path))?;
    ensure_private_file(path, &metadata)
}

pub(crate) fn ensure_private_file(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    if !metadata.is_file() {
        return Err(StoreError::NotARegularFile(path.to_path_buf()));
    }
    ensure_private(path, metadata)
}

#[cfg(unix)]
pub(crate) fn engine_account() -> u32 {
    rustix::process::geteuid().as_raw()
}

#[cfg(unix)]
fn set_private_file_mode(options: &mut fs::OpenOptions) {
    use std::os::unix::fs::OpenOptionsExt;
    options.mode(0o600);
}

#[cfg(unix)]
fn ensure_private(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    use std::os::unix::fs::MetadataExt;
    check_private_owner_and_mode(path, metadata.uid(), metadata.mode(), engine_account())
}

#[cfg(not(windows))]
pub(crate) fn ensure_private_root(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    ensure_private(path, metadata)
}

#[cfg(unix)]
fn check_private_owner_and_mode(
    path: &Path,
    owner: u32,
    mode: u32,
    engine_account: u32,
) -> Result<(), StoreError> {
    if owner != engine_account {
        return Err(StoreError::UntrustedOwner {
            path: path.to_path_buf(),
            owner,
            engine_account,
        });
    }
    let mode = mode & 0o777;
    if mode & 0o077 != 0 {
        return Err(StoreError::InsecurePermissions {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

/// Whoever can write to a directory above the store can rename the store
/// away and put their own in its place, so each one must belong to root or
/// the engine's account. Shared directories such as /tmp are accepted when
/// they carry the sticky bit, which stops other accounts renaming entries
/// they do not own.
#[cfg(unix)]
pub fn ensure_ancestors_protected(root: &Path) -> Result<(), StoreError> {
    use std::os::unix::fs::MetadataExt;
    let engine_account = engine_account();
    for ancestor in root.ancestors().skip(1) {
        let metadata = fs::metadata(ancestor).map_err(io_error("inspect", ancestor))?;
        check_ancestor_owner_and_mode(ancestor, metadata.uid(), metadata.mode(), engine_account)?;
    }
    Ok(())
}

#[cfg(unix)]
fn check_ancestor_owner_and_mode(
    ancestor: &Path,
    owner: u32,
    mode: u32,
    engine_account: u32,
) -> Result<(), StoreError> {
    const ROOT_ACCOUNT: u32 = 0;
    const STICKY_BIT: u32 = 0o1000;
    let mode = mode & 0o7777;
    let trusted_owner = owner == ROOT_ACCOUNT || owner == engine_account;
    let writable_by_others = mode & 0o022 != 0;
    let sticky = mode & STICKY_BIT != 0;
    if !trusted_owner || (writable_by_others && !sticky) {
        return Err(StoreError::UnprotectedAncestor {
            path: ancestor.to_path_buf(),
            owner,
            mode,
        });
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn engine_account_sid() -> Result<String, StoreError> {
    crate::windows_security::current_account_sid().map_err(StoreError::EngineAccountUnavailable)
}

#[cfg(windows)]
fn ensure_private(path: &Path, _metadata: &fs::Metadata) -> Result<(), StoreError> {
    let security = read_security_of_ordinary_entry(path)?;
    crate::windows_acl::check_store_entry(path, &security, &engine_account_sid()?)
}

#[cfg(windows)]
pub(crate) fn ensure_private_root(path: &Path, _metadata: &fs::Metadata) -> Result<(), StoreError> {
    let security = read_security_of_ordinary_entry(path)?;
    crate::windows_acl::check_store_root(path, &security, &engine_account_sid()?)
}

/// Network shares do not enforce Windows share modes, and a volume without
/// persistent ACLs cannot keep anyone out, so the store must sit on a local
/// drive letter on NTFS or ReFS (specs/0002, WIN-1).
#[cfg(windows)]
pub fn ensure_ancestors_protected(root: &Path) -> Result<(), StoreError> {
    use crate::windows_security::{open_for_inspection, volume_keeps_acls};
    use std::path::{Component, Prefix};

    let on_local_drive = matches!(
        root.components().next(),
        Some(Component::Prefix(prefix))
            if matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
    );
    if !on_local_drive {
        return Err(StoreError::NotOnLocalDrive(root.to_path_buf()));
    }
    // A root that does not exist yet, such as the home `anet setup` is about
    // to create (specs/0049, SET-3), will be made on its parent's volume, so
    // the parent is the one inspected; the Unix check reads only ancestors.
    let volume_entry = match fs::symlink_metadata(root) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => root.parent().unwrap_or(root),
        _ => root,
    };
    let root_handle = open_for_inspection(volume_entry).map_err(io_error("open", volume_entry))?;
    if !volume_keeps_acls(&root_handle).map_err(io_error("inspect the volume of", root))? {
        return Err(StoreError::VolumeWithoutAcls(root.to_path_buf()));
    }

    let engine_sid = engine_account_sid()?;
    for ancestor in root.ancestors().skip(1) {
        let security = read_security_of_ordinary_entry(ancestor)?;
        crate::windows_acl::check_ancestor(ancestor, &security, &engine_sid)?;
    }
    Ok(())
}

/// Opens the entry itself rather than what a junction or symbolic link
/// points at, and refuses it if it is one (specs/0002, WIN-2).
#[cfg(windows)]
fn read_security_of_ordinary_entry(
    path: &Path,
) -> Result<crate::windows_acl::SecurityInfo, StoreError> {
    use crate::windows_security::{is_reparse_point, open_for_inspection, read_security};
    let handle = open_for_inspection(path).map_err(io_error("open", path))?;
    if is_reparse_point(&handle).map_err(io_error("inspect", path))? {
        return Err(StoreError::ReparsePoint(path.to_path_buf()));
    }
    read_security(&handle).map_err(io_error("read the access rights of", path))
}

// Other platforms keep access rights in ways the store cannot check, so it
// refuses to open there rather than run without its access checks.
#[cfg(not(any(unix, windows)))]
fn set_private_file_mode(_options: &mut fs::OpenOptions) {}

#[cfg(not(any(unix, windows)))]
fn ensure_private(_path: &Path, _metadata: &fs::Metadata) -> Result<(), StoreError> {
    Err(StoreError::AccessChecksUnsupported {
        platform: std::env::consts::OS,
    })
}

#[cfg(not(any(unix, windows)))]
pub fn ensure_ancestors_protected(_root: &Path) -> Result<(), StoreError> {
    Err(StoreError::AccessChecksUnsupported {
        platform: std::env::consts::OS,
    })
}

#[cfg(unix)]
pub(crate) fn sync_directory(path: &Path) -> Result<(), StoreError> {
    fs::File::open(path)
        .and_then(|directory| directory.sync_all())
        .map_err(io_error("sync", path))
}

// The standard library cannot open a directory handle on Windows, and NTFS
// records renames in its metadata journal, so there is no directory sync.
#[cfg(not(unix))]
pub(crate) fn sync_directory(_path: &Path) -> Result<(), StoreError> {
    Ok(())
}

pub(crate) fn io_error(
    action: &'static str,
    path: &Path,
) -> impl FnOnce(std::io::Error) -> StoreError {
    let path = path.to_path_buf();
    move |source| StoreError::Io {
        action,
        path,
        source,
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    const ENGINE_ACCOUNT: u32 = 1000;
    const OTHER_ACCOUNT: u32 = 1001;
    const DIRECTORY: u32 = 0o040000;

    #[test]
    fn entry_owned_by_the_engine_account_is_accepted() {
        let result = check_private_owner_and_mode(
            Path::new("/store"),
            ENGINE_ACCOUNT,
            DIRECTORY | 0o700,
            ENGINE_ACCOUNT,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn entry_owned_by_another_account_is_refused() {
        for owner in [OTHER_ACCOUNT, 0] {
            let result = check_private_owner_and_mode(
                Path::new("/store"),
                owner,
                DIRECTORY | 0o700,
                ENGINE_ACCOUNT,
            );
            assert!(
                matches!(result, Err(StoreError::UntrustedOwner { .. })),
                "owner {owner} was accepted"
            );
        }
    }

    #[test]
    fn ancestor_owned_by_root_or_the_engine_account_is_accepted() {
        for owner in [0, ENGINE_ACCOUNT] {
            let result = check_ancestor_owner_and_mode(
                Path::new("/srv"),
                owner,
                DIRECTORY | 0o755,
                ENGINE_ACCOUNT,
            );
            assert!(result.is_ok(), "owner {owner} was refused");
        }
    }

    #[test]
    fn a_socket_directory_gives_only_its_own_group_search_permission() {
        const SOCKET_GROUP: u32 = 500;
        const OTHER_GROUP: u32 = 501;
        let check = |group: u32, mode: u32| {
            check_socket_directory(
                Path::new("/run/anet"),
                ENGINE_ACCOUNT,
                group,
                DIRECTORY | mode,
                ENGINE_ACCOUNT,
                SOCKET_GROUP,
            )
        };
        assert!(check(SOCKET_GROUP, 0o710).is_ok());
        for (group, mode) in [
            (SOCKET_GROUP, 0o700),
            (OTHER_GROUP, 0o710),
            (SOCKET_GROUP, 0o750),
            (SOCKET_GROUP, 0o730),
            (SOCKET_GROUP, 0o711),
            (SOCKET_GROUP, 0o701),
        ] {
            assert!(
                matches!(
                    check(group, mode),
                    Err(StoreError::SocketDirectoryNotShared { .. })
                ),
                "group {group} with mode {mode:o} was accepted"
            );
        }
        let owned_by_another = check_socket_directory(
            Path::new("/run/anet"),
            OTHER_ACCOUNT,
            SOCKET_GROUP,
            DIRECTORY | 0o710,
            ENGINE_ACCOUNT,
            SOCKET_GROUP,
        );
        assert!(matches!(
            owned_by_another,
            Err(StoreError::UntrustedOwner { .. })
        ));
    }

    #[test]
    fn ancestor_owned_by_another_account_is_refused() {
        for mode in [0o755, 0o1777] {
            let result = check_ancestor_owner_and_mode(
                Path::new("/srv"),
                OTHER_ACCOUNT,
                DIRECTORY | mode,
                ENGINE_ACCOUNT,
            );
            assert!(
                matches!(result, Err(StoreError::UnprotectedAncestor { .. })),
                "mode {mode:o} was accepted"
            );
        }
    }
}
