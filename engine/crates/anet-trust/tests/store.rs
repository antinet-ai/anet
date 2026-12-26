// These tests set up stores with Unix ownership and permission bits.
// tests/windows_store.rs covers Windows.
#![cfg(unix)]

use anet_test_support::AccessFixture;
use anet_trust::errors::{AccessError, StoreError, VerifyError};
use anet_trust::sign::{
    BundleSpec, sign_bundle_directory, sign_bundle_directory_with_digests, sign_next_version,
    sign_split_bundle_directory_with_digests,
};
use anet_trust::{
    BundleKind, DRAFTER_FILE_NAME, ENVELOPE_FILE_NAME, ModelRole, ModelStore, PROJECTOR_FILE_NAME,
    RolePatterns, SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair, SiteKey,
    TrustAnchor, TrustAnchors,
};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Site {
    sources: PathBuf,
    store_root: PathBuf,
    security_log: Arc<SecurityLog>,
    access: AccessFixture,
    vendor: SignerKeyPair,
    second_vendor: SignerKeyPair,
    site: SignerKeyPair,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let sources = workspace.path().join("sources");
        let store_root = workspace.path().join("store");
        let log_directory = workspace.path().join("security-log");
        fs::create_dir(&sources).unwrap();
        create_private_directory(&store_root);
        create_private_directory(&log_directory);
        let (security_log, _initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let access_log_directory = workspace.path().join("access-log");
        let access_directory = workspace.path().join("access");
        create_private_directory(&access_log_directory);
        create_private_directory(&access_directory);
        let (access_log, _) =
            SecurityLog::create(SecurityLogConfig::new(&access_log_directory)).unwrap();
        let access = AccessFixture::create(
            &access_directory,
            access_log,
            SiteKey::from_bytes([9u8; 32]),
        );
        Self {
            workspace: workspace.into(),
            sources,
            store_root,
            security_log,
            access,
            vendor: SignerKeyPair::generate().unwrap(),
            second_vendor: SignerKeyPair::generate().unwrap(),
            site: SignerKeyPair::generate().unwrap(),
        }
    }

    fn anchors(&self) -> TrustAnchors {
        TrustAnchors::new(vec![
            TrustAnchor::new(
                "vendor",
                self.vendor.public_keys().unwrap(),
                [BundleKind::Base],
                anet_trust::RolePatterns::every_role(),
            )
            .unwrap(),
            TrustAnchor::new(
                "second-vendor",
                self.second_vendor.public_keys().unwrap(),
                [BundleKind::Base],
                RolePatterns::parse("explanation,embedding").unwrap(),
            )
            .unwrap(),
            TrustAnchor::new(
                "site",
                self.site.public_keys().unwrap(),
                [BundleKind::Adapter],
                anet_trust::RolePatterns::every_role(),
            )
            .unwrap(),
        ])
        .unwrap()
    }

    fn store(&self) -> ModelStore {
        self.open_store(&self.store_root).unwrap()
    }

    fn open_store(&self, root: &Path) -> Result<ModelStore, StoreError> {
        ModelStore::new(
            root,
            self.anchors(),
            Arc::clone(&self.security_log),
            Arc::clone(&self.access.control),
        )
    }

    fn bundle(
        &self,
        name: &str,
        contents: &[u8],
        spec: BundleSpec,
        signer: &SignerKeyPair,
    ) -> (PathBuf, Sha256Digest) {
        let directory = self.sources.join(name);
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join(&spec.entry), contents).unwrap();
        let digest = sign_bundle_directory(&directory, &spec, signer).unwrap();
        (directory, digest)
    }

    fn base(&self, name: &str, version: u64) -> (PathBuf, Sha256Digest) {
        self.bundle(name, name.as_bytes(), base_spec(version), &self.vendor)
    }

    fn base_with_tokenizer(&self) -> (PathBuf, Sha256Digest) {
        let directory = self.sources.join("base-with-tokenizer");
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("model.gguf"), b"weights").unwrap();
        fs::write(directory.join("tokenizer.json"), b"{}").unwrap();
        let digest = sign_bundle_directory(&directory, &base_spec(1), &self.vendor).unwrap();
        (directory, digest)
    }
}

fn base_spec(version: u64) -> BundleSpec {
    BundleSpec {
        role: ModelRole::explanation(),
        kind: BundleKind::Base,
        version,
        base_bundle: None,
        entry: "model.gguf".to_string(),
    }
}

fn adapter_spec(version: u64, base: Sha256Digest) -> BundleSpec {
    BundleSpec {
        role: ModelRole::explanation(),
        kind: BundleKind::Adapter,
        version,
        base_bundle: Some(base),
        entry: "adapter.gguf".to_string(),
    }
}

fn create_private_directory(path: &Path) {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().mode(0o700).create(path).unwrap();
}

fn stored_file(site: &Site, digest: Sha256Digest, name: &str) -> PathBuf {
    site.store_root
        .join("bundles")
        .join(digest.to_string())
        .join(name)
}

fn overwrite_read_only(path: &Path, contents: &[u8]) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(path, contents).unwrap();
}

#[test]
fn imported_bundle_opens_with_its_metadata() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);

    let imported = store.import(&site.access.engineer, &source).unwrap();
    assert_eq!(imported, digest);

    let opened = store.verified_bundle(digest).unwrap();
    assert_eq!(opened.role(), ModelRole::explanation());
    assert_eq!(opened.kind(), BundleKind::Base);
    assert_eq!(opened.version(), 1);
    assert_eq!(opened.signer(), "vendor");
    assert_eq!(fs::read(opened.entry_path()).unwrap(), b"base-one");
}

#[test]
fn source_changed_after_signing_is_refused_on_import() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.base("base-one", 1);
    fs::write(source.join("model.gguf"), b"base-ONE").unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::FileDigestMismatch { .. })));
    // specs/0120 LCS-36: the copy that was refused is not left behind.
    let left_in_staging: Vec<_> = fs::read_dir(site.store_root.join("staging"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(left_in_staging.is_empty(), "{left_in_staging:?}");
}

#[test]
fn a_wrong_digest_given_at_signing_is_refused_on_import() {
    let site = Site::new();
    let store = site.store();
    let source = site.sources.join("given-digest");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("model.gguf"), b"weights").unwrap();
    sign_bundle_directory_with_digests(
        &source,
        &base_spec(1),
        &site.vendor,
        &[anet_trust::FileEntry {
            name: "model.gguf".to_string(),
            size: 7,
            sha256: Sha256Digest::of_bytes(b"WEIGHTS"),
        }],
    )
    .unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::FileDigestMismatch { .. })));
}

#[test]
fn source_that_grew_after_signing_is_refused_on_import() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.base("base-one", 1);
    fs::write(source.join("model.gguf"), b"base-one plus more").unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::FileSizeMismatch { .. })));
}

#[test]
fn stored_file_changed_after_import_is_refused_on_open() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    store.import(&site.access.engineer, &source).unwrap();

    overwrite_read_only(&stored_file(&site, digest, "model.gguf"), b"base-ONE");

    let result = store.verified_bundle(digest);
    assert!(matches!(result, Err(StoreError::FileDigestMismatch { .. })));
}

#[test]
fn stored_file_grown_after_import_is_refused_on_open() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    store.import(&site.access.engineer, &source).unwrap();

    overwrite_read_only(
        &stored_file(&site, digest, "model.gguf"),
        b"base-one plus more",
    );

    let result = store.verified_bundle(digest);
    assert!(matches!(result, Err(StoreError::FileSizeMismatch { .. })));
}

#[test]
fn every_stored_file_is_checked_not_only_the_entry() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base_with_tokenizer();
    store.import(&site.access.engineer, &source).unwrap();

    let bundle = store.verified_bundle(digest).unwrap();
    assert_eq!(fs::read(bundle.entry_path()).unwrap(), b"weights");
    drop(bundle);

    overwrite_read_only(&stored_file(&site, digest, "tokenizer.json"), b"[]");
    let result = store.verified_bundle(digest);
    assert!(matches!(
        result,
        Err(StoreError::FileDigestMismatch { name }) if name == "tokenizer.json"
    ));
}

#[test]
fn every_listed_file_is_reachable_through_the_bundle() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base_with_tokenizer();
    store.import(&site.access.engineer, &source).unwrap();

    let bundle = store.verified_bundle(digest).unwrap();
    let read_listed = |name| fs::read(bundle.file_path(name).unwrap()).unwrap();
    assert_eq!(read_listed("model.gguf"), b"weights");
    assert_eq!(read_listed("tokenizer.json"), b"{}");
    assert!(bundle.file_path("vocab.txt").is_none());
    assert_eq!(Some(bundle.entry_path()), bundle.file_path("model.gguf"));
}

/// specs/0146, BDS-3: a drafter rides in the bundle as a projector does, listed,
/// signed and verified with it.
#[test]
fn a_drafter_and_a_projector_are_listed_and_verified_with_the_bundle() {
    let site = Site::new();
    let store = site.store();
    let directory = site.sources.join("with-drafter");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("model.gguf"), b"weights").unwrap();
    fs::write(directory.join(PROJECTOR_FILE_NAME), b"projector").unwrap();
    fs::write(directory.join(DRAFTER_FILE_NAME), b"drafter").unwrap();
    let digest = sign_bundle_directory(&directory, &base_spec(1), &site.vendor).unwrap();
    store.import(&site.access.engineer, &directory).unwrap();
    let (plain_source, plain) = site.base("plain", 2);
    store.import(&site.access.engineer, &plain_source).unwrap();

    let listed = store.list(&site.access.engineer).unwrap();
    let summary = |wanted| {
        listed
            .iter()
            .find(|bundle| bundle.digest == wanted)
            .unwrap()
    };
    let drafter = fs::read(stored_file(&site, digest, DRAFTER_FILE_NAME)).unwrap();
    assert_eq!(
        summary(digest).drafter_digest,
        Some(Sha256Digest::of_bytes(&drafter))
    );
    assert_eq!(
        summary(digest).projector_path,
        Some(fs::canonicalize(stored_file(&site, digest, PROJECTOR_FILE_NAME)).unwrap())
    );
    assert_eq!(summary(plain).drafter_digest, None);
    assert_eq!(summary(plain).projector_path, None);

    let bundle = store.verified_bundle(digest).unwrap();
    assert_eq!(
        fs::read(bundle.file_path(DRAFTER_FILE_NAME).unwrap()).unwrap(),
        b"drafter"
    );
    drop(bundle);

    let mut bundle = store.verified_bundle_chunked(digest).unwrap();
    assert_eq!(bundle.entry_name(), "model.gguf");
    let drafter = bundle.take_drafter().expect("the bundle lists a drafter");
    assert!(bundle.drafter().is_none());
    assert!(bundle.file_path(DRAFTER_FILE_NAME).is_none());
    assert_eq!(
        Some(bundle.entry_path()),
        bundle.file_path("model.gguf"),
        "taking the drafter moved no other file"
    );
    drop(bundle);
    assert_eq!(drafter.digest(), Sha256Digest::of_bytes(b"drafter"));
    assert_eq!(drafter.bytes(), 7);
    assert_eq!(fs::read(drafter.path()).unwrap(), b"drafter");
    assert!(
        !drafter.is_sealed_in_memory(),
        "a drafter read in chunks needs no copy in memory"
    );
    #[cfg(any(target_os = "linux", target_os = "android"))]
    assert!(drafter.chunks().is_some());
    drop(drafter);

    overwrite_read_only(&stored_file(&site, digest, DRAFTER_FILE_NAME), b"Drafter");
    assert!(matches!(
        store.verified_bundle(digest),
        Err(StoreError::FileDigestMismatch { name }) if name == DRAFTER_FILE_NAME
    ));
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn non_entry_file_changed_after_verification_does_not_change_what_loads() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base_with_tokenizer();
    store.import(&site.access.engineer, &source).unwrap();
    let bundle = store.verified_bundle(digest).unwrap();

    overwrite_read_only(&stored_file(&site, digest, "tokenizer.json"), b"[]");

    assert_eq!(
        fs::read(bundle.file_path("tokenizer.json").unwrap()).unwrap(),
        b"{}"
    );
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn every_file_is_sealed_against_any_change() {
    use rustix::fs::{SealFlags, fcntl_get_seals};
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base_with_tokenizer();
    store.import(&site.access.engineer, &source).unwrap();
    let bundle = store.verified_bundle(digest).unwrap();
    assert!(bundle.is_sealed_in_memory());

    // F_SEAL_FUTURE_WRITE would not do: a writable mapping made before
    // sealing keeps working under it, so the copy could change after it
    // was hashed.
    let required = SealFlags::SHRINK | SealFlags::GROW | SealFlags::WRITE | SealFlags::SEAL;
    for name in ["model.gguf", "tokenizer.json"] {
        let file = fs::File::open(bundle.file_path(name).unwrap()).unwrap();
        let seals = fcntl_get_seals(&file).unwrap();
        assert!(seals.contains(required), "{name} has seals {seals:?}");
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn stored_file_changed_after_verification_does_not_change_what_loads() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    store.import(&site.access.engineer, &source).unwrap();
    let bundle = store.verified_bundle(digest).unwrap();

    overwrite_read_only(&stored_file(&site, digest, "model.gguf"), b"base-ONE");

    assert_eq!(fs::read(bundle.entry_path()).unwrap(), b"base-one");
}

#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn verified_entry_cannot_be_written() {
    use std::io::Write;
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    store.import(&site.access.engineer, &source).unwrap();
    let bundle = store.verified_bundle(digest).unwrap();

    let write_result = fs::OpenOptions::new()
        .write(true)
        .open(bundle.entry_path())
        .and_then(|mut entry| entry.write_all(b"base-ONE"));
    assert!(write_result.is_err());
    assert_eq!(fs::read(bundle.entry_path()).unwrap(), b"base-one");
}

#[test]
fn extra_file_in_source_is_refused() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.base("base-one", 1);
    fs::write(source.join("payload.so"), b"not signed").unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::UnlistedFile(_))));
}

#[test]
fn macos_metadata_in_source_is_refused_and_named() {
    for name in [".DS_Store", "._model.gguf"] {
        let site = Site::new();
        let store = site.store();
        let (source, _) = site.base("base-one", 1);
        fs::write(source.join(name), b"finder metadata").unwrap();

        let result = store.import(&site.access.engineer, &source);
        assert!(
            matches!(&result, Err(StoreError::MacosMetadataFile(path)) if path.ends_with(name)),
            "{name} gave {result:?}"
        );
        let message = result.unwrap_err().to_string();
        assert!(message.contains(name) && message.contains("delete it"));

        fs::remove_file(source.join(name)).unwrap();
        store.import(&site.access.engineer, &source).unwrap();
    }
}

#[test]
fn older_or_equal_versions_are_refused() {
    let site = Site::new();
    let store = site.store();
    store
        .import(&site.access.engineer, &site.base("base-two", 2).0)
        .unwrap();

    let older = store.import(&site.access.engineer, &site.base("base-one", 1).0);
    assert!(matches!(
        older,
        Err(StoreError::VersionNotNewer { highest: 2, .. })
    ));

    let reused = store.import(&site.access.engineer, &site.base("base-two-again", 2).0);
    assert!(matches!(
        reused,
        Err(StoreError::VersionReusedWithDifferentContents { version: 2, .. })
    ));

    store
        .import(&site.access.engineer, &site.base("base-three", 3).0)
        .unwrap();
}

#[test]
fn version_history_is_kept_per_signer() {
    let site = Site::new();
    let store = site.store();
    store
        .import(&site.access.engineer, &site.base("vendor-max", u64::MAX).0)
        .unwrap();

    let (second_source, _) = site.bundle(
        "second-vendor-one",
        b"second-vendor-one",
        base_spec(1),
        &site.second_vendor,
    );
    store.import(&site.access.engineer, &second_source).unwrap();

    let older_from_vendor = store.import(&site.access.engineer, &site.base("vendor-one", 1).0);
    assert!(matches!(
        older_from_vendor,
        Err(StoreError::VersionNotNewer {
            highest: u64::MAX,
            ..
        })
    ));

    let (second_reused, _) = site.bundle(
        "second-vendor-one-again",
        b"second-vendor-one-again",
        base_spec(1),
        &site.second_vendor,
    );
    let reused = store.import(&site.access.engineer, &second_reused);
    assert!(matches!(
        reused,
        Err(StoreError::VersionReusedWithDifferentContents { signer, version: 1, .. })
            if signer == "second-vendor"
    ));
}

#[test]
fn every_imported_version_stays_available_for_rollback() {
    let site = Site::new();
    let store = site.store();
    let (first_source, first) = site.base("base-one", 1);
    store.import(&site.access.engineer, &first_source).unwrap();
    store
        .import(&site.access.engineer, &site.base("base-two", 2).0)
        .unwrap();

    assert_eq!(store.verified_bundle(first).unwrap().version(), 1);
}

#[test]
fn reimporting_the_same_bundle_is_refused() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    store.import(&site.access.engineer, &source).unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::AlreadyImported(found)) if found == digest));
}

#[test]
fn site_key_cannot_sign_a_base_model() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.bundle("forged-base", b"forged", base_spec(1), &site.site);

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(
        result,
        Err(StoreError::SignerNotAllowed {
            kind: BundleKind::Base,
            ..
        })
    ));
}

fn detector_spec(version: u64) -> BundleSpec {
    BundleSpec {
        role: ModelRole::new("detector-7982161").unwrap(),
        kind: BundleKind::Base,
        version,
        base_bundle: None,
        entry: "config.json".to_string(),
    }
}

fn logged_events(site: &Site, name: &str) -> Vec<serde_json::Value> {
    let head = site.security_log.head().unwrap();
    let mut exported = Vec::new();
    anet_trust::security_log::export_records(
        &site.workspace.path().join("security-log"),
        1,
        head.seq,
        &mut exported,
    )
    .unwrap();
    exported
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
        .filter(|record| record["event"] == name)
        .collect()
}

#[test]
fn a_signer_may_sign_only_the_roles_its_anchor_names() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.bundle("detector", b"{}", detector_spec(1), &site.second_vendor);

    let result = store.import(&site.access.engineer, &source);
    assert!(
        matches!(&result, Err(StoreError::SignerRoleNotAllowed { signer, role })
            if signer == "second-vendor" && role.as_str() == "detector-7982161"),
        "{result:?}"
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .starts_with("role_not_allowed")
    );
    let refusals = logged_events(&site, "bundle_import_refused");
    let refusal = refusals.last().unwrap();
    assert!(
        refusal["fields"]["error"]
            .as_str()
            .unwrap()
            .starts_with("role_not_allowed")
    );
    assert_eq!(refusal["fields"]["principal"].as_str().unwrap().len(), 64);

    let (allowed, _) = site.bundle("explanation", b"weights", base_spec(1), &site.second_vendor);
    store.import(&site.access.engineer, &allowed).unwrap();
    let imported = logged_events(&site, "bundle_imported");
    assert_eq!(
        imported.last().unwrap()["fields"]["principal"],
        refusal["fields"]["principal"],
        "the import names who imported"
    );
}

#[test]
fn a_bundle_whose_signer_lost_the_role_is_refused_on_open() {
    let site = Site::new();
    let (source, digest) = site.bundle("detector", b"{}", detector_spec(1), &site.vendor);
    site.store().import(&site.access.engineer, &source).unwrap();

    let narrowed = ModelStore::new(
        &site.store_root,
        TrustAnchors::new(vec![
            TrustAnchor::new(
                "vendor",
                site.vendor.public_keys().unwrap(),
                [BundleKind::Base],
                RolePatterns::parse("explanation").unwrap(),
            )
            .unwrap(),
        ])
        .unwrap(),
        Arc::clone(&site.security_log),
        Arc::clone(&site.access.control),
    )
    .unwrap();
    let result = narrowed.verified_bundle(digest);
    assert!(
        matches!(result, Err(StoreError::SignerRoleNotAllowed { .. })),
        "{result:?}"
    );
}

#[test]
fn untrusted_signer_is_refused() {
    let site = Site::new();
    let store = site.store();
    let stranger = SignerKeyPair::generate().unwrap();
    let (source, _) = site.bundle("stranger", b"stranger", base_spec(1), &stranger);

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(
        result,
        Err(StoreError::Verify(VerifyError::UnknownSigner))
    ));
}

#[test]
fn adapter_needs_its_base_in_the_store() {
    let site = Site::new();
    let store = site.store();
    let (base_source, base) = site.base("base-one", 1);
    let adapter_spec = adapter_spec(1, base);
    let (adapter_source, adapter) =
        site.bundle("adapter-one", b"adapter", adapter_spec, &site.site);

    let missing = store.import(&site.access.engineer, &adapter_source);
    assert!(matches!(missing, Err(StoreError::BaseBundleMissing(found)) if found == base));

    store.import(&site.access.engineer, &base_source).unwrap();
    store
        .import(&site.access.engineer, &adapter_source)
        .unwrap();
    let opened = store.verified_bundle(adapter).unwrap();
    assert_eq!(opened.base_bundle(), Some(base));
    assert_eq!(opened.signer(), "site");
}

#[test]
fn adapter_cannot_sit_on_another_adapter() {
    let site = Site::new();
    let store = site.store();
    let (base_source, base) = site.base("base-one", 1);
    store.import(&site.access.engineer, &base_source).unwrap();
    let (first_source, first) =
        site.bundle("adapter-one", b"one", adapter_spec(1, base), &site.site);
    store.import(&site.access.engineer, &first_source).unwrap();

    let (second_source, _) = site.bundle("adapter-two", b"two", adapter_spec(2, first), &site.site);
    let result = store.import(&site.access.engineer, &second_source);
    assert!(matches!(result, Err(StoreError::BaseBundleMismatch { .. })));
}

#[test]
fn deleted_state_file_blocks_further_imports() {
    let site = Site::new();
    let store = site.store();
    store
        .import(&site.access.engineer, &site.base("base-two", 2).0)
        .unwrap();
    fs::remove_file(site.store_root.join("state.json")).unwrap();

    let result = store.import(&site.access.engineer, &site.base("base-one", 1).0);
    assert!(matches!(result, Err(StoreError::StateFileMissing(_))));
}

#[test]
fn envelope_swapped_between_bundles_is_refused_on_open() {
    let site = Site::new();
    let store = site.store();
    let (first_source, first) = site.base("base-one", 1);
    let (second_source, _) = site.base("base-two", 2);
    store.import(&site.access.engineer, &first_source).unwrap();
    store.import(&site.access.engineer, &second_source).unwrap();

    let first_envelope = stored_file(&site, first, ENVELOPE_FILE_NAME);
    overwrite_read_only(
        &first_envelope,
        &fs::read(second_source.join(ENVELOPE_FILE_NAME)).unwrap(),
    );

    let result = store.verified_bundle(first);
    assert!(matches!(
        result,
        Err(StoreError::BundleDigestMismatch { .. })
    ));
}

#[test]
fn store_reachable_by_group_or_others_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::new();
    for mode in [0o770, 0o750, 0o705] {
        fs::set_permissions(&site.store_root, fs::Permissions::from_mode(mode)).unwrap();
        let result = site.open_store(&site.store_root);
        assert!(
            matches!(result, Err(StoreError::InsecurePermissions { .. })),
            "mode {mode:o} was accepted"
        );
    }
}

#[test]
fn store_under_a_directory_others_can_write_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::new();
    let shared = site.workspace.path().join("shared");
    fs::create_dir(&shared).unwrap();
    let nested_store = shared.join("store");
    create_private_directory(&nested_store);

    fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
    let result = site.open_store(&nested_store);
    assert!(matches!(
        result,
        Err(StoreError::UnprotectedAncestor { .. })
    ));

    fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
    site.open_store(&nested_store).unwrap();
}

#[test]
fn state_and_lock_files_are_private() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::new();
    let store = site.store();
    store
        .import(&site.access.engineer, &site.base("base-one", 1).0)
        .unwrap();

    for name in ["state.json", "store.lock"] {
        let mode = fs::metadata(site.store_root.join(name))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "{name} has mode {mode:o}");
    }
}

#[test]
fn state_file_others_can_reach_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::new();
    let store = site.store();
    store
        .import(&site.access.engineer, &site.base("base-one", 1).0)
        .unwrap();
    fs::set_permissions(
        site.store_root.join("state.json"),
        fs::Permissions::from_mode(0o644),
    )
    .unwrap();

    let result = store.import(&site.access.engineer, &site.base("base-two", 2).0);
    assert!(matches!(
        result,
        Err(StoreError::InsecurePermissions { .. })
    ));
}

#[test]
fn symlinked_source_file_is_refused() {
    let site = Site::new();
    let store = site.store();
    let (source, _) = site.base("base-one", 1);
    let outside = site.sources.join("outside.gguf");
    fs::rename(source.join("model.gguf"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, source.join("model.gguf")).unwrap();

    let result = store.import(&site.access.engineer, &source);
    assert!(matches!(result, Err(StoreError::NotARegularFile(_))));
}

/// specs/0005, DEC-6: a listed file read into memory is checked against
/// its signed digest as it is read. On Linux the sealed copy is immune to a
/// change of the stored file; elsewhere the change is caught at the read.
#[test]
fn read_file_returns_only_the_signed_bytes() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base_with_tokenizer();
    store.import(&site.access.engineer, &source).unwrap();
    let bundle = store.verified_bundle(digest).unwrap();
    assert_eq!(bundle.read_file("tokenizer.json").unwrap(), b"{}");
    assert_eq!(bundle.read_file("model.gguf").unwrap(), b"weights");
    assert!(matches!(
        bundle.read_file("vocab.txt"),
        Err(StoreError::FileNotListed(name)) if name == "vocab.txt"
    ));

    overwrite_read_only(&stored_file(&site, digest, "tokenizer.json"), b"[]");
    let after_change = bundle.read_file("tokenizer.json");
    if bundle.is_sealed_in_memory() {
        assert_eq!(after_change.unwrap(), b"{}");
    } else {
        assert!(matches!(
            after_change,
            Err(StoreError::FileDigestMismatch { name }) if name == "tokenizer.json"
        ));
    }
}

/// specs/0014, ACC-23: an import runs only for a principal permitted
/// `ImportBundle`; the refusal is the access layer's.
#[test]
fn import_needs_the_import_permit() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("base-one", 1);
    for session in [
        &site.access.observer,
        &site.access.operator,
        &site.access.supervisor,
        &site.access.security_admin,
        &site.access.product,
        &site.access.audit,
    ] {
        let result = store.import(session, &source);
        assert!(
            matches!(
                &result,
                Err(StoreError::Access(AccessError::Refused {
                    action: anet_trust::Action::ImportBundle,
                    ..
                }))
            ),
            "{} imported: {result:?}",
            session.principal()
        );
    }
    assert_eq!(
        store.import(&site.access.training, &source).unwrap(),
        digest
    );
}

#[test]
fn a_bundle_that_no_longer_verifies_is_left_out_of_the_listing_and_recorded() {
    let site = Site::new();
    let store = site.store();
    let (kept_source, kept) = site.base("kept", 1);
    let (broken_source, broken) = site.base("broken", 2);
    store.import(&site.access.engineer, &kept_source).unwrap();
    store.import(&site.access.engineer, &broken_source).unwrap();
    overwrite_read_only(
        &stored_file(&site, broken, ENVELOPE_FILE_NAME),
        b"not an envelope",
    );

    let listed = store.list(&site.access.engineer).unwrap();

    assert_eq!(
        listed
            .iter()
            .map(|bundle| bundle.digest)
            .collect::<Vec<_>>(),
        vec![kept]
    );
    let failures = logged_events(&site, "bundle_verification_failed");
    let failure = failures.last().expect("the broken bundle is recorded");
    assert_eq!(
        failure["fields"]["bundle"].as_str(),
        Some(broken.to_string().as_str())
    );
}

#[test]
fn an_envelope_moved_under_another_bundle_name_is_left_out_of_the_listing() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("moved", 1);
    store.import(&site.access.engineer, &source).unwrap();
    let bundles = site.store_root.join("bundles");
    let other_name = Sha256Digest::of_bytes(b"another bundle").to_string();
    fs::rename(bundles.join(digest.to_string()), bundles.join(&other_name)).unwrap();

    assert!(store.list(&site.access.engineer).unwrap().is_empty());
    let failures = logged_events(&site, "bundle_verification_failed");
    assert_eq!(
        failures.last().unwrap()["fields"]["bundle"].as_str(),
        Some(other_name.as_str())
    );
}

#[test]
fn a_stored_bundle_is_removed_by_digest_and_recorded() {
    let site = Site::new();
    let store = site.store();
    let (older_source, older) = site.base("older", 1);
    let (newer_source, newer) = site.base("newer", 2);
    store.import(&site.access.engineer, &older_source).unwrap();
    store.import(&site.access.engineer, &newer_source).unwrap();

    store
        .remove(&site.access.engineer, older, &BTreeSet::new())
        .unwrap();

    assert!(!store.contains(older).unwrap());
    assert!(
        !site
            .store_root
            .join("staging")
            .join(format!("removing-{older}"))
            .exists()
    );
    assert_eq!(
        store
            .list(&site.access.engineer)
            .unwrap()
            .iter()
            .map(|bundle| bundle.digest)
            .collect::<Vec<_>>(),
        vec![newer]
    );
    let removals = logged_events(&site, "bundle_removed");
    let removal = removals.last().expect("the removal is recorded");
    assert_eq!(
        removal["fields"]["bundle"].as_str(),
        Some(older.to_string().as_str())
    );
    assert_eq!(removal["fields"]["principal"].as_str().unwrap().len(), 64);
    assert_eq!(removal["fields"]["version"], 1);
}

#[test]
fn removing_the_newest_bundle_does_not_let_an_older_version_back_in() {
    let site = Site::new();
    let store = site.store();
    let (older_source, _) = site.base("older", 1);
    let (newer_source, newer) = site.base("newer", 2);
    store.import(&site.access.engineer, &newer_source).unwrap();
    store
        .remove(&site.access.engineer, newer, &BTreeSet::new())
        .unwrap();

    let result = store.import(&site.access.engineer, &older_source);
    assert!(
        matches!(result, Err(StoreError::VersionNotNewer { highest: 2, .. })),
        "{result:?}"
    );
}

#[test]
fn a_loaded_bundle_is_refused_removal_until_it_is_unloaded() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("loaded", 1);
    store.import(&site.access.engineer, &source).unwrap();

    let result = store.remove(&site.access.engineer, digest, &BTreeSet::from([digest]));

    assert!(
        matches!(result, Err(StoreError::BundleLoaded(refused)) if refused == digest),
        "{result:?}"
    );
    assert!(store.contains(digest).unwrap());
    let refusals = logged_events(&site, "bundle_removal_refused");
    assert_eq!(
        refusals.last().unwrap()["fields"]["bundle"].as_str(),
        Some(digest.to_string().as_str())
    );
    store
        .remove(&site.access.engineer, digest, &BTreeSet::new())
        .unwrap();
    assert!(!store.contains(digest).unwrap());
}

#[test]
fn a_base_is_refused_removal_while_an_adapter_on_it_is_stored() {
    let site = Site::new();
    let store = site.store();
    let (base_source, base) = site.base("base", 1);
    store.import(&site.access.engineer, &base_source).unwrap();
    let (adapter_source, adapter) =
        site.bundle("adapter", b"adapter", adapter_spec(1, base), &site.site);
    store
        .import(&site.access.engineer, &adapter_source)
        .unwrap();

    let result = store.remove(&site.access.engineer, base, &BTreeSet::new());
    assert!(
        matches!(result, Err(StoreError::BundleIsBase { base: refused, adapter: named })
            if refused == base && named == adapter),
        "{result:?}"
    );

    store
        .remove(&site.access.engineer, adapter, &BTreeSet::new())
        .unwrap();
    store
        .remove(&site.access.engineer, base, &BTreeSet::new())
        .unwrap();
}

#[test]
fn a_bundle_that_no_longer_verifies_can_be_removed() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("broken", 1);
    store.import(&site.access.engineer, &source).unwrap();
    overwrite_read_only(
        &stored_file(&site, digest, ENVELOPE_FILE_NAME),
        b"not an envelope",
    );

    store
        .remove(&site.access.engineer, digest, &BTreeSet::new())
        .unwrap();

    assert!(!store.contains(digest).unwrap());
    let removals = logged_events(&site, "bundle_removed");
    assert!(removals.last().unwrap()["fields"]["unverified"].is_string());
}

#[test]
fn removal_needs_the_store_changing_permit() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = site.base("kept", 1);
    store.import(&site.access.engineer, &source).unwrap();
    for session in [
        &site.access.observer,
        &site.access.operator,
        &site.access.supervisor,
        &site.access.security_admin,
        &site.access.product,
        &site.access.audit,
    ] {
        let result = store.remove(session, digest, &BTreeSet::new());
        assert!(
            matches!(
                &result,
                Err(StoreError::Access(AccessError::Refused {
                    action: anet_trust::Action::ImportBundle,
                    ..
                }))
            ),
            "{} removed: {result:?}",
            session.principal()
        );
    }
    assert!(store.contains(digest).unwrap());
    let result = store.remove(
        &site.access.engineer,
        Sha256Digest::of_bytes(b"absent"),
        &BTreeSet::new(),
    );
    assert!(
        matches!(result, Err(StoreError::BundleNotFound(_))),
        "{result:?}"
    );
}

/// specs/0147, TWI-13: an import with no version takes one past the highest
/// its signer ever imported for the role, also once that bundle is removed,
/// so a removed version is never handed out again.
#[test]
fn the_next_free_version_is_past_every_version_ever_imported() {
    let site = Site::new();
    let store = site.store();
    let vendor = site.vendor.public_keys().unwrap().key_ids();
    let next = |store: &ModelStore| {
        store
            .next_version(
                &site.access.engineer,
                &ModelRole::explanation(),
                BundleKind::Base,
                &vendor,
            )
            .unwrap()
    };
    assert_eq!(next(&store), 1);

    let (first, _) = site.base("base-one", 1);
    store.import(&site.access.engineer, &first).unwrap();
    let (second, second_digest) = site.base("base-two", next(&store));
    store.import(&site.access.engineer, &second).unwrap();
    assert_eq!(next(&store), 3);

    store
        .remove(&site.access.engineer, second_digest, &BTreeSet::new())
        .unwrap();
    assert_eq!(next(&store), 3);
    assert_eq!(
        store
            .next_version(
                &site.access.engineer,
                &ModelRole::embedding(),
                BundleKind::Base,
                &vendor,
            )
            .unwrap(),
        1
    );
}

const SPLIT_PARTS: [&str; 3] = [
    "model.gguf",
    "model-part-00002.gguf",
    "model-part-00003.gguf",
];

fn split_source(site: &Site) -> (PathBuf, Sha256Digest) {
    let directory = site.sources.join("split");
    fs::create_dir(&directory).unwrap();
    for (index, name) in SPLIT_PARTS.iter().enumerate() {
        fs::write(directory.join(name), format!("part {}", index + 1)).unwrap();
    }
    let parts = SPLIT_PARTS.map(str::to_string);
    let digest = sign_split_bundle_directory_with_digests(
        &directory,
        &base_spec(1),
        &parts,
        &site.vendor,
        &[],
    )
    .unwrap();
    (directory, digest)
}

fn one_file_source(site: &Site, name: &str) -> PathBuf {
    let directory = site.sources.join(format!("alone-{name}"));
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join(name), b"drafter").unwrap();
    directory
}

/// specs/0174, DRM-22: the next version of a stored model is made from the
/// model's own files and a drafter, and the version before it stays.
#[test]
fn a_next_version_takes_its_files_from_the_stored_one() {
    let site = Site::new();
    let store = site.store();
    let (source, held) = split_source(&site);
    store.import(&site.access.engineer, &source).unwrap();
    let drafter = one_file_source(&site, DRAFTER_FILE_NAME);

    let manifest = store.stored_manifest(held).unwrap();
    let digest = sign_next_version(&drafter, &manifest, 2, &site.vendor, &[]).unwrap();
    let imported = store
        .import_next_version(&site.access.engineer, &drafter, held)
        .unwrap();
    assert_eq!(imported, digest);

    let next = store.verified_bundle(digest).unwrap();
    let before = store.verified_bundle(held).unwrap();
    assert_eq!(next.version(), 2);
    assert_eq!(next.model_part_names(), before.model_part_names());
    for (part, of_before) in next
        .model_part_paths()
        .iter()
        .zip(before.model_part_paths())
    {
        assert_eq!(fs::read(part).unwrap(), fs::read(of_before).unwrap());
    }
    assert_eq!(next.read_file(DRAFTER_FILE_NAME).unwrap(), b"drafter");
    assert_eq!(before.file_path(DRAFTER_FILE_NAME), None);
}

/// What was stored is hashed again as it is copied, so a file damaged since
/// is not signed over.
#[test]
fn a_next_version_of_a_damaged_model_is_refused_and_leaves_nothing() {
    let site = Site::new();
    let store = site.store();
    let (source, held) = site.base("held", 1);
    store.import(&site.access.engineer, &source).unwrap();
    let drafter = one_file_source(&site, DRAFTER_FILE_NAME);
    let manifest = store.stored_manifest(held).unwrap();
    let digest = sign_next_version(&drafter, &manifest, 2, &site.vendor, &[]).unwrap();
    overwrite_read_only(&stored_file(&site, held, "model.gguf"), b"HELD");

    let refused = store.import_next_version(&site.access.engineer, &drafter, held);
    assert!(
        matches!(refused, Err(StoreError::FileDigestMismatch { .. })),
        "{refused:?}"
    );
    assert!(!store.contains(digest).unwrap());
}

#[test]
fn a_next_version_needs_the_bundle_it_follows() {
    let site = Site::new();
    let store = site.store();
    let (source, held) = site.base("held", 1);
    store.import(&site.access.engineer, &source).unwrap();
    let manifest = store.stored_manifest(held).unwrap();
    let drafter = one_file_source(&site, DRAFTER_FILE_NAME);
    sign_next_version(&drafter, &manifest, 2, &site.vendor, &[]).unwrap();
    store
        .remove(&site.access.engineer, held, &BTreeSet::new())
        .unwrap();
    let refused = store.import_next_version(&site.access.engineer, &drafter, held);
    assert!(
        matches!(refused, Err(StoreError::BundleNotFound(missing)) if missing == held),
        "{refused:?}"
    );

    let twice = one_file_source(&site, "model.gguf");
    let refused = sign_next_version(&twice, &manifest, 3, &site.vendor, &[]);
    assert!(refused.unwrap_err().to_string().contains("model.gguf"));
}

/// specs/0154, SPL-2 and SPL-3: a split model's parts are signed in order,
/// listed with the bundle, reachable in order through the verified bundle,
/// and each is verified as the entry is.
#[test]
fn a_split_bundle_lists_and_verifies_every_part_in_order() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = split_source(&site);
    store.import(&site.access.engineer, &source).unwrap();

    let listed = store.list(&site.access.engineer).unwrap();
    let expected_paths = SPLIT_PARTS
        .iter()
        .map(|name| fs::canonicalize(stored_file(&site, digest, name)).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(listed[0].part_paths, expected_paths);

    let bundle = store.verified_bundle(digest).unwrap();
    assert_eq!(bundle.model_part_names(), SPLIT_PARTS.to_vec());
    let contents = bundle
        .model_part_paths()
        .into_iter()
        .map(|path| fs::read(path).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        contents,
        vec![b"part 1".to_vec(), b"part 2".to_vec(), b"part 3".to_vec()]
    );
    drop(bundle);

    let (plain_source, plain) = site.base("plain", 2);
    store.import(&site.access.engineer, &plain_source).unwrap();
    let plain_bundle = store.verified_bundle(plain).unwrap();
    assert_eq!(plain_bundle.model_part_names(), vec!["model.gguf"]);
    drop(plain_bundle);

    overwrite_read_only(
        &stored_file(&site, digest, "model-part-00002.gguf"),
        b"part X",
    );
    assert!(matches!(
        store.verified_bundle(digest),
        Err(StoreError::FileDigestMismatch { name }) if name == "model-part-00002.gguf"
    ));
}

/// specs/0154, SPL-3: where sealed copies are made, every part of a split
/// model is chunk-verified as the entry is, and no part is copied whole.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn every_part_of_a_split_bundle_is_chunk_verified() {
    let site = Site::new();
    let store = site.store();
    let (source, digest) = split_source(&site);
    store.import(&site.access.engineer, &source).unwrap();

    let bundle = store.verified_bundle_chunked(digest).unwrap();
    let chunks = bundle
        .model_part_chunks()
        .expect("every part is chunk-verified");
    assert_eq!(chunks.len(), SPLIT_PARTS.len());
    assert_eq!(bundle.model_part_files().len(), SPLIT_PARTS.len());
}

/// specs/0154, SPL-2: the parts are checked before any file is hashed.
#[test]
fn a_split_bundle_with_a_part_it_does_not_hold_is_not_signed() {
    let site = Site::new();
    let directory = site.sources.join("missing-part");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("model.gguf"), b"part 1").unwrap();
    let parts = [
        "model.gguf".to_string(),
        "model-part-00002.gguf".to_string(),
    ];
    let result = sign_split_bundle_directory_with_digests(
        &directory,
        &base_spec(1),
        &parts,
        &site.vendor,
        &[],
    );
    assert!(matches!(
        result,
        Err(anet_trust::errors::SignError::Manifest(
            anet_trust::errors::ManifestError::PartNotListed(name)
        )) if name == "model-part-00002.gguf"
    ));
    assert!(!directory.join(anet_trust::ENVELOPE_FILE_NAME).exists());
}
