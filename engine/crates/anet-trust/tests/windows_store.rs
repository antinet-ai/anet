// The model store on Windows (specs/0002). These run only on a real Windows
// machine. Tests that need more than an ordinary account on a local NTFS
// drive are ignored by default and say what they need; run them with
// `--ignored` once that is set up. Running the whole suite again as
// LocalSystem (for example with `psexec -s`) and as a virtual service
// account covers the other accounts WIN-6 lists.
#![cfg(windows)]

use anet_trust::errors::{SecurityLogError, StoreError};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::windows_security::{create_store_root, current_account_sid, dacl_sddl};
use anet_trust::{
    BundleKind, ENVELOPE_FILE_NAME, ModelRole, ModelStore, SecurityEvent, SecurityEventKind,
    SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair, TrustAnchor, TrustAnchors,
};
use std::collections::BTreeSet;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::Arc;
use tempfile::TempDir;

const SYSTEM_SID: &str = "S-1-5-18";
const ADMINISTRATORS_SID: &str = "S-1-5-32-544";
const USERS_SID: &str = "S-1-5-32-545";
const SHARING_VIOLATION: i32 = 32;

struct Site {
    sources: PathBuf,
    store_root: PathBuf,
    security_log: Arc<SecurityLog>,
    access: anet_test_support::AccessFixture,
    vendor: SignerKeyPair,
    account: String,
    /// The store's parent when the store lies outside the workspace.
    store_parent: Option<RemovedOnDrop>,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    workspace: anet_test_support::TempWorkspace,
}

/// A directory outside the workspace, removed when the site is dropped.
struct RemovedOnDrop(PathBuf);

impl Drop for RemovedOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Site {
    fn new() -> Self {
        Self::in_workspace(anet_test_support::private_temp_dir())
    }

    /// A site whose store alone lies in the directory `variable` names. The
    /// security log and the access store apply the same checks as the store
    /// and would refuse the place first, so they stay in an ordinary private
    /// workspace. The store's parent is created with the store's protected
    /// DACL, so the check that refuses the place is the one under test, not
    /// the default DACL of the directory a test volume gave it.
    fn in_directory_named_by(variable: &str) -> Self {
        let directory =
            PathBuf::from(std::env::var(variable).unwrap_or_else(|_| {
                panic!("{variable} must name the directory this test runs in")
            }));
        let mut site = Self::new();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let parent = directory.join(format!("anet-{}-{nanos}", std::process::id()));
        create_store_root(&parent, &site.account).unwrap();
        let store_root = parent.join("store");
        create_store_root(&store_root, &site.account).unwrap();
        site.store_root = store_root;
        site.store_parent = Some(RemovedOnDrop(parent));
        site
    }

    fn in_workspace(workspace: TempDir) -> Self {
        let sources = workspace.path().join("sources");
        let store_root = workspace.path().join("store");
        let log_directory = workspace.path().join("security-log");
        fs::create_dir(&sources).unwrap();
        let account = current_account_sid().unwrap();
        create_store_root(&store_root, &account).unwrap();
        create_store_root(&log_directory, &account).unwrap();
        let (security_log, _initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let access_log_directory = workspace.path().join("access-log");
        let access_directory = workspace.path().join("access");
        create_store_root(&access_log_directory, &account).unwrap();
        create_store_root(&access_directory, &account).unwrap();
        let (access_log, _) =
            SecurityLog::create(SecurityLogConfig::new(&access_log_directory)).unwrap();
        let access = anet_test_support::AccessFixture::create(
            &access_directory,
            access_log,
            anet_trust::SiteKey::from_bytes([9u8; 32]),
        );
        Self {
            workspace: workspace.into(),
            sources,
            store_root,
            security_log,
            access,
            vendor: SignerKeyPair::generate().unwrap(),
            account,
            store_parent: None,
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
        ])
        .unwrap()
    }

    fn open_store(&self) -> Result<ModelStore, StoreError> {
        self.open_store_at(&self.store_root)
    }

    fn open_store_at(&self, root: &Path) -> Result<ModelStore, StoreError> {
        ModelStore::new(
            root,
            self.anchors(),
            Arc::clone(&self.security_log),
            Arc::clone(&self.access.control),
        )
    }

    /// A signed base bundle whose model holds `name` as its bytes.
    fn signed_source(&self, name: &str, version: u64) -> PathBuf {
        let directory = self.sources.join(name);
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join("model.gguf"), name.as_bytes()).unwrap();
        let spec = BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version,
            base_bundle: None,
            entry: "model.gguf".to_string(),
        };
        sign_bundle_directory(&directory, &spec, &self.vendor).unwrap();
        directory
    }

    fn import(&self, store: &ModelStore, name: &str, version: u64) -> Sha256Digest {
        store
            .import(&self.access.engineer, &self.signed_source(name, version))
            .unwrap()
    }

    fn bundle_directory(&self, digest: Sha256Digest) -> PathBuf {
        self.store_root.join("bundles").join(digest.to_string())
    }

    fn stored_model(&self, digest: Sha256Digest) -> PathBuf {
        self.bundle_directory(digest).join("model.gguf")
    }

    /// The DACL the store and the installer give every directory, with
    /// `extra` entries appended.
    fn store_directory_dacl(&self, protected: bool, extra: &str) -> String {
        self.store_dacl(protected, "OICI", extra)
    }

    /// The DACL the store gives every file, with `extra` entries appended.
    fn store_file_dacl(&self, extra: &str) -> String {
        self.store_dacl(true, "", extra)
    }

    fn store_dacl(&self, protected: bool, inheritance: &str, extra: &str) -> String {
        let protection = if protected { "P" } else { "" };
        let mut sddl = format!("D:{protection}");
        for entry in self.expected_entries(inheritance) {
            sddl.push_str(&entry);
        }
        sddl.push_str(extra);
        sddl
    }

    /// The entries a store directory (`inheritance` "OICI") or file
    /// (`inheritance` "") must carry. SDDL prints SYSTEM, Administrators and
    /// the service accounts by their aliases and an ordinary account by its
    /// SID.
    fn expected_entries(&self, inheritance: &str) -> BTreeSet<String> {
        let mut entries = BTreeSet::from([
            format!("(A;{inheritance};FA;;;SY)"),
            format!("(A;{inheritance};FA;;;BA)"),
        ]);
        let account = match self.account.as_str() {
            "S-1-5-19" => "LS",
            "S-1-5-20" => "NS",
            other => other,
        };
        if self.account != SYSTEM_SID && self.account != ADMINISTRATORS_SID {
            entries.insert(format!("(A;{inheritance};FA;;;{account})"));
        }
        entries
    }
}

/// Splits a DACL's SDDL into its control flags and its entries.
fn parse_dacl(sddl: &str) -> (String, BTreeSet<String>) {
    let body = sddl
        .strip_prefix("D:")
        .unwrap_or_else(|| panic!("{sddl} is not a DACL"));
    let entries_start = body.find('(').unwrap_or(body.len());
    let flags = body[..entries_start].to_string();
    let entries = body[entries_start..]
        .split_inclusive(')')
        .map(str::to_string)
        .collect();
    (flags, entries)
}

fn assert_protected_dacl(path: &Path, expected: &BTreeSet<String>) {
    let sddl = dacl_sddl(path).unwrap();
    let (flags, entries) = parse_dacl(&sddl);
    assert!(
        flags.contains('P'),
        "{} is not protected: {sddl}",
        path.display()
    );
    assert_eq!(&entries, expected, "{} has {sddl}", path.display());
}

fn wide(text: &std::ffi::OsStr) -> Vec<u16> {
    text.encode_wide().chain(std::iter::once(0)).collect()
}

fn set_dacl(path: &Path, sddl: &str) {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{DACL_SECURITY_INFORMATION, SetFileSecurityW};

    let wide_sddl = wide(std::ffi::OsStr::new(sddl));
    let mut descriptor = null_mut();
    let converted = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide_sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            null_mut(),
        )
    };
    assert_ne!(converted, 0, "{sddl}: {}", std::io::Error::last_os_error());
    let set = unsafe {
        SetFileSecurityW(
            wide(path.as_os_str()).as_ptr(),
            DACL_SECURITY_INFORMATION,
            descriptor,
        )
    };
    let error = std::io::Error::last_os_error();
    unsafe { LocalFree(descriptor) };
    assert_ne!(set, 0, "{} with {sddl}: {error}", path.display());
}

/// Store files are read-only, which would refuse a writer before the share
/// mode is ever checked. Attributes are not covered by share modes, so this
/// works even while the store pins the file.
fn clear_read_only(path: &Path) {
    use windows_sys::Win32::Storage::FileSystem::{FILE_ATTRIBUTE_NORMAL, SetFileAttributesW};
    let cleared =
        unsafe { SetFileAttributesW(wide(path.as_os_str()).as_ptr(), FILE_ATTRIBUTE_NORMAL) };
    assert_ne!(
        cleared,
        0,
        "{}: {}",
        path.display(),
        std::io::Error::last_os_error()
    );
}

fn create_junction(link: &Path, target: &Path) {
    let status = std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(link)
        .arg(target)
        .status()
        .unwrap();
    assert!(status.success(), "mklink /J failed with {status}");
}

fn sharing_violation(result: std::io::Result<impl Sized>) -> bool {
    matches!(result, Err(error) if error.raw_os_error() == Some(SHARING_VIOLATION))
}

// WIN-1

#[test]
#[ignore = "set ANET_TEST_FAT_DIR to a directory on a FAT32 or exFAT volume"]
fn store_on_a_volume_without_acls_is_refused() {
    let site = Site::in_directory_named_by("ANET_TEST_FAT_DIR");
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::VolumeWithoutAcls(_))),
        "{result:?}"
    );
}

#[test]
#[ignore = "set ANET_TEST_SMB_DIR to a directory on an SMB share, as a \\\\server\\share path"]
fn store_on_a_network_share_is_refused() {
    let site = Site::in_directory_named_by("ANET_TEST_SMB_DIR");
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::NotOnLocalDrive(_))),
        "{result:?}"
    );
}

#[test]
#[ignore = "set ANET_TEST_MAPPED_DRIVE_DIR to a directory on a mapped network drive"]
fn store_on_a_mapped_network_drive_is_refused() {
    let site = Site::in_directory_named_by("ANET_TEST_MAPPED_DRIVE_DIR");
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::NotOnLocalDrive(_))),
        "{result:?}"
    );
}

// WIN-2

#[test]
fn store_reached_through_a_junction_works_at_its_real_path() {
    let site = Site::new();
    let link = site.workspace.path().join("store-link");
    create_junction(&link, &site.store_root);
    let store = site.open_store_at(&link).unwrap();
    let digest = site.import(&store, "base", 1);
    assert!(site.stored_model(digest).is_file());
}

#[test]
fn store_entry_that_is_a_junction_is_refused() {
    let site = Site::new();
    site.open_store().unwrap();
    let staging = site.store_root.join("staging");
    let elsewhere = site.workspace.path().join("elsewhere");
    create_store_root(&elsewhere, &site.account).unwrap();
    fs::remove_dir(&staging).unwrap();
    create_junction(&staging, &elsewhere);
    let result = site.open_store();
    assert!(
        matches!(
            result,
            Err(StoreError::StoreRootMissing(_) | StoreError::ReparsePoint(_))
        ),
        "{result:?}"
    );
}

#[test]
fn bundle_directory_replaced_by_a_junction_is_refused() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let real_directory = site.workspace.path().join("moved-bundle");
    fs::rename(site.bundle_directory(digest), &real_directory).unwrap();
    create_junction(&site.bundle_directory(digest), &real_directory);
    let result = store.verified_bundle(digest);
    assert!(
        matches!(
            result,
            Err(StoreError::NotARegularFile(_) | StoreError::ReparsePoint(_))
        ),
        "{result:?}"
    );
}

#[test]
#[ignore = "needs SeCreateSymbolicLinkPrivilege or Developer Mode"]
fn bundle_file_replaced_by_a_symbolic_link_is_refused() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    let real_file = site.workspace.path().join("moved-model.gguf");
    clear_read_only(&stored);
    fs::rename(&stored, &real_file).unwrap();
    std::os::windows::fs::symlink_file(&real_file, &stored).unwrap();
    let result = store.verified_bundle(digest);
    assert!(
        matches!(
            result,
            Err(StoreError::NotARegularFile(_) | StoreError::ReparsePoint(_))
        ),
        "{result:?}"
    );
}

#[test]
#[ignore = "set ANET_TEST_MOUNT_FOLDER_DIR to a directory inside a volume mounted into a folder"]
fn store_under_a_mount_folder_is_refused() {
    let site = Site::in_directory_named_by("ANET_TEST_MOUNT_FOLDER_DIR");
    let result = site.open_store();
    // The reason goes to the log of a run with --nocapture (WIN-2 names the
    // mount folder as a reparse point among the ancestors).
    eprintln!("store under a mount folder: {result:?}");
    assert!(result.is_err(), "a store under a mount folder opened");
}

// WIN-3 and WIN-5

#[test]
fn root_granting_another_account_access_is_refused() {
    let site = Site::new();
    for extra in ["(A;OICI;FR;;;BU)", "(A;OICIIO;FR;;;BU)"] {
        set_dacl(&site.store_root, &site.store_directory_dacl(true, extra));
        let result = site.open_store();
        assert!(
            matches!(&result, Err(StoreError::UntrustedAccessEntry { sid, .. }) if sid == USERS_SID),
            "{extra} gave {result:?}"
        );
    }
}

#[test]
fn root_without_inheritance_protection_is_refused() {
    let site = Site::new();
    set_dacl(&site.store_root, &site.store_directory_dacl(false, ""));
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::UnprotectedDacl(_))),
        "{result:?}"
    );
}

#[test]
fn root_with_a_null_dacl_is_refused() {
    let site = Site::new();
    set_dacl(&site.store_root, "D:NO_ACCESS_CONTROL");
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::MissingDacl(_))),
        "{result:?}"
    );
}

#[test]
fn root_with_a_conditional_entry_is_refused() {
    let site = Site::new();
    set_dacl(
        &site.store_root,
        &site.store_directory_dacl(true, "(XA;OICI;FR;;;WD;(Member_of {SID(BA)}))"),
    );
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::UnsupportedAccessEntry { .. })),
        "{result:?}"
    );
}

#[test]
fn state_file_granting_another_account_access_is_refused() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    site.import(&store, "base-one", 1);
    let state = site.store_root.join("state.json");
    set_dacl(&state, &site.store_file_dacl("(A;;FR;;;BU)"));
    let result = store.import(&site.access.engineer, &site.signed_source("base-two", 2));
    assert!(
        matches!(&result, Err(StoreError::UntrustedAccessEntry { sid, .. }) if sid == USERS_SID),
        "{result:?}"
    );
}

// WIN-4 and WIN-5

#[test]
fn store_under_program_data_opens() {
    let program_data = std::env::var("ProgramData").unwrap();
    let site = Site::in_workspace(anet_test_support::private_temp_dir_in(
        std::path::Path::new(&program_data),
    ));
    site.open_store().unwrap();
}

#[test]
fn ancestor_letting_another_account_replace_its_entries_is_refused() {
    for (rights, expected) in [
        ("0x40", 0x40u32),
        ("SD", 0x0001_0000),
        ("WD", 0x0004_0000),
        ("WO", 0x0008_0000),
    ] {
        let workspace = anet_test_support::private_temp_dir();
        let parent = workspace.path().join("parent");
        fs::create_dir(&parent).unwrap();
        let site = Site::in_workspace(anet_test_support::private_temp_dir_in(&parent));
        set_dacl(
            &parent,
            &site.store_directory_dacl(true, &format!("(A;;{rights};;;BU)")),
        );
        let result = site.open_store();
        assert!(
            matches!(&result, Err(StoreError::UnprotectedAncestorAcl { sid, rights, .. }) if sid == USERS_SID && *rights == expected),
            "{rights} gave {result:?}"
        );
    }
}

#[test]
#[ignore = "set ANET_TEST_SQUATTED_DIR to a folder that another account created in C:\\ProgramData"]
fn store_under_a_folder_another_account_owns_is_refused() {
    let site = Site::in_directory_named_by("ANET_TEST_SQUATTED_DIR");
    let result = site.open_store();
    assert!(
        matches!(result, Err(StoreError::UntrustedAclOwner { .. })),
        "{result:?}"
    );
}

// WIN-6

#[test]
fn store_creates_every_entry_with_the_protected_dacl() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    drop(store.verified_bundle(digest).unwrap());

    let directory_entries = site.expected_entries("OICI");
    for directory in [
        site.store_root.clone(),
        site.store_root.join("bundles"),
        site.store_root.join("staging"),
        site.bundle_directory(digest),
    ] {
        assert_protected_dacl(&directory, &directory_entries);
    }
    let file_entries = site.expected_entries("");
    for file in [
        site.store_root.join("store.lock"),
        site.store_root.join("state.json"),
        site.stored_model(digest),
        site.bundle_directory(digest).join(ENVELOPE_FILE_NAME),
    ] {
        assert_protected_dacl(&file, &file_entries);
    }
}

// WIN-7 and WIN-8

#[test]
fn verified_bundle_keeps_others_from_writing_its_files() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    clear_read_only(&stored);

    let bundle = store.verified_bundle(digest).unwrap();
    assert!(sharing_violation(
        fs::OpenOptions::new().write(true).open(&stored)
    ));
    drop(bundle);
    fs::OpenOptions::new().write(true).open(&stored).unwrap();
}

#[test]
fn bundle_file_open_for_writing_elsewhere_is_refused() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    clear_read_only(&stored);

    // The store reports paths under its canonical root, which Windows gives
    // in the verbatim `\\?\` form.
    let stored_canonical = fs::canonicalize(&stored).unwrap();
    let writer = fs::OpenOptions::new().write(true).open(&stored).unwrap();
    let result = store.verified_bundle(digest);
    assert!(
        matches!(&result, Err(StoreError::FileInUse(path)) if *path == stored_canonical),
        "{result:?}"
    );
    drop(writer);
    store.verified_bundle(digest).unwrap();
}

#[test]
fn bundle_file_open_for_deletion_elsewhere_is_refused() {
    use windows_sys::Win32::Storage::FileSystem::DELETE;
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    clear_read_only(&stored);

    let deleter = fs::OpenOptions::new()
        .access_mode(DELETE)
        .open(&stored)
        .unwrap();
    let result = store.verified_bundle(digest);
    assert!(
        matches!(result, Err(StoreError::FileInUse(_))),
        "{result:?}"
    );
    drop(deleter);
    store.verified_bundle(digest).unwrap();
}

#[test]
fn bundle_file_mapped_writable_after_its_handles_closed_is_refused() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
    };
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    clear_read_only(&stored);

    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&stored)
        .unwrap();
    let mapping =
        unsafe { CreateFileMappingW(file.as_raw_handle(), null(), PAGE_READWRITE, 0, 0, null()) };
    assert!(!mapping.is_null(), "{}", std::io::Error::last_os_error());
    let view = unsafe { MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, 0) };
    assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
    assert_ne!(unsafe { CloseHandle(mapping) }, 0);
    drop(file);

    let result = store.verified_bundle(digest);
    assert!(
        matches!(result, Err(StoreError::FileInUse(_))),
        "{result:?}"
    );
    assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
    store.verified_bundle(digest).unwrap();
}

#[test]
fn bundle_file_with_a_second_name_is_refused() {
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let second_name = site.workspace.path().join("second-name.gguf");
    fs::hard_link(site.stored_model(digest), &second_name).unwrap();

    let result = store.verified_bundle(digest);
    assert!(
        matches!(result, Err(StoreError::MultipleLinks { links: 2, .. })),
        "{result:?}"
    );
    fs::remove_file(&second_name).unwrap();
    store.verified_bundle(digest).unwrap();
}

// WIN-9

#[test]
fn verified_bundle_pins_its_file_and_every_directory_above_it() {
    use windows_sys::Win32::Storage::FileSystem::ReplaceFileW;
    let site = Site::new();
    let store = site.open_store().unwrap();
    let digest = site.import(&store, "base", 1);
    let stored = site.stored_model(digest);
    clear_read_only(&stored);
    let decoy = site.workspace.path().join("decoy.gguf");
    fs::write(&decoy, b"decoy").unwrap();

    let bundle = store.verified_bundle(digest).unwrap();
    assert!(sharing_violation(fs::remove_file(&stored)));
    assert!(fs::rename(&stored, site.workspace.path().join("moved.gguf")).is_err());
    assert!(fs::rename(&decoy, &stored).is_err());
    let replaced = unsafe {
        ReplaceFileW(
            wide(stored.as_os_str()).as_ptr(),
            wide(decoy.as_os_str()).as_ptr(),
            null(),
            0,
            null(),
            null(),
        )
    };
    assert_eq!(replaced, 0, "ReplaceFileW replaced a pinned file");
    for directory in [
        site.bundle_directory(digest),
        site.store_root.join("bundles"),
        site.store_root.clone(),
    ] {
        let renamed = directory.with_extension("renamed");
        assert!(
            fs::rename(&directory, &renamed).is_err(),
            "{} was renamed while its file was pinned",
            directory.display()
        );
    }
    assert_eq!(fs::read(&stored).unwrap(), b"base");

    drop(bundle);
    let renamed = site.bundle_directory(digest).with_extension("renamed");
    fs::rename(site.bundle_directory(digest), &renamed).unwrap();
    fs::rename(&renamed, site.bundle_directory(digest)).unwrap();
}

// specs/0003, LOG-7: the security log directory passes the same checks as
// the store root, and every file the log creates carries the store's
// protected DACL.

#[test]
fn security_log_directory_granting_another_account_access_is_refused() {
    let site = Site::new();
    let log_directory = site.workspace.path().join("second-security-log");
    create_store_root(&log_directory, &site.account).unwrap();
    set_dacl(
        &log_directory,
        &site.store_directory_dacl(true, "(A;OICI;FR;;;BU)"),
    );
    let result = SecurityLog::create(SecurityLogConfig::new(&log_directory));
    assert!(
        matches!(
            &result,
            Err(SecurityLogError::Directory { source, .. })
                if matches!(**source, StoreError::UntrustedAccessEntry { ref sid, .. } if sid == USERS_SID)
        ),
        "{result:?}"
    );
}

#[test]
fn security_log_creates_every_file_with_the_protected_dacl() {
    let site = Site::new();
    let log_directory = site.workspace.path().join("second-security-log");
    create_store_root(&log_directory, &site.account).unwrap();
    let config = SecurityLogConfig::new(&log_directory).with_rotate_after_bytes(1);
    let (log, _key) = SecurityLog::create(config).unwrap();
    log.record(SecurityEvent::new(SecurityEventKind::ModelLoaded, "test"))
        .unwrap();

    let file_entries = site.expected_entries("");
    let mut files = 0;
    for entry in fs::read_dir(&log_directory).unwrap() {
        assert_protected_dacl(&entry.unwrap().path(), &file_entries);
        files += 1;
    }
    assert_eq!(files, 4, "two record files, the key state and the lock");
}

// specs/0067 TMF-12: a vendor public key file may be read by anyone and
// changed only by SYSTEM, Administrators and the engine's account.

const EVERYONE_SID: &str = "S-1-1-0";
const KEY_FILE_LIMIT: u64 = 1 << 16;

/// A key file in a folder only the trusted accounts may change, with `extra`
/// entries appended to the file's own protected DACL.
fn vendor_key_file(site: &Site, extra: &str) -> PathBuf {
    let folder = site.workspace.path().join("vendor-keys");
    if !folder.exists() {
        create_store_root(&folder, &site.account).unwrap();
    }
    let file = folder.join("keys.json");
    fs::write(&file, br#"{"keys":[]}"#).unwrap();
    set_dacl(&file, &site.store_file_dacl(extra));
    file
}

#[test]
fn a_vendor_key_file_that_anyone_may_read_is_read() {
    let site = Site::new();
    let file = vendor_key_file(&site, "(A;;FR;;;BU)(A;;FR;;;WD)");
    let bytes = anet_trust::protected_file::read_protected_file(&file, KEY_FILE_LIMIT).unwrap();
    assert_eq!(bytes, br#"{"keys":[]}"#);
}

#[test]
fn a_vendor_key_file_that_users_or_everyone_may_change_is_refused() {
    let site = Site::new();
    for (extra, refused_sid) in [
        ("(A;;FW;;;BU)", USERS_SID),
        ("(A;;FA;;;WD)", EVERYONE_SID),
        ("(A;;0x40000;;;BU)", USERS_SID),
        ("(A;;GW;;;WD)", EVERYONE_SID),
    ] {
        let file = vendor_key_file(&site, extra);
        let result = anet_trust::protected_file::read_protected_file(&file, KEY_FILE_LIMIT);
        assert!(
            matches!(&result, Err(StoreError::WritableByOtherAccount { sid, .. }) if sid == refused_sid),
            "{extra} gave {result:?}"
        );
    }
}

#[test]
fn a_vendor_key_file_in_a_folder_users_may_change_is_refused() {
    let site = Site::new();
    let file = vendor_key_file(&site, "");
    let folder = file.parent().unwrap();
    set_dacl(folder, &site.store_directory_dacl(true, "(A;OICI;FA;;;BU)"));
    let result = anet_trust::protected_file::read_protected_file(&file, KEY_FILE_LIMIT);
    assert!(result.is_err(), "{result:?}");
}

#[test]
#[ignore = "needs SeCreateSymbolicLinkPrivilege or Developer Mode"]
fn a_vendor_key_file_that_is_a_symbolic_link_is_refused() {
    let site = Site::new();
    let real = vendor_key_file(&site, "");
    let link = real.with_file_name("linked-keys.json");
    std::os::windows::fs::symlink_file(&real, &link).unwrap();
    let result = anet_trust::protected_file::read_protected_file(&link, KEY_FILE_LIMIT);
    assert!(
        matches!(
            result,
            Err(StoreError::NotAnOrdinaryFile(_) | StoreError::ReparsePoint(_))
        ),
        "{result:?}"
    );
}
