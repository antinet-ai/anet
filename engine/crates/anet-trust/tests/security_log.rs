// The tamper-evident security log (specs/0003). These set up directories
// with Unix ownership and permission bits; the Windows access checks are
// covered by tests/windows_store.rs through the shared store rules.
#![cfg(unix)]

use anet_test_support::AccessFixture;
use anet_trust::errors::{SecurityLogError, StoreError};
use anet_trust::security_log::{self, LogHead, SecurityEvent, SecurityEventKind};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{
    BundleKind, InitialKey, ModelRole, ModelStore, SecurityLog, SecurityLogConfig, Sha256Digest,
    SignerKeyPair, SiteKey, TrustAnchor, TrustAnchors,
};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const KEY_STATE_FILE: &str = "key.state";

struct Fixture {
    log_directory: PathBuf,
    store_root: PathBuf,
    sources: PathBuf,
    vendor: SignerKeyPair,
    access: AccessFixture,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    workspace: anet_test_support::TempWorkspace,
}

impl Fixture {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let log_directory = workspace.path().join("security-log");
        let store_root = workspace.path().join("store");
        let sources = workspace.path().join("sources");
        create_private_directory(&log_directory);
        create_private_directory(&store_root);
        fs::create_dir(&sources).unwrap();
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
            log_directory,
            store_root,
            sources,
            vendor: SignerKeyPair::generate().unwrap(),
            access,
        }
    }

    fn config(&self) -> SecurityLogConfig {
        SecurityLogConfig::new(&self.log_directory)
    }

    fn create_log(&self) -> (Arc<SecurityLog>, InitialKey) {
        SecurityLog::create(self.config()).unwrap()
    }

    fn open_store(&self, log: &Arc<SecurityLog>) -> Result<ModelStore, StoreError> {
        let anchors = TrustAnchors::new(vec![
            TrustAnchor::new(
                "vendor",
                self.vendor.public_keys().unwrap(),
                [BundleKind::Base],
                anet_trust::RolePatterns::every_role(),
            )
            .unwrap(),
        ])
        .unwrap();
        ModelStore::new(
            &self.store_root,
            anchors,
            Arc::clone(log),
            Arc::clone(&self.access.control),
        )
    }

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

    fn record_files(&self) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = fs::read_dir(&self.log_directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with("security-")
            })
            .collect();
        files.sort();
        files
    }

    /// Every stored record line, in order, across every record file.
    fn lines(&self) -> Vec<String> {
        self.record_files()
            .iter()
            .flat_map(|path| {
                fs::read_to_string(path)
                    .unwrap()
                    .lines()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn key_state(&self) -> String {
        fs::read_to_string(self.log_directory.join(KEY_STATE_FILE)).unwrap()
    }

    fn export(&self, log: &SecurityLog, from: u64, to: u64) -> Vec<u8> {
        let mut exported = Vec::new();
        security_log::export_records(log.directory(), from, to, &mut exported).unwrap();
        exported
    }
}

fn create_private_directory(path: &Path) {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().mode(0o700).create(path).unwrap();
}

/// As the engine creates a record file, before its first record is written.
fn create_empty_private_file(path: &Path) {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .unwrap();
}

fn event(kind: SecurityEventKind) -> SecurityEvent {
    SecurityEvent::new(kind, "test").field("detail", "value")
}

fn verify_lines(
    lines: &[String],
    key: &InitialKey,
    head: Option<LogHead>,
) -> Result<security_log::VerifiedRange, SecurityLogError> {
    let joined = lines
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>();
    security_log::verify(Cursor::new(joined), key, head)
}

fn member_value<'a>(line: &'a str, member: &str) -> &'a str {
    let start = line.find(&format!("\"{member}\":")).unwrap() + member.len() + 3;
    let rest = &line[start..];
    if let Some(text) = rest.strip_prefix('"') {
        &text[..text.find('"').unwrap()]
    } else {
        &rest[..rest.find([',', '}']).unwrap()]
    }
}

/// LOG-1: every member, in order, with the time in RFC 3339 UTC form and
/// the sequence counting up by one, through the real store operations.
#[test]
fn store_operations_are_recorded_with_every_member() {
    let fixture = Fixture::new();
    let (log, _key) = fixture.create_log();
    let store = fixture.open_store(&log).unwrap();
    let digest = store
        .import(&fixture.access.engineer, &fixture.signed_source("base", 1))
        .unwrap();
    store.verified_bundle(digest).unwrap();
    let unsigned = fixture.sources.join("unsigned");
    fs::create_dir(&unsigned).unwrap();
    assert!(store.import(&fixture.access.engineer, &unsigned).is_err());
    assert!(
        store
            .verified_bundle(Sha256Digest::of_bytes(b"missing"))
            .is_err()
    );

    let lines = fixture.lines();
    let events: Vec<&str> = lines
        .iter()
        .map(|line| member_value(line, "event"))
        .collect();
    assert_eq!(
        events,
        [
            "log_created",
            "bundle_imported",
            "bundle_verified",
            "bundle_import_refused",
            "bundle_verification_failed",
        ]
    );
    let members = [
        "v", "seq", "time", "source", "category", "event", "outcome", "fields", "message", "prev",
        "hash", "mac",
    ];
    for (index, line) in lines.iter().enumerate() {
        let positions: Vec<usize> = members
            .iter()
            .map(|member| line.find(&format!("\"{member}\":")).unwrap())
            .collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "members out of order in {line}"
        );
        assert!(line.starts_with("{\"v\":1,\"seq\":"));
        assert_eq!(member_value(line, "seq"), (index + 1).to_string());
        let time = member_value(line, "time");
        assert_eq!(time.len(), 24, "time {time}");
        assert!(time.ends_with('Z') && time.as_bytes()[10] == b'T' && time.as_bytes()[19] == b'.');
        assert!(line.ends_with('}'));
    }
    assert_eq!(member_value(&lines[1], "source"), "anet-trust");
    assert_eq!(member_value(&lines[1], "category"), "store");
    assert_eq!(member_value(&lines[1], "outcome"), "success");
    assert_eq!(member_value(&lines[3], "outcome"), "refused");
    assert_eq!(member_value(&lines[4], "outcome"), "failed");
    assert!(lines[1].contains(&format!("\"bundle\":\"{digest}\"")));
    assert!(lines[1].contains("\"version\":1"));
}

/// LOG-2: every record's hash is the SHA-256 of the line up to its hash
/// member, prev is the previous hash, and the chain starts at the genesis
/// value, across a file rotation.
#[test]
fn hashes_chain_from_genesis_across_files() {
    let fixture = Fixture::new();
    let (log, _key) = SecurityLog::create(fixture.config().with_rotate_after_bytes(1)).unwrap();
    for _ in 0..3 {
        log.record(event(SecurityEventKind::BundleVerified))
            .unwrap();
    }
    assert!(fixture.record_files().len() > 1);

    let genesis = Sha256Digest::of_bytes(b"anet security log genesis v1");
    let mut expected_prev = genesis;
    for line in fixture.lines() {
        let chain_input = &line[..line.rfind(",\"hash\":\"").unwrap()];
        let hash = Sha256Digest::of_bytes(chain_input.as_bytes());
        assert_eq!(member_value(&line, "hash"), hash.to_string());
        assert_eq!(member_value(&line, "prev"), expected_prev.to_string());
        expected_prev = hash;
    }
    assert_eq!(log.head().unwrap().hash, expected_prev);
}

/// LOG-3: the MACs verify under keys derived from the initial key, and the
/// key state never holds a key that already authenticated a record.
#[test]
fn keys_evolve_after_every_record_and_old_keys_are_gone() {
    let fixture = Fixture::new();
    let (log, key) = fixture.create_log();
    let mut previous_key_states = vec![fixture.key_state()];
    for _ in 0..3 {
        log.record(event(SecurityEventKind::ModelLoaded)).unwrap();
        let state = fixture.key_state();
        for previous in &previous_key_states {
            let previous_hex = member_value(previous, "key");
            assert!(!state.contains(previous_hex), "an old key is still stored");
        }
        assert!(!state.contains(&*key.to_hex()));
        previous_key_states.push(state);
    }
    let verified = verify_lines(&fixture.lines(), &key, None).unwrap();
    assert_eq!(verified.first_seq, 1);
    assert_eq!(verified.head.seq, 4);
}

/// LOG-4: a correct range is accepted, and an edited, inserted, removed or
/// reordered record, or the wrong initial key, is reported at the first
/// record that fails.
#[test]
fn verification_accepts_the_log_and_rejects_every_tampering() {
    let fixture = Fixture::new();
    let (log, key) = fixture.create_log();
    for _ in 0..4 {
        log.record(event(SecurityEventKind::BundleImported))
            .unwrap();
    }
    let lines = fixture.lines();
    let head = log.head().unwrap();
    assert_eq!(verify_lines(&lines, &key, Some(head)).unwrap().head, head);

    let mut edited = lines.clone();
    edited[2] = edited[2].replace("\"detail\":\"value\"", "\"detail\":\"other\"");
    assert!(matches!(
        verify_lines(&edited, &key, None),
        Err(SecurityLogError::RecordRejected { seq: 3, .. })
    ));

    let mut inserted = lines.clone();
    inserted.insert(2, lines[2].clone());
    assert!(matches!(
        verify_lines(&inserted, &key, None),
        Err(SecurityLogError::SequenceGap {
            found: 3,
            expected: 4,
            ..
        })
    ));

    let mut removed = lines.clone();
    removed.remove(2);
    assert!(matches!(
        verify_lines(&removed, &key, None),
        Err(SecurityLogError::SequenceGap {
            found: 4,
            expected: 3,
            ..
        })
    ));

    let mut reordered = lines.clone();
    reordered.swap(1, 2);
    assert!(matches!(
        verify_lines(&reordered, &key, None),
        Err(SecurityLogError::SequenceGap {
            found: 3,
            expected: 2,
            ..
        })
    ));

    let mut truncated = lines.clone();
    truncated.pop();
    assert!(matches!(
        verify_lines(&truncated, &key, Some(head)),
        Err(SecurityLogError::HeadMismatch { found_seq: 4, .. })
    ));

    let wrong_key = InitialKey::from_hex(&"0".repeat(64)).unwrap();
    assert!(matches!(
        verify_lines(&lines, &wrong_key, None),
        Err(SecurityLogError::RecordRejected { seq: 1, .. })
    ));

    let later_range = verify_lines(&lines[2..], &key, Some(head)).unwrap();
    assert_eq!(later_range.first_seq, 3);
    assert!(matches!(
        verify_lines(&[], &key, None),
        Err(SecurityLogError::NoRecords)
    ));
}

/// LOG-6: when the log cannot record, the import, the verification and the
/// store refusal all fail with the log error, and the log refuses every
/// later event in the process.
#[test]
fn operations_fail_when_the_log_cannot_record() {
    let fixture = Fixture::new();
    let (log, _key) = fixture.create_log();
    let store = fixture.open_store(&log).unwrap();
    let digest = store
        .import(&fixture.access.engineer, &fixture.signed_source("base", 1))
        .unwrap();

    // A directory where the key state's temporary file goes stops the key
    // from evolving, which fails the record whoever runs the test.
    fs::create_dir(fixture.log_directory.join("key.state.tmp")).unwrap();
    let result = store.import(
        &fixture.access.engineer,
        &fixture.signed_source("base-two", 2),
    );
    assert!(
        matches!(result, Err(StoreError::SecurityLog(_))),
        "{result:?}"
    );

    let result = store.verified_bundle(digest);
    assert!(matches!(
        result,
        Err(StoreError::SecurityLog(SecurityLogError::Broken { .. }))
    ));
    let result = store.verified_bundle(Sha256Digest::of_bytes(b"missing"));
    assert!(matches!(
        result,
        Err(StoreError::SecurityLogAfterFailure { .. })
    ));
    assert!(matches!(
        log.record(event(SecurityEventKind::ModelLoaded)),
        Err(SecurityLogError::Broken { .. })
    ));
}

/// LOG-7: the log directory must pass the store's access checks.
#[test]
fn log_directory_reachable_by_others_is_refused() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new();
    for mode in [0o770, 0o750, 0o705] {
        fs::set_permissions(&fixture.log_directory, fs::Permissions::from_mode(mode)).unwrap();
        let result = SecurityLog::create(fixture.config());
        assert!(
            matches!(result, Err(SecurityLogError::Directory { .. })),
            "mode {mode:o} was accepted"
        );
    }
    fs::set_permissions(&fixture.log_directory, fs::Permissions::from_mode(0o700)).unwrap();

    let shared = fixture.workspace.path().join("shared");
    fs::create_dir(&shared).unwrap();
    let nested = shared.join("security-log");
    create_private_directory(&nested);
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
    let result = SecurityLog::create(SecurityLogConfig::new(&nested));
    assert!(matches!(result, Err(SecurityLogError::Directory { .. })));
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
    SecurityLog::create(SecurityLogConfig::new(&nested)).unwrap();

    assert!(matches!(
        SecurityLog::open(SecurityLogConfig::new(
            fixture.workspace.path().join("absent")
        )),
        Err(SecurityLogError::DirectoryMissing(_))
    ));
}

/// LOG-7: every file the log creates is private to the engine's account.
#[test]
fn every_log_file_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new();
    let (log, _key) = SecurityLog::create(fixture.config().with_rotate_after_bytes(1)).unwrap();
    log.record(event(SecurityEventKind::ModelLoaded)).unwrap();
    for entry in fs::read_dir(&fixture.log_directory).unwrap() {
        let path = entry.unwrap().path();
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "{} has mode {mode:o}", path.display());
    }
}

/// LOG-8: a second open in the same process and one from another process
/// are refused while the log is held.
#[test]
fn log_cannot_be_opened_twice() {
    let fixture = Fixture::new();
    let (log, _key) = fixture.create_log();
    assert!(matches!(
        SecurityLog::open(fixture.config()),
        Err(SecurityLogError::InUse(_))
    ));
    assert!(matches!(
        SecurityLog::create(fixture.config()),
        Err(SecurityLogError::InUse(_))
    ));

    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "helper_opens_the_log_named_by_the_environment",
            "--nocapture",
        ])
        .env("ANET_TEST_LOG_DIRECTORY", &fixture.log_directory)
        .output()
        .unwrap();
    let child_output = String::from_utf8_lossy(&child.stdout);
    assert!(
        child_output.contains("child saw: in use"),
        "child output: {child_output}"
    );

    drop(log);
    SecurityLog::open(fixture.config()).unwrap();
}

/// Not a test of its own: `log_cannot_be_opened_twice` runs it in a child
/// process, where it reports what opening the parent's log gave.
#[test]
fn helper_opens_the_log_named_by_the_environment() {
    let Ok(directory) = std::env::var("ANET_TEST_LOG_DIRECTORY") else {
        return;
    };
    match SecurityLog::open(SecurityLogConfig::new(directory)) {
        Err(SecurityLogError::InUse(_)) => println!("child saw: in use"),
        other => println!("child saw: {other:?}"),
    }
}

/// SLR-1 (was LOG-9): reopening continues the chain, a cut complete record is refused,
/// a key state one step behind is repaired, and any other mismatch is
/// refused.
#[test]
fn reopening_checks_the_newest_file_against_the_key_state() {
    let fixture = Fixture::new();
    let (log, key) = fixture.create_log();
    log.record(event(SecurityEventKind::BundleVerified))
        .unwrap();
    let key_state_before_last_record = fixture.key_state();
    log.record(event(SecurityEventKind::BundleVerified))
        .unwrap();
    let head_before_reopen = log.head().unwrap();
    drop(log);

    let log = SecurityLog::open(fixture.config()).unwrap();
    let head = log.head().unwrap();
    assert_eq!(head.seq, head_before_reopen.seq + 1);
    let lines = fixture.lines();
    assert_eq!(member_value(lines.last().unwrap(), "event"), "log_opened");
    assert!(
        lines
            .last()
            .unwrap()
            .contains(&format!("\"head_hash\":\"{}\"", head_before_reopen.hash))
    );
    drop(log);

    let key_state_path = fixture.log_directory.join(KEY_STATE_FILE);
    let good_key_state = fixture.key_state();
    // Two steps behind, because the one-step case is a crash to repair.
    fs::write(&key_state_path, &key_state_before_last_record).unwrap();
    let result = SecurityLog::open(fixture.config());
    assert!(
        matches!(result, Err(SecurityLogError::KeyStateMismatch { .. })),
        "{result:?}"
    );
    let far_ahead = good_key_state.replace(
        &format!("\"next_seq\":{}", head.seq + 1),
        &format!("\"next_seq\":{}", head.seq + 7),
    );
    assert_ne!(far_ahead, good_key_state);
    fs::write(&key_state_path, far_ahead).unwrap();
    let result = SecurityLog::open(fixture.config());
    assert!(
        matches!(result, Err(SecurityLogError::KeyStateMismatch { .. })),
        "{result:?}"
    );

    fs::write(&key_state_path, &good_key_state).unwrap();
    let record_file = fixture.record_files().pop().unwrap();
    let contents = fs::read_to_string(&record_file).unwrap();
    // A complete record whose key was evolved past it, cut afterwards, is
    // refused; a write cut off before its key moved on is recovered
    // (specs/0127, tests/security_log_recovery.rs).
    fs::write(&record_file, &contents[..contents.len() - 10]).unwrap();
    let result = SecurityLog::open(fixture.config());
    assert!(
        matches!(result, Err(SecurityLogError::CompleteRecordCut { .. })),
        "{result:?}"
    );
    fs::write(&record_file, &contents).unwrap();

    // A crash between creating a new record file and writing its first
    // record leaves an empty newest file, which open continues from.
    let empty_newest = fixture
        .log_directory
        .join(format!("security-{:020}.jsonl", head.seq + 1));
    create_empty_private_file(&empty_newest);
    let log = SecurityLog::open(fixture.config()).unwrap();
    assert_eq!(log.head().unwrap().seq, head.seq + 1);
    assert_eq!(fixture.record_files().last().unwrap(), &empty_newest);
    assert_eq!(
        fs::read_to_string(&empty_newest).unwrap().lines().count(),
        1
    );
    drop(log);
    let misnamed = fixture
        .log_directory
        .join(format!("security-{:020}.jsonl", head.seq + 9));
    create_empty_private_file(&misnamed);
    let result = SecurityLog::open(fixture.config());
    assert!(
        matches!(result, Err(SecurityLogError::FileNameMismatch { .. })),
        "{result:?}"
    );
    fs::remove_file(&misnamed).unwrap();

    // A crash between appending a record and storing the next key leaves
    // the key state one step behind, which open repairs.
    let crashed = Fixture::new();
    let (crashed_log, crashed_key) = crashed.create_log();
    crashed_log
        .record(event(SecurityEventKind::BundleVerified))
        .unwrap();
    let state_before = crashed.key_state();
    crashed_log
        .record(event(SecurityEventKind::BundleVerified))
        .unwrap();
    drop(crashed_log);
    fs::write(crashed.log_directory.join(KEY_STATE_FILE), state_before).unwrap();
    let crashed_log = SecurityLog::open(crashed.config()).unwrap();
    crashed_log
        .record(event(SecurityEventKind::ModelLoaded))
        .unwrap();
    verify_lines(
        &crashed.lines(),
        &crashed_key,
        Some(crashed_log.head().unwrap()),
    )
    .unwrap();
    verify_lines(&fixture.lines(), &key, None).unwrap();
}

/// LOG-10: rotation names files after their first record, chains across
/// them and never shrinks a file.
#[test]
fn rotation_chains_files_and_never_shrinks_them() {
    let fixture = Fixture::new();
    let (log, key) = SecurityLog::create(fixture.config().with_rotate_after_bytes(600)).unwrap();
    let mut sizes_seen: Vec<(PathBuf, u64)> = Vec::new();
    for _ in 0..12 {
        log.record(event(SecurityEventKind::BundleVerified))
            .unwrap();
        for file in fixture.record_files() {
            let size = fs::metadata(&file).unwrap().len();
            if let Some((_, earlier)) = sizes_seen.iter().find(|(path, _)| *path == file) {
                assert!(size >= *earlier, "{} shrank", file.display());
            }
            sizes_seen.retain(|(path, _)| *path != file);
            sizes_seen.push((file, size));
        }
    }
    let files = fixture.record_files();
    assert!(files.len() >= 3, "{files:?}");
    let lines = fixture.lines();
    let mut seq = 1;
    for file in &files {
        let name = file.file_name().unwrap().to_str().unwrap();
        assert_eq!(name, format!("security-{seq:020}.jsonl"));
        let count = fs::read_to_string(file).unwrap().lines().count();
        seq += count as u64;
    }
    assert_eq!(seq - 1, lines.len() as u64);
    let rotated = lines
        .iter()
        .filter(|line| member_value(line, "event") == "log_rotated")
        .count();
    assert_eq!(rotated, files.len() - 1);
    verify_lines(&lines, &key, Some(log.head().unwrap())).unwrap();
}

/// LOG-11: one warning per record file while over the warning size, and
/// events keep being accepted.
#[test]
fn storage_warning_is_written_once_per_file() {
    let fixture = Fixture::new();
    let config = fixture
        .config()
        .with_rotate_after_bytes(1500)
        .with_warn_after_bytes(300);
    let (log, _key) = SecurityLog::create(config).unwrap();
    for _ in 0..12 {
        log.record(event(SecurityEventKind::BundleVerified))
            .unwrap();
    }
    let files = fixture.record_files();
    assert!(files.len() >= 2);
    for file in &files {
        let warnings = fs::read_to_string(file)
            .unwrap()
            .lines()
            .filter(|line| member_value(line, "event") == "log_storage_warning")
            .count();
        assert_eq!(warnings, 1, "{}", file.display());
    }
}

/// LOG-12: an export is the stored lines for the range, byte for byte,
/// including across files, and a missing record fails the export.
#[test]
fn export_is_the_stored_records_byte_for_byte() {
    let fixture = Fixture::new();
    let (log, _key) = SecurityLog::create(fixture.config().with_rotate_after_bytes(1)).unwrap();
    for _ in 0..3 {
        log.record(event(SecurityEventKind::ModelLoaded)).unwrap();
    }
    let lines = fixture.lines();
    let expected: String = lines[1..4].iter().map(|line| format!("{line}\n")).collect();
    assert_eq!(fixture.export(&log, 2, 4), expected.as_bytes());
    let everything: String = lines.iter().map(|line| format!("{line}\n")).collect();
    assert_eq!(
        fixture.export(&log, 1, lines.len() as u64),
        everything.as_bytes()
    );
    let mut sink = Vec::new();
    assert!(matches!(
        security_log::export_records(log.directory(), 1, lines.len() as u64 + 1, &mut sink),
        Err(SecurityLogError::RangeIncomplete { .. })
    ));
    assert!(matches!(
        security_log::export_records(log.directory(), 0, 1, &mut sink),
        Err(SecurityLogError::InvalidRange { .. })
    ));
}

/// LOG-13: each event is repeated on the `anet::security` tracing target
/// with its sequence number once it is recorded.
#[test]
fn events_are_repeated_on_the_tracing_target() {
    use std::sync::Mutex;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    #[derive(Default)]
    struct Capture {
        events: Mutex<Vec<(String, String, String)>>,
    }

    struct Fields(Vec<(String, String)>);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .push((field.name().to_string(), format!("{value:?}")));
        }
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.push((field.name().to_string(), value.to_string()));
        }
        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.push((field.name().to_string(), value.to_string()));
        }
    }

    impl Subscriber for Capture {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(Vec::new());
            event.record(&mut fields);
            let seq = fields
                .0
                .iter()
                .find(|(name, _)| name == "seq")
                .map(|(_, value)| value.clone())
                .unwrap_or_default();
            let name = fields
                .0
                .iter()
                .find(|(name, _)| name == "event")
                .map(|(_, value)| value.clone())
                .unwrap_or_default();
            let recorded_fields = fields
                .0
                .iter()
                .find(|(name, _)| name == "fields")
                .map(|(_, value)| value.clone())
                .unwrap_or_default();
            self.events.lock().unwrap().push((
                format!("{}:{seq}", event.metadata().target()),
                name,
                recorded_fields,
            ));
        }
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
    }

    // The subscriber is the process-wide default rather than a scoped one:
    // tracing caches each callsite's interest the first time any thread
    // hits it, and a parallel test hitting a callsite first, with no
    // subscriber, would cache it as never interesting. Events are picked
    // out by this log's id, which both records here carry.
    let fixture = Fixture::new();
    let capture = Arc::new(Capture::default());
    tracing::subscriber::set_global_default(Arc::clone(&capture)).unwrap();
    let (log, key) = fixture.create_log();
    let marker = key.log_id().to_string();
    log.record(event(SecurityEventKind::ModelLoadRefused).field("log_id", key.log_id()))
        .unwrap();
    let seen: Vec<(String, String)> = capture
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, _, fields)| fields.contains(&marker))
        .map(|(target_and_seq, name, _)| (target_and_seq.clone(), name.clone()))
        .collect();
    assert_eq!(
        seen,
        [
            ("anet::security:1".to_string(), "log_created".to_string()),
            (
                "anet::security:2".to_string(),
                "model_load_refused".to_string()
            ),
        ]
    );
}

/// LOG-14: the initial key comes back from `create` once and is in no file
/// of the log directory, and `open` cannot give it back.
#[test]
fn initial_key_is_returned_once_and_stored_nowhere() {
    let fixture = Fixture::new();
    let (log, key) = fixture.create_log();
    log.record(event(SecurityEventKind::BundleImported))
        .unwrap();
    let key_hex = key.to_hex();
    for entry in fs::read_dir(&fixture.log_directory).unwrap() {
        let path = entry.unwrap().path();
        let contents = fs::read_to_string(&path).unwrap();
        assert!(
            !contents.contains(&*key_hex),
            "{} holds the initial key",
            path.display()
        );
    }
    assert!(fixture.lines()[0].contains(&format!("\"log_id\":\"{}\"", key.log_id())));
    drop(log);
    let reopened: Arc<SecurityLog> = SecurityLog::open(fixture.config()).unwrap();
    assert!(reopened.head().unwrap().seq >= 3);
}
