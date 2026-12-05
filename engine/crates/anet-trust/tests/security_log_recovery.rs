// Recovery of a security log record write cut off by a crash or a full
// disk (specs/0127). Unix only: the directories are set up with Unix
// permission bits.
#![cfg(unix)]

use anet_trust::errors::SecurityLogError;
use anet_trust::security_log::{self, LogHead, SecurityEvent, SecurityEventKind};
use anet_trust::{InitialKey, SecurityLog, SecurityLogConfig, Sha256Digest};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const KEY_STATE_FILE: &str = "key.state";

struct Site {
    directory: PathBuf,
    _workspace: tempfile::TempDir,
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let directory = workspace.path().join("security-log");
        private_directory(&directory);
        Self {
            directory,
            _workspace: workspace,
        }
    }

    fn config(&self) -> SecurityLogConfig {
        SecurityLogConfig::new(&self.directory)
    }

    fn record_file(&self, first_seq: u64) -> PathBuf {
        self.directory
            .join(format!("security-{first_seq:020}.jsonl"))
    }

    fn record_files(&self) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = fs::read_dir(&self.directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| file_name(path).starts_with("security-"))
            .collect();
        files.sort();
        files
    }

    fn key_state(&self) -> Vec<u8> {
        fs::read(self.directory.join(KEY_STATE_FILE)).unwrap()
    }

    fn put_key_state(&self, contents: &[u8]) {
        fs::write(self.directory.join(KEY_STATE_FILE), contents).unwrap();
    }

    /// A log with records 1 to 3 complete and the write of record 4 cut
    /// off after `kept` of its bytes, as a power cut leaves it: the line
    /// is part-written and the key state is still for record 4.
    fn log_with_a_cut_off_fourth_record(&self, kept: usize) -> (InitialKey, CutOff) {
        let (log, key) = SecurityLog::create(self.config()).unwrap();
        log.record(event()).unwrap();
        log.record(event()).unwrap();
        let key_state_for_the_fourth = self.key_state();
        let head_of_the_third = log.head().unwrap();
        log.record(event()).unwrap();
        drop(log);

        let path = self.record_file(1);
        let contents = fs::read(&path).unwrap();
        let fourth_starts_at = contents[..contents.len() - 1]
            .iter()
            .rposition(|byte| *byte == b'\n')
            .unwrap()
            + 1;
        let cut_off = contents[fourth_starts_at..fourth_starts_at + kept].to_vec();
        let mut kept_contents = contents[..fourth_starts_at].to_vec();
        kept_contents.extend_from_slice(&cut_off);
        fs::write(&path, &kept_contents).unwrap();
        self.put_key_state(&key_state_for_the_fourth);
        (
            key,
            CutOff {
                file: path,
                at_byte: fourth_starts_at as u64,
                bytes: cut_off,
                head_before: head_of_the_third,
                file_contents: kept_contents,
            },
        )
    }

    fn export_all(&self, head: LogHead) -> Result<Vec<u8>, SecurityLogError> {
        let mut exported = Vec::new();
        security_log::export_records(&self.directory, 1, head.seq, &mut exported)?;
        Ok(exported)
    }
}

struct CutOff {
    file: PathBuf,
    at_byte: u64,
    bytes: Vec<u8>,
    head_before: LogHead,
    file_contents: Vec<u8>,
}

fn private_directory(path: &Path) {
    use std::os::unix::fs::DirBuilderExt;
    fs::DirBuilder::new().mode(0o700).create(path).unwrap();
}

fn private_file_with(path: &Path, contents: &[u8]) {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .unwrap()
        .write_all(contents)
        .unwrap();
}

fn event() -> SecurityEvent {
    SecurityEvent::new(SecurityEventKind::BundleVerified, "test").field("detail", "value")
}

fn file_name(path: &Path) -> &str {
    path.file_name().unwrap().to_str().unwrap()
}

fn lines_of(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect()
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

fn verify_export(exported: &[u8], key: &InitialKey, head: LogHead) {
    let verified = security_log::verify(Cursor::new(exported), key, Some(head)).unwrap();
    assert_eq!(verified.first_seq, 1);
    assert_eq!(verified.head, head);
}

fn assert_recovery_record(line: &str, file: &str, at_byte: u64, cut_off: &[u8]) {
    assert_eq!(member_value(line, "event"), "log_recovered");
    assert_eq!(member_value(line, "category"), "log");
    assert_eq!(member_value(line, "outcome"), "failed");
    assert_eq!(member_value(line, "file"), file);
    assert_eq!(member_value(line, "cut_off_at_byte"), at_byte.to_string());
    assert_eq!(
        member_value(line, "cut_off_bytes"),
        cut_off.len().to_string()
    );
    assert_eq!(
        member_value(line, "cut_off_sha256"),
        Sha256Digest::of_bytes(cut_off).to_string()
    );
}

/// SLR-2, SLR-5, SLR-7, SLR-9: the cut-off write stays where it is, the
/// chain continues in a file named after the next record, whose first
/// record says what was cut off, and the whole log verifies.
#[test]
fn a_cut_off_write_is_recovered_in_a_new_file() {
    let site = Site::new();
    let (key, cut_off) = site.log_with_a_cut_off_fourth_record(37);

    let log = SecurityLog::open(site.config()).unwrap();
    assert_eq!(fs::read(&cut_off.file).unwrap(), cut_off.file_contents);
    let new_file = site.record_file(4);
    assert_eq!(
        site.record_files(),
        vec![cut_off.file.clone(), new_file.clone()]
    );
    let lines = lines_of(&new_file);
    assert_eq!(lines.len(), 2);
    assert_recovery_record(
        &lines[0],
        file_name(&cut_off.file),
        cut_off.at_byte,
        &cut_off.bytes,
    );
    assert_eq!(member_value(&lines[0], "seq"), "4");
    assert_eq!(
        member_value(&lines[0], "prev"),
        cut_off.head_before.hash.to_string()
    );
    assert_eq!(member_value(&lines[1], "event"), "log_opened");
    assert_eq!(member_value(&lines[1], "head_seq"), "3");

    log.record(event()).unwrap();
    assert_eq!(lines_of(&new_file).len(), 3);
    assert_eq!(fs::read(&cut_off.file).unwrap(), cut_off.file_contents);
    let head = log.head().unwrap();
    assert_eq!(head.seq, 6);
    verify_export(&site.export_all(head).unwrap(), &key, head);
    drop(log);

    let log = SecurityLog::open(site.config()).unwrap();
    assert_eq!(site.record_files().len(), 2);
    let head = log.head().unwrap();
    verify_export(&site.export_all(head).unwrap(), &key, head);
}

/// SLR-8: a recovery cut off after it created its file and before it
/// wrote to it leaves that file empty; the next open writes the recovery
/// record there.
#[test]
fn a_recovery_cut_off_before_its_first_record_is_finished() {
    let site = Site::new();
    let (key, cut_off) = site.log_with_a_cut_off_fourth_record(11);
    let new_file = site.record_file(4);
    private_file_with(&new_file, b"");

    let log = SecurityLog::open(site.config()).unwrap();
    assert_eq!(fs::read(&cut_off.file).unwrap(), cut_off.file_contents);
    assert_eq!(
        site.record_files(),
        vec![cut_off.file.clone(), new_file.clone()]
    );
    let lines = lines_of(&new_file);
    assert_eq!(lines.len(), 2);
    assert_recovery_record(
        &lines[0],
        file_name(&cut_off.file),
        cut_off.at_byte,
        &cut_off.bytes,
    );
    assert_eq!(member_value(&lines[1], "event"), "log_opened");
    let head = log.head().unwrap();
    verify_export(&site.export_all(head).unwrap(), &key, head);
}

/// SLR-3, SLR-8: a file whose first record's write was cut off is moved
/// aside unchanged under the first unused name, and a recovery whose own
/// first record was cut off is recovered again, keeping both writes.
#[test]
fn a_file_holding_only_a_cut_off_write_is_moved_aside() {
    let rotation_cut = Site::new();
    let (log, key) = SecurityLog::create(rotation_cut.config()).unwrap();
    log.record(event()).unwrap();
    log.record(event()).unwrap();
    drop(log);
    let first_file = rotation_cut.record_file(1);
    let first_file_contents = fs::read(&first_file).unwrap();
    let cut_off_first_line = b"{\"v\":1,\"seq\":4,\"time\":\"2026-12-02T10";
    private_file_with(&rotation_cut.record_file(4), cut_off_first_line);

    let log = SecurityLog::open(rotation_cut.config()).unwrap();
    let moved_to = rotation_cut
        .directory
        .join(format!("cut-off-{:020}-1.bytes", 4));
    assert_eq!(fs::read(&moved_to).unwrap(), cut_off_first_line);
    assert_eq!(rotation_cut.record_files(), vec![first_file.clone()]);
    let lines = lines_of(&first_file);
    assert!(
        fs::read(&first_file)
            .unwrap()
            .starts_with(&first_file_contents)
    );
    let recovered = &lines[lines.len() - 2];
    assert_recovery_record(
        recovered,
        &format!("security-{:020}.jsonl", 4),
        0,
        cut_off_first_line,
    );
    assert_eq!(member_value(recovered, "moved_to"), file_name(&moved_to));
    let head = log.head().unwrap();
    verify_export(&rotation_cut.export_all(head).unwrap(), &key, head);
    drop(log);

    let recovery_cut = Site::new();
    let (key, cut_off) = recovery_cut.log_with_a_cut_off_fourth_record(52);
    let cut_off_recovery = b"{\"v\":1,\"seq\":4,\"time\":\"2026-12-02T11:00:00.000Z\",\"sou";
    private_file_with(&recovery_cut.record_file(4), cut_off_recovery);
    let earlier_move = recovery_cut
        .directory
        .join(format!("cut-off-{:020}-1.bytes", 4));
    private_file_with(&earlier_move, b"an earlier cut-off write");

    let log = SecurityLog::open(recovery_cut.config()).unwrap();
    let moved_to = recovery_cut
        .directory
        .join(format!("cut-off-{:020}-2.bytes", 4));
    assert_eq!(fs::read(&moved_to).unwrap(), cut_off_recovery);
    assert_eq!(
        fs::read(&earlier_move).unwrap(),
        b"an earlier cut-off write"
    );
    assert_eq!(fs::read(&cut_off.file).unwrap(), cut_off.file_contents);
    let new_file = recovery_cut.record_file(4);
    let lines = lines_of(&new_file);
    assert_eq!(lines.len(), 3);
    assert_recovery_record(
        &lines[0],
        file_name(&cut_off.file),
        cut_off.at_byte,
        &cut_off.bytes,
    );
    assert_recovery_record(
        &lines[1],
        &format!("security-{:020}.jsonl", 4),
        0,
        cut_off_recovery,
    );
    assert_eq!(member_value(&lines[1], "moved_to"), file_name(&moved_to));
    assert_eq!(member_value(&lines[2], "event"), "log_opened");
    let head = log.head().unwrap();
    verify_export(&recovery_cut.export_all(head).unwrap(), &key, head);
}

/// SLR-4: a record that was complete, and whose key has been evolved past
/// it, has lost bytes: a crash cannot do that, so the log is refused and
/// nothing in the directory changes.
#[test]
fn a_cut_complete_record_is_refused() {
    let site = Site::new();
    let (log, _key) = SecurityLog::create(site.config()).unwrap();
    log.record(event()).unwrap();
    log.record(event()).unwrap();
    drop(log);
    let path = site.record_file(1);
    let contents = fs::read(&path).unwrap();
    let cut = &contents[..contents.len() - 10];
    fs::write(&path, cut).unwrap();

    let refused = SecurityLog::open(site.config());
    assert!(
        matches!(
            refused,
            Err(SecurityLogError::CompleteRecordCut {
                key_for: 4,
                last_complete: 2,
                ..
            })
        ),
        "{refused:?}"
    );
    assert_eq!(fs::read(&path).unwrap(), cut);
    assert_eq!(site.record_files(), vec![path]);
}

/// SLR-6: an export reads past a cut-off write only where the next file
/// starts with its recovery record. Bytes added after the last line of an
/// older file, and a cut-off write not yet recovered, stop the export.
#[test]
fn an_export_skips_a_cut_off_write_only_where_it_was_recorded() {
    let not_recovered = Site::new();
    let (_key, cut_off) = not_recovered.log_with_a_cut_off_fourth_record(20);
    let refused = not_recovered.export_all(cut_off.head_before);
    assert!(
        matches!(refused, Err(SecurityLogError::IncompleteLastRecord(_))),
        "{refused:?}"
    );

    let added_to = Site::new();
    let (log, _key) = SecurityLog::create(added_to.config().with_rotate_after_bytes(600)).unwrap();
    for _ in 0..6 {
        log.record(event()).unwrap();
    }
    let head = log.head().unwrap();
    drop(log);
    let files = added_to.record_files();
    assert!(files.len() >= 2, "{files:?}");
    added_to.export_all(head).unwrap();
    let mut older = fs::read(&files[0]).unwrap();
    older.extend_from_slice(b"{\"v\":1,\"seq\":");
    fs::write(&files[0], &older).unwrap();
    let refused = added_to.export_all(head);
    assert!(
        matches!(refused, Err(SecurityLogError::IncompleteLastRecord(ref path)) if *path == files[0]),
        "{refused:?}"
    );
}

/// The open log keeps working after a recovery: rotation from the new
/// file chains on, and the log still verifies.
#[test]
fn a_recovered_log_rotates_and_verifies() {
    let site = Site::new();
    let (key, _cut_off) = site.log_with_a_cut_off_fourth_record(5);
    let log: Arc<SecurityLog> =
        SecurityLog::open(site.config().with_rotate_after_bytes(600)).unwrap();
    for _ in 0..8 {
        log.record(event()).unwrap();
    }
    assert!(site.record_files().len() >= 3);
    let head = log.head().unwrap();
    verify_export(&site.export_all(head).unwrap(), &key, head);
}
