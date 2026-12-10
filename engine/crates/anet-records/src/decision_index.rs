//! Where each decision of the stream stands for an operator action
//! (specs/0144, LCF-2): recorded and open, reassigned and still open, or
//! closed by a confirm or a dismiss.
//! The stream itself is the truth; this index is drawn from it so an action
//! is checked without reading the whole stream, and without holding every
//! decision id in memory, since a camera task records one per frame.
//!
//! Each decision id falls in one of 256 bucket files by its first byte.
//! An entry is the id, the stage and the stream sequence number of the
//! record it was drawn from, appended and synced after that record is in
//! the stream. The entries of a bucket are therefore in sequence order, the
//! newest synced entry of all buckets says how far the index reaches, and
//! anything after it is read again from the stream.

use crate::errors::RecordsError;
use crate::records::DecisionId;
use anet_trust::SecurityLog;
use anet_trust::security_log::export_records;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const INDEX_DIRECTORY_NAME: &str = "decision-index";
const ID_BYTES: usize = 32;
const ENTRY_BYTES: usize = ID_BYTES + 1 + 8;
const RECORDED_STAGE: u8 = 1;
const CONFIRMED_STAGE: u8 = 2;
const DISMISSED_STAGE: u8 = 3;
const REASSIGNED_STAGE: u8 = 4;
const SHREDDED_ACTION_STAGE: u8 = 5;

/// What one stream record did to its decision. A confirm or a dismiss
/// closes it; a reassign leaves it open for its assignee (specs/0144,
/// LCF-2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Recorded,
    Confirmed,
    Dismissed,
    Reassigned,
    /// An action whose day was shredded, so which action it was can no
    /// longer be read; it is taken as closing the decision.
    ShreddedAction,
}

impl Stage {
    fn byte(self) -> u8 {
        match self {
            Stage::Recorded => RECORDED_STAGE,
            Stage::Confirmed => CONFIRMED_STAGE,
            Stage::Dismissed => DISMISSED_STAGE,
            Stage::Reassigned => REASSIGNED_STAGE,
            Stage::ShreddedAction => SHREDDED_ACTION_STAGE,
        }
    }

    fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            RECORDED_STAGE => Some(Stage::Recorded),
            CONFIRMED_STAGE => Some(Stage::Confirmed),
            DISMISSED_STAGE => Some(Stage::Dismissed),
            REASSIGNED_STAGE => Some(Stage::Reassigned),
            SHREDDED_ACTION_STAGE => Some(Stage::ShreddedAction),
            _ => None,
        }
    }

    /// The action that closed the decision, for a stage that closes it.
    fn closing_action(self) -> Option<&'static str> {
        match self {
            Stage::Confirmed => Some("confirm"),
            Stage::Dismissed => Some("dismiss"),
            Stage::ShreddedAction => Some("an action whose day was shredded"),
            Stage::Recorded | Stage::Reassigned => None,
        }
    }
}

/// Where a decision stands, as an action sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecisionStanding {
    NeverRecorded,
    Open,
    Closed { by: &'static str },
}

/// What a stream line means for the index: the decision, the stage and
/// the line's sequence number, or nothing for a line about no decision.
pub(crate) type LineStage = Option<(DecisionId, Stage, u64)>;

pub(crate) struct DecisionIndex {
    directory: PathBuf,
    /// The stream sequence number of the newest entry the index holds.
    reaches_seq: u64,
    /// Set when an entry could not be written after its record went into
    /// the stream: the index is behind and is read again from the stream
    /// before it is used.
    behind_the_stream: bool,
}

impl DecisionIndex {
    /// Opens the index beside the stream, creating it when missing. It is
    /// brought up to the stream's head by `catch_up` before its first use.
    pub(crate) fn open(stream: &SecurityLog) -> Result<Self, RecordsError> {
        let directory = stream.directory().join(INDEX_DIRECTORY_NAME);
        create_private_directory(&directory)?;
        Ok(Self {
            directory,
            reaches_seq: 0,
            behind_the_stream: true,
        })
    }

    /// Reads into the index every decision and action of the stream after
    /// the newest entry it holds, when it is behind. The caller holds every
    /// writer of the stream off while it runs, so no record is read while
    /// it is being written.
    pub(crate) fn catch_up(
        &mut self,
        stream: &SecurityLog,
        stage_of_line: &mut dyn FnMut(&[u8]) -> Result<LineStage, RecordsError>,
    ) -> Result<(), RecordsError> {
        if !self.behind_the_stream {
            return Ok(());
        }
        self.reaches_seq = self.trim_cut_off_entries()?;
        let head_seq = stream.head()?.seq;
        if self.reaches_seq < head_seq {
            let mut reader = StreamReader {
                index: self,
                stage_of_line,
                pending: Vec::new(),
                failure: None,
            };
            let exported = export_records(
                stream.directory(),
                reader.index.reaches_seq + 1,
                head_seq,
                &mut reader,
            );
            let failure = reader.failure;
            if let Some(failure) = failure {
                self.behind_the_stream = true;
                return Err(failure);
            }
            if let Err(error) = exported {
                self.behind_the_stream = true;
                return Err(error.into());
            }
        }
        self.behind_the_stream = false;
        Ok(())
    }

    /// Notes the stage a record put in the stream at `seq` gave its
    /// decision. A failure leaves the index marked behind, so the next
    /// use reads the record again from the stream.
    pub(crate) fn note(
        &mut self,
        decision: DecisionId,
        stage: Stage,
        seq: u64,
    ) -> Result<(), RecordsError> {
        self.behind_the_stream = true;
        let mut entry = [0u8; ENTRY_BYTES];
        entry[..ID_BYTES].copy_from_slice(decision.0.as_bytes());
        entry[ID_BYTES] = stage.byte();
        entry[ID_BYTES + 1..].copy_from_slice(&seq.to_le_bytes());
        let path = self.bucket_path(decision.0.as_bytes()[0]);
        let mut file = open_private_file(&path)?;
        file.seek(SeekFrom::End(0))
            .and_then(|_| file.write_all(&entry))
            .and_then(|()| file.sync_all())
            .map_err(io_error("append to", &path))?;
        self.reaches_seq = seq;
        self.behind_the_stream = false;
        Ok(())
    }

    pub(crate) fn standing_of(
        &self,
        decision: DecisionId,
    ) -> Result<DecisionStanding, RecordsError> {
        let path = self.bucket_path(decision.0.as_bytes()[0]);
        let mut standing = DecisionStanding::NeverRecorded;
        for entry in read_entries(&path)? {
            if &entry[..ID_BYTES] != decision.0.as_bytes() {
                continue;
            }
            let stage = Stage::from_byte(entry[ID_BYTES]).ok_or_else(|| {
                malformed(&path, format!("an entry has stage {}", entry[ID_BYTES]))
            })?;
            if let Some(by) = stage.closing_action() {
                return Ok(DecisionStanding::Closed { by });
            }
            standing = DecisionStanding::Open;
        }
        Ok(standing)
    }

    fn bucket_path(&self, first_byte: u8) -> PathBuf {
        self.directory.join(format!("bucket-{first_byte:02x}"))
    }

    /// Cuts every bucket back to whole entries, dropping the one a crash
    /// cut off part-way, and returns the newest sequence number left.
    fn trim_cut_off_entries(&self) -> Result<u64, RecordsError> {
        let mut newest = 0u64;
        for first_byte in 0..=u8::MAX {
            let path = self.bucket_path(first_byte);
            if !path_exists(&path)? {
                continue;
            }
            let mut file = open_private_file(&path)?;
            let bytes = file.metadata().map_err(io_error("inspect", &path))?.len();
            let whole = bytes - bytes % ENTRY_BYTES as u64;
            if whole != bytes {
                file.set_len(whole)
                    .and_then(|()| file.sync_all())
                    .map_err(io_error("cut the broken entry off", &path))?;
            }
            if whole == 0 {
                continue;
            }
            let mut last = [0u8; ENTRY_BYTES];
            file.seek(SeekFrom::Start(whole - ENTRY_BYTES as u64))
                .and_then(|_| file.read_exact(&mut last))
                .map_err(io_error("read", &path))?;
            newest = newest.max(entry_seq(&last));
        }
        Ok(newest)
    }
}

/// Takes the stream's exported lines one at a time and notes the
/// decisions and actions among them, so the stream is never held whole in
/// memory.
struct StreamReader<'index> {
    index: &'index mut DecisionIndex,
    stage_of_line: &'index mut dyn FnMut(&[u8]) -> Result<LineStage, RecordsError>,
    pending: Vec<u8>,
    failure: Option<RecordsError>,
}

impl StreamReader<'_> {
    fn note_line(&mut self, line: &[u8]) -> Result<(), RecordsError> {
        match (self.stage_of_line)(line)? {
            Some((decision, stage, seq)) => self.index.note(decision, stage, seq),
            None => Ok(()),
        }
    }
}

impl Write for StreamReader<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for &byte in bytes {
            if byte != b'\n' {
                self.pending.push(byte);
                continue;
            }
            let line = std::mem::take(&mut self.pending);
            if let Err(error) = self.note_line(&line) {
                let message = error.to_string();
                self.failure = Some(error);
                return Err(std::io::Error::other(message));
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn entry_seq(entry: &[u8; ENTRY_BYTES]) -> u64 {
    let mut seq = [0u8; 8];
    seq.copy_from_slice(&entry[ID_BYTES + 1..]);
    u64::from_le_bytes(seq)
}

fn read_entries(path: &Path) -> Result<Vec<[u8; ENTRY_BYTES]>, RecordsError> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(io_error("read", path)(source)),
    };
    let (entries, rest) = bytes.as_chunks::<ENTRY_BYTES>();
    if !rest.is_empty() {
        return Err(malformed(path, "the file ends inside an entry".to_string()));
    }
    Ok(entries.to_vec())
}

fn malformed(path: &Path, reason: String) -> RecordsError {
    RecordsError::DecisionIndex {
        path: path.to_path_buf(),
        reason,
    }
}

fn path_exists(path: &Path) -> Result<bool, RecordsError> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(io_error("inspect", path)(source)),
    }
}

#[cfg(unix)]
fn create_private_directory(path: &Path) -> Result<(), RecordsError> {
    use std::os::unix::fs::DirBuilderExt;
    if path_exists(path)? {
        return Ok(());
    }
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(path)
        .map_err(io_error("create", path))
}

#[cfg(unix)]
fn open_private_file(path: &Path) -> Result<File, RecordsError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .map_err(io_error("open", path))
}

#[cfg(windows)]
fn create_private_directory(path: &Path) -> Result<(), RecordsError> {
    if path_exists(path)? {
        return Ok(());
    }
    let account = anet_trust::windows_security::current_account_sid()
        .map_err(io_error("find the account that will own", path))?;
    anet_trust::windows_security::create_directory_for_accounts(path, &[&account])
        .map_err(io_error("create", path))
}

#[cfg(windows)]
fn open_private_file(path: &Path) -> Result<File, RecordsError> {
    let account = anet_trust::windows_security::current_account_sid()
        .map_err(io_error("find the account that will own", path))?;
    anet_trust::windows_security::open_or_create_file_for_accounts(path, &[&account])
        .map_err(io_error("open", path))
}

#[cfg(not(any(unix, windows)))]
fn create_private_directory(path: &Path) -> Result<(), RecordsError> {
    Err(unsupported(path))
}

#[cfg(not(any(unix, windows)))]
fn open_private_file(path: &Path) -> Result<File, RecordsError> {
    Err(unsupported(path))
}

#[cfg(not(any(unix, windows)))]
fn unsupported(path: &Path) -> RecordsError {
    RecordsError::Io {
        action: "create a private file on an unsupported platform at",
        path: path.to_path_buf(),
        source: std::io::Error::from(std::io::ErrorKind::Unsupported),
    }
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> RecordsError {
    let path = path.to_path_buf();
    move |source| RecordsError::Io {
        action,
        path,
        source,
    }
}
