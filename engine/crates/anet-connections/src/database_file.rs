//! A database file opened without leaving a trace beside it (specs/0170, CNX-10).

use crate::call::CallError;
use rusqlite::{Connection, OpenFlags};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const HEADER_START: &[u8; 16] = b"SQLite format 3\0";
/// Where the header says how the file is written, and what it says for a
/// database that keeps its changes in a log beside it.
const WRITE_VERSION_AT: usize = 18;
const READ_VERSION_AT: usize = 19;
const WRITTEN_WITH_LOG: u8 = 2;
/// Where the header holds the size of a page and the number of pages, and
/// the two counters that are equal where that number is up to date.
const PAGE_SIZE_AT: usize = 16;
const CHANGE_COUNTER_AT: usize = 24;
const PAGE_COUNT_AT: usize = 28;
const PAGE_COUNT_VALID_FOR_AT: usize = 92;
/// The largest page size does not fit its field and is written as 1.
const LARGEST_PAGE_SIZE: u64 = 65_536;
const HEADER_BYTES: usize = 100;

/// What the library adds to a database's name for its log, the log's index
/// and the pages a writer has yet to finish.
const LOG_ENDING: &str = "-wal";
const LOG_INDEX_ENDING: &str = "-shm";
const UNFINISHED_ENDING: &str = "-journal";

/// Every file the library may read to answer from the database at `path`.
pub(crate) fn files_of(path: &Path) -> [PathBuf; 4] {
    [
        path.to_path_buf(),
        beside(path, LOG_ENDING),
        beside(path, LOG_INDEX_ENDING),
        beside(path, UNFINISHED_ENDING),
    ]
}

fn beside(path: &Path, ending: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(ending);
    PathBuf::from(name)
}

/// What tells that a file was written to.
#[derive(Debug, PartialEq, Eq)]
struct FileState {
    size: u64,
    modified: SystemTime,
    has_log: bool,
}

pub(crate) struct DatabaseFile {
    connection: Connection,
    path: PathBuf,
    /// The file as it was opened, where it was opened as one that does not
    /// change.
    opened_as_unchanging: Option<FileState>,
}

impl DatabaseFile {
    pub(crate) fn open(path: &Path) -> Result<Self, CallError> {
        let header = Header::of(path)?;
        let state = state_of(path)?;
        // The library reads a file that was copied only in part and gives back rows that were
        // never there. With a log beside it, a file may rightly be shorter than its header says.
        if !state.has_log && header.pages_end() > state.size {
            return Err(CallError::DatabaseUnavailable);
        }
        // To read a database that keeps a log, the library writes a shared index beside it. An
        // index that is there is used without writing to it, and one that is missing must not be
        // made, which the library does on Windows although it is told to write none. Where there
        // is no log, the file alone is the whole database, and it is read as a file that does not
        // change; whether it did is checked afterwards.
        if state.has_log && fs::metadata(beside(path, LOG_INDEX_ENDING)).is_err() {
            return Err(CallError::DatabaseUnavailable);
        }
        let is_unchanging = header.keeps_log() && !state.has_log;
        let mut address = address_of(path)?;
        address.push_str("?mode=ro&readonly_shm=1");
        if is_unchanging {
            address.push_str("&immutable=1");
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW;
        let connection = Connection::open_with_flags(address, flags)
            .map_err(|_| CallError::DatabaseUnavailable)?;
        connection
            .execute_batch(
                "PRAGMA temp_store = MEMORY; PRAGMA cell_size_check = ON; \
                 PRAGMA mmap_size = 0; PRAGMA query_only = ON;",
            )
            .map_err(|_| CallError::DatabaseUnavailable)?;
        // The file itself is first read here.
        connection
            .query_row("SELECT count(*) FROM sqlite_schema", [], |row| {
                row.get::<_, i64>(0)
            })
            .map_err(|_| CallError::DatabaseUnavailable)?;
        Ok(Self {
            connection,
            path: path.to_path_buf(),
            opened_as_unchanging: is_unchanging.then_some(state),
        })
    }

    pub(crate) fn connection(&mut self) -> &mut Connection {
        &mut self.connection
    }

    /// Fails where another program wrote to a file that was read as one that
    /// does not change, since the answer may mix the two states.
    pub(crate) fn check_unchanged(&self) -> Result<(), CallError> {
        match &self.opened_as_unchanging {
            Some(opened) if *opened != state_of(&self.path)? => {
                Err(CallError::DatabaseChangedWhileRead)
            }
            _ => Ok(()),
        }
    }
}

struct Header([u8; HEADER_BYTES]);

impl Header {
    fn of(path: &Path) -> Result<Self, CallError> {
        let mut header = [0; HEADER_BYTES];
        File::open(path)
            .and_then(|mut file| file.read_exact(&mut header))
            .map_err(|error| match error.kind() {
                ErrorKind::UnexpectedEof => CallError::NotADatabase,
                _ => CallError::DatabaseUnavailable,
            })?;
        if !header.starts_with(HEADER_START) {
            return Err(CallError::NotADatabase);
        }
        Ok(Self(header))
    }

    fn keeps_log(&self) -> bool {
        self.0[WRITE_VERSION_AT] == WRITTEN_WITH_LOG || self.0[READ_VERSION_AT] == WRITTEN_WITH_LOG
    }

    /// How long the header says the file is at least; 0 where it does not
    /// know, as after a write by a very old version of the library.
    fn pages_end(&self) -> u64 {
        if self.number_at(CHANGE_COUNTER_AT) != self.number_at(PAGE_COUNT_VALID_FOR_AT) {
            return 0;
        }
        let page_size = match u16::from_be_bytes([self.0[PAGE_SIZE_AT], self.0[PAGE_SIZE_AT + 1]]) {
            1 => LARGEST_PAGE_SIZE,
            page_size => u64::from(page_size),
        };
        page_size * u64::from(self.number_at(PAGE_COUNT_AT))
    }

    fn number_at(&self, place: usize) -> u32 {
        let mut bytes = [0; 4];
        bytes.copy_from_slice(&self.0[place..place + 4]);
        u32::from_be_bytes(bytes)
    }
}

fn state_of(path: &Path) -> Result<FileState, CallError> {
    let metadata = fs::metadata(path).map_err(|_| CallError::DatabaseUnavailable)?;
    let modified = metadata
        .modified()
        .map_err(|_| CallError::DatabaseUnavailable)?;
    let has_log = match fs::metadata(beside(path, LOG_ENDING)) {
        Ok(log) => log.len() > 0,
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(_) => return Err(CallError::DatabaseUnavailable),
    };
    Ok(FileState {
        size: metadata.len(),
        modified,
        has_log,
    })
}

/// The file's address as the library reads it, with every byte that means
/// something in an address written as its number.
fn address_of(path: &Path) -> Result<String, CallError> {
    let path = path.to_str().ok_or(CallError::DatabaseUnavailable)?;
    let mut address = String::from("file:");
    if cfg!(windows) {
        // A resolved path starts with two separators, which an address without an empty host
        // before them would read as the host.
        address.push_str(if path.starts_with(r"\\") { "//" } else { "/" });
    }
    for byte in path.bytes() {
        match byte {
            b'\\' if cfg!(windows) => address.push('/'),
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'/' | b'.' | b'-' | b'_' => {
                address.push(char::from(byte));
            }
            b':' if cfg!(windows) => address.push(':'),
            _ => address.push_str(&format!("%{byte:02X}")),
        }
    }
    Ok(address)
}
