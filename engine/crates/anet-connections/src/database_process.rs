//! A connected database read in a process of its own (specs/0170, CNX-10).
//!
//! A database file can come from anywhere, and the library that reads it is written in C. So each
//! call starts a process that holds the one database open, can reach nothing else, and ends with
//! the call. What it answers is checked like anything else from outside. Tables from a conversation
//! are read in the same way, in memory and with no file open (specs/0186, TQA-10).

use crate::call::{CallError, CallLimits, CallResult, ConnectedTool, ProgramDeaths, StopSignal};
use crate::confinement;
use crate::database::Database;
use crate::database_file::files_of;
use crate::table_query::{self, TableToRead};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

/// Tables of a conversation come with the request. The service bounds a
/// conversation far below this, and the library's memory bounds what is read.
const MAX_REQUEST_BYTES: u64 = 64 * 1024 * 1024;
/// A byte of text takes at most six in JSON, and the statement comes back
/// beside the text.
const MAX_JSON_BYTES_PER_BYTE: usize = 6;
const MAX_REPLY_BYTES_BESIDE_TEXT: usize = 256 * 1024;
const TIME_BETWEEN_STOP_CHECKS: Duration = Duration::from_millis(10);
/// The memory the database library may use for a statement.
const MAX_LIBRARY_MEMORY_BYTES: i64 = 256 * 1024 * 1024;

/// An executable, with the arguments that make it play one part for a
/// connection: read a database with [`run_database_reader`], or keep a
/// program.
#[derive(Debug, Clone)]
pub struct HelperProgram {
    pub executable: PathBuf,
    pub arguments: Vec<OsString>,
}

/// A connected database whose file is only ever opened by a reader process.
#[derive(Debug, Clone)]
pub struct DatabaseProcess {
    reader: HelperProgram,
    path: PathBuf,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReaderRequest {
    source: ReaderSource,
    tool: String,
    arguments: Value,
    max_result_bytes: usize,
    time_limit: Duration,
}

/// What a reader reads: a file, or tables that come with the request and are
/// held in memory only (specs/0186, TQA-10).
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReaderSource {
    File(PathBuf),
    Tables(Vec<TableToRead>),
}

impl ReaderSource {
    fn files(&self) -> Vec<PathBuf> {
        match self {
            Self::File(path) => files_of(path).to_vec(),
            Self::Tables(_) => Vec::new(),
        }
    }
}

type ReaderReply = Result<CallResult, CallError>;

impl DatabaseProcess {
    pub fn new(reader: HelperProgram, path: PathBuf) -> Self {
        Self { reader, path }
    }

    pub fn tools(&self) -> Vec<ConnectedTool> {
        Database::new(self.path.clone()).tools()
    }

    pub fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        call_reader(
            &self.reader,
            ReaderSource::File(self.path.clone()),
            (tool, arguments),
            limits,
        )
    }
}

/// One call to a reader process of its own.
pub(crate) fn call_reader(
    reader: &HelperProgram,
    source: ReaderSource,
    (tool, arguments): (&str, &Value),
    limits: &CallLimits,
) -> Result<CallResult, CallError> {
    limits.stop.check()?;
    let files = source.files();
    let request = serde_json::to_vec(&ReaderRequest {
        source,
        tool: tool.to_string(),
        arguments: arguments.clone(),
        max_result_bytes: limits.max_result_bytes,
        time_limit: limits.stop.time_left(),
    })
    .map_err(reader_failed)?;
    if request.len() as u64 > MAX_REQUEST_BYTES {
        return Err(CallError::TooMuchWork);
    }
    let max_reply_bytes =
        limits.max_result_bytes * MAX_JSON_BYTES_PER_BYTE + MAX_REPLY_BYTES_BESIDE_TEXT;
    let reply = ask_reader(reader, &files, request, max_reply_bytes, &limits.stop)?;
    let result = serde_json::from_slice::<ReaderReply>(&reply).map_err(reader_failed)??;
    if result.text.len() > limits.max_result_bytes {
        return Err(reader_failed("it answered with more than it was asked for"));
    }
    Ok(result)
}

fn ask_reader(
    reader: &HelperProgram,
    files: &[PathBuf],
    request: Vec<u8>,
    max_reply_bytes: usize,
    stop: &StopSignal,
) -> Result<Vec<u8>, CallError> {
    let mut command =
        confinement::command_that_reads_only(&reader.executable, &reader.arguments, files)
            .map_err(reader_failed)?;
    command
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut reader = RunningReader(command.spawn().map_err(reader_failed)?);
    let (Some(input), Some(output)) = (reader.0.stdin.take(), reader.0.stdout.take()) else {
        return Err(reader_failed("it has no input or output"));
    };
    let (send_reply, receive_reply) = mpsc::channel();
    std::thread::Builder::new()
        .name("anet database call".to_string())
        .spawn(move || {
            // The receiver is gone when the call was stopped, and then nobody wants the reply.
            let _ = send_reply.send(exchange(input, output, &request, max_reply_bytes));
        })
        .map_err(reader_failed)?;
    loop {
        match receive_reply.recv_timeout(TIME_BETWEEN_STOP_CHECKS) {
            Ok(reply) => return reply.map_err(reader_failed),
            Err(RecvTimeoutError::Timeout) => stop.check()?,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(reader_failed("its answer could not be read"));
            }
        }
    }
}

fn reader_failed(reason: impl std::fmt::Display) -> CallError {
    CallError::ReaderFailed(reason.to_string())
}

fn exchange(
    mut input: ChildStdin,
    output: ChildStdout,
    request: &[u8],
    max_reply_bytes: usize,
) -> io::Result<Vec<u8>> {
    input.write_all(request)?;
    drop(input);
    read_at_most(output, max_reply_bytes as u64)
}

pub(crate) fn read_at_most(source: impl Read, max_bytes: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    source.take(max_bytes + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            "the message is too long",
        ));
    }
    Ok(bytes)
}

/// A reader that is ended, and waited for, when the call is over.
pub(crate) struct RunningReader(pub(crate) Child);

impl Drop for RunningReader {
    fn drop(&mut self) {
        // Ending a process fails only where it has ended already.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// What a reader process does: reads one call from its standard input, gives
/// up everything the call does not need, and writes the result.
pub fn run_database_reader() -> io::Result<()> {
    let request = read_at_most(io::stdin().lock(), MAX_REQUEST_BYTES)?;
    let request: ReaderRequest = serde_json::from_slice(&request)?;
    let limits = CallLimits {
        max_result_bytes: request.max_result_bytes,
        stop: StopSignal::after(request.time_limit),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    let reply: ReaderReply = prepare(&request.source.files())
        .map_err(reader_failed)
        .and_then(|()| match request.source {
            ReaderSource::File(path) => {
                Database::new(path).call(&request.tool, &request.arguments, &limits)
            }
            ReaderSource::Tables(tables) => table_query::call(&tables, &request.arguments, &limits),
        });
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &reply)?;
    output.flush()
}

fn prepare(readable_files: &[PathBuf]) -> Result<(), Box<dyn std::error::Error>> {
    let library = rusqlite::Connection::open_in_memory()?;
    let limit: i64 = library.query_row(
        &format!("PRAGMA hard_heap_limit = {MAX_LIBRARY_MEMORY_BYTES}"),
        [],
        |row| row.get(0),
    )?;
    if limit != MAX_LIBRARY_MEMORY_BYTES {
        return Err("its memory could not be limited".into());
    }
    // The system reads its time zone from a file at the first use of local time, which has to
    // come before that file is out of reach.
    library.query_row("SELECT datetime('now', 'localtime')", [], |_| Ok(()))?;
    confinement::confine_this_process(readable_files)?;
    Ok(())
}
