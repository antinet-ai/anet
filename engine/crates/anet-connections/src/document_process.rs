//! A document read in a process of its own (specs/0200, FIL-9 and FIL-10).
//!
//! A document comes from anywhere, and the package that parses it is large. So one process is
//! started for one document. It can open no file and reach no socket, it gets the document's
//! bytes from the service, and it ends with its answer. The service watches its time and its
//! memory and checks what it answers, so a document that takes its parser over can falsify its
//! own text and nothing else.

use crate::call::{CallError, StopSignal};
use crate::confinement;
use crate::database_process::{HelperProgram, RunningReader, read_at_most};
use crate::document::{DocumentKind, DocumentRefusal, MAX_DOCUMENT_BYTES, PagesRead};
use crate::pdf_text;
use std::io::{self, BufRead, Read, Write};
use std::process::Stdio;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

/// What the reader writes first, once nothing but its pipes is in its reach.
const READY_LINE: &[u8] = b"anet document reader 1\n";
/// What it writes instead where the system gave it no confinement.
const UNCONFINED_LINE: &[u8] = b"anet document reader unconfined\n";
const MAX_HEADER_BYTES: u64 = 64;
/// The text of a document is at most 16 MiB, and a byte of it takes at most
/// two in the answer, since the reader leaves out the characters that would
/// take more.
const MAX_REPLY_BYTES: u64 = 2 * crate::document::MAX_TEXT_BYTES as u64 + 1024 * 1024;
const TIME_BETWEEN_CHECKS: Duration = Duration::from_millis(10);

/// How long a reader may take and how much memory it may use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReaderLimits {
    pub(crate) time: Duration,
    pub(crate) memory_bytes: u64,
}

impl ReaderLimits {
    pub(crate) const OF_A_DOCUMENT: Self = Self {
        time: Duration::from_secs(20),
        memory_bytes: 512 * 1024 * 1024,
    };
}

/// Reads one document in a process of its own. The outer error is a call
/// that was stopped; the inner one is why this document gives no text.
pub(crate) fn read_in_a_process(
    reader: &HelperProgram,
    kind: DocumentKind,
    document: Vec<u8>,
    limits: ReaderLimits,
    stop: &StopSignal,
) -> Result<Result<PagesRead, DocumentRefusal>, CallError> {
    stop.check()?;
    if !confinement::CONFINES_A_READER {
        return Ok(Err(DocumentRefusal::NotConfinedHere));
    }
    let Ok(mut command) =
        confinement::command_that_reads_only(&reader.executable, &reader.arguments, &[])
    else {
        return Ok(Err(DocumentRefusal::ReaderNotStarted));
    };
    command
        .env_clear()
        // The parser's package may start a thread for every core, each with a stack of its own.
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let Ok(child) = command.spawn() else {
        return Ok(Err(DocumentRefusal::ReaderNotStarted));
    };
    let process_id = child.id();
    let mut running = RunningReader(child);
    let (Some(mut input), Some(output)) = (running.0.stdin.take(), running.0.stdout.take()) else {
        return Ok(Err(DocumentRefusal::ReaderNotStarted));
    };
    let header = format!("{} {}\n", kind.as_str(), document.len());
    let writer = std::thread::Builder::new()
        .name("anet document to its reader".to_string())
        .spawn(move || {
            // A reader that ended early takes no more, and its answer says why.
            let _ = input
                .write_all(header.as_bytes())
                .and_then(|()| input.write_all(&document));
        });
    let (send_reply, receive_reply) = mpsc::channel();
    let answer_reader = std::thread::Builder::new()
        .name("anet document reader's answer".to_string())
        .spawn(move || {
            // The receiver is gone when the reader was ended, and then nobody wants the reply.
            let _ = send_reply.send(read_at_most(output, MAX_REPLY_BYTES));
        });
    if writer.is_err() || answer_reader.is_err() {
        return Ok(Err(DocumentRefusal::ReaderNotStarted));
    }
    let deadline = Instant::now() + limits.time;
    loop {
        match receive_reply.recv_timeout(TIME_BETWEEN_CHECKS) {
            Ok(Ok(reply)) => return Ok(pages_of_reply(&reply)),
            Ok(Err(error)) if error.kind() == io::ErrorKind::FileTooLarge => {
                return Ok(Err(DocumentRefusal::BeyondALimit));
            }
            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => {
                return Ok(Err(DocumentRefusal::Damaged));
            }
            Err(RecvTimeoutError::Timeout) => {
                stop.check()?;
                if Instant::now() >= deadline || uses_more_than(process_id, limits.memory_bytes) {
                    return Ok(Err(DocumentRefusal::BeyondALimit));
                }
            }
        }
    }
}

/// Whether the process holds more memory than it may. A process that has
/// ended holds none.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn uses_more_than(process_id: u32, max_bytes: u64) -> bool {
    anet_host::memory::private_memory_bytes_of(process_id).is_ok_and(|bytes| bytes > max_bytes)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn uses_more_than(_process_id: u32, _max_bytes: u64) -> bool {
    false
}

/// What a reader's whole answer says. An answer that does not begin as a
/// started reader's does means the reader never ran, and one of another form
/// after that means the document broke it.
fn pages_of_reply(reply: &[u8]) -> Result<PagesRead, DocumentRefusal> {
    if reply.starts_with(UNCONFINED_LINE) {
        return Err(DocumentRefusal::NotConfinedHere);
    }
    let Some(answer) = reply.strip_prefix(READY_LINE) else {
        return Err(DocumentRefusal::ReaderNotStarted);
    };
    match serde_json::from_slice::<Result<PagesRead, DocumentRefusal>>(answer) {
        Ok(Ok(pages)) => Ok(pages),
        // A reader gives these reasons; any other is the service's to give.
        Ok(Err(
            reason @ (DocumentRefusal::Locked
            | DocumentRefusal::BeyondALimit
            | DocumentRefusal::NoText),
        )) => Err(reason),
        Ok(Err(_)) | Err(_) => Err(DocumentRefusal::Damaged),
    }
}

/// What a reader process does: gives up everything but its pipes, says so,
/// reads one document from its standard input and writes what it holds.
pub fn run_document_reader() -> io::Result<()> {
    let is_confined = confinement::confine_a_reader_without_files();
    let mut output = io::stdout().lock();
    if !is_confined {
        output.write_all(UNCONFINED_LINE)?;
        return output.flush();
    }
    output.write_all(READY_LINE)?;
    output.flush()?;
    let mut input = io::stdin().lock();
    let mut header = Vec::new();
    input
        .by_ref()
        .take(MAX_HEADER_BYTES)
        .read_until(b'\n', &mut header)?;
    let (kind, length) = header_of(&header)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "the request has no header"))?;
    let mut document = Vec::new();
    input.take(length).read_to_end(&mut document)?;
    if document.len() as u64 != length {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "the document ended before its length",
        ));
    }
    let answer: Result<PagesRead, DocumentRefusal> = match kind {
        DocumentKind::Pdf => pdf_text::pages_of(document),
    };
    serde_json::to_writer(&mut output, &answer)?;
    output.flush()
}

fn header_of(header: &[u8]) -> Option<(DocumentKind, u64)> {
    let header = std::str::from_utf8(header).ok()?.strip_suffix('\n')?;
    let (kind, length) = header.split_once(' ')?;
    let kind = [DocumentKind::Pdf]
        .into_iter()
        .find(|known| known.as_str() == kind)?;
    let length: u64 = length.parse().ok()?;
    (length <= MAX_DOCUMENT_BYTES).then_some((kind, length))
}

#[cfg(all(test, target_os = "macos"))]
#[path = "document_process_tests.rs"]
mod tests;
