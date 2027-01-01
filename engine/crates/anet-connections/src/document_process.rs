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
const MOST_LIFE_OF_A_READER: Duration = Duration::from_secs(30);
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
    if !confinement::confines_a_document_reader() {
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
    let mut memory = MemoryWatch {
        process_id: running.0.id(),
        max_bytes: limits.memory_bytes,
        unmeasured_since: None,
    };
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
                if Instant::now() >= deadline || memory.finds_too_much() {
                    return Ok(Err(DocumentRefusal::BeyondALimit));
                }
            }
        }
    }
}

/// Watches that a reader holds no more memory than it may.
struct MemoryWatch {
    process_id: u32,
    max_bytes: u64,
    /// Since when the system says nothing of the reader's memory.
    unmeasured_since: Option<Instant>,
}

impl MemoryWatch {
    /// A reader that is ending has given its memory back and cannot be
    /// measured for a moment, while its answer is on the way. One that stays
    /// unmeasured is taken to hold too much, since nothing else bounds it.
    const LONGEST_UNMEASURED: Duration = Duration::from_secs(1);

    fn finds_too_much(&mut self) -> bool {
        match private_memory_bytes_of(self.process_id) {
            Ok(bytes) => {
                self.unmeasured_since = None;
                bytes > self.max_bytes
            }
            Err(_) => {
                self.unmeasured_since
                    .get_or_insert_with(Instant::now)
                    .elapsed()
                    > Self::LONGEST_UNMEASURED
            }
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
use anet_host::private_memory_bytes_of;

/// No reader runs on a system that cannot confine it.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn private_memory_bytes_of(_process_id: u32) -> io::Result<u64> {
    Err(io::ErrorKind::Unsupported.into())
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
    let is_confined = confinement::confine_this_document_reader();
    let mut output = io::stdout().lock();
    if !is_confined {
        output.write_all(UNCONFINED_LINE)?;
        return output.flush();
    }
    end_this_process_after(MOST_LIFE_OF_A_READER)?;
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

/// The service ends a reader at its time. Where the service itself is gone,
/// nothing else would end one that never finishes.
fn end_this_process_after(time: Duration) -> io::Result<()> {
    std::thread::Builder::new()
        .name("anet document reader's end".to_string())
        .spawn(move || {
            std::thread::sleep(time);
            std::process::exit(1);
        })
        .map(|_| ())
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

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "document_process_tests.rs"]
mod tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "document_confinement_tests.rs"]
mod confinement_tests;
