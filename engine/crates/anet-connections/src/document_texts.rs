//! The text taken from a connection's documents, kept in memory only (specs/0200, FIL-11).
//!
//! Parsing a document is too slow to happen inside a question, so its text is kept from one
//! reading to the next, for each connection apart and within one bound for the whole site. A
//! text is used only for the file it was read from as that file is now: its size and its times
//! are compared each time, after the folder's own way of opening the file.

use crate::call::{CallError, StopSignal};
use crate::database_process::HelperProgram;
use crate::document::{DocumentKind, DocumentRefusal, DocumentText};
use crate::document_process::{ReaderLimits, read_in_a_process};
use crate::folder_files::{FileStamp, OpenDocument};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A document's text, or why there is none.
pub type DocumentOutcome = Result<Arc<DocumentText>, DocumentRefusal>;

/// The memory all connections of a site may fill with the text of documents.
#[derive(Debug)]
pub struct TextRoom {
    max_bytes: usize,
    used_bytes: Mutex<usize>,
}

impl TextRoom {
    pub fn of(max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            max_bytes,
            used_bytes: Mutex::new(0),
        })
    }

    pub fn used_bytes(&self) -> usize {
        *self.used()
    }

    fn take(&self, bytes: usize) -> bool {
        let mut used = self.used();
        let fits = used.saturating_add(bytes) <= self.max_bytes;
        if fits {
            *used += bytes;
        }
        fits
    }

    fn give_back(&self, bytes: usize) {
        let mut used = self.used();
        *used = used.saturating_sub(bytes);
    }

    fn used(&self) -> MutexGuard<'_, usize> {
        // The count is whole after every step.
        self.used_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// How many documents were refused, by kind and reason, for the log.
pub type RefusedDocuments = BTreeMap<(DocumentKind, DocumentRefusal), usize>;

/// The texts of one connection's documents, by their paths in its folder.
#[derive(Debug)]
pub struct DocumentTexts {
    reader: HelperProgram,
    room: Arc<TextRoom>,
    limits: ReaderLimits,
    kept: Mutex<Kept>,
}

#[derive(Debug, Default)]
struct Kept {
    documents: BTreeMap<String, KeptDocument>,
    /// Refusals since they were last taken for the log.
    refused: RefusedDocuments,
}

#[derive(Debug)]
struct KeptDocument {
    stamp: FileStamp,
    outcome: DocumentOutcome,
}

impl KeptDocument {
    fn kept_bytes(&self) -> usize {
        self.outcome.as_ref().map_or(0, |text| text.kept_bytes())
    }
}

impl DocumentTexts {
    /// `reader` is the program that reads one document in a process of its
    /// own.
    pub fn new(reader: HelperProgram, room: Arc<TextRoom>) -> Arc<Self> {
        Self::with_limits(reader, room, ReaderLimits::OF_A_DOCUMENT)
    }

    pub(crate) fn with_limits(
        reader: HelperProgram,
        room: Arc<TextRoom>,
        limits: ReaderLimits,
    ) -> Arc<Self> {
        Arc::new(Self {
            reader,
            room,
            limits,
            kept: Mutex::default(),
        })
    }

    /// What is kept for the file at `path`, where the file is still as it
    /// was read.
    pub(crate) fn kept(&self, path: &str, stamp: &FileStamp) -> Option<DocumentOutcome> {
        self.lock()
            .documents
            .get(path)
            .filter(|kept| kept.stamp == *stamp)
            .map(|kept| kept.outcome.clone())
    }

    /// The text of an open document: what is kept for it, or what a reader
    /// process finds in it now, which is then kept. The error is a call that
    /// was stopped, or a file that could not be read from the folder.
    pub(crate) fn read(
        &self,
        path: &str,
        document: OpenDocument,
        stop: &StopSignal,
    ) -> Result<DocumentOutcome, CallError> {
        if let Some(outcome) = self.kept(path, &document.stamp) {
            return Ok(outcome);
        }
        let (kind, stamp) = (document.kind, document.stamp.clone());
        let read = match document.bytes()? {
            Err(refusal) => Err(refusal),
            Ok(bytes) => read_in_a_process(&self.reader, kind, bytes, self.limits, stop)?,
        };
        let outcome: DocumentOutcome = read.and_then(DocumentText::of).map(Arc::new);
        Ok(self.keep(path, kind, stamp, outcome))
    }

    fn keep(
        &self,
        path: &str,
        kind: DocumentKind,
        stamp: FileStamp,
        outcome: DocumentOutcome,
    ) -> DocumentOutcome {
        let mut kept = self.lock();
        if let Some(earlier) = kept.documents.remove(path) {
            self.room.give_back(earlier.kept_bytes());
        }
        let outcome = match outcome {
            Ok(text) if !self.room.take(text.kept_bytes()) => Err(DocumentRefusal::NoRoom),
            outcome => outcome,
        };
        if let Err(refusal) = &outcome {
            *kept.refused.entry((kind, *refusal)).or_default() += 1;
        }
        // A reader that did not start may start the next time.
        if outcome != Err(DocumentRefusal::ReaderNotStarted) {
            let outcome = outcome.clone();
            kept.documents
                .insert(path.to_string(), KeptDocument { stamp, outcome });
        }
        outcome
    }

    /// Lets go of the text of every file that is not among `paths`, which are
    /// sorted: the documents a whole look at the folder has just found.
    pub(crate) fn keep_only(&self, paths: &[String]) {
        let mut kept = self.lock();
        let gone: Vec<String> = kept
            .documents
            .keys()
            .filter(|path| paths.binary_search(path).is_err())
            .cloned()
            .collect();
        for path in gone {
            if let Some(document) = kept.documents.remove(&path) {
                self.room.give_back(document.kept_bytes());
            }
        }
    }

    /// The documents refused since this was last asked, by kind and reason.
    pub fn take_refused(&self) -> RefusedDocuments {
        std::mem::take(&mut self.lock().refused)
    }

    fn lock(&self) -> MutexGuard<'_, Kept> {
        // Every change is one insert or one removal with its count, so a thread that ended
        // while it held the lock left the map whole.
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for DocumentTexts {
    fn drop(&mut self) {
        let kept = self.kept.get_mut().unwrap_or_else(PoisonError::into_inner);
        let bytes: usize = kept.documents.values().map(KeptDocument::kept_bytes).sum();
        self.room.give_back(bytes);
    }
}
