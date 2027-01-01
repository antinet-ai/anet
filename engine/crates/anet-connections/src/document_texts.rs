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
use anet_host::{EngineBudget, MemoryReservation};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// A document's text, or why there is none.
pub type DocumentOutcome = Result<Arc<DocumentText>, DocumentRefusal>;

/// The memory all connections of a site may fill with the text of documents:
/// a bound of its own, inside the engine's memory budget.
#[derive(Debug)]
pub struct TextRoom {
    readers: ReaderPlaces,
    max_bytes: usize,
    budget: Arc<EngineBudget>,
    used_bytes: Mutex<usize>,
}

impl TextRoom {
    pub fn within(max_bytes: usize, budget: Arc<EngineBudget>) -> Arc<Self> {
        Arc::new(Self {
            readers: ReaderPlaces::default(),
            max_bytes,
            budget,
            used_bytes: Mutex::new(0),
        })
    }

    pub fn used_bytes(&self) -> usize {
        *self.used()
    }

    fn has_room_for(&self, bytes: usize) -> bool {
        self.used().saturating_add(bytes) <= self.max_bytes
            && self.budget.free_bytes() >= bytes as u64
    }

    /// Room for a text, or `None` where the bound or the budget has none.
    fn take(self: &Arc<Self>, bytes: usize) -> Option<HeldRoom> {
        let mut used = self.used();
        if used.saturating_add(bytes) > self.max_bytes {
            return None;
        }
        let memory = self
            .budget
            .reserve(bytes as u64, "The text of a document")
            .ok()?;
        *used += bytes;
        drop(used);
        Some(HeldRoom {
            room: Arc::clone(self),
            bytes,
            _memory: memory,
        })
    }

    fn used(&self) -> MutexGuard<'_, usize> {
        // The count is whole after every step.
        self.used_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Who may run a reader process: the look that reads ahead and one call at a
/// time beside it, for the whole site, and nobody for a document that is being
/// read already.
#[derive(Debug, Default)]
struct ReaderPlaces {
    /// What is being read, by the texts it is for and its path in the folder.
    taken: Mutex<Vec<(usize, String)>>,
    left: Condvar,
}

const MOST_READERS: usize = 2;
const TIME_BEFORE_A_READER_IS_TRIED_AGAIN: Duration = Duration::from_secs(60);
const TIME_BETWEEN_STOP_CHECKS: Duration = Duration::from_millis(20);

struct ReaderPlace<'room> {
    places: &'room ReaderPlaces,
    document: (usize, String),
}

impl ReaderPlaces {
    /// Waits for a place to read `document`, until the call is stopped.
    fn take(
        &self,
        document: (usize, String),
        stop: &StopSignal,
    ) -> Result<ReaderPlace<'_>, CallError> {
        let mut taken = self.taken.lock().unwrap_or_else(PoisonError::into_inner);
        while taken.len() >= MOST_READERS || taken.contains(&document) {
            stop.check()?;
            taken = self
                .left
                .wait_timeout(taken, TIME_BETWEEN_STOP_CHECKS)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        taken.push(document.clone());
        Ok(ReaderPlace {
            places: self,
            document,
        })
    }
}

impl Drop for ReaderPlace<'_> {
    fn drop(&mut self) {
        let mut taken = self
            .places
            .taken
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        taken.retain(|document| *document != self.document);
        self.places.left.notify_all();
    }
}

/// The room one text takes, given back when the text is let go.
#[derive(Debug)]
struct HeldRoom {
    room: Arc<TextRoom>,
    bytes: usize,
    _memory: MemoryReservation,
}

impl Drop for HeldRoom {
    fn drop(&mut self) {
        let mut used = self.room.used();
        *used = used.saturating_sub(self.bytes);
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
    /// Whether a search found a document whose text is not ready since this
    /// was last asked.
    has_waiting: bool,
}

#[derive(Debug)]
struct KeptDocument {
    stamp: FileStamp,
    outcome: DocumentOutcome,
    /// The room a text needed that did not fit.
    missing_room: Option<usize>,
    /// When a reader that did not start is tried again.
    tried_again_at: Option<Instant>,
    /// The room its text takes, where there is a text.
    _room: Option<HeldRoom>,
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
            // A text that did not fit is read again once there is room for it.
            .filter(|kept| {
                kept.missing_room
                    .is_none_or(|bytes| !self.room.has_room_for(bytes))
            })
            .filter(|kept| kept.tried_again_at.is_none_or(|at| Instant::now() < at))
            .map(|kept| kept.outcome.clone())
    }

    /// As [`Self::kept`], for a search, which waits for no reader: a document
    /// whose text is not ready is noted, so that it is read ahead.
    pub(crate) fn kept_or_noted(&self, path: &str, stamp: &FileStamp) -> Option<DocumentOutcome> {
        let kept = self.kept(path, stamp);
        if kept.is_none() {
            self.lock().has_waiting = true;
        }
        kept
    }

    /// Whether a search found a document that waits since this was last asked.
    pub fn take_has_waiting(&self) -> bool {
        std::mem::take(&mut self.lock().has_waiting)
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
        // The address of this object tells its connection's documents from any other's.
        let _place = self
            .room
            .readers
            .take((std::ptr::from_ref(self).addr(), path.to_string()), stop)?;
        // Another call may have read it while this one waited.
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
        kept.documents.remove(path);
        let (outcome, missing_room, room) = match outcome {
            Err(refusal) => (Err(refusal), None, None),
            Ok(text) => match self.room.take(text.kept_bytes()) {
                Some(room) => (Ok(text), None, Some(room)),
                None => (Err(DocumentRefusal::NoRoom), Some(text.kept_bytes()), None),
            },
        };
        if let Err(refusal) = &outcome {
            *kept.refused.entry((kind, *refusal)).or_default() += 1;
        }
        let tried_again_at = (outcome == Err(DocumentRefusal::ReaderNotStarted))
            .then(|| Instant::now() + TIME_BEFORE_A_READER_IS_TRIED_AGAIN);
        kept.documents.insert(
            path.to_string(),
            KeptDocument {
                stamp,
                outcome: outcome.clone(),
                missing_room,
                tried_again_at,
                _room: room,
            },
        );
        outcome
    }

    /// Lets go of the text of every file that is not among `paths`, the
    /// documents a whole look at the folder has just found.
    pub(crate) fn keep_only(&self, paths: &BTreeSet<String>) {
        self.lock().documents.retain(|path, _| paths.contains(path));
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
