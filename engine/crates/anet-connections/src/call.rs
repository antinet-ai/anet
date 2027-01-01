//! One call to a connected tool: its limits, its result and what the result came from.

use crate::document::DocumentRefusal;
use anet_trust::Sha256Digest;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// A tool as a model is offered it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedTool {
    pub name: String,
    pub description: String,
    /// The JSON schema of the call's arguments.
    pub parameters: Value,
}

/// What a result was read from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Source {
    FileLines {
        file: String,
        first_line: usize,
        last_line: usize,
        /// The pages of a document that hold these lines of its text, counted
        /// from one and taken from what its reader returned for each page
        /// (specs/0200, FIL-13). A file that is text has none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_page: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        last_page: Option<usize>,
    },
    Query {
        statement: String,
        row_count: usize,
    },
}

/// What a call gave: the text the model reads, and where it came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallResult {
    pub text: String,
    pub sources: Vec<Source>,
    /// Whether the connection holds more than `text` says; `text` tells the
    /// model so too.
    pub was_cut: bool,
}

impl CallResult {
    pub fn digest(&self) -> Sha256Digest {
        Sha256Digest::of_bytes(self.text.as_bytes())
    }
}

/// A passage of a file, by where it begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassageStart {
    pub file: String,
    pub first_line: usize,
}

/// How much a call may return and how long it may take.
#[derive(Debug, Clone)]
pub struct CallLimits {
    pub max_result_bytes: usize,
    pub stop: StopSignal,
    /// Shared by all calls of one request.
    pub deaths: ProgramDeaths,
    /// Passages a search of a folder leaves out, because the model that asked
    /// cannot be shown what they hold (specs/0200, FIL-5). The pieces of
    /// one long line begin on the same line and are left out together.
    pub passages_not_shown: Vec<PassageStart>,
    /// What earlier results of the same answer began with, so that a search
    /// does not give the start of the file that describes a folder a second
    /// time (specs/0201, WIC-7).
    pub passages_shown_before: Vec<PassageStart>,
}

/// How often each connected program died during one request, which may start
/// a program once more and not again (specs/0170, CNX-15). Clones share the
/// count.
#[derive(Debug, Clone, Default)]
pub struct ProgramDeaths(Arc<Mutex<BTreeMap<Sha256Digest, u32>>>);

impl ProgramDeaths {
    const MOST: u32 = 2;

    pub(crate) fn note(&self, program: Sha256Digest) {
        *self.counts().entry(program).or_default() += 1;
    }

    pub(crate) fn may_start(&self, program: &Sha256Digest) -> bool {
        self.counts()
            .get(program)
            .is_none_or(|&count| count < Self::MOST)
    }

    fn counts(&self) -> MutexGuard<'_, BTreeMap<Sha256Digest, u32>> {
        // A count is whole after every step, so a thread that ended while it held the lock left
        // nothing half done.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Ends a running call: at its deadline, or before it when the client has
/// left. Clones share the signal.
#[derive(Debug, Clone)]
pub struct StopSignal {
    is_stopped: Arc<AtomicBool>,
    /// Set once what is called is connected no more.
    is_retired: Arc<AtomicBool>,
    deadline: Instant,
}

impl StopSignal {
    pub fn after(time_limit: Duration) -> Self {
        Self {
            is_stopped: Arc::new(AtomicBool::new(false)),
            is_retired: Arc::new(AtomicBool::new(false)),
            deadline: Instant::now() + time_limit,
        }
    }

    /// The same signal with a time limit of its own, for one call of several.
    pub fn within(&self, time_limit: Duration) -> Self {
        Self {
            is_stopped: Arc::clone(&self.is_stopped),
            is_retired: Arc::clone(&self.is_retired),
            deadline: Instant::now() + time_limit,
        }
    }

    /// The same signal and deadline for a program that can be retired
    /// meanwhile.
    pub(crate) fn or_retired(&self, is_retired: &Arc<AtomicBool>) -> Self {
        Self {
            is_retired: Arc::clone(is_retired),
            ..self.clone()
        }
    }

    pub fn stop(&self) {
        self.is_stopped.store(true, Ordering::Relaxed);
    }

    pub fn is_stopped(&self) -> bool {
        self.is_stopped.load(Ordering::Relaxed)
    }

    pub(crate) fn time_left(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    /// Fails once the call has to end.
    pub fn check(&self) -> Result<(), CallError> {
        if self.is_stopped() {
            return Err(CallError::Stopped);
        }
        if self.is_retired.load(Ordering::Relaxed) {
            return Err(CallError::Disconnected);
        }
        if Instant::now() >= self.deadline {
            return Err(CallError::TimedOut);
        }
        Ok(())
    }
}

/// Why a call gave no result. The model reads the message, so it says what
/// to do differently and never quotes what was read, but for a value of a table that stands in
/// the conversation itself.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallError {
    #[error("this connection has no such tool")]
    UnknownTool,
    #[error("the arguments do not fit the tool: {0}")]
    Arguments(String),
    #[error("the call took too long and was stopped; ask for less")]
    TimedOut,
    #[error("the call was stopped")]
    Stopped,
    #[error("this was disconnected or approved anew while the call ran")]
    Disconnected,
    #[error("the connected folder cannot be opened: {0}")]
    FolderUnavailable(String),
    #[error("the folder holds no readable file of that name; use a file name that search returned")]
    NoSuchFile,
    #[error("that file cannot be read: {0}")]
    FileUnreadable(String),
    #[error("that file is larger than the {limit} bytes this connection reads")]
    FileTooLarge { limit: u64 },
    #[error("that file is not text")]
    NotText,
    #[error("that file is a document, which is read and never changed")]
    IsADocument,
    #[error("that document {}", .0.as_words())]
    DocumentNotRead(DocumentRefusal),
    #[error("there is no room left in this conversation to show any of that file")]
    NoRoomToShow,
    #[error("the file has {line_count} lines, and the call asked for lines after them")]
    PastTheEnd { line_count: usize },
    #[error("that file is not a SQLite database")]
    NotADatabase,
    #[error(
        "the connected database cannot be read without writing beside it, is damaged, or is gone"
    )]
    DatabaseUnavailable,
    #[error("another program wrote to the database during the call; try again")]
    DatabaseChangedWhileRead,
    #[error("only one statement that reads, such as one SELECT, is run in a call")]
    NotOneReadingStatement,
    #[error(
        "the statement uses something this connection does not allow; it may only read the tables \
         that are listed, with common functions"
    )]
    StatementNotAllowed,
    #[error("the statement takes too much work; ask for less, or for a count or a sum")]
    TooMuchWork,
    #[error(
        "the column {column} holds values that cannot be read as numbers or dates for certain, \
         such as '{example}', so nothing can be worked out with it. Leave it out. If the question \
         needs it, tell the person that these values can be read in more than one way"
    )]
    UnsettledColumn { column: String, example: String },
    #[error("the database refused the statement: {0}")]
    Database(String),
    #[error("the program that reads the database could not do its work: {0}")]
    ReaderFailed(String),
    #[error(
        "this machine cannot keep a connected program away from the network and from other \
         files, so it is not started: {0}"
    )]
    CannotConfine(String),
    #[error("the connected program could not be started: {0}")]
    ProgramNotStarted(String),
    #[error("the connected program ended before it answered")]
    ProgramEnded,
    #[error("the connected program gave no usable answer: {0}")]
    ProgramAnswer(String),
    #[error("the tool answered with an error: {0}")]
    ToolFailed(String),
    #[error(
        "the connected program is not what was approved any more, so nothing is asked of it \
         until its owner approves the change"
    )]
    ProgramChanged,
    #[error("the folder holds a file of that name already; edit it, or choose another name")]
    FileExists,
    #[error("the folder holds no folder of that name; name a file in one that is there")]
    NoSuchFolder,
    #[error("that file may not be changed: {0}")]
    FileNotChangeable(String),
    #[error("old_text is not in the file; read the file and copy the text exactly")]
    PassageNotFound,
    #[error(
        "old_text is in the file {times} times; copy more of the text around it, so that it is \
         there once"
    )]
    PassageNotUnique { times: usize },
    #[error("old_text and new_text are the same, so nothing would change")]
    NothingChanged,
    #[error("this is too much for one change: at most 100 files and 1 MiB of old and new text")]
    ChangeTooLarge,
}

pub(crate) fn read_arguments<Arguments: DeserializeOwned>(
    arguments: &Value,
) -> Result<Arguments, CallError> {
    Arguments::deserialize(arguments).map_err(|error| CallError::Arguments(error.to_string()))
}

/// `text` up to at most `max_bytes`, ending between two characters.
pub(crate) fn cut_to(text: &str, max_bytes: usize) -> &str {
    &text[..text.floor_char_boundary(max_bytes)]
}
