//! Why a connection cannot be made, used or read (specs/0170, CNX-1, CNX-9, CNX-13).

use anet_connections::CallError;
use std::io;

/// Why a path cannot be connected, or a connection cannot be used now.
#[derive(Debug, thiserror::Error)]
pub enum ConnectionProblem {
    #[error(
        "The service cannot open it ({0}). The service reads files as the computer account it runs under, so that account must be allowed to read this one; a service installed on Linux never sees /home, so there the folder has to be somewhere else, such as /srv"
    )]
    CannotOpen(io::ErrorKind),
    #[error(
        "It holds anet's own files, which no model may read; connect a folder inside it instead, such as Documents"
    )]
    HoldsSiteFiles,
    #[error("It is among anet's own files, which no model may read")]
    AmongSiteFiles,
    #[error("Only a folder or a SQLite database file can be connected, and it is neither")]
    NeitherFolderNorDatabase,
    #[error("The whole path is needed, in characters that are valid text")]
    PathNotUsable,
    #[error("Its path now leads to something else; disconnect it and connect it again")]
    LeadsElsewhere,
    #[error("It cannot be used: {0}")]
    Unusable(CallError),
    #[error("It could not be connected: {error}{}", last_words.as_ref().map(|line| format!(". Its last words were: {line}")).unwrap_or_default())]
    ProgramNotStarted {
        error: CallError,
        /// For the owner who connects or approves the program, who is the
        /// only one to be shown this.
        last_words: Option<String>,
    },
    #[error(
        "It is not what was approved any more, so nothing is asked of it; `anet approve` with its name shows what changed and asks for a yes"
    )]
    Changed,
    #[error("It changed again since it was shown; look at it once more")]
    ChangedAgain,
    #[error("Only a connected program is approved; this is a folder or a database")]
    NotAProgram,
    /// The reason and what to do instead (specs/0177, CHG-2).
    #[error("Answers cannot prepare changes to it. {0}")]
    NotChangeable(&'static str),
    #[error("Answers can prepare changes to a folder only; connect this without `--may-change`")]
    OnlyFoldersChange,
    #[error(
        "It is started from files in a folder that was connected with `--may-change`, so an answer could change the program; keep its files somewhere else"
    )]
    StartsFromChangeable,
    #[error(
        "A change to it stopped half way and could not be settled; `anet changes` says what is in which state"
    )]
    HalfChanged,
}

impl ConnectionProblem {
    pub(crate) fn is_ours(&self) -> bool {
        matches!(self, Self::Unusable(CallError::ReaderFailed(_)))
    }

    pub(crate) fn waits_for_approval(&self) -> bool {
        matches!(self, Self::Changed | Self::ChangedAgain)
    }

    pub(crate) fn of_program(failure: anet_connections::StartFailure) -> Self {
        Self::ProgramNotStarted {
            error: failure.error,
            last_words: failure.last_words,
        }
    }
}

/// Why a call to a connection gave nothing.
#[derive(Debug, thiserror::Error)]
pub enum ReadFailure {
    #[error("this connection was removed, or is no longer for this caller")]
    Gone,
    #[error("the connection cannot be used now. {0}")]
    Problem(ConnectionProblem),
    #[error(
        "{0} changes wait for this person's yes already, and no more can; they decide with `anet changes`"
    )]
    TooManyWaiting(usize),
    #[error(transparent)]
    Call(CallError),
}

impl ReadFailure {
    /// The outcome as the security log names it, which says nothing of what
    /// was asked or read (CNX-13).
    pub(crate) fn outcome(&self) -> &'static str {
        match self {
            Self::Gone => "connection_gone",
            Self::Problem(_) => "connection_unusable",
            Self::Call(CallError::TimedOut) => "timed_out",
            Self::Call(CallError::Stopped) => "stopped",
            Self::Call(CallError::ProgramChanged) => "waits_for_approval",
            Self::TooManyWaiting(_) | Self::Call(_) => "failed",
        }
    }
}
