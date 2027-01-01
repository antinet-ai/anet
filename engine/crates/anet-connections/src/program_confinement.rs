//! What a connected program may do (specs/0170, CNX-8): read the folders named for it and the
//! system's own files, write in one folder of its own, and start programs that are held to the
//! same. It reaches no network, no other program's socket and no other program.
//!
//! On macOS the system confines the program from its start. On Linux a starter confines itself
//! and then becomes the program, and everything the program starts inherits the rules.

use serde::{Deserialize, Serialize};
use std::os::fd::RawFd;
use std::path::PathBuf;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

#[cfg(target_os = "linux")]
pub(crate) use linux::{
    confine_this_document_reader, confine_this_process, missing_here, needs_older_signal_rule,
};
#[cfg(target_os = "macos")]
pub(crate) use macos::{
    Strangers, confined_command, end_processes_marked, missing_here, needs_older_signal_rule,
};

/// A program as its keeper starts it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProgramStart {
    /// The program's own path and its arguments.
    pub command: Vec<String>,
    /// Files, and folders with all that is in them, beside the system's.
    pub readable: Vec<PathBuf>,
    /// The one folder it may write in.
    pub scratch: PathBuf,
    /// The number under which the keeper holds one end of a pipe whose other
    /// end only the engine has.
    pub lifeline: RawFd,
    /// Whether every call that signals another process is refused, because
    /// this system cannot keep signals inside the rules (before Linux 6.12).
    pub refuses_every_signal: bool,
}
