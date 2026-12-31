//! One connection, whatever it reads.

use crate::call::{CallError, CallLimits, CallResult, ConnectedTool, ProgramDeaths, StopSignal};
use crate::connected_program::ProgramSlot;
use crate::database::TABLES_TOOL;
use crate::database_process::DatabaseProcess;
use crate::folder::{Folder, FolderContents};
use crate::folder_draft::FolderDraft;
use crate::source_draft::SourceDraft;
use serde_json::{Value, json};
use std::sync::Arc;

const MAX_CHECKED_TABLES_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone)]
pub enum ConnectedSource {
    Folder(Folder),
    Database(DatabaseProcess),
    Program(Arc<ProgramSlot>),
}

/// What there is to answer from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contents {
    Folder(FolderContents),
    /// A database whose tables were read.
    Database,
    /// A program that is what its owner approved.
    Program,
}

impl ConnectedSource {
    /// The tools a call may name, which are those that only read (CNX-7).
    pub fn tools(&self) -> Vec<ConnectedTool> {
        match self {
            Self::Folder(folder) => folder.tools(),
            Self::Database(database) => database.tools(),
            Self::Program(program) => program.tools(),
        }
    }

    pub fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        match self {
            Self::Folder(folder) => folder.call(tool, arguments, limits),
            Self::Database(database) => database.call(tool, arguments, limits),
            Self::Program(program) => program.call(tool, arguments, limits),
        }
    }

    /// The tools that prepare a change, beside those that read
    /// (specs/0177, CHG-4). A database and a program have none.
    pub fn changing_tools(&self) -> Vec<ConnectedTool> {
        match self {
            Self::Folder(_) => crate::folder_draft::changing_tools(),
            Self::Database(_) | Self::Program(_) => Vec::new(),
        }
    }

    /// Where an answer gathers the changes it prepares, or `None` where the
    /// connection has no tool for that.
    pub fn new_draft(&self) -> Option<SourceDraft> {
        match self {
            Self::Folder(_) => Some(SourceDraft::Folder(FolderDraft::default())),
            Self::Database(_) | Self::Program(_) => None,
        }
    }

    /// As [`Self::call`], for an answer that may prepare changes, which
    /// `draft` gathers.
    pub fn call_preparing(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
        draft: &mut SourceDraft,
    ) -> Result<CallResult, CallError> {
        match (self, draft) {
            (Self::Folder(folder), SourceDraft::Folder(draft)) => {
                folder.call_preparing(tool, arguments, limits, draft)
            }
            (Self::Database(_) | Self::Program(_), _) => self.call(tool, arguments, limits),
        }
    }

    /// Reads enough of the source to know that calls will find something.
    pub fn contents(&self, stop: &StopSignal) -> Result<Contents, CallError> {
        match self {
            Self::Folder(folder) => folder.contents(stop).map(Contents::Folder),
            Self::Database(database) => {
                let limits = CallLimits {
                    max_result_bytes: MAX_CHECKED_TABLES_BYTES,
                    stop: stop.clone(),
                    deaths: ProgramDeaths::default(),
                    passages_not_shown: Vec::new(),
                    passages_shown_before: Vec::new(),
                };
                database.call(TABLES_TOOL, &json!({}), &limits)?;
                Ok(Contents::Database)
            }
            Self::Program(program) => program.check(stop).map(|()| Contents::Program),
        }
    }
}
