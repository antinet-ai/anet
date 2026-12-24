//! One connection, whatever it reads.

use crate::call::{CallError, CallLimits, CallResult, ConnectedTool, ProgramDeaths, StopSignal};
use crate::connected_program::ProgramSlot;
use crate::database::TABLES_TOOL;
use crate::database_process::DatabaseProcess;
use crate::folder::{Folder, FolderContents};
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

    /// Reads enough of the source to know that calls will find something.
    pub fn contents(&self, stop: &StopSignal) -> Result<Contents, CallError> {
        match self {
            Self::Folder(folder) => folder.contents(stop).map(Contents::Folder),
            Self::Database(database) => {
                let limits = CallLimits {
                    max_result_bytes: MAX_CHECKED_TABLES_BYTES,
                    stop: stop.clone(),
                    deaths: ProgramDeaths::default(),
                };
                database.call(TABLES_TOOL, &json!({}), &limits)?;
                Ok(Contents::Database)
            }
            Self::Program(program) => program.check(stop).map(|()| Contents::Program),
        }
    }
}
