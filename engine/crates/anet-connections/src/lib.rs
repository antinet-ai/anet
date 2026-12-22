//! Connections a model answers from, all on this machine and all read-only (specs/0170, Part B).
//!
//! Every kind lists its tools and runs a call the same way: a call returns the text for the
//! model and the sources it came from, which the engine records as evidence.

mod call;
mod confinement;
mod connected_source;
mod database;
mod database_file;
mod database_process;
mod database_rows;
mod folder;
mod folder_files;
mod passages;
mod words;

pub use call::{CallError, CallLimits, CallResult, ConnectedTool, Source, StopSignal};
pub use connected_source::{ConnectedSource, Contents};
pub use database::Database;
pub use database_process::{DatabaseProcess, ReaderProgram, run_database_reader};
pub use folder::{Folder, FolderContents};
pub use words::shared_word_count;
