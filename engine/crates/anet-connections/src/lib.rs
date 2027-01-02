//! Connections a model answers from, all on this machine and all read-only (specs/0170, Part B).
//!
//! Every kind lists its tools and runs a call the same way: a call returns the text for the
//! model and the sources it came from, which the engine records as evidence.

mod call;
mod change;
mod changeable_files;
mod confinement;
mod connected_program;
mod connected_source;
mod conversation_tables;
mod database;
mod database_file;
mod database_process;
mod database_rows;
mod document;
mod document_process;
mod document_texts;
mod file_swap;
mod folder;
mod folder_change;
mod folder_description;
mod folder_draft;
mod folder_files;
mod folder_tools;
mod folder_top_start;
mod ignore_rules;
mod passages;
mod pdf_text;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod program_confinement;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod program_dialogue;
mod program_files;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod program_keeper;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod program_session;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[path = "program_session_elsewhere.rs"]
mod program_session;
mod source_draft;
mod table_dates;
mod table_names;
mod table_query;
mod table_sums;
mod table_text;
mod table_time_functions;
mod table_total;
mod table_values;
mod text_encoding;
mod word_forms;
mod words;

pub use call::{
    CallError, CallLimits, CallResult, ConnectedTool, PassageStart, ProgramDeaths, Source,
    StopSignal,
};
pub use change::{ChangeFailure, ChangeLimits, PlaceState, Settled, Side, SourceChange};
pub use connected_program::{ConnectedPrograms, ProgramCap, ProgramSlot};
pub use connected_source::{ConnectedSource, Contents};
pub use conversation_tables::{ConversationTables, FoundTables, QUERY_TABLE_TOOL};
pub use database::Database;
pub use database_process::{DatabaseProcess, HelperProgram, run_database_reader};
pub use document::{DocumentKind, DocumentRefusal, DocumentText, Pages};
pub use document_process::run_document_reader;
pub use document_texts::{DocumentOutcome, DocumentTexts, RefusedDocuments, TextRoom};
pub use folder::{
    DocumentsState, Folder, FolderContents, SEARCH_TOOL, ShownPassage, shown_passages,
};
pub use folder_change::{FileChange, FolderChange, check_can_change};
pub use folder_description::{FolderDescription, MOST_DESCRIPTION_BYTES, may_be_named};
pub use folder_draft::FolderDraft;
pub use ignore_rules::LeftOutByRules;
#[cfg(fuzzing)]
pub use ignore_rules::decision_of_rules;
#[cfg(fuzzing)]
pub use pdf_text::text_of_pdf;
#[cfg(fuzzing)]
pub use program_dialogue::speak_with_program;
#[cfg(fuzzing)]
pub use word_forms::halves_found;
pub use program_files::{NamedPaths, readable_places};
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use program_keeper::run_program_keeper;
pub use program_session::StartFailure;
pub use source_draft::SourceDraft;
pub use words::shared_word_count;
