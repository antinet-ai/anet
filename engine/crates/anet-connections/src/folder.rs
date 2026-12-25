//! A connected folder of text files: a model searches it and reads from it (specs/0170, CNX-10).

use crate::call::{
    CallError, CallLimits, CallResult, ConnectedTool, Source, StopSignal, cut_to, read_arguments,
};
use crate::folder_draft::{CREATE_TOOL, EDIT_TOOL, FolderDraft};
use crate::folder_files::{FileList, FolderFiles};
use crate::passages::{FoundPassage, PassageSearch};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;

pub const SEARCH_TOOL: &str = "search";
pub const READ_TOOL: &str = "read";

const MAX_PASSAGES: usize = 6;
const MAX_NAMED_FILES: usize = 40;
const MAX_SEARCHED_BYTES: usize = 512 * 1024 * 1024;
/// Room kept in a result for what is said after its text.
const NOTICE_BYTES: usize = 320;

#[derive(Debug, Clone)]
pub struct Folder {
    path: PathBuf,
}

/// The files of a folder, by whether a model can read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FolderContents {
    pub text_files: usize,
    pub other_files: usize,
    /// Whether every file was looked at in the time given.
    pub is_whole: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArguments {
    query: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadArguments {
    file: String,
    first_line: Option<usize>,
    last_line: Option<usize>,
}

/// What a search went through.
#[derive(Default)]
struct SearchReach {
    searched_files: usize,
    unread_files: usize,
    left_files: bool,
}

impl SearchReach {
    /// What the search did not go through, for the model to know.
    fn notice(&self) -> Option<String> {
        let mut notices = Vec::new();
        if self.unread_files > 0 {
            notices.push(format!(
                "{} files could not be read as text.",
                self.unread_files
            ));
        }
        if self.left_files {
            notices.push("The folder holds more files than were searched.".to_string());
        }
        (!notices.is_empty()).then(|| format!("[{}]", notices.join(" ")))
    }
}

impl Folder {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn tools(&self) -> Vec<ConnectedTool> {
        vec![
            ConnectedTool {
                name: SEARCH_TOOL.to_string(),
                description:
                    "Search the text files of the folder, which hold notes, papers, plans \
                              and records of the people who ask. Call it before answering \
                              whenever a question is about them or something of theirs, also \
                              where a general answer is at hand. Returns the best passages with \
                              their file and line numbers. What the files do not say is not \
                              known: say so and do not guess."
                        .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The words to look for"
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
            },
            ConnectedTool {
                name: READ_TOOL.to_string(),
                description: "Read a text file of the folder, whole or from one line to another."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "file": {
                            "type": "string",
                            "description": "The file's name as search returned it"
                        },
                        "first_line": { "type": "integer", "minimum": 1 },
                        "last_line": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["file"],
                    "additionalProperties": false
                }),
            },
        ]
    }

    /// Counts the files by the start of each, until `stop`.
    pub fn contents(&self, stop: &StopSignal) -> Result<FolderContents, CallError> {
        let files = FolderFiles::open(&self.path)?;
        let list = files.list(stop)?;
        let mut contents = FolderContents {
            text_files: 0,
            other_files: 0,
            is_whole: list.is_whole,
        };
        for path in &list.paths {
            if stop.check().is_err() {
                contents.is_whole = false;
                break;
            }
            if files.starts_as_text(path) {
                contents.text_files += 1;
            } else {
                contents.other_files += 1;
            }
        }
        Ok(contents)
    }

    pub fn call(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
    ) -> Result<CallResult, CallError> {
        self.read_with(tool, arguments, limits, &FolderDraft::default())
    }

    /// As [`Self::call`], for an answer that may prepare changes: `draft`
    /// holds those so far, and the folder is read as they would leave it
    /// (specs/0177, CHG-7).
    pub fn call_preparing(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
        draft: &mut FolderDraft,
    ) -> Result<CallResult, CallError> {
        limits.stop.check()?;
        match tool {
            CREATE_TOOL => draft.create(&FolderFiles::open(&self.path)?, arguments),
            EDIT_TOOL => draft.edit(&FolderFiles::open(&self.path)?, arguments),
            _ => self.read_with(tool, arguments, limits, draft),
        }
    }

    fn read_with(
        &self,
        tool: &str,
        arguments: &Value,
        limits: &CallLimits,
        draft: &FolderDraft,
    ) -> Result<CallResult, CallError> {
        limits.stop.check()?;
        match tool {
            SEARCH_TOOL => self.search(&read_arguments(arguments)?, limits, draft),
            READ_TOOL => self.read(&read_arguments(arguments)?, limits, draft),
            _ => Err(CallError::UnknownTool),
        }
    }

    fn search(
        &self,
        arguments: &SearchArguments,
        limits: &CallLimits,
        draft: &FolderDraft,
    ) -> Result<CallResult, CallError> {
        let mut search = PassageSearch::of(&arguments.query)
            .ok_or_else(|| CallError::Arguments("query holds no word".to_string()))?;
        let files = FolderFiles::open(&self.path)?;
        let mut list = files.list(&limits.stop)?;
        draft.add_new_files_to(&mut list);
        let mut reach = SearchReach {
            left_files: !list.is_whole,
            ..SearchReach::default()
        };
        let mut searched_bytes = 0;
        for path in &list.paths {
            limits.stop.check()?;
            if searched_bytes >= MAX_SEARCHED_BYTES {
                reach.left_files = true;
                break;
            }
            // A file that is no text, or that went away since it was listed, is counted and
            // the model is told; it does not end the search of the others.
            let Ok(text) = draft.read_text(&files, path) else {
                reach.unread_files += 1;
                continue;
            };
            searched_bytes += text.len();
            reach.searched_files += 1;
            search.read(path, &text);
        }
        let found = search.finish();
        if found.is_empty() {
            return Ok(nothing_found(&list, &reach, limits.max_result_bytes));
        }
        Ok(found_text(&found, &reach, limits.max_result_bytes))
    }

    fn read(
        &self,
        arguments: &ReadArguments,
        limits: &CallLimits,
        draft: &FolderDraft,
    ) -> Result<CallResult, CallError> {
        let first_line = arguments.first_line.unwrap_or(1);
        let last_line = arguments.last_line.unwrap_or(usize::MAX);
        if first_line == 0 || last_line < first_line {
            return Err(CallError::Arguments(
                "first_line is at least 1 and last_line at least first_line".to_string(),
            ));
        }
        let text = draft.read_text(&FolderFiles::open(&self.path)?, &arguments.file)?;
        let line_count = text.lines().count();
        if first_line > line_count.max(1) {
            return Err(CallError::PastTheEnd { line_count });
        }
        let last_line = last_line.min(line_count.max(1));
        let wanted: String = text
            .split_inclusive('\n')
            .skip(first_line - 1)
            .take(last_line - first_line + 1)
            .collect();
        if wanted.is_empty() {
            return Ok(CallResult {
                text: "The file is empty.".to_string(),
                sources: vec![lines_of(&arguments.file, first_line, last_line)],
                was_cut: false,
            });
        }
        if wanted.len() <= limits.max_result_bytes {
            return Ok(CallResult {
                text: wanted,
                sources: vec![lines_of(&arguments.file, first_line, last_line)],
                was_cut: false,
            });
        }
        let shown = whole_lines_within(
            &wanted,
            limits.max_result_bytes.saturating_sub(NOTICE_BYTES),
        );
        let shown_last_line = first_line + shown.lines().count().saturating_sub(1);
        let next_line = shown_last_line + 1;
        let notice = if shown.ends_with('\n') {
            format!(
                "[Cut after line {shown_last_line} of {line_count}. Read on from line {next_line}.]"
            )
        } else {
            format!(
                "[Line {shown_last_line} of {line_count} is too long to show whole and is cut \
                 here. Search finds what the rest of it holds. Read on from line {next_line}.]"
            )
        };
        let result_text = format!("{}\n\n{notice}", shown.trim_end());
        Ok(CallResult {
            text: result_text,
            sources: vec![lines_of(&arguments.file, first_line, shown_last_line)],
            was_cut: true,
        })
    }
}

fn lines_of(file: &str, first_line: usize, last_line: usize) -> Source {
    Source::FileLines {
        file: file.to_string(),
        first_line,
        last_line,
    }
}

/// The lines of `text` that fit whole in `max_bytes`, or a part of the first
/// one where not even that fits.
fn whole_lines_within(text: &str, max_bytes: usize) -> &str {
    let fitting = cut_to(text, max_bytes);
    match fitting.rfind('\n') {
        Some(end) => &fitting[..=end],
        None => fitting,
    }
}

fn found_text(found: &[FoundPassage], reach: &SearchReach, max_bytes: usize) -> CallResult {
    let room = max_bytes.saturating_sub(NOTICE_BYTES);
    let mut text = String::new();
    let mut sources = Vec::new();
    let mut was_cut = found.len() > MAX_PASSAGES || reach.left_files;
    for passage in found.iter().take(MAX_PASSAGES) {
        let heading = if passage.first_line == passage.last_line {
            format!("{}, line {}:\n", passage.file, passage.first_line)
        } else {
            format!(
                "{}, lines {} to {}:\n",
                passage.file, passage.first_line, passage.last_line
            )
        };
        let free = room.saturating_sub(text.len() + heading.len() + 2);
        if passage.text.len() > free {
            was_cut = true;
            if !sources.is_empty() {
                break;
            }
        }
        let shown = cut_to(&passage.text, free);
        if shown.is_empty() {
            break;
        }
        text.push_str(&heading);
        text.push_str(shown);
        text.push_str("\n\n");
        let shown_last_line = passage.first_line + shown.lines().count().saturating_sub(1);
        sources.push(lines_of(&passage.file, passage.first_line, shown_last_line));
    }
    if found.len() > sources.len() {
        text.push_str(
            "[More passages hold some of these words. Search for other words to see them.]\n",
        );
    }
    if let Some(notice) = reach.notice() {
        text.push_str(&notice);
    }
    CallResult {
        text: text.trim_end().to_string(),
        sources,
        was_cut,
    }
}

/// Names what the folder holds, so that the model can search again with
/// words the files use, or read one of them.
fn nothing_found(list: &FileList, reach: &SearchReach, max_bytes: usize) -> CallResult {
    let mut text = format!(
        "No text holds any of these words. Files searched: {}.",
        reach.searched_files
    );
    if let Some(notice) = reach.notice() {
        text.push('\n');
        text.push_str(&notice);
    }
    if reach.searched_files > 0 {
        let heading = if list.paths.len() > MAX_NAMED_FILES {
            "\nSome of the files:"
        } else {
            "\nThe files:"
        };
        text.push_str(heading);
        for path in list.paths.iter().take(MAX_NAMED_FILES) {
            if text.len() + path.len() + 1 > max_bytes {
                break;
            }
            text.push('\n');
            text.push_str(path);
        }
    }
    CallResult {
        text: cut_to(&text, max_bytes).to_string(),
        sources: Vec::new(),
        was_cut: reach.left_files,
    }
}

#[cfg(test)]
#[path = "folder_tests.rs"]
mod tests;
