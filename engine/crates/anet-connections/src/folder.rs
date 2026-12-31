//! A connected folder of files: a model searches it and reads from it (specs/0170, CNX-10;
//! specs/0200).

use crate::call::{
    CallError, CallLimits, CallResult, PassageStart, Source, StopSignal, cut_to, read_arguments,
};
use crate::folder_description::FolderDescription;
use crate::folder_draft::{CREATE_TOOL, EDIT_TOOL, FolderDraft};
use crate::folder_files::{FileList, FolderFiles};
use crate::folder_top_start::{is_start_among, top_start_of};
use crate::ignore_rules::LeftOutByRules;
use crate::passages::{FoundPassage, PassageSearch};
use serde::Deserialize;
use serde_json::Value;
use std::path::PathBuf;

pub const SEARCH_TOOL: &str = "search";
pub const READ_TOOL: &str = "read";

const MAX_PASSAGES: usize = 6;
const MAX_NAMED_FILES: usize = 40;
const MAX_SEARCHED_BYTES: usize = 512 * 1024 * 1024;
/// Room kept in a result for what is said after its text.
const NOTICE_BYTES: usize = 320;
/// What stands after each passage of a search's result.
pub(crate) const PASSAGE_END: &str = "\n\n";
#[derive(Debug, Clone)]
pub struct Folder {
    pub(crate) path: PathBuf,
    /// What the folder holds, where it was looked at (specs/0201, WIC-1).
    pub(crate) description: Option<FolderDescription>,
}

/// The files of a folder, by whether a model can read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FolderContents {
    pub text_files: usize,
    pub other_files: usize,
    /// Whether every file was looked at in the time given.
    pub is_whole: bool,
    /// What the ignore rules of the folder's checkout left out, which is in
    /// neither count (specs/0200, FIL-2).
    pub left_out_by_rules: LeftOutByRules,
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
    /// Found passages that the model which asked cannot be shown.
    passages_not_shown: usize,
    /// Whether some ignore rules of the checkout were not applied.
    were_rules_not_applied: bool,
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
        if self.were_rules_not_applied {
            notices.push("Some ignore rules were not applied.".to_string());
        }
        if self.passages_not_shown > 0 {
            notices.push(format!(
                "{} passages are not shown: only the engine may write what they hold.",
                self.passages_not_shown
            ));
        }
        (!notices.is_empty()).then(|| format!("[{}]", notices.join(" ")))
    }
}

impl Folder {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            description: None,
        }
    }

    /// The folder with what its tools say it holds, or with nothing said of
    /// that.
    pub fn described_as(self, description: Option<FolderDescription>) -> Self {
        Self {
            description,
            ..self
        }
    }

    /// Counts the files by the start of each, until `stop`.
    pub fn contents(&self, stop: &StopSignal) -> Result<FolderContents, CallError> {
        self.described_contents(stop).map(|(contents, _)| contents)
    }

    /// Counts the files by the start of each, until `stop`, and describes
    /// the folder from those that can be read (specs/0201, WIC-1, WIC-3).
    pub fn described_contents(
        &self,
        stop: &StopSignal,
    ) -> Result<(FolderContents, Option<FolderDescription>), CallError> {
        let files = FolderFiles::open(&self.path)?;
        let list = files.list(stop)?;
        let mut contents = FolderContents {
            text_files: 0,
            other_files: 0,
            is_whole: list.is_whole,
            left_out_by_rules: list.left_out_by_rules,
        };
        let mut readable_paths: Vec<&str> = Vec::new();
        for path in &list.paths {
            if stop.check().is_err() {
                contents.is_whole = false;
                break;
            }
            if files.starts_as_text(path) {
                contents.text_files += 1;
                readable_paths.push(path);
            } else {
                contents.other_files += 1;
            }
        }
        let description = FolderDescription::of(readable_paths, contents.is_whole);
        Ok((contents, description))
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
            were_rules_not_applied: list.left_out_by_rules.rule_files_not_applied > 0
                || list.left_out_by_rules.rules_above_not_read,
            ..SearchReach::default()
        };
        let room = limits.max_result_bytes.saturating_sub(NOTICE_BYTES);
        let mut start_not_shown: Option<String> = None;
        let top_start = match top_start_of(&list, &files, draft, room / 2) {
            Some(start) if is_start_among(&limits.passages_not_shown, &start.file) => {
                start_not_shown = Some(start.file);
                None
            }
            Some(start) if is_start_among(&limits.passages_shown_before, &start.file) => None,
            top_start => top_start,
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
        let (not_shown, mut found): (Vec<FoundPassage>, Vec<FoundPassage>) = search
            .finish()
            .into_iter()
            .partition(|passage| is_among(&limits.passages_not_shown, passage));
        // The start that is left out is counted once, also where a passage that holds the
        // searched words begins on the same line and is left out with it.
        let starts_not_counted = start_not_shown
            .iter()
            .filter(|file| !is_start_among(&passage_starts_of(&not_shown), file))
            .count();
        reach.passages_not_shown = not_shown.len() + starts_not_counted;
        let was_nothing_found = found.is_empty() && not_shown.is_empty();
        let Some(top_start) = top_start else {
            return Ok(if was_nothing_found {
                nothing_found(&list, &reach, limits.max_result_bytes)
            } else {
                found_text(&found, &reach, limits.max_result_bytes)
            });
        };
        // What the start already shows is not shown a second time below it.
        found.retain(|passage| {
            passage.file != top_start.file || passage.last_line > top_start.last_line
        });
        let shown_start = top_start.shown();
        // The start's room is taken from that of what follows it, so that the result is no
        // longer than one without it.
        let bytes_left = limits.max_result_bytes.saturating_sub(shown_start.len());
        let rest = if was_nothing_found {
            nothing_found(&list, &reach, bytes_left)
        } else {
            found_text(&found, &reach, bytes_left)
        };
        let mut sources = vec![lines_of(&top_start.file, 1, top_start.last_line)];
        sources.extend(rest.sources);
        Ok(CallResult {
            text: format!("{shown_start}{}", rest.text).trim_end().to_string(),
            sources,
            was_cut: rest.was_cut,
        })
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

fn passage_starts_of(found: &[FoundPassage]) -> Vec<PassageStart> {
    found
        .iter()
        .map(|passage| PassageStart {
            file: passage.file.clone(),
            first_line: passage.first_line,
        })
        .collect()
}

fn is_among(passages: &[PassageStart], found: &FoundPassage) -> bool {
    passages
        .iter()
        .any(|passage| passage.file == found.file && passage.first_line == found.first_line)
}

/// The words before a passage that say where it stands.
pub(crate) fn heading_of(file: &str, first_line: usize, last_line: usize) -> String {
    if first_line == last_line {
        format!("{file}, line {first_line}:\n")
    } else {
        format!("{file}, lines {first_line} to {last_line}:\n")
    }
}

/// A passage of a search's result, as the model reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShownPassage<'result> {
    pub start: PassageStart,
    /// The heading and the text below it.
    pub text: &'result str,
}

/// The passages of the result of a folder's search, in its order, or `None`
/// where `result` is not built as a search builds one. Each passage is its
/// heading and as many lines as its source names, since the start of a file
/// that describes its folder may hold blank lines. A passage that was cut has
/// fewer lines than its heading says.
pub fn shown_passages(result: &CallResult) -> Option<Vec<ShownPassage<'_>>> {
    let mut passages = Vec::with_capacity(result.sources.len());
    let mut rest = result.text.as_str();
    for source in &result.sources {
        let Source::FileLines {
            file,
            first_line,
            last_line,
        } = source
        else {
            return None;
        };
        let (heading, below_heading) = rest.split_once(":\n")?;
        let names_these_lines = heading == format!("{file}, line {first_line}")
            || heading
                .strip_prefix(&format!("{file}, lines {first_line} to "))
                .is_some_and(|last| last.parse::<usize>().is_ok());
        if !names_these_lines {
            return None;
        }
        let line_count = last_line.checked_sub(*first_line)? + 1;
        let lines_end: usize = below_heading
            .split_inclusive('\n')
            .take(line_count)
            .map(str::len)
            .sum();
        let (text, after) = rest.split_at(heading.len() + ":\n".len() + lines_end);
        passages.push(ShownPassage {
            start: PassageStart {
                file: file.clone(),
                first_line: *first_line,
            },
            text: text.trim_end_matches('\n'),
        });
        rest = after.trim_start_matches('\n');
    }
    Some(passages)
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
    let mut was_cut =
        found.len() > MAX_PASSAGES || reach.left_files || reach.passages_not_shown > 0;
    for passage in found.iter().take(MAX_PASSAGES) {
        let heading = heading_of(&passage.file, passage.first_line, passage.last_line);
        let free = room.saturating_sub(text.len() + heading.len() + PASSAGE_END.len());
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
        text.push_str(PASSAGE_END);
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

#[cfg(test)]
#[path = "folder_top_start_tests.rs"]
mod top_start_tests;
