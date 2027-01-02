//! A connected folder of files: a model searches it and reads from it (specs/0170, CNX-10;
//! specs/0200).

use crate::call::{
    CallError, CallLimits, CallResult, PassageStart, Source, StopSignal, cut_to, read_arguments,
};
use crate::confinement;
use crate::document::{DocumentRefusal, DocumentText};
use crate::document_texts::{DocumentOutcome, DocumentTexts};
use crate::folder_description::FolderDescription;
use crate::folder_draft::{CREATE_TOOL, EDIT_TOOL, FolderDraft};
use crate::folder_files::{FileList, FileStart, FolderFiles};
use crate::folder_top_start::{is_start_among, top_start_of};
use crate::ignore_rules::LeftOutByRules;
use crate::passages::{FoundPassage, PassageSearch};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

pub const SEARCH_TOOL: &str = "search";
pub const READ_TOOL: &str = "read";

const MAX_PASSAGES: usize = 6;
const MAX_NAMED_FILES: usize = 40;
const MOST_NAMED_WORDS: usize = 8;
const MOST_CHARACTERS_OF_NAMED_WORD: usize = 40;
const READ_BEFORE_SAYING_NO: &str = "\nIf one of these files should hold the answer, read it \
                                     before you say that it is not there.";
const MAX_SEARCHED_BYTES: usize = 512 * 1024 * 1024;
/// Room a search keeps for what is said after its passages, when it sizes
/// the start of the file that describes the folder.
const NOTICE_BYTES: usize = 320;
/// Room kept in what a read returns for the words that say where it was cut,
/// which are at most this long with three line numbers in them.
const CUT_NOTICE_BYTES: usize = 200;
const MORE_PASSAGES: &str =
    "[More passages hold some of these words. Search for other words to see them.]\n";
/// What stands after each passage of a search's result.
pub(crate) const PASSAGE_END: &str = "\n\n";
#[derive(Debug, Clone)]
pub struct Folder {
    pub(crate) path: PathBuf,
    /// What the folder holds, where it was looked at (specs/0201, WIC-1).
    pub(crate) description: Option<FolderDescription>,
    /// The texts of the connection's documents, where it reads documents
    /// (specs/0200, FIL-11).
    pub(crate) documents: Option<Arc<DocumentTexts>>,
}

/// The documents of a folder, by how far they are read (specs/0200, FIL-12).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DocumentsState {
    pub read: usize,
    /// Documents whose text is not there yet, or is of an earlier state of
    /// the file.
    pub waiting: usize,
    pub left_out: BTreeMap<DocumentRefusal, usize>,
    /// Whether every file of the folder was looked at.
    pub is_whole: bool,
}

/// The files of a folder, by whether a model can read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FolderContents {
    pub text_files: usize,
    /// Files that begin as a document does, whose text a reader takes out of
    /// them (specs/0200, FIL-12).
    pub documents: usize,
    /// Whether this system can confine the reader of documents, without
    /// which they are left out (specs/0200, FIL-9).
    pub are_documents_read: bool,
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
    /// Documents whose text is not ready, which a search does not wait for.
    documents_waiting: usize,
    documents_left_out: BTreeMap<DocumentRefusal, usize>,
}

impl DocumentsState {
    fn count(&mut self, outcome: &DocumentOutcome) {
        match outcome {
            Ok(_) => self.read += 1,
            Err(reason) => *self.left_out.entry(*reason).or_default() += 1,
        }
    }
}

impl SearchReach {
    /// What the search did not go through, for the model to know.
    fn notices(&self) -> Vec<String> {
        let mut notices = Vec::new();
        if self.unread_files > 0 {
            notices.push(format!(
                "{} files could not be read as text.",
                self.unread_files
            ));
        }
        match self.documents_waiting {
            0 => {}
            1 => notices.push(
                "1 document is not read yet and was not searched; search again in a moment."
                    .to_string(),
            ),
            waiting => notices.push(format!(
                "{waiting} documents are not read yet and were not searched; search again in a \
                 moment."
            )),
        }
        for (reason, count) in &self.documents_left_out {
            notices.push(if *count == 1 {
                format!("1 document was left out: it {}.", reason.as_words())
            } else {
                format!(
                    "{count} documents were left out: each {}.",
                    reason.as_words()
                )
            });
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
        notices
    }
}

fn in_brackets(notices: &[String]) -> Option<String> {
    (!notices.is_empty()).then(|| format!("[{}]", notices.join(" ")))
}

/// The documents a search went through, by their paths.
type SearchedDocuments = BTreeMap<String, Arc<DocumentText>>;

impl Folder {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            description: None,
            documents: None,
        }
    }

    /// The folder with the place its documents' texts are kept in. Without
    /// one, its documents are not read.
    pub fn reading_documents_with(self, documents: Arc<DocumentTexts>) -> Self {
        Self {
            documents: Some(documents),
            ..self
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
            documents: 0,
            are_documents_read: confinement::confines_a_document_reader(),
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
            match files.start_of(path) {
                FileStart::Text => {
                    contents.text_files += 1;
                    readable_paths.push(path);
                }
                FileStart::Document(_) => {
                    contents.documents += 1;
                    readable_paths.push(path);
                }
                FileStart::Other => contents.other_files += 1,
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
        let mut documents = SearchedDocuments::new();
        for path in &list.paths {
            limits.stop.check()?;
            if searched_bytes >= MAX_SEARCHED_BYTES {
                reach.left_files = true;
                break;
            }
            // A file that is no text, or that went away since it was listed, is counted and
            // the model is told; it does not end the search of the others.
            let text = match draft.read_text(&files, path) {
                Ok(text) => text,
                Err(CallError::IsADocument) => {
                    // A search uses the text that is ready and waits for no reader.
                    match self.kept_document(&files, path) {
                        Ok(Some(Ok(document))) => {
                            searched_bytes += document.text().len();
                            reach.searched_files += 1;
                            search.read(path, document.text(), &limits.stop)?;
                            documents.insert(path.clone(), document);
                        }
                        Ok(Some(Err(reason))) => {
                            *reach.documents_left_out.entry(reason).or_default() += 1;
                        }
                        Ok(None) => reach.documents_waiting += 1,
                        Err(_) => reach.unread_files += 1,
                    }
                    continue;
                }
                Err(_) => {
                    reach.unread_files += 1;
                    continue;
                }
            };
            searched_bytes += text.len();
            reach.searched_files += 1;
            search.read(path, &text, &limits.stop)?;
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
                nothing_found(&arguments.query, &list, &reach, limits.max_result_bytes)
            } else {
                found_text(&found, &reach, &documents, limits.max_result_bytes)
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
            nothing_found(&arguments.query, &list, &reach, bytes_left)
        } else {
            found_text(&found, &reach, &documents, bytes_left)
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
        let files = FolderFiles::open(&self.path)?;
        let (text, document): (Cow<'_, str>, Option<Arc<DocumentText>>) =
            match draft.read_text(&files, &arguments.file) {
                Ok(text) => (Cow::Owned(text), None),
                Err(CallError::IsADocument) => {
                    let document = self.read_document(&files, &arguments.file, &limits.stop)?;
                    (Cow::Borrowed(""), Some(document))
                }
                Err(error) => return Err(error),
            };
        let text: &str = document.as_deref().map_or(&text, DocumentText::text);
        let source = |first_line, last_line| {
            vec![lines_with_pages(
                document.as_deref(),
                &arguments.file,
                first_line,
                last_line,
            )]
        };
        let line_count = text.lines().count();
        if first_line > line_count.max(1) {
            return Err(CallError::PastTheEnd { line_count });
        }
        let last_line = last_line.min(line_count.max(1));
        // What has to be said with these lines of a document, which a file of text has not.
        let said_of_document = document
            .as_deref()
            .and_then(|document| document.notice(&arguments.file, first_line, last_line))
            .map(|notice| format!("\n\n[{notice}]"))
            .unwrap_or_default();
        let wanted: String = text
            .split_inclusive('\n')
            .skip(first_line - 1)
            .take(last_line - first_line + 1)
            .collect();
        if wanted.is_empty() {
            return Ok(CallResult {
                text: "The file is empty.".to_string(),
                sources: source(first_line, last_line),
                was_cut: false,
            });
        }
        if wanted.len() + said_of_document.len() <= limits.max_result_bytes {
            let text = if said_of_document.is_empty() {
                wanted
            } else {
                format!("{}{said_of_document}", wanted.trim_end())
            };
            return Ok(CallResult {
                text,
                sources: source(first_line, last_line),
                was_cut: false,
            });
        }
        let shown = whole_lines_within(
            &wanted,
            limits
                .max_result_bytes
                .saturating_sub(CUT_NOTICE_BYTES + said_of_document.len()),
        );
        if shown.is_empty() {
            // Saying "read on from the next line" here would pass over a line unseen.
            return Err(CallError::NoRoomToShow);
        }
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
        let result_text = format!("{}\n\n{notice}{said_of_document}", shown.trim_end());
        Ok(CallResult {
            text: result_text,
            sources: source(first_line, shown_last_line),
            was_cut: true,
        })
    }

    /// What is kept of the document at `path` as the file is now, or `None`
    /// where its text is not ready.
    fn kept_document(
        &self,
        files: &FolderFiles,
        path: &str,
    ) -> Result<Option<DocumentOutcome>, CallError> {
        let Some(texts) = &self.documents else {
            return Ok(Some(Err(DocumentRefusal::ReaderNotStarted)));
        };
        match files.document_at(path)? {
            Some(document) => Ok(texts.kept_or_noted(path, &document.stamp)),
            // The file was a document a moment ago and is none now.
            None => Err(CallError::NotText),
        }
    }

    /// The text of the document at `path`, read now where it is not kept: a
    /// read of one document waits for its reader, as a search does not.
    fn read_document(
        &self,
        files: &FolderFiles,
        path: &str,
        stop: &StopSignal,
    ) -> Result<Arc<DocumentText>, CallError> {
        let Some(texts) = &self.documents else {
            return Err(CallError::DocumentNotRead(
                DocumentRefusal::ReaderNotStarted,
            ));
        };
        let document = files.document_at(path)?.ok_or(CallError::NotText)?;
        texts
            .read(path, document, stop)?
            .map_err(CallError::DocumentNotRead)
    }

    /// Reads every document of the folder that is not read yet, one after
    /// another until `stop`, and lets go of the text of those that are gone
    /// (specs/0200, FIL-12). `progress` is told how far it is after each.
    pub fn read_documents_ahead(
        &self,
        stop: &StopSignal,
        mut progress: impl FnMut(&DocumentsState),
    ) -> Result<(), CallError> {
        let files = FolderFiles::open(&self.path)?;
        let list = files.list(stop)?;
        let mut state = DocumentsState {
            is_whole: list.is_whole,
            ..DocumentsState::default()
        };
        let mut found = BTreeSet::new();
        let mut waiting = Vec::new();
        for path in list.paths {
            stop.check()?;
            let Ok(Some(document)) = files.document_at(&path) else {
                continue;
            };
            found.insert(path.clone());
            let kept = match &self.documents {
                None => Some(Err(DocumentRefusal::ReaderNotStarted)),
                Some(texts) => texts.kept(&path, &document.stamp),
            };
            match kept {
                Some(outcome) => state.count(&outcome),
                None => waiting.push(path),
            }
        }
        if let Some(texts) = &self.documents
            && state.is_whole
        {
            texts.keep_only(&found);
        }
        state.waiting = waiting.len();
        progress(&state);
        for path in waiting {
            // A file that is gone or is no document any more waits no longer.
            match self.read_document(&files, &path, stop) {
                Ok(_) => state.read += 1,
                Err(CallError::DocumentNotRead(reason)) => {
                    *state.left_out.entry(reason).or_default() += 1;
                }
                Err(
                    error @ (CallError::TimedOut | CallError::Stopped | CallError::Disconnected),
                ) => return Err(error),
                Err(_) => {}
            }
            state.waiting -= 1;
            progress(&state);
        }
        Ok(())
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
            ..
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
    lines_with_pages(None, file, first_line, last_line)
}

/// The source of some lines of a file, with their pages where the file is a
/// document.
fn lines_with_pages(
    document: Option<&DocumentText>,
    file: &str,
    first_line: usize,
    last_line: usize,
) -> Source {
    let pages = document.map(|document| document.pages_of_lines(first_line, last_line));
    Source::FileLines {
        file: file.to_string(),
        first_line,
        last_line,
        first_page: pages.map(|pages| pages.first),
        last_page: pages.map(|pages| pages.last),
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

fn found_text(
    found: &[FoundPassage],
    reach: &SearchReach,
    documents: &SearchedDocuments,
    max_bytes: usize,
) -> CallResult {
    let mut notices = reach.notices();
    let mut said_of_documents = BTreeSet::new();
    for passage in found.iter().take(MAX_PASSAGES) {
        let said = documents.get(&passage.file).and_then(|document| {
            document.notice(&passage.file, passage.first_line, passage.last_line)
        });
        if let Some(said) = said
            && said_of_documents.insert(said.clone())
        {
            notices.push(said);
        }
    }
    let notice = in_brackets(&notices).unwrap_or_default();
    // The room for the passages is what the words after them leave, so that a small result
    // still shows a passage.
    let room = max_bytes.saturating_sub(notice.len() + MORE_PASSAGES.len());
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
        sources.push(lines_with_pages(
            documents.get(&passage.file).map(Arc::as_ref),
            &passage.file,
            passage.first_line,
            shown_last_line,
        ));
    }
    if found.len() > sources.len() {
        text.push_str(MORE_PASSAGES);
    }
    text.push_str(&notice);
    CallResult {
        text: cut_to(text.trim_end(), max_bytes).to_string(),
        sources,
        was_cut,
    }
}

/// The words of `query` as a result names them, in quotes and within `max_bytes`.
fn named_words(query: &str, max_bytes: usize) -> String {
    let mut words: Vec<&str> = Vec::new();
    for word in query.split(|character: char| !character.is_alphanumeric()) {
        let is_nameable = !word.is_empty() && word.chars().count() <= MOST_CHARACTERS_OF_NAMED_WORD;
        if is_nameable && !words.contains(&word) {
            words.push(word);
        }
    }
    let mut named = String::new();
    for word in words.into_iter().take(MOST_NAMED_WORDS) {
        let separator = if named.is_empty() { ": " } else { ", " };
        if named.len() + separator.len() + word.len() + 2 > max_bytes {
            break;
        }
        named.push_str(&format!("{separator}\"{word}\""));
    }
    named
}

/// Names the words that were looked for and what the folder holds, so that the model can
/// search again with words the files use, or read one of them.
fn nothing_found(
    query: &str,
    list: &FileList,
    reach: &SearchReach,
    max_bytes: usize,
) -> CallResult {
    let mut text = format!(
        "No file searched holds any of these words{}. Files searched: {}.",
        named_words(query, max_bytes / 4),
        reach.searched_files
    );
    if let Some(notice) = in_brackets(&reach.notices()) {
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
            if text.len() + path.len() + 1 + READ_BEFORE_SAYING_NO.len() > max_bytes {
                break;
            }
            text.push('\n');
            text.push_str(path);
        }
        if text.len() + READ_BEFORE_SAYING_NO.len() <= max_bytes {
            text.push_str(READ_BEFORE_SAYING_NO);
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
