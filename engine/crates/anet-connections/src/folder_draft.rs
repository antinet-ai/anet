//! The changes one answer prepares to a connected folder (specs/0177, CHG-4, CHG-7, CHG-10): held
//! here and seen by the calls that follow, while the folder itself stays as it is.

use crate::call::{CallError, CallResult, ConnectedTool, Source, read_arguments};
use crate::change::ChangeLimits;
use crate::folder_change::{FileChange, FolderChange};
use crate::folder_files::{FileList, FolderFiles};
use crate::text_encoding::without_mark;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const CREATE_TOOL: &str = "create";
pub const EDIT_TOOL: &str = "edit";

const PREPARED: &str = "It is prepared and not made yet: the person sees it after your answer and \
                        decides then.";

#[derive(Debug, Clone, Default)]
pub struct FolderDraft {
    files: BTreeMap<String, FileChange>,
    limits: ChangeLimits,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateArguments {
    file: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditArguments {
    file: String,
    old_text: String,
    new_text: String,
}

/// The tools a folder has beside its reading ones where it may change.
pub(crate) fn changing_tools() -> Vec<ConnectedTool> {
    vec![
        ConnectedTool {
            name: CREATE_TOOL.to_string(),
            description: "Prepare a new text file in the folder, when the person asks for one. \
                          The person sees it and decides before it is made."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "The new file's name, such as shopping.txt"
                    },
                    "text": { "type": "string", "description": "All the file is to hold" }
                },
                "required": ["file", "text"],
                "additionalProperties": false
            }),
        },
        ConnectedTool {
            name: EDIT_TOOL.to_string(),
            description: "Prepare a change to a text file of the folder, when the person asks to \
                          change, add, move or remove something in their files. Read the file \
                          first. It replaces old_text, which has to be in the file exactly once, \
                          with new_text. The person sees the change and decides before it is made."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "The file's name as search returned it"
                    },
                    "old_text": {
                        "type": "string",
                        "description": "The text to replace, copied exactly from the file"
                    },
                    "new_text": {
                        "type": "string",
                        "description": "What stands there instead; to add something, repeat \
                                        old_text and add to it"
                    }
                },
                "required": ["file", "old_text", "new_text"],
                "additionalProperties": false
            }),
        },
    ]
}

impl FolderDraft {
    pub fn with_limits(limits: ChangeLimits) -> Self {
        Self {
            files: BTreeMap::new(),
            limits,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// The text of the file at `path` as the prepared changes leave it.
    pub(crate) fn read_text(&self, files: &FolderFiles, path: &str) -> Result<String, CallError> {
        let prepared = self
            .files
            .get(plain(path))
            .and_then(|change| change.after.as_deref());
        match prepared {
            Some(text) => Ok(without_mark(text).to_string()),
            None => files.read_text(path),
        }
    }

    pub(crate) fn add_new_files_to(&self, list: &mut FileList) {
        for change in self.files.values().filter(|change| change.before.is_none()) {
            // The names are in order folder by folder, which is not the order of whole paths.
            if !list.paths.contains(&change.file) {
                let place = list.paths.partition_point(|path| *path < change.file);
                list.paths.insert(place, change.file.clone());
            }
        }
    }

    pub(crate) fn create(
        &mut self,
        files: &FolderFiles,
        arguments: &Value,
    ) -> Result<CallResult, CallError> {
        let CreateArguments { file, text } = read_arguments(arguments)?;
        let file = plain(&file).to_string();
        // Where the system ignores case, two spellings are one file.
        let is_prepared = |path: &String| path.to_lowercase() == file.to_lowercase();
        if self.files.keys().any(is_prepared) {
            return Err(CallError::FileExists);
        }
        files.check_may_create(&file)?;
        let last_line = text.lines().count().max(1);
        self.keep(FileChange {
            file: file.clone(),
            before: None,
            after: Some(text),
        })?;
        Ok(CallResult {
            text: format!("The new file {file} is as you wrote it. {PREPARED}"),
            sources: vec![Source::FileLines {
                file,
                first_line: 1,
                last_line,
                first_page: None,
                last_page: None,
            }],
            was_cut: false,
        })
    }

    pub(crate) fn edit(
        &mut self,
        files: &FolderFiles,
        arguments: &Value,
    ) -> Result<CallResult, CallError> {
        let EditArguments {
            file,
            old_text,
            new_text,
        } = read_arguments(arguments)?;
        let file = plain(&file).to_string();
        let (before, text) = match self.files.get(&file) {
            Some(change) => (change.before.clone(), change.after.clone()),
            None => {
                let text = files.read_changeable(&file)?;
                (Some(text.clone()), Some(text))
            }
        };
        let text = text.ok_or(CallError::NoSuchFile)?;
        let edited = with_passage_replaced(&text, &old_text, &new_text)?;
        let is_as_at_first = before.as_ref() == Some(&edited.text);
        self.keep(FileChange {
            file: file.clone(),
            before,
            after: Some(edited.text),
        })?;
        Ok(CallResult {
            text: if is_as_at_first {
                format!("With this, {file} is as it was before, so nothing in it will change.")
            } else {
                format!(
                    "Line {} of {file} is changed as you asked. {PREPARED}",
                    edited.first_line
                )
            },
            sources: vec![Source::FileLines {
                file,
                first_line: edited.first_line,
                last_line: edited.last_line,
                first_page: None,
                last_page: None,
            }],
            was_cut: false,
        })
    }

    /// Takes the change of one file in, or leaves the draft as it was.
    fn keep(&mut self, change: FileChange) -> Result<(), CallError> {
        if change
            .after
            .as_ref()
            .is_some_and(|text| text.contains('\0'))
        {
            return Err(CallError::NotText);
        }
        let others = || {
            self.files
                .values()
                .filter(|other| other.file != change.file)
        };
        let bytes: usize =
            others().map(FileChange::text_bytes).sum::<usize>() + change.text_bytes();
        if bytes > self.limits.text_bytes || others().count() + 1 > self.limits.files {
            return Err(CallError::ChangeTooLarge);
        }
        self.files.insert(change.file.clone(), change);
        Ok(())
    }

    /// What differs in the end, or `None` where nothing does.
    pub fn into_change(self) -> Option<FolderChange> {
        let files: Vec<FileChange> = self
            .files
            .into_values()
            .filter(|change| change.before != change.after)
            .collect();
        (!files.is_empty()).then_some(FolderChange { files })
    }
}

/// `./notes/a.txt` and `notes/a.txt` are one file.
fn plain(path: &str) -> &str {
    path.strip_prefix("./").unwrap_or(path)
}

struct Edited {
    text: String,
    first_line: usize,
    last_line: usize,
}

/// Models write line breaks as `\n`, so a file whose lines all end in
/// `\r\n` is matched and written with those.
fn with_passage_replaced(text: &str, old: &str, new: &str) -> Result<Edited, CallError> {
    let breaks = text.matches('\n').count();
    let has_windows_breaks = breaks > 0 && text.matches("\r\n").count() == breaks;
    let as_the_file_does = |passage: &str| {
        if has_windows_breaks {
            passage.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            passage.to_string()
        }
    };
    let (old, new) = (as_the_file_does(old), as_the_file_does(new));
    if old.is_empty() {
        return Err(CallError::Arguments("old_text is empty".to_string()));
    }
    if old == new {
        return Err(CallError::NothingChanged);
    }
    let mut places = overlapping_places(text, &old);
    let start = places.next().ok_or(CallError::PassageNotFound)?;
    let more = places.count();
    if more > 0 {
        return Err(CallError::PassageNotUnique { times: more + 1 });
    }
    let end = start + old.len();
    let first_line = text[..start].matches('\n').count() + 1;
    Ok(Edited {
        text: format!("{}{new}{}", &text[..start], &text[end..]),
        first_line,
        last_line: first_line + new.lines().count().saturating_sub(1),
    })
}

/// Where `passage` starts in `text`, places that overlap included.
fn overlapping_places<'text>(
    text: &'text str,
    passage: &'text str,
) -> impl Iterator<Item = usize> + 'text {
    let mut from = 0;
    std::iter::from_fn(move || {
        let place = from + text.get(from..)?.find(passage)?;
        from = place + text[place..].chars().next().map_or(1, char::len_utf8);
        Some(place)
    })
}

#[cfg(test)]
#[path = "folder_draft_tests.rs"]
mod tests;
