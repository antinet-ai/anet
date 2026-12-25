//! A change to files, made whole or not at all (specs/0177, CHG-21, CHG-23 to CHG-25).
//!
//! A new version is written beside its file and the two change places in one step. What comes out
//! is then compared with what should have been there, so a write by another program in between is
//! noticed and put back.

use crate::change::{ChangeFailure, PlaceState, Settled, Side};
use crate::changeable_files::{bytes_of, open_to_change};
use crate::file_swap::{
    create_new, finish_swap, keep_identity, move_without_replacing, remove_ours, swap, sync_folder,
};
use crate::folder_files::FolderFiles;
use cap_std::fs::Dir;
use serde::{Deserialize, Serialize};
use std::io::{self, ErrorKind, Write};
use std::path::Path;

/// A file's whole text on both sides, a byte order mark included; `None`
/// where the file is not there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileChange {
    /// The path from the folder, with `/` between names.
    pub file: String,
    pub before: Option<String>,
    pub after: Option<String>,
}

impl FileChange {
    pub(crate) fn text_bytes(&self) -> usize {
        self.before.as_ref().map_or(0, String::len) + self.after.as_ref().map_or(0, String::len)
    }

    fn reversed(&self) -> Self {
        Self {
            file: self.file.clone(),
            before: self.after.clone(),
            after: self.before.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FolderChange {
    pub files: Vec<FileChange>,
}

/// The moments between which a stop or another program's write can fall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Checked,
    NewVersionStarted,
    NewVersionWritten,
    InPlace,
    Compared,
    PutBack,
    FileDone,
}

/// Why one file was not changed.
enum NotPlaced {
    /// Another program wrote there. `kept` is where its text is, if not in
    /// the file.
    Changed {
        kept: Option<String>,
    },
    Failed(io::Error),
}

impl From<io::Error> for NotPlaced {
    fn from(error: io::Error) -> Self {
        Self::Failed(error)
    }
}

impl FolderChange {
    /// Files to remove come last, so that little has to be made anew where
    /// one of them cannot be.
    pub(crate) fn reversed(&self) -> Self {
        let mut files: Vec<FileChange> = self.files.iter().map(FileChange::reversed).collect();
        files.sort_by_key(|change| change.after.is_none());
        Self { files }
    }

    pub(crate) fn make(&self, folder: &Path, mark: &str) -> Result<(), ChangeFailure> {
        self.make_watched(folder, mark, &mut |_| {})
    }

    fn make_watched(
        &self,
        folder: &Path,
        mark: &str,
        watch: &mut dyn FnMut(Step),
    ) -> Result<(), ChangeFailure> {
        let files = FolderFiles::open(folder).map_err(|error| ChangeFailure::Failed {
            file: None,
            reason: error.to_string(),
        })?;
        let changed: Vec<String> = self
            .files
            .iter()
            .filter(|change| side_of(&files, change) != Side::Before)
            .map(|change| change.file.clone())
            .collect();
        if !changed.is_empty() {
            return Err(ChangeFailure::OutOfDate {
                places: changed,
                kept: Vec::new(),
            });
        }
        watch(Step::Checked);
        for (position, change) in self.files.iter().enumerate() {
            let Err(reason) = place(&files, change, &temporary_name(mark, position), watch) else {
                watch(Step::FileDone);
                continue;
            };
            let is_as_before = match &reason {
                NotPlaced::Changed { .. } => true,
                NotPlaced::Failed(_) => {
                    put_back(&files, change, &temporary_name(mark, position)).is_ok()
                }
            };
            if !self.take_back(&files, position, mark) || !is_as_before {
                return Err(ChangeFailure::Mixed(self.states(&files)));
            }
            return Err(match reason {
                NotPlaced::Changed { kept } => ChangeFailure::OutOfDate {
                    places: vec![change.file.clone()],
                    kept: kept.into_iter().collect(),
                },
                NotPlaced::Failed(error) => ChangeFailure::Failed {
                    file: Some(change.file.clone()),
                    reason: error.to_string(),
                },
            });
        }
        Ok(())
    }

    /// Takes back the first `count` files, whether they were changed or not.
    fn take_back(&self, files: &FolderFiles, count: usize, mark: &str) -> bool {
        let mut is_whole = true;
        for (position, change) in self.files[..count].iter().enumerate().rev() {
            if side_of(files, change) == Side::After {
                let temporary = temporary_name(mark, position);
                is_whole &= place(files, &change.reversed(), &temporary, &mut |_| {}).is_ok();
            } else {
                is_whole = false;
            }
        }
        is_whole
    }

    fn states(&self, files: &FolderFiles) -> Vec<PlaceState> {
        self.files
            .iter()
            .map(|change| PlaceState {
                place: change.file.clone(),
                side: side_of(files, change),
            })
            .collect()
    }

    pub(crate) fn settle(&self, folder: &Path, mark: &str) -> Settled {
        let Ok(files) = FolderFiles::open(folder) else {
            return Settled::NotReachable;
        };
        for (position, change) in self.files.iter().enumerate() {
            if clear_temporary(&files, change, &temporary_name(mark, position)).is_err() {
                return Settled::Mixed(self.states(&files));
            }
        }
        let states = self.states(&files);
        let all_are = |side: Side| states.iter().all(|state| state.side == side);
        if all_are(Side::After) {
            return Settled::Made;
        }
        if all_are(Side::Before) {
            return Settled::NotMade;
        }
        if states.iter().any(|state| state.side == Side::Neither) {
            return Settled::Mixed(states);
        }
        for (position, change) in self.files.iter().enumerate().rev() {
            if states[position].side == Side::After
                && place(
                    &files,
                    &change.reversed(),
                    &temporary_name(mark, position),
                    &mut |_| {},
                )
                .is_err()
            {
                return Settled::Mixed(self.states(&files));
            }
        }
        Settled::NotMade
    }
}

/// Hidden, so that no connection shows it.
fn temporary_name(mark: &str, position: usize) -> String {
    format!(".anet-{mark}-{position}")
}

fn side_of(files: &FolderFiles, change: &FileChange) -> Side {
    let now = match files.read_if_there(&change.file) {
        Ok(now) => now,
        Err(_) => return Side::Neither,
    };
    if now == change.before {
        Side::Before
    } else if now == change.after {
        Side::After
    } else {
        Side::Neither
    }
}

fn place(
    files: &FolderFiles,
    change: &FileChange,
    temporary: &str,
    watch: &mut dyn FnMut(Step),
) -> Result<(), NotPlaced> {
    let (folder, name) = files
        .folder_of(&change.file)
        .map_err(|error| io::Error::other(error.to_string()))?;
    match (&change.before, &change.after) {
        (Some(before), Some(after)) => replace(&folder, name, temporary, before, after, watch),
        (None, Some(after)) => create(&folder, name, temporary, after, watch),
        (Some(before), None) => remove(&folder, name, temporary, before, watch),
        (None, None) => Ok(()),
    }?;
    sync_folder(&folder)?;
    Ok(())
}

fn replace(
    folder: &Dir,
    name: &str,
    temporary: &str,
    before: &str,
    after: &str,
    watch: &mut dyn FnMut(Step),
) -> Result<(), NotPlaced> {
    let original =
        open_to_change(folder, name).map_err(|error| io::Error::other(error.to_string()))?;
    let written = write_new(folder, temporary, after, true, watch).and_then(|new| {
        keep_identity(&original, &new)?;
        new.sync_all()
    });
    drop(original);
    if let Err(error) = written {
        remove_ours(folder, temporary)?;
        return Err(error.into());
    }
    watch(Step::NewVersionWritten);
    if let Err(error) = swap(folder, temporary, name) {
        remove_ours(folder, temporary)?;
        return Err(match error.kind() {
            ErrorKind::NotFound => NotPlaced::Changed { kept: None },
            _ => error.into(),
        });
    }
    watch(Step::InPlace);
    if holds(folder, temporary, before)? {
        watch(Step::Compared);
        remove_ours(folder, temporary)?;
        return Ok(());
    }
    swap(folder, temporary, name)?;
    watch(Step::PutBack);
    let kept = if holds(folder, temporary, after)? {
        remove_ours(folder, temporary)?;
        None
    } else {
        Some(show_under_free_name(folder, temporary, name)?)
    };
    Err(NotPlaced::Changed { kept })
}

fn create(
    folder: &Dir,
    name: &str,
    temporary: &str,
    after: &str,
    watch: &mut dyn FnMut(Step),
) -> Result<(), NotPlaced> {
    let written = write_new(folder, temporary, after, false, watch).and_then(|new| new.sync_all());
    if let Err(error) = written {
        remove_ours(folder, temporary)?;
        return Err(error.into());
    }
    watch(Step::NewVersionWritten);
    if let Err(error) = move_without_replacing(folder, temporary, name) {
        remove_ours(folder, temporary)?;
        return Err(match error.kind() {
            ErrorKind::AlreadyExists => NotPlaced::Changed { kept: None },
            _ => error.into(),
        });
    }
    watch(Step::InPlace);
    Ok(())
}

fn remove(
    folder: &Dir,
    name: &str,
    temporary: &str,
    before: &str,
    watch: &mut dyn FnMut(Step),
) -> Result<(), NotPlaced> {
    move_without_replacing(folder, name, temporary).map_err(|error| match error.kind() {
        ErrorKind::NotFound => NotPlaced::Changed { kept: None },
        _ => error.into(),
    })?;
    watch(Step::InPlace);
    if holds(folder, temporary, before)? {
        watch(Step::Compared);
        remove_ours(folder, temporary)?;
        return Ok(());
    }
    let kept = match move_without_replacing(folder, temporary, name) {
        Ok(()) => None,
        Err(_) => Some(show_under_free_name(folder, temporary, name)?),
    };
    Err(NotPlaced::Changed { kept })
}

fn write_new(
    folder: &Dir,
    temporary: &str,
    text: &str,
    is_private: bool,
    watch: &mut dyn FnMut(Step),
) -> io::Result<cap_std::fs::File> {
    let mut new = create_new(folder, temporary, is_private)?;
    watch(Step::NewVersionStarted);
    new.write_all(text.as_bytes())?;
    Ok(new)
}

fn holds(folder: &Dir, name: &str, text: &str) -> io::Result<bool> {
    Ok(bytes_of(folder, name)? == text.as_bytes())
}

/// Takes back a file whose change failed at an unknown step.
fn put_back(files: &FolderFiles, change: &FileChange, temporary: &str) -> Result<(), NotPlaced> {
    clear_temporary(files, change, temporary)?;
    match side_of(files, change) {
        Side::Before => Ok(()),
        Side::After => place(files, &change.reversed(), temporary, &mut |_| {}),
        Side::Neither => Err(NotPlaced::Changed { kept: None }),
    }
}

/// Removes what a stopped change left beside a file. What is not ours there
/// is another program's text, which goes back to its place or is kept in
/// sight.
fn clear_temporary(files: &FolderFiles, change: &FileChange, temporary: &str) -> io::Result<()> {
    let (folder, name) = files
        .folder_of(&change.file)
        .map_err(|error| io::Error::other(error.to_string()))?;
    finish_swap(&folder, temporary, name)?;
    let left = match bytes_of(&folder, temporary) {
        Ok(left) => left,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let is_before = change
        .before
        .as_ref()
        .is_some_and(|text| text.as_bytes() == left);
    let is_start_of_after = change
        .after
        .as_ref()
        .is_some_and(|text| text.as_bytes().starts_with(&left));
    if change.after.is_none() {
        // The file was moved aside to be removed, and this is the only copy.
        if move_without_replacing(&folder, temporary, name).is_ok() {
            return sync_folder(&folder);
        }
        if is_before {
            remove_ours(&folder, temporary)?;
        } else {
            show_under_free_name(&folder, temporary, name)?;
        }
    } else if change.before.is_some() && side_of(files, change) == Side::After {
        // The two were exchanged, so this came out of the file's place, or someone made the same
        // change by hand and this is as far as ours got.
        if !is_before && !is_start_of_after {
            swap(&folder, temporary, name)?;
        }
        remove_ours(&folder, temporary)?;
    } else if is_start_of_after {
        remove_ours(&folder, temporary)?;
    } else {
        show_under_free_name(&folder, temporary, name)?;
    }
    sync_folder(&folder)
}

const MOST_KEPT_NAMES: u32 = 1000;

/// Gives a file that is not ours a name its owner will find.
fn show_under_free_name(folder: &Dir, temporary: &str, name: &str) -> io::Result<String> {
    let (stem, ending) = match name.rsplit_once('.') {
        Some((stem, ending)) => (stem, format!(".{ending}")),
        None => (name, String::new()),
    };
    for number in 1..=MOST_KEPT_NAMES {
        let shown = format!("{stem} (kept {number}){ending}");
        match move_without_replacing(folder, temporary, &shown) {
            Ok(()) => return Ok(shown),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other("no free name was found for it"))
}

/// Whether two files of `folder` can change places, tried with two files of
/// our own (CHG-2).
pub fn check_can_change(folder: &Path) -> io::Result<()> {
    let files = FolderFiles::open(folder).map_err(|error| io::Error::other(error.to_string()))?;
    let trial = |side: &str| format!(".anet-trial-{}-{side}", std::process::id());
    let (one, other) = (trial("a"), trial("b"));
    let folder = files.root();
    let tried = write_new(folder, &one, &one, true, &mut |_| {})
        .and_then(|_| write_new(folder, &other, &other, true, &mut |_| {}))
        .and_then(|_| swap(folder, &one, &other))
        .and_then(|()| {
            if holds(folder, &one, &other)? {
                Ok(())
            } else {
                Err(ErrorKind::Unsupported.into())
            }
        });
    remove_ours(folder, &one)?;
    remove_ours(folder, &other)?;
    tried
}

#[cfg(test)]
#[path = "folder_change_tests.rs"]
mod tests;
