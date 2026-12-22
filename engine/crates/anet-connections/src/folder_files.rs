//! The files of a connected folder, opened so that nothing outside it can be read (specs/0170,
//! CNX-10).
//!
//! Every path is walked one name at a time from an open handle of the folder, and no link is
//! followed at any step. The handle that is checked is the handle that is read, so a link
//! swapped in between leads nowhere.

use crate::call::{CallError, StopSignal};
use cap_fs_ext::{DirExt, FollowSymlinks, OpenOptionsFollowExt};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, OpenOptions};
use std::io::{ErrorKind, Read};
use std::path::Path;

pub(crate) const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// How much of a file says whether it is text.
const CHECKED_START_BYTES: u64 = 4096;
const MAX_FOLDER_DEPTH: usize = 32;
const MAX_LISTED_FILES: usize = 20_000;

pub(crate) struct FolderFiles {
    root: Dir,
}

/// The files of a folder, by their paths from it with `/` between names.
pub(crate) struct FileList {
    pub(crate) paths: Vec<String>,
    /// Whether every file the folder shows is in `paths`.
    pub(crate) is_whole: bool,
}

impl FolderFiles {
    pub(crate) fn open(folder: &Path) -> Result<Self, CallError> {
        Dir::open_ambient_dir(folder, ambient_authority())
            .map(|root| Self { root })
            .map_err(|error| CallError::FolderUnavailable(error.kind().to_string()))
    }

    /// Lists the files, in the order of their names. Hidden files and
    /// folders, links and folders that cannot be opened are left out.
    pub(crate) fn list(&self, stop: &StopSignal) -> Result<FileList, CallError> {
        let mut list = FileList {
            paths: Vec::new(),
            is_whole: true,
        };
        let root = self
            .root
            .try_clone()
            .map_err(|error| CallError::FolderUnavailable(error.kind().to_string()))?;
        add_files_of(&root, "", 0, &mut list, stop)?;
        Ok(list)
    }

    /// The text of the file at `path`, without a byte order mark.
    pub(crate) fn read_text(&self, path: &str) -> Result<String, CallError> {
        let (folder, file_name) = self.folder_of(path)?;
        read_text_of(&folder, file_name)
    }

    /// Whether the file at `path` can be opened and begins as text does.
    pub(crate) fn starts_as_text(&self, path: &str) -> bool {
        let start = self
            .folder_of(path)
            .and_then(|(folder, file_name)| read_up_to(&folder, file_name, CHECKED_START_BYTES));
        start.is_ok_and(|bytes| {
            let is_cut_character = |error: std::str::Utf8Error| error.error_len().is_none();
            !bytes.contains(&0)
                && std::str::from_utf8(&bytes).map_or_else(is_cut_character, |_| true)
        })
    }

    /// The open folder that holds the file at `path`, and the file's name.
    fn folder_of<'path>(&self, path: &'path str) -> Result<(Dir, &'path str), CallError> {
        let names: Vec<&str> = path.strip_prefix("./").unwrap_or(path).split('/').collect();
        let Some((file_name, folder_names)) = names.split_last() else {
            return Err(CallError::NoSuchFile);
        };
        if names.len() > MAX_FOLDER_DEPTH || !names.iter().copied().all(is_shown) {
            return Err(CallError::NoSuchFile);
        }
        let mut folder = self
            .root
            .try_clone()
            .map_err(|error| CallError::FolderUnavailable(error.kind().to_string()))?;
        for name in folder_names {
            folder = folder
                .open_dir_nofollow(name)
                .map_err(|error| unreadable(&error))?;
        }
        Ok((folder, file_name))
    }
}

/// Whether a connection shows an entry of this name. It leaves out hidden
/// entries, and with them `.` and `..`.
fn is_shown(name: &str) -> bool {
    let names_a_stream = cfg!(windows) && name.contains(':');
    !name.is_empty() && !name.starts_with('.') && !name.contains('\\') && !names_a_stream
}

fn add_files_of(
    folder: &Dir,
    path_of_folder: &str,
    depth: usize,
    list: &mut FileList,
    stop: &StopSignal,
) -> Result<(), CallError> {
    stop.check()?;
    let Ok(entries) = folder.entries() else {
        list.is_whole = false;
        return Ok(());
    };
    let mut named_entries = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            list.is_whole = false;
            continue;
        };
        let (Ok(name), Ok(file_type)) = (entry.file_name().into_string(), entry.file_type()) else {
            list.is_whole = false;
            continue;
        };
        if is_shown(&name) && (file_type.is_file() || file_type.is_dir()) {
            named_entries.push((name, file_type.is_dir()));
        }
        if named_entries.len() > MAX_LISTED_FILES {
            list.is_whole = false;
            break;
        }
    }
    named_entries.sort();
    for (name, is_folder) in named_entries {
        if list.paths.len() >= MAX_LISTED_FILES {
            list.is_whole = false;
            return Ok(());
        }
        let path = format!("{path_of_folder}{name}");
        if !is_folder {
            list.paths.push(path);
            continue;
        }
        match folder.open_dir_nofollow(&name) {
            Ok(inner) if depth + 1 < MAX_FOLDER_DEPTH => {
                add_files_of(&inner, &format!("{path}/"), depth + 1, list, stop)?;
            }
            _ => list.is_whole = false,
        }
    }
    Ok(())
}

/// The first `max_bytes` of a regular file.
fn read_up_to(folder: &Dir, file_name: &str, max_bytes: u64) -> Result<Vec<u8>, CallError> {
    let mut options = OpenOptions::new();
    options.read(true).follow(FollowSymlinks::No);
    #[cfg(unix)]
    {
        // Opening a named pipe would otherwise wait for a writer.
        use cap_fs_ext::OpenOptionsSyncExt;
        options.nonblock(true);
    }
    let file = folder
        .open_with(file_name, &options)
        .map_err(|error| unreadable(&error))?;
    let metadata = file.metadata().map_err(|error| unreadable(&error))?;
    if !metadata.is_file() {
        return Err(CallError::NoSuchFile);
    }
    let mut bytes = Vec::new();
    file.take(max_bytes)
        .read_to_end(&mut bytes)
        .map_err(|error| unreadable(&error))?;
    Ok(bytes)
}

fn read_text_of(folder: &Dir, file_name: &str) -> Result<String, CallError> {
    let bytes = read_up_to(folder, file_name, MAX_FILE_BYTES + 1)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(CallError::FileTooLarge {
            limit: MAX_FILE_BYTES,
        });
    }
    if bytes.contains(&0) {
        return Err(CallError::NotText);
    }
    let text = String::from_utf8(bytes).map_err(|_| CallError::NotText)?;
    Ok(match text.strip_prefix('\u{feff}') {
        Some(without_mark) => without_mark.to_string(),
        None => text,
    })
}

fn unreadable(error: &std::io::Error) -> CallError {
    match error.kind() {
        ErrorKind::NotFound | ErrorKind::NotADirectory => CallError::NoSuchFile,
        kind => CallError::FileUnreadable(kind.to_string()),
    }
}

#[cfg(test)]
#[path = "folder_files_tests.rs"]
mod tests;
