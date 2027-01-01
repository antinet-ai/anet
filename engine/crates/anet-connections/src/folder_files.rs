//! The files of a connected folder, opened so that nothing outside it can be read (specs/0170,
//! CNX-10).
//!
//! Every path is walked one name at a time from an open handle of the folder, and no link is
//! followed at any step. The handle that is checked is the handle that is read, so a link
//! swapped in between leads nowhere.

use crate::call::{CallError, StopSignal};
use crate::document::{DocumentKind, DocumentRefusal, MAX_DOCUMENT_BYTES};
use crate::ignore_rules::{IgnoreRules, LeftOutByRules};
use crate::text_encoding;
use cap_fs_ext::{DirExt, FollowSymlinks, OpenOptionsFollowExt};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, File, Metadata, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub(crate) const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// How much of a file says whether it is text.
const CHECKED_START_BYTES: u64 = 4096;
/// How much of a file says which kind of document it is.
const DOCUMENT_START_BYTES: u64 = 8;
const MAX_FOLDER_DEPTH: usize = 32;
const MAX_LISTED_FILES: usize = 20_000;

/// What a file begins as, which decides how it is read: a document by its
/// first bytes, then text (specs/0200, FIL-15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileStart {
    Text,
    Document(DocumentKind),
    Other,
}

/// What tells a file from the one that was read under the same name before.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileStamp {
    size: u64,
    modified: Option<std::time::SystemTime>,
    /// When the file or what is written about it last changed, in seconds
    /// and nanoseconds, where the system keeps that.
    changed: Option<(i64, i64)>,
}

impl FileStamp {
    fn of(metadata: &cap_std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let changed = {
            use cap_std::fs::MetadataExt;
            Some((metadata.ctime(), metadata.ctime_nsec()))
        };
        #[cfg(not(unix))]
        let changed = None;
        Self {
            size: metadata.len(),
            modified: metadata
                .modified()
                .ok()
                .map(cap_std::time::SystemTime::into_std),
            changed,
        }
    }
}

/// A document of the folder, opened as every file of it is.
pub(crate) struct OpenDocument {
    pub(crate) kind: DocumentKind,
    pub(crate) stamp: FileStamp,
    file: File,
}

impl OpenDocument {
    /// The document's bytes, where it is within the size a reader is given.
    pub(crate) fn bytes(self) -> Result<Result<Vec<u8>, DocumentRefusal>, CallError> {
        if self.stamp.size > MAX_DOCUMENT_BYTES {
            return Ok(Err(DocumentRefusal::BeyondALimit));
        }
        let mut bytes = Vec::new();
        self.file
            .take(MAX_DOCUMENT_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| unreadable(&error))?;
        // The file may have grown since its size was read.
        if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
            return Ok(Err(DocumentRefusal::BeyondALimit));
        }
        Ok(Ok(bytes))
    }
}

pub(crate) struct FolderFiles {
    root: Dir,
    /// Where the folder lies, to find the rule files above it.
    path: PathBuf,
}

/// The files of a folder, by their paths from it with `/` between names.
pub(crate) struct FileList {
    pub(crate) paths: Vec<String>,
    /// Whether every file the folder shows is in `paths`.
    pub(crate) is_whole: bool,
    /// What the ignore rules of the folder's checkout left out of `paths`
    /// (specs/0200, FIL-2).
    pub(crate) left_out_by_rules: LeftOutByRules,
}

impl FolderFiles {
    pub(crate) fn open(folder: &Path) -> Result<Self, CallError> {
        Dir::open_ambient_dir(folder, ambient_authority())
            .map(|root| Self {
                root,
                path: folder.to_path_buf(),
            })
            .map_err(|error| CallError::FolderUnavailable(error.kind().to_string()))
    }

    /// Lists the files, in the order of their names. Hidden files and
    /// folders, links and folders that cannot be opened are left out, and so
    /// is what the ignore rules of the folder's checkout name: a folder they
    /// name is not entered, and nothing they name counts toward a limit.
    pub(crate) fn list(&self, stop: &StopSignal) -> Result<FileList, CallError> {
        let mut list = FileList {
            paths: Vec::new(),
            is_whole: true,
            left_out_by_rules: LeftOutByRules::default(),
        };
        let root = self
            .root
            .try_clone()
            .map_err(|error| CallError::FolderUnavailable(error.kind().to_string()))?;
        let mut rules = IgnoreRules::above(&self.path);
        add_files_of(&root, "", 0, &mut list, &mut rules, stop)?;
        list.left_out_by_rules = rules.left_out();
        Ok(list)
    }

    /// The text of the file at `path`, without a byte order mark. A file in
    /// UTF-16 with a mark is read too (specs/0200, FIL-6).
    pub(crate) fn read_text(&self, path: &str) -> Result<String, CallError> {
        let (folder, file_name) = self.folder_of(path)?;
        read_text_of(&folder, file_name)
    }

    /// What the file at `path` begins as. A file that cannot be opened is
    /// neither text nor a document.
    pub(crate) fn start_of(&self, path: &str) -> FileStart {
        let start = self
            .folder_of(path)
            .and_then(|(folder, file_name)| read_up_to(&folder, file_name, CHECKED_START_BYTES));
        match start {
            Err(_) => FileStart::Other,
            Ok(bytes) => match DocumentKind::of_start(&bytes) {
                Some(kind) => FileStart::Document(kind),
                None if text_encoding::starts_as_text(&bytes) => FileStart::Text,
                None => FileStart::Other,
            },
        }
    }

    /// The file at `path`, open, where it begins as a document does.
    pub(crate) fn document_at(&self, path: &str) -> Result<Option<OpenDocument>, CallError> {
        let (folder, file_name) = self.folder_of(path)?;
        let (mut file, metadata) = open_regular(&folder, file_name)?;
        let (Some(kind), _) = kind_of_open_file(&mut file)? else {
            return Ok(None);
        };
        file.seek(SeekFrom::Start(0))
            .map_err(|error| unreadable(&error))?;
        Ok(Some(OpenDocument {
            kind,
            stamp: FileStamp::of(&metadata),
            file,
        }))
    }

    pub(crate) fn root(&self) -> &Dir {
        &self.root
    }

    /// The whole text of the file at `path`, a byte order mark included, or
    /// `None` where there is no such file.
    pub(crate) fn read_if_there(&self, path: &str) -> Result<Option<String>, CallError> {
        let (folder, file_name) = self.folder_of(path)?;
        match folder.symlink_metadata(file_name) {
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(unreadable(&error)),
            Ok(_) => text_with_mark(&folder, file_name).map(Some),
        }
    }

    /// The open folder that holds the file at `path`, and the file's name.
    pub(crate) fn folder_of<'path>(
        &self,
        path: &'path str,
    ) -> Result<(Dir, &'path str), CallError> {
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
pub(crate) fn is_shown(name: &str) -> bool {
    let names_a_stream = cfg!(windows) && name.contains(':');
    !name.is_empty() && !name.starts_with('.') && !name.contains('\\') && !names_a_stream
}

fn add_files_of(
    folder: &Dir,
    path_of_folder: &str,
    depth: usize,
    list: &mut FileList,
    rules: &mut IgnoreRules,
    stop: &StopSignal,
) -> Result<(), CallError> {
    stop.check()?;
    let has_rules_of_its_own = rules.enter(folder, path_of_folder);
    let added = add_entries_of(folder, path_of_folder, depth, list, rules, stop);
    if has_rules_of_its_own {
        rules.leave();
    }
    added
}

fn add_entries_of(
    folder: &Dir,
    path_of_folder: &str,
    depth: usize,
    list: &mut FileList,
    rules: &mut IgnoreRules,
    stop: &StopSignal,
) -> Result<(), CallError> {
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
        let is_listed = is_shown(&name)
            && (file_type.is_file() || file_type.is_dir())
            && !rules
                .is_left_out_and_counted(&format!("{path_of_folder}{name}"), file_type.is_dir());
        if is_listed {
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
                add_files_of(&inner, &format!("{path}/"), depth + 1, list, rules, stop)?;
            }
            _ => list.is_whole = false,
        }
    }
    Ok(())
}

/// The first `max_bytes` of a regular file.
pub(crate) fn read_up_to(
    folder: &Dir,
    file_name: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, CallError> {
    let (file, _) = open_regular(folder, file_name)?;
    let mut bytes = Vec::new();
    file.take(max_bytes)
        .read_to_end(&mut bytes)
        .map_err(|error| unreadable(&error))?;
    Ok(bytes)
}

fn open_regular(folder: &Dir, file_name: &str) -> Result<(File, Metadata), CallError> {
    let file = open_no_follow(folder, file_name, OpenOptions::new().read(true))
        .map_err(|error| unreadable(&error))?;
    let metadata = file.metadata().map_err(|error| unreadable(&error))?;
    if !metadata.is_file() {
        return Err(CallError::NoSuchFile);
    }
    Ok((file, metadata))
}

/// The kind of document an open file begins as. What was read of it for that
/// is in the second value.
fn kind_of_open_file(file: &mut File) -> Result<(Option<DocumentKind>, Vec<u8>), CallError> {
    let mut start = Vec::with_capacity(DOCUMENT_START_BYTES as usize);
    file.take(DOCUMENT_START_BYTES)
        .read_to_end(&mut start)
        .map_err(|error| unreadable(&error))?;
    Ok((DocumentKind::of_start(&start), start))
}

pub(crate) fn open_no_follow(
    folder: &Dir,
    file_name: &str,
    options: &mut OpenOptions,
) -> io::Result<File> {
    options.follow(FollowSymlinks::No);
    #[cfg(unix)]
    {
        // Opening a named pipe would otherwise wait for a writer.
        use cap_fs_ext::OpenOptionsSyncExt;
        options.nonblock(true);
    }
    folder.open_with(file_name, options)
}

fn read_text_of(folder: &Dir, file_name: &str) -> Result<String, CallError> {
    text_encoding::text_of(bytes_of(folder, file_name)?).ok_or(CallError::NotText)
}

/// The text of a file that may be changed, which is UTF-8 alone: a file in
/// UTF-16 is read and never written (specs/0177, CHG-10).
pub(crate) fn text_with_mark(folder: &Dir, file_name: &str) -> Result<String, CallError> {
    let bytes = match bytes_of(folder, file_name) {
        Err(CallError::IsADocument) => {
            return Err(CallError::FileNotChangeable(
                "a document is read and not changed".to_string(),
            ));
        }
        bytes => bytes?,
    };
    if text_encoding::is_utf16_text(&bytes) {
        return Err(CallError::FileNotChangeable(
            "a file in UTF-16 is read and not changed".to_string(),
        ));
    }
    if bytes.contains(&0) {
        return Err(CallError::NotText);
    }
    String::from_utf8(bytes).map_err(|_| CallError::NotText)
}

/// The bytes of a file within the size a connection reads. A file that
/// begins as a document is never read as text, also where its bytes would
/// pass as text (specs/0200, FIL-15), and no more than its start is read here.
fn bytes_of(folder: &Dir, file_name: &str) -> Result<Vec<u8>, CallError> {
    let (mut file, _) = open_regular(folder, file_name)?;
    let (kind, mut bytes) = kind_of_open_file(&mut file)?;
    if kind.is_some() {
        return Err(CallError::IsADocument);
    }
    file.take(MAX_FILE_BYTES + 1 - bytes.len() as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| unreadable(&error))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(CallError::FileTooLarge {
            limit: MAX_FILE_BYTES,
        });
    }
    Ok(bytes)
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
