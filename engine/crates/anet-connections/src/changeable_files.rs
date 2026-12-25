//! Which files of a folder a change may touch (specs/0177, CHG-10).

use crate::call::CallError;
use crate::folder_files::{FolderFiles, MAX_FILE_BYTES, open_no_follow, text_with_mark};
use cap_fs_ext::MetadataExt;
use cap_std::fs::{Dir, File, OpenOptions};
use std::io::{self, ErrorKind, Read};

/// The most common limit of a file system, less room for `(kept 1)`.
const MAX_NAME_BYTES: usize = 240;

/// Kinds a system or a shell runs when they are opened by name.
const RUNNABLE_KINDS: [&str; 52] = [
    "action",
    "app",
    "appimage",
    "applescript",
    "bash",
    "bat",
    "cmd",
    "com",
    "command",
    "cpl",
    "csh",
    "desktop",
    "dll",
    "exe",
    "fileloc",
    "fish",
    "hta",
    "inetloc",
    "inf",
    "jar",
    "js",
    "jse",
    "ksh",
    "lnk",
    "mobileconfig",
    "msc",
    "msi",
    "php",
    "pif",
    "pl",
    "plist",
    "ps1",
    "psd1",
    "psm1",
    "py",
    "pyw",
    "rb",
    "reg",
    "scpt",
    "scr",
    "service",
    "sh",
    "terminal",
    "timer",
    "tool",
    "url",
    "vbe",
    "vbs",
    "webloc",
    "workflow",
    "wsf",
    "zsh",
];

impl FolderFiles {
    /// The whole text of a file a change may touch, a byte order mark
    /// included.
    pub(crate) fn read_changeable(&self, path: &str) -> Result<String, CallError> {
        let (folder, file_name) = self.folder_to_change(path)?;
        if !has_entry(&folder, file_name)? {
            return Err(CallError::NoSuchFile);
        }
        open_to_change(&folder, file_name)?;
        text_with_mark(&folder, file_name)
    }

    pub(crate) fn check_may_create(&self, path: &str) -> Result<(), CallError> {
        let (folder, file_name) = self.folder_to_change(path).map_err(|error| match error {
            CallError::NoSuchFile => CallError::NoSuchFolder,
            other => other,
        })?;
        if file_name.len() > MAX_NAME_BYTES
            || file_name.chars().any(char::is_control)
            || file_name.ends_with(['.', ' '])
        {
            return Err(not_changeable("a file cannot be given that name"));
        }
        match folder.symlink_metadata(file_name) {
            Ok(_) => Err(CallError::FileExists),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(CallError::FileUnreadable(error.kind().to_string())),
        }
    }

    /// The open folder of the file at `path`, whose names are spelled as the
    /// folder has them: a system that ignores case would otherwise show one
    /// file as two.
    fn folder_to_change<'path>(&self, path: &'path str) -> Result<(Dir, &'path str), CallError> {
        let (folder, file_name) = self.folder_of(path)?;
        let kind = file_name
            .rsplit_once('.')
            .map(|(_, kind)| kind.to_ascii_lowercase());
        if kind.is_some_and(|kind| RUNNABLE_KINDS.contains(&kind.as_str())) {
            return Err(not_changeable("it is of a kind the computer runs"));
        }
        for (end, _) in path.match_indices('/') {
            let (parent, folder_name) = self.folder_of(&path[..end])?;
            if !has_entry(&parent, folder_name)? {
                return Err(CallError::NoSuchFile);
            }
        }
        Ok((folder, file_name))
    }
}

/// Opens a file a change may touch, and fails where it may not.
pub(crate) fn open_to_change(folder: &Dir, file_name: &str) -> Result<File, CallError> {
    let file = open_no_follow(folder, file_name, OpenOptions::new().read(true).write(true))
        .map_err(|error| match error.kind() {
            ErrorKind::NotFound => CallError::NoSuchFile,
            kind => not_changeable(&kind.to_string()),
        })?;
    let unreadable = |error: io::Error| CallError::FileUnreadable(error.kind().to_string());
    let metadata = file.metadata().map_err(unreadable)?;
    if !metadata.is_file() {
        return Err(CallError::NoSuchFile);
    }
    if metadata.nlink() != 1 {
        return Err(not_changeable("it has more than one name"));
    }
    #[cfg(unix)]
    {
        use cap_std::fs::MetadataExt as _;
        const ANYONE_MAY_RUN_IT: u32 = 0o111;
        if metadata.mode() & ANYONE_MAY_RUN_IT != 0 {
            return Err(not_changeable("the computer may run it"));
        }
        if metadata.uid() != rustix::process::geteuid().as_raw() {
            return Err(not_changeable("it belongs to another account"));
        }
    }
    #[cfg(windows)]
    if !anet_trust::windows_security::belongs_to_this_account(&file).map_err(unreadable)? {
        return Err(not_changeable("it belongs to another account"));
    }
    Ok(file)
}

/// The bytes of a file beside the one that changes, which has our own name.
pub(crate) fn bytes_of(folder: &Dir, file_name: &str) -> io::Result<Vec<u8>> {
    let file = open_no_follow(folder, file_name, OpenOptions::new().read(true))?;
    if !file.metadata()?.is_file() {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn has_entry(folder: &Dir, name: &str) -> Result<bool, CallError> {
    let unreadable = |error: io::Error| CallError::FolderUnavailable(error.kind().to_string());
    for entry in folder.entries().map_err(unreadable)? {
        if entry.map_err(unreadable)?.file_name() == name {
            return Ok(true);
        }
    }
    Ok(false)
}

fn not_changeable(reason: &str) -> CallError {
    CallError::FileNotChangeable(reason.to_string())
}
