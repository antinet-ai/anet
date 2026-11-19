//! The install tree on disk: archived from a directory (VRL-1), unpacked
//! into a new one (VRL-6) and compared with its archive (VRL-7).

use super::header::{BLOCK_BYTES, Header};
use super::{
    ArchiveEntry, ArchiveKind, DIRECTORY_MODE, VisionArchiveError, path_components, read_archive,
    resolve_link,
};
use crate::digest::copy_and_hash;
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

fn io_error(
    action: &'static str,
    path: &Path,
) -> impl FnOnce(std::io::Error) -> VisionArchiveError {
    let path = path.to_path_buf();
    move |source| VisionArchiveError::Io {
        action,
        path,
        source,
    }
}

fn unarchivable(path: &Path, reason: impl Into<String>) -> VisionArchiveError {
    VisionArchiveError::Unarchivable {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

/// Every entry below `root`, in the order of their paths.
fn collect_entries(root: &Path) -> Result<Vec<(ArchiveEntry, PathBuf)>, VisionArchiveError> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for item in fs::read_dir(&directory).map_err(io_error("list", &directory))? {
            let item = item.map_err(io_error("list", &directory))?;
            let full = item.path();
            let relative = full
                .strip_prefix(root)
                .map_err(|_| unarchivable(&full, "it is not below the install directory"))?
                .to_str()
                .ok_or_else(|| unarchivable(&full, "its path is not UTF-8"))?
                .to_string();
            path_components(&relative).map_err(|reason| unarchivable(&full, reason))?;
            let metadata = fs::symlink_metadata(&full).map_err(io_error("inspect", &full))?;
            let kind = if metadata.file_type().is_symlink() {
                let target = fs::read_link(&full).map_err(io_error("read the link", &full))?;
                let target = target
                    .to_str()
                    .ok_or_else(|| unarchivable(&full, "its link target is not UTF-8"))?
                    .to_string();
                resolve_link(&relative, &target).map_err(|reason| unarchivable(&full, reason))?;
                ArchiveKind::Link { target }
            } else if metadata.is_dir() {
                pending.push(full.clone());
                ArchiveKind::Directory
            } else if metadata.is_file() {
                ArchiveKind::File {
                    executable: metadata.permissions().mode() & 0o111 != 0,
                    size: metadata.len(),
                }
            } else {
                return Err(unarchivable(
                    &full,
                    "it is neither a directory, a file nor a link",
                ));
            };
            found.push((
                ArchiveEntry {
                    path: relative,
                    kind,
                },
                full,
            ));
        }
    }
    found.sort_by(|(left, _), (right, _)| left.path.cmp(&right.path));
    Ok(found)
}

/// VRL-1: the archive of `root`, written to `out`. A file that changes size
/// while it is written fails the write.
pub fn write_archive(root: &Path, out: &mut impl Write) -> Result<(), VisionArchiveError> {
    let entries = collect_entries(root)?;
    let paths: BTreeSet<&str> = entries
        .iter()
        .map(|(entry, _)| entry.path.as_str())
        .collect();
    for (entry, full) in &entries {
        if let ArchiveKind::Link { target } = &entry.kind {
            let resolved =
                resolve_link(&entry.path, target).map_err(|reason| unarchivable(full, reason))?;
            if !paths.contains(resolved.as_str()) {
                return Err(unarchivable(
                    full,
                    format!("its link target {target:?} is not in the tree"),
                ));
            }
        }
    }
    let output = Path::new("the archive");
    for (entry, full) in &entries {
        let header = Header::encode(entry).map_err(|reason| unarchivable(full, reason))?;
        out.write_all(&header).map_err(io_error("write", output))?;
        if let ArchiveKind::File { size, .. } = entry.kind {
            let mut file = fs::File::open(full).map_err(io_error("open", full))?;
            let (_, copied) = copy_and_hash(&mut file, out, size.saturating_add(1))
                .map_err(io_error("copy", full))?;
            if copied != size {
                return Err(unarchivable(full, "it changed size while it was archived"));
            }
            let padding = (BLOCK_BYTES as u64 - size % BLOCK_BYTES as u64) % BLOCK_BYTES as u64;
            out.write_all(&vec![0u8; padding as usize])
                .map_err(io_error("write", output))?;
        }
    }
    out.write_all(&[0u8; BLOCK_BYTES * 2])
        .map_err(io_error("write", output))?;
    out.flush().map_err(io_error("write", output))
}

fn create_directory(path: &Path) -> Result<(), VisionArchiveError> {
    fs::DirBuilder::new()
        .mode(DIRECTORY_MODE)
        .create(path)
        .map_err(io_error("create", path))?;
    // The mode given at creation is narrowed by the umask.
    fs::set_permissions(path, fs::Permissions::from_mode(DIRECTORY_MODE))
        .map_err(io_error("set the mode of", path))
}

/// VRL-6: the archive's entries created under `destination`, which must not
/// exist yet. Files are created new and never through a link.
pub fn unpack_archive(
    reader: impl Read,
    destination: &Path,
) -> Result<Vec<ArchiveEntry>, VisionArchiveError> {
    create_directory(destination)?;
    read_archive(reader, |entry: &ArchiveEntry, content: &mut dyn Read| {
        let path = destination.join(&entry.path);
        match &entry.kind {
            ArchiveKind::Directory => create_directory(&path),
            ArchiveKind::Link { target } => std::os::unix::fs::symlink(target, &path)
                .map_err(io_error("create the link", &path)),
            ArchiveKind::File { size, .. } => {
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(entry.mode())
                    .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
                    .open(&path)
                    .map_err(io_error("create", &path))?;
                file.set_permissions(fs::Permissions::from_mode(entry.mode()))
                    .map_err(io_error("set the mode of", &path))?;
                let (_, written) = copy_and_hash(&mut &mut *content, &mut file, *size)
                    .map_err(io_error("write", &path))?;
                if written != *size {
                    return Err(VisionArchiveError::Refused {
                        entry: entry.path.clone(),
                        reason: "the archive ends inside the file".to_string(),
                    });
                }
                file.sync_all().map_err(io_error("sync", &path))
            }
        }
    })
}

fn mismatch(path: &str, reason: impl Into<String>) -> VisionArchiveError {
    VisionArchiveError::Mismatch {
        path: path.to_string(),
        reason: reason.into(),
    }
}

/// VRL-7: `root` holds exactly the archive's entries, each with its kind,
/// mode, bytes or link target.
pub fn compare_tree(reader: impl Read, root: &Path) -> Result<(), VisionArchiveError> {
    let entries = read_archive(reader, |entry: &ArchiveEntry, content: &mut dyn Read| {
        let path = root.join(&entry.path);
        let metadata = fs::symlink_metadata(&path)
            .map_err(|error| mismatch(&entry.path, format!("it cannot be read: {error}")))?;
        let mode = metadata.permissions().mode() & 0o7777;
        match &entry.kind {
            ArchiveKind::Directory => {
                if !metadata.is_dir() || metadata.file_type().is_symlink() {
                    return Err(mismatch(&entry.path, "it is not a directory"));
                }
                if mode != entry.mode() {
                    return Err(mismatch(&entry.path, format!("its mode is {mode:o}")));
                }
            }
            ArchiveKind::Link { target } => {
                if !metadata.file_type().is_symlink() {
                    return Err(mismatch(&entry.path, "it is not a link"));
                }
                let found = fs::read_link(&path).map_err(io_error("read the link", &path))?;
                if found.as_os_str() != std::ffi::OsStr::new(target) {
                    return Err(mismatch(
                        &entry.path,
                        format!("it points to {}", found.display()),
                    ));
                }
            }
            ArchiveKind::File { size, .. } => {
                if !metadata.is_file() || metadata.file_type().is_symlink() {
                    return Err(mismatch(&entry.path, "it is not a regular file"));
                }
                if mode != entry.mode() {
                    return Err(mismatch(&entry.path, format!("its mode is {mode:o}")));
                }
                if metadata.len() != *size {
                    return Err(mismatch(
                        &entry.path,
                        format!("it is {} bytes", metadata.len()),
                    ));
                }
                let (expected, _) = copy_and_hash(&mut &mut *content, &mut std::io::sink(), *size)
                    .map_err(|error| mismatch(&entry.path, error.to_string()))?;
                let mut file = fs::File::open(&path).map_err(io_error("open", &path))?;
                let (found, _) =
                    copy_and_hash(&mut file, &mut std::io::sink(), size.saturating_add(1))
                        .map_err(io_error("read", &path))?;
                if found != expected {
                    return Err(mismatch(&entry.path, "its bytes differ"));
                }
            }
        }
        Ok(())
    })?;
    let expected: BTreeSet<String> = entries.into_iter().map(|entry| entry.path).collect();
    for (entry, _) in collect_entries(root)? {
        if !expected.contains(&entry.path) {
            return Err(mismatch(&entry.path, "it is not in the archive"));
        }
    }
    Ok(())
}
