//! The vision tier's install tree as one file of an engine release
//! (specs/0036): a POSIX ustar stream of directories, regular files and
//! links inside the tree, written in one canonical form and read back only
//! in that form.

mod header;
#[cfg(unix)]
mod tree;

#[cfg(unix)]
pub use tree::{compare_tree, unpack_archive, write_archive};

use header::{BLOCK_BYTES, Header};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::PathBuf;

/// VRL-2's bounds: the RV1126B build holds 334 entries and 114 MB.
pub const MAX_ENTRIES: usize = 20_000;
pub const MAX_CONTENT_BYTES: u64 = 4 << 30;

pub const EXECUTABLE_MODE: u32 = 0o755;
pub const PLAIN_FILE_MODE: u32 = 0o644;
pub const DIRECTORY_MODE: u32 = 0o755;
const LINK_MODE: u32 = 0o777;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveKind {
    Directory,
    File { executable: bool, size: u64 },
    Link { target: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveEntry {
    pub path: String,
    pub kind: ArchiveKind,
}

impl ArchiveEntry {
    pub fn mode(&self) -> u32 {
        match self.kind {
            ArchiveKind::Directory => DIRECTORY_MODE,
            ArchiveKind::File {
                executable: true, ..
            } => EXECUTABLE_MODE,
            ArchiveKind::File {
                executable: false, ..
            } => PLAIN_FILE_MODE,
            ArchiveKind::Link { .. } => LINK_MODE,
        }
    }

    fn content_size(&self) -> u64 {
        match self.kind {
            ArchiveKind::File { size, .. } => size,
            ArchiveKind::Directory | ArchiveKind::Link { .. } => 0,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum VisionArchiveError {
    #[error("The vision archive is refused at {entry}: {reason}")]
    Refused { entry: String, reason: String },
    #[error("{path} cannot go into a vision archive: {reason}")]
    Unarchivable { path: PathBuf, reason: String },
    #[error("The vision tree differs from its archive at {path}: {reason}")]
    Mismatch { path: String, reason: String },
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn refused(entry: &str, reason: impl Into<String>) -> VisionArchiveError {
    VisionArchiveError::Refused {
        entry: entry.to_string(),
        reason: reason.into(),
    }
}

/// The components of a relative path, or why it is not one an archive may
/// hold.
pub fn path_components(path: &str) -> Result<Vec<&str>, String> {
    if path.is_empty() || path.starts_with('/') {
        return Err("the path is empty or absolute".to_string());
    }
    let components: Vec<&str> = path.split('/').collect();
    for component in &components {
        if component.is_empty() || *component == "." || *component == ".." {
            return Err(format!("the path has the component {component:?}"));
        }
        if component.bytes().any(|byte| byte == 0) {
            return Err("the path holds a NUL byte".to_string());
        }
    }
    Ok(components)
}

/// Where a link at `link_path` with `target` points, as a path in the tree,
/// or why it leaves the tree.
pub fn resolve_link(link_path: &str, target: &str) -> Result<String, String> {
    if target.is_empty() || target.starts_with('/') || target.bytes().any(|byte| byte == 0) {
        return Err(format!("the link target {target:?} is empty or absolute"));
    }
    let mut resolved: Vec<&str> = link_path.split('/').collect();
    resolved.pop();
    for component in target.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if resolved.pop().is_none() {
                    return Err(format!("the link target {target:?} leaves the tree"));
                }
            }
            name => resolved.push(name),
        }
    }
    if resolved.is_empty() {
        return Err(format!("the link target {target:?} names the tree itself"));
    }
    Ok(resolved.join("/"))
}

/// Reads an archive of VRL-1's form, handing each entry and, for a file, a
/// reader of exactly its content to `visit`; returns every entry. Anything
/// outside that form is refused (VRL-2).
pub fn read_archive<R, E>(
    reader: R,
    mut visit: impl FnMut(&ArchiveEntry, &mut dyn Read) -> Result<(), E>,
) -> Result<Vec<ArchiveEntry>, E>
where
    R: Read,
    E: From<VisionArchiveError>,
{
    let mut reader = reader;
    let mut entries: Vec<ArchiveEntry> = Vec::new();
    let mut directories: BTreeSet<String> = BTreeSet::new();
    let mut paths: BTreeSet<String> = BTreeSet::new();
    let mut content_bytes = 0u64;
    let mut block = [0u8; BLOCK_BYTES];
    loop {
        let position = format!("entry {}", entries.len() + 1);
        read_block(&mut reader, &mut block, &position)?;
        if block.iter().all(|byte| *byte == 0) {
            read_block(&mut reader, &mut block, "the end")?;
            if block.iter().any(|byte| *byte != 0) {
                return Err(refused("the end", "the second end block is not zero").into());
            }
            let mut trailing = [0u8; 1];
            match reader.read(&mut trailing) {
                Ok(0) => break,
                Ok(_) => {
                    return Err(refused("the end", "data follows the two end blocks").into());
                }
                Err(error) => return Err(refused("the end", error.to_string()).into()),
            }
        }
        let entry = Header::parse(&block).map_err(|reason| refused(&position, reason))?;
        let name = entry.path.clone();
        if entries.len() == MAX_ENTRIES {
            return Err(refused(&name, format!("more than {MAX_ENTRIES} entries")).into());
        }
        let components = path_components(&name).map_err(|reason| refused(&name, reason))?;
        if components.len() > 1 {
            let parent = components[..components.len() - 1].join("/");
            if !directories.contains(&parent) {
                return Err(refused(&name, "its directory does not come before it").into());
            }
        }
        if let Some(previous) = entries.last()
            && previous.path.as_str() >= name.as_str()
        {
            return Err(refused(&name, "the paths are repeated or out of order").into());
        }
        paths.insert(name.clone());
        if let ArchiveKind::Link { target } = &entry.kind {
            resolve_link(&name, target).map_err(|reason| refused(&name, reason))?;
        }
        content_bytes = content_bytes.saturating_add(entry.content_size());
        if content_bytes > MAX_CONTENT_BYTES {
            return Err(refused(
                &name,
                format!("more than {MAX_CONTENT_BYTES} bytes of files"),
            )
            .into());
        }
        if entry.kind == ArchiveKind::Directory {
            directories.insert(name.clone());
        }
        let size = entry.content_size();
        let mut content = (&mut reader).take(size);
        visit(&entry, &mut content)?;
        std::io::copy(&mut content, &mut std::io::sink())
            .map_err(|error| refused(&name, error.to_string()))?;
        if content.limit() != 0 {
            return Err(refused(&name, "the archive ends inside the file").into());
        }
        skip_padding(&mut reader, size, &name)?;
        entries.push(entry);
    }
    for entry in &entries {
        if let ArchiveKind::Link { target } = &entry.kind {
            let resolved =
                resolve_link(&entry.path, target).map_err(|reason| refused(&entry.path, reason))?;
            if !paths.contains(&resolved) {
                return Err(refused(
                    &entry.path,
                    format!("the link target {target:?} is not in the archive"),
                )
                .into());
            }
        }
    }
    Ok(entries)
}

fn read_block<R: Read>(
    reader: &mut R,
    block: &mut [u8; BLOCK_BYTES],
    position: &str,
) -> Result<(), VisionArchiveError> {
    reader
        .read_exact(block)
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::UnexpectedEof => {
                refused(position, "the archive ends without its two end blocks")
            }
            _ => refused(position, error.to_string()),
        })
}

fn skip_padding<R: Read>(reader: &mut R, size: u64, name: &str) -> Result<(), VisionArchiveError> {
    let padding = (BLOCK_BYTES as u64 - size % BLOCK_BYTES as u64) % BLOCK_BYTES as u64;
    let mut bytes = vec![0u8; padding as usize];
    reader
        .read_exact(&mut bytes)
        .map_err(|_| refused(name, "the archive ends inside the file's padding"))?;
    if bytes.iter().any(|byte| *byte != 0) {
        return Err(refused(name, "the file's padding is not zero"));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
