//! The memory limits Linux sets around a process (specs/0193): what a
//! container, a systemd unit or a login session may use of the machine.
//! No file holds the limit that results from a group and the groups above
//! it, so every level is read.

use crate::usable::MemoryLimit;
use std::ffi::{OsStr, OsString};
use std::io::{self, ErrorKind};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Component, Path, PathBuf};

/// Memory above `memory.high` can be used, but the group is then slowed
/// down so hard that a model planned into it would not answer in time.
const V2_LIMIT_FILES: &[&str] = &["memory.max", "memory.high"];
const V1_LIMIT_FILES: &[&str] = &["memory.limit_in_bytes"];

/// The group that holds systemd's slices, and beside them the installed
/// engine (specs/0194, OCS-10): systemd keeps itself, the first process, in
/// `init.scope` there.
pub(crate) fn group_of_the_slices(first_process_group: &Path) -> PathBuf {
    match (
        first_process_group.file_name(),
        first_process_group.parent(),
    ) {
        (Some(name), Some(parent)) if name == "init.scope" => parent.to_path_buf(),
        _ => first_process_group.to_path_buf(),
    }
}

/// A mounted tree of groups and the place of one process in it.
struct GroupTree {
    mount: PathBuf,
    group: PathBuf,
    limit_files: &'static [&'static str],
}

/// The smallest limit on the way from a group up to the mount. The group is
/// the one `process_file` names, or another that `place` finds from it.
pub(crate) fn smallest_limit(
    process_file: &Path,
    groups_mount: &Path,
    place: impl Fn(&Path) -> PathBuf,
) -> io::Result<Option<MemoryLimit>> {
    let memberships = match std::fs::read(process_file) {
        Ok(memberships) => memberships,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(naming(process_file, &error)),
    };
    let mut smallest: Option<MemoryLimit> = None;
    for tree in group_trees(&memberships, groups_mount) {
        let group = place(&tree.group);
        // A process outside its namespace's root is in a group that is not
        // below the mount, so no limit there says anything about it.
        if group.components().any(|part| part == Component::ParentDir) {
            continue;
        }
        let folder = tree.mount.join(group.strip_prefix("/").unwrap_or(&group));
        for level in folder
            .ancestors()
            .take_while(|level| level.starts_with(&tree.mount))
        {
            for name in tree.limit_files {
                let file = level.join(name);
                let Some(bytes) = read_limit(&file)? else {
                    continue;
                };
                if smallest.as_ref().is_none_or(|limit| bytes < limit.bytes) {
                    smallest = Some(MemoryLimit { bytes, file });
                }
            }
        }
    }
    Ok(smallest)
}

/// The trees that can limit memory: cgroup v2 (`0::<group>`) and the v1
/// memory controller (`<id>:memory:<group>`), each only where it is mounted.
fn group_trees(memberships: &[u8], groups_mount: &Path) -> Vec<GroupTree> {
    let mut trees = Vec::new();
    for line in memberships.split(|byte| *byte == b'\n') {
        let mut fields = line.splitn(3, |byte| *byte == b':');
        let (Some(_), Some(controllers), Some(group)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let group = PathBuf::from(OsString::from_vec(group.to_vec()));
        if controllers.is_empty() {
            if groups_mount.join("cgroup.controllers").exists() {
                trees.push(GroupTree {
                    mount: groups_mount.to_path_buf(),
                    group,
                    limit_files: V2_LIMIT_FILES,
                });
            }
        } else if controllers
            .split(|byte| *byte == b',')
            .any(|controller| OsStr::from_bytes(controller) == "memory")
        {
            let mount = groups_mount.join("memory");
            if mount.join("cgroup.procs").exists() {
                trees.push(GroupTree {
                    mount,
                    group,
                    limit_files: V1_LIMIT_FILES,
                });
            }
        }
    }
    trees
}

/// `None` where this level sets no limit.
fn read_limit(file: &Path) -> io::Result<Option<u64>> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(naming(file, &error)),
    };
    let text = text.trim();
    if text == "max" {
        return Ok(None);
    }
    text.parse().map(Some).map_err(|_| {
        io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "{} holds {text:?}, which is no memory limit",
                file.display()
            ),
        )
    })
}

fn naming(file: &Path, error: &io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{} cannot be read: {error}", file.display()),
    )
}

#[cfg(test)]
#[path = "memory_limit_tests.rs"]
mod tests;
