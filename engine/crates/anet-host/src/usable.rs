//! The memory this process may use, which sizes the engine's budget and is
//! what the screens call the machine's memory (specs/0193): what is
//! installed, or less where a container or a systemd unit has a limit.

use crate::installed::installed_memory_bytes;
use std::io;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsableMemory {
    pub bytes: u64,
    /// The file of the limit, where one leaves less than is installed.
    pub limited_by: Option<PathBuf>,
}

/// A limit on memory and the file that sets it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct MemoryLimit {
    pub bytes: u64,
    pub file: PathBuf,
}

/// The memory this process may use.
pub fn usable_memory() -> io::Result<UsableMemory> {
    Ok(smaller_of(
        installed_memory_bytes()?,
        platform::limit_of_this_process()?,
    ))
}

/// The memory the installed engine may use, which runs beside systemd's
/// slices (specs/0194, OCS-11). The command that installs it is usually in a
/// login session, which has other limits.
pub fn usable_memory_of_the_installed_service() -> io::Result<UsableMemory> {
    Ok(smaller_of(
        installed_memory_bytes()?,
        platform::limit_of_the_installed_service()?,
    ))
}

fn smaller_of(installed_bytes: u64, limit: Option<MemoryLimit>) -> UsableMemory {
    match limit {
        Some(MemoryLimit { bytes, file }) if bytes < installed_bytes => UsableMemory {
            bytes,
            limited_by: Some(file),
        },
        _ => UsableMemory {
            bytes: installed_bytes,
            limited_by: None,
        },
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use super::MemoryLimit;
    use crate::memory_limit::{group_of_the_slices, smallest_limit};
    use std::io;
    use std::path::Path;

    const GROUPS_MOUNT: &str = "/sys/fs/cgroup";

    pub(super) fn limit_of_this_process() -> io::Result<Option<MemoryLimit>> {
        smallest_limit(
            Path::new("/proc/self/cgroup"),
            Path::new(GROUPS_MOUNT),
            Path::to_path_buf,
        )
    }

    pub(super) fn limit_of_the_installed_service() -> io::Result<Option<MemoryLimit>> {
        smallest_limit(
            Path::new("/proc/1/cgroup"),
            Path::new(GROUPS_MOUNT),
            group_of_the_slices,
        )
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
mod platform {
    use super::MemoryLimit;
    use std::io;

    pub(super) fn limit_of_this_process() -> io::Result<Option<MemoryLimit>> {
        Ok(None)
    }

    pub(super) fn limit_of_the_installed_service() -> io::Result<Option<MemoryLimit>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_smaller_of_the_machine_and_the_limit_is_usable() {
        let file = PathBuf::from("memory.max");
        let limited = UsableMemory {
            bytes: 9 << 30,
            limited_by: Some(file.clone()),
        };
        let limit_of = |bytes| {
            Some(MemoryLimit {
                bytes,
                file: file.clone(),
            })
        };
        assert_eq!(smaller_of(24 << 30, limit_of(9 << 30)), limited);
        let whole_machine = UsableMemory {
            bytes: 24 << 30,
            limited_by: None,
        };
        for limit in [None, limit_of(24 << 30), limit_of(u64::MAX)] {
            assert_eq!(smaller_of(24 << 30, limit), whole_machine);
        }
    }

    #[test]
    fn this_machine_has_usable_memory() {
        let usable = usable_memory().unwrap();
        assert!(usable.bytes > 0);
        assert!(usable.bytes <= installed_memory_bytes().unwrap());
    }
}
