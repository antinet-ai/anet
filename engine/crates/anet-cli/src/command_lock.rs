//! One command at a time makes a site, or starts, replaces or stops its
//! service (specs/0206). The lock is a file held open: it ends with the
//! process that holds it, however that ends.

use crate::{CliError, io_error};
use std::fs;
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(50);

/// Held for as long as this value lives; the file goes with it.
pub struct CommandLock {
    #[cfg(unix)]
    path: PathBuf,
    _file: fs::File,
}

impl CommandLock {
    /// Waits in this thread until no other command holds `path`.
    /// `what_others_do` completes "another anet command has been …".
    pub fn take(path: &Path, limit: Duration, what_others_do: &str) -> Result<Self, CliError> {
        let asked = Instant::now();
        loop {
            if let Some(lock) = Self::try_take(path)? {
                return Ok(lock);
            }
            if asked.elapsed() >= limit {
                return Err(waited_too_long(path, limit, what_others_do));
            }
            std::thread::sleep(POLL);
        }
    }

    /// As [`Self::take`], giving way to other work while it waits.
    pub async fn take_in_turn(
        path: &Path,
        limit: Duration,
        what_others_do: &str,
    ) -> Result<Self, CliError> {
        let asked = Instant::now();
        loop {
            if let Some(lock) = Self::try_take(path)? {
                return Ok(lock);
            }
            if asked.elapsed() >= limit {
                return Err(waited_too_long(path, limit, what_others_do));
            }
            tokio::time::sleep(POLL).await;
        }
    }

    /// `None` while another command holds `path`, or has just let it go.
    #[cfg(unix)]
    fn try_take(path: &Path) -> Result<Option<Self>, CliError> {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        const OWNER_ONLY: u32 = 0o600;
        const OTHERS: u32 = 0o077;
        // Without O_NONBLOCK a pipe somebody put there would be waited on.
        let file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(OWNER_ONLY)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .map_err(io_error("open", path))?;
        let opened = file.metadata().map_err(io_error("inspect", path))?;
        let account = rustix::process::geteuid().as_raw();
        if !opened.is_file() || opened.uid() != account || opened.mode() & OTHERS != 0 {
            return Err(CliError::Failed(format!(
                "{} is not a private file of this account, so it cannot show whose turn it is; remove it, or have its owner remove it",
                path.display()
            )));
        }
        match file.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Ok(None),
            Err(fs::TryLockError::Error(source)) => return Err(io_error("lock", path)(source)),
        }
        // The holder before removed the file while this one waited for it.
        let still_there = match fs::symlink_metadata(path) {
            Ok(there) => (there.dev(), there.ino()) == (opened.dev(), opened.ino()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(source) => return Err(io_error("inspect", path)(source)),
        };
        Ok(still_there.then(|| Self {
            path: path.to_path_buf(),
            _file: file,
        }))
    }

    /// Windows opens the file for one handle alone and deletes it when that
    /// handle closes.
    #[cfg(windows)]
    fn try_take(path: &Path) -> Result<Option<Self>, CliError> {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION};
        use windows_sys::Win32::Storage::FileSystem::{
            DELETE, FILE_FLAG_DELETE_ON_CLOSE, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_WRITE,
        };
        // A file on its way out is refused like one that may not be opened.
        const BEING_DELETED_LIMIT: Duration = Duration::from_secs(1);
        let asked = Instant::now();
        loop {
            let opened = fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .access_mode(FILE_GENERIC_WRITE | DELETE)
                .share_mode(0)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path);
            let error = match opened {
                Ok(file) => return Ok(Some(Self { _file: file })),
                Err(error) => error,
            };
            let code = error.raw_os_error().map(i32::cast_unsigned);
            if code == Some(ERROR_SHARING_VIOLATION) {
                return Ok(None);
            }
            if code != Some(ERROR_ACCESS_DENIED) || asked.elapsed() >= BEING_DELETED_LIMIT {
                return Err(io_error("open", path)(error));
            }
            std::thread::sleep(POLL);
        }
    }
}

/// Removed while it is still locked, so no command can hold a file that a
/// later one does not see.
#[cfg(unix)]
impl Drop for CommandLock {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.path) {
            eprintln!("anet: could not remove {}: {error}", self.path.display());
        }
    }
}

fn waited_too_long(path: &Path, limit: Duration, what_others_do: &str) -> CliError {
    CliError::Failed(format!(
        "another anet command has been {what_others_do} for more than {} s and holds {}; try again when it has ended",
        limit.as_secs(),
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SHORT: Duration = Duration::from_millis(200);
    const LONG: Duration = Duration::from_secs(60);

    #[test]
    fn a_second_taker_waits_for_the_first_and_the_file_goes() {
        let folder = anet_test_support::private_temp_dir();
        let path = folder.path().join("lock");
        let first = CommandLock::take(&path, SHORT, "working").unwrap();
        let refusal = CommandLock::take(&path, SHORT, "working").err().unwrap();
        assert!(
            refusal
                .to_string()
                .contains("another anet command has been working"),
            "{refusal}"
        );
        std::thread::scope(|threads| {
            let second = threads.spawn(|| CommandLock::take(&path, LONG, "working").map(drop));
            std::thread::sleep(SHORT);
            assert!(!second.is_finished());
            drop(first);
            second.join().unwrap().unwrap();
        });
        assert!(!path.exists());
    }

    #[test]
    fn many_takers_never_hold_it_together() {
        let folder = anet_test_support::private_temp_dir();
        let path = folder.path().join("lock");
        let holders = AtomicUsize::new(0);
        std::thread::scope(|threads| {
            for _ in 0..8 {
                threads.spawn(|| {
                    for _ in 0..200 {
                        let lock = loop {
                            if let Some(lock) = CommandLock::try_take(&path).unwrap() {
                                break lock;
                            }
                            std::thread::yield_now();
                        };
                        assert_eq!(holders.fetch_add(1, Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        holders.fetch_sub(1, Ordering::SeqCst);
                        drop(lock);
                    }
                });
            }
        });
        assert!(!path.exists());
    }

    /// A kill leaves the empty file, and nobody holds it then.
    #[test]
    fn a_file_left_behind_is_taken_and_removed() {
        let folder = anet_test_support::private_temp_dir();
        let path = folder.path().join("lock");
        drop(anet_trust::store::create_private_file(&path).unwrap());
        drop(CommandLock::take(&path, SHORT, "working").unwrap());
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_and_a_file_open_to_others_are_refused_and_left() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let folder = anet_test_support::private_temp_dir();
        let target = folder.path().join("target");
        fs::write(&target, "kept").unwrap();
        let link = folder.path().join("link");
        symlink(&target, &link).unwrap();
        assert!(CommandLock::take(&link, LONG, "working").is_err());
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());

        fs::set_permissions(&target, fs::Permissions::from_mode(0o666)).unwrap();
        let refusal = CommandLock::take(&target, LONG, "working").err().unwrap();
        assert!(
            refusal.to_string().contains("not a private file"),
            "{refusal}"
        );
        assert_eq!(fs::read_to_string(&target).unwrap(), "kept");
    }
}
