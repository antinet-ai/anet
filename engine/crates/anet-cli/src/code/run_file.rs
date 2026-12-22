//! What shows other runs that this one lives, and the private file that hands
//! an agent its settings, the bridge's key among them (specs/0171, CDA-9).
//! Both go when the run ends. A killed run leaves them, which a later run removes once the lock beside it is
//! free, and the system frees that lock only when the run's process is gone.

use crate::private_folders::prepare_folders_above;
use crate::{CliError, io_error};
use anet_trust::errors::StoreError;
use anet_trust::store::{create_private_file, create_private_folder, open_private_directory};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

/// Held while runs' files are made or swept, so no run is taken for dead
/// between making its files and locking them.
const FOLDER_LOCK: &str = "folder.lock";
const LOCK_EXTENSION: &str = "lock";
const SETTINGS_EXTENSION: &str = "json";

pub struct RunFile {
    path: PathBuf,
    lock_path: PathBuf,
    /// Shows other runs that this one lives.
    lock: Option<File>,
}

impl RunFile {
    /// Writes `contents`, where the agent takes a file, for this run in
    /// `folder`, which is made if it is missing, after removing what dead
    /// runs left there.
    pub fn write(folder: &Path, contents: Option<&[u8]>) -> Result<Self, CliError> {
        prepare_folders_above(folder)?;
        if std::fs::symlink_metadata(folder).is_err() {
            create_private_folder(folder)?;
        }
        let folder = open_private_directory(folder)?;
        let _folder_lock = lock_folder(&folder)?;
        remove_dead_runs(&folder)?;

        let name = anet_serve::api::stream::random_id("run-")?;
        let lock_path = folder.join(&name).with_extension(LOCK_EXTENSION);
        let lock = create_private_file(&lock_path)?;
        lock.lock().map_err(io_error("lock", &lock_path))?;
        let run_file = Self {
            path: folder.join(&name).with_extension(SETTINGS_EXTENSION),
            lock_path,
            lock: Some(lock),
        };
        if let Some(contents) = contents {
            create_private_file(&run_file.path)?
                .write_all(contents)
                .map_err(io_error("write", &run_file.path))?;
        }
        Ok(run_file)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn remove_files(&mut self) -> Result<(), CliError> {
        let Some(lock) = self.lock.take() else {
            return Ok(());
        };
        remove_if_there(&self.path)?;
        // Windows removes no file that is open.
        drop(lock);
        remove_if_there(&self.lock_path)
    }
}

impl Drop for RunFile {
    fn drop(&mut self) {
        if let Err(error) = self.remove_files() {
            eprintln!("anet: {error}; the next `anet code` tries again");
        }
    }
}

fn lock_folder(folder: &Path) -> Result<File, CliError> {
    let path = folder.join(FOLDER_LOCK);
    let file = match create_private_file(&path) {
        Ok(file) => file,
        Err(StoreError::Io { source, .. }) if source.kind() == ErrorKind::AlreadyExists => {
            OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(io_error("open", &path))?
        }
        Err(error) => return Err(error.into()),
    };
    file.lock().map_err(io_error("lock", &path))?;
    Ok(file)
}

/// Under the folder's lock.
fn remove_dead_runs(folder: &Path) -> Result<(), CliError> {
    for entry in std::fs::read_dir(folder).map_err(io_error("read", folder))? {
        let path = entry.map_err(io_error("read", folder))?.path();
        let is_a_runs = path
            .extension()
            .is_some_and(|kind| kind == SETTINGS_EXTENSION || kind == LOCK_EXTENSION);
        if !is_a_runs || path.ends_with(FOLDER_LOCK) {
            continue;
        }
        let lock_path = path.with_extension(LOCK_EXTENSION);
        if run_lives(&lock_path)? {
            continue;
        }
        remove_if_there(&path.with_extension(SETTINGS_EXTENSION))?;
        remove_if_there(&lock_path)?;
    }
    Ok(())
}

/// Whether a run that uses `folder` is going on.
pub fn another_run_lives(folder: &Path) -> Result<bool, CliError> {
    let entries = match std::fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(source) => return Err(io_error("read", folder)(source)),
    };
    for entry in entries {
        let path = entry.map_err(io_error("read", folder))?.path();
        if path.extension().is_some_and(|kind| kind == LOCK_EXTENSION)
            && !path.ends_with(FOLDER_LOCK)
            && run_lives(&path)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn run_lives(lock_path: &Path) -> Result<bool, CliError> {
    let lock = match OpenOptions::new().write(true).open(lock_path) {
        Ok(lock) => lock,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
        Err(source) => return Err(io_error("open", lock_path)(source)),
    };
    match lock.try_lock() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(TryLockError::Error(source)) => Err(io_error("lock", lock_path)(source)),
    }
}

fn remove_if_there(path: &Path) -> Result<(), CliError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_error("remove", path)(source)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_test_support::private_temp_dir;

    fn names(folder: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != FOLDER_LOCK)
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_runs_file_is_private_and_goes_with_the_run() {
        let place = private_temp_dir();
        let folder = place.path().join("runs");
        let run = RunFile::write(&folder, Some(b"settings")).unwrap();
        assert_eq!(std::fs::read(run.path()).unwrap(), b"settings");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(run.path()).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(run);
        assert!(names(&folder).is_empty());
    }

    #[test]
    fn only_a_dead_runs_file_is_removed_by_the_next_run() {
        let place = private_temp_dir();
        let folder = place.path().join("runs");
        assert!(!another_run_lives(&folder).unwrap());
        let living = RunFile::write(&folder, Some(b"living")).unwrap();
        assert!(another_run_lives(&folder).unwrap());
        // A killed process leaves its files and frees its lock.
        for (name, with_lock) in [("run-killed", true), ("run-killed-early", false)] {
            let settings = folder.join(name).with_extension(SETTINGS_EXTENSION);
            std::fs::write(&settings, b"dead").unwrap();
            if with_lock {
                std::fs::write(settings.with_extension(LOCK_EXTENSION), b"").unwrap();
            }
        }
        let next = RunFile::write(&folder, Some(b"next")).unwrap();
        assert_eq!(names(&folder).len(), 4);
        assert!(living.path().exists() && next.path().exists());
        drop(next);
        assert!(living.path().exists());
        drop(living);
        assert!(!another_run_lives(&folder).unwrap());

        let without_settings = RunFile::write(&folder, None).unwrap();
        assert!(!without_settings.path().exists());
        assert!(another_run_lives(&folder).unwrap());
        drop(without_settings);
        assert!(names(&folder).is_empty());
    }
}
