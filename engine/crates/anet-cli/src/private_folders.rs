//! The folders above a private one of this account, such as its personal
//! site or its downloads (specs/0151, QIN-1; specs/0164).

use crate::{CliError, Options, io_error};
use anet_trust::errors::StoreError;
use anet_trust::store::{create_private_folder, ensure_ancestors_protected};
use std::path::{Path, PathBuf};

/// This account's own folder `name` for a command's work: in its personal
/// site's home, or beside its other program data where it has no such site.
/// It is the same at every run, and may not exist yet.
pub fn own_folder(options: &Options, name: &str) -> Result<PathBuf, CliError> {
    if let Some(home) = options.personal_home()? {
        return Ok(home.root().join(name));
    }
    std::env::home_dir()
        .filter(|home| !home.as_os_str().is_empty())
        .and_then(|home| antinet::default_pulls_folder(&home))
        .map(|pulls| pulls.with_file_name(name))
        .ok_or_else(|| CliError::Failed("this account has no folder for program data".to_string()))
}

/// Makes the folders above `private_folder` ready to hold it: the ones this
/// account left open to others inside its home folder are closed, and the
/// missing ones are made private to it.
pub fn prepare_folders_above(private_folder: &Path) -> Result<(), CliError> {
    #[cfg(unix)]
    close_own_folders_above(private_folder)?;
    create_missing_folders_above(private_folder)
}

/// Takes the write access of group and others from this account's own
/// folders between its home folder and `private_folder` (FRU-2): where the
/// umask is 002, as on Ubuntu, other programs make `~/.local/share`
/// group-writable, and the store trusts nothing under such a folder.
#[cfg(unix)]
fn close_own_folders_above(private_folder: &Path) -> Result<(), CliError> {
    use anet_trust::PeerAccount;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    const WRITABLE_BY_OTHERS: u32 = 0o022;
    const STICKY_BIT: u32 = 0o1000;
    let Some(account_home) = std::env::home_dir() else {
        return Ok(());
    };
    let account =
        PeerAccount::current().map_err(io_error("read", Path::new("this process's account")))?;
    let inside_account_home = private_folder
        .ancestors()
        .skip(1)
        .take_while(|folder| *folder != account_home && folder.starts_with(&account_home));
    for path in inside_account_home {
        let folder = match std::fs::File::open(path) {
            Ok(folder) => folder,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => return Err(io_error("open", path)(source)),
        };
        let metadata = folder.metadata().map_err(io_error("inspect", path))?;
        let owner = PeerAccount::Unix {
            uid: metadata.uid(),
        };
        let mode = metadata.mode() & 0o7777;
        if owner != account || mode & WRITABLE_BY_OTHERS == 0 || mode & STICKY_BIT != 0 {
            continue;
        }
        folder
            .set_permissions(std::fs::Permissions::from_mode(mode & !WRITABLE_BY_OTHERS))
            .map_err(io_error("close to other accounts", path))?;
        eprintln!(
            "anet: other accounts can no longer write to {}, which holds anet's private files",
            path.display()
        );
    }
    Ok(())
}

/// The folders above `private_folder` that do not exist yet, such as `anet`
/// in the platform's data folder on a machine's first run (specs/0151,
/// QIN-1). The folders already there are checked as they are for a site
/// before anything is made.
fn create_missing_folders_above(private_folder: &Path) -> Result<(), CliError> {
    let Some(parent) = private_folder.parent() else {
        return Ok(());
    };
    let mut missing = Vec::new();
    for ancestor in parent.ancestors() {
        if ancestor.as_os_str().is_empty() {
            break;
        }
        match std::fs::symlink_metadata(ancestor) {
            Ok(_) => break,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => missing.push(ancestor),
            Err(source) => {
                return Err(CliError::Io {
                    action: "inspect",
                    path: ancestor.to_path_buf(),
                    source,
                });
            }
        }
    }
    let Some(topmost_missing) = missing.last() else {
        return Ok(());
    };
    let existing = match topmost_missing.parent() {
        Some(existing) if !existing.as_os_str().is_empty() => existing,
        _ => Path::new("."),
    };
    let existing = std::fs::canonicalize(existing).map_err(io_error("resolve", existing))?;
    let name = topmost_missing.file_name().ok_or_else(|| {
        CliError::Usage(format!(
            "{} does not name a folder",
            topmost_missing.display()
        ))
    })?;
    ensure_ancestors_protected(&existing.join(name))?;
    for folder in missing.iter().rev() {
        create_private_folder_if_missing(folder)?;
    }
    Ok(())
}

/// Makes `folder` private to this account, or leaves the one that is there,
/// which another command may have made a moment ago (specs/0206, SAM-5). The
/// caller opens what it puts there with the checks of a private folder.
pub fn create_private_folder_if_missing(folder: &Path) -> Result<(), CliError> {
    match create_private_folder(folder) {
        Ok(()) => Ok(()),
        Err(StoreError::Io { source, .. })
            if source.kind() == std::io::ErrorKind::AlreadyExists =>
        {
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// specs/0206, SAM-5.
    #[test]
    fn a_folder_another_command_made_in_the_meantime_is_used() {
        let workspace = anet_test_support::private_temp_dir();
        let folder = workspace.path().join("pulls");
        create_private_folder_if_missing(&folder).unwrap();
        std::fs::write(folder.join("part"), "kept").unwrap();
        create_private_folder_if_missing(&folder).unwrap();
        assert_eq!(
            std::fs::read_to_string(folder.join("part")).unwrap(),
            "kept"
        );

        let refused = create_private_folder_if_missing(&workspace.path().join("none/pulls"));
        assert!(refused.is_err());
    }
}
