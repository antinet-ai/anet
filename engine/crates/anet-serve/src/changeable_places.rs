//! Which folders may be connected so that answers prepare changes to them (specs/0177, CHG-2).

use crate::connections::ConnectionProblem;
use crate::same_place::{is_same_file, is_within};
use anet_connections::{NamedPaths, check_can_change};
use anet_trust::ConnectedProgram;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

#[cfg(target_os = "macos")]
const SYSTEM_FOLDERS: &[&str] = &[
    "/Applications",
    "/Library",
    "/System",
    "/bin",
    "/dev",
    "/private/etc",
    "/private/var/db",
    "/private/var/log",
    "/sbin",
    "/usr",
];
#[cfg(all(unix, not(target_os = "macos")))]
const SYSTEM_FOLDERS: &[&str] = &[
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib32",
    "/lib64",
    "/proc",
    "/run",
    "/sbin",
    "/sys",
    "/usr",
    "/var/cache",
    "/var/log",
    "/var/spool",
];
/// Where a home keeps the settings and programs of its owner's system,
/// beside its hidden folders.
const SETTINGS_IN_HOME: [&str; 2] = ["Library", "AppData"];

fn refused(reason: &'static str) -> ConnectionProblem {
    ConnectionProblem::NotChangeable(reason)
}

fn cannot_open(error: io::Error) -> ConnectionProblem {
    ConnectionProblem::CannotOpen(error.kind())
}

/// Refuses a folder in which a change could reach more than a person's own
/// documents, and one whose files cannot be changed in one step. `folder` is
/// a resolved path.
pub(crate) fn check_changeable(
    folder: &Path,
    programs: &[ConnectedProgram],
) -> Result<(), ConnectionProblem> {
    let Some(parent) = folder.parent() else {
        return Err(refused("It is a whole disk; connect a folder on it"));
    };
    if is_on_another_disk(folder, parent).map_err(cannot_open)? {
        return Err(refused("It is a whole disk; connect a folder on it"));
    }
    if let Some(home) = home_around(folder).map_err(cannot_open)? {
        let Ok(inside) = folder.strip_prefix(&home) else {
            return Err(refused(
                "It is a home folder; connect a folder in it, such as Documents",
            ));
        };
        let Some(first) = inside.components().next() else {
            return Err(refused(
                "It is a home folder; connect a folder in it, such as Documents",
            ));
        };
        let first = first.as_os_str().to_string_lossy();
        if first.starts_with('.') || SETTINGS_IN_HOME.contains(&first.as_ref()) {
            return Err(refused("It holds the settings of this account's programs"));
        }
    }
    for system_folder in system_folders()
        .into_iter()
        .filter(|system_folder| system_folder.exists())
    {
        let system_folder = system_folder.canonicalize().map_err(cannot_open)?;
        if is_within(folder, &system_folder).map_err(cannot_open)?
            || is_within(&system_folder, folder).map_err(cannot_open)?
        {
            if is_on_a_persons_disk(folder).map_err(cannot_open)? {
                continue;
            }
            return Err(refused("It is a folder of the system"));
        }
    }
    for program in programs {
        if touches_program(folder, &program.command).map_err(cannot_open)? {
            return Err(refused(
                "A connected program is started from files in it, and those are not to be changed",
            ));
        }
    }
    check_can_change(folder).map_err(|error| match error.kind() {
        ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem => refused(
            "The service cannot write in it; let the computer account it runs under write there",
        ),
        ErrorKind::Unsupported | ErrorKind::InvalidInput => refused(
            "The disk it is on cannot exchange two files in one step, so a change could be left \
             half done; connect a folder on another disk",
        ),
        kind => ConnectionProblem::CannotOpen(kind),
    })
}

/// Linux shows the disks a person plugs in inside a folder of the system.
#[cfg(all(unix, not(target_os = "macos")))]
fn is_on_a_persons_disk(folder: &Path) -> io::Result<bool> {
    let disks = Path::new("/run/media");
    Ok(folder.starts_with(disks) && is_on_another_disk(folder, disks)?)
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn is_on_a_persons_disk(_folder: &Path) -> io::Result<bool> {
    Ok(false)
}

/// Whether the command names a file in `folder`, or `folder` lies in a place
/// the command names.
pub(crate) fn touches_program(folder: &Path, command: &[String]) -> io::Result<bool> {
    let named = NamedPaths::of(command)?;
    for file in &named.files {
        if is_within(file, folder)? {
            return Ok(true);
        }
    }
    for named_folder in &named.folders {
        if is_within(folder, named_folder)? || is_within(named_folder, folder)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The home folder that is `folder` or holds it.
fn home_around(folder: &Path) -> io::Result<Option<PathBuf>> {
    let own_home = match std::env::home_dir().filter(|home| home.is_dir()) {
        Some(home) => Some(home.canonicalize()?),
        None => None,
    };
    for ancestor in folder.ancestors() {
        let is_home = match &own_home {
            Some(home) => is_same_file(ancestor, home)?,
            None => false,
        };
        let is_in_homes = ancestor
            .parent()
            .is_some_and(|parent| homes().iter().any(|homes| parent == homes));
        if is_home || is_in_homes || ancestor == Path::new("/root") {
            return Ok(Some(ancestor.to_path_buf()));
        }
    }
    Ok(None)
}

#[cfg(unix)]
fn homes() -> Vec<PathBuf> {
    vec![PathBuf::from("/home"), PathBuf::from("/Users")]
}

#[cfg(windows)]
fn homes() -> Vec<PathBuf> {
    // Resolved paths carry the prefix for long paths.
    std::env::var_os("PUBLIC")
        .map(PathBuf::from)
        .and_then(|public| public.parent().map(Path::to_path_buf))
        .and_then(|homes| homes.canonicalize().ok())
        .into_iter()
        .collect()
}

#[cfg(unix)]
fn system_folders() -> Vec<PathBuf> {
    SYSTEM_FOLDERS.iter().map(PathBuf::from).collect()
}

#[cfg(windows)]
fn system_folders() -> Vec<PathBuf> {
    [
        "SystemRoot",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
    ]
    .into_iter()
    .filter_map(std::env::var_os)
    .map(PathBuf::from)
    .collect()
}

#[cfg(unix)]
fn is_on_another_disk(folder: &Path, parent: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    Ok(folder.metadata()?.dev() != parent.metadata()?.dev())
}

/// A mounted disk has no parent here, which the caller has looked at.
#[cfg(windows)]
fn is_on_another_disk(_folder: &Path, _parent: &Path) -> io::Result<bool> {
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn reason(folder: &Path) -> String {
        check_changeable(folder, &[]).unwrap_err().to_string()
    }

    #[test]
    fn a_folder_of_documents_may_change_and_is_left_as_it_was() {
        let place = anet_test_support::private_temp_dir();
        let folder = place.path().canonicalize().unwrap().join("notes");
        std::fs::create_dir(&folder).unwrap();
        check_changeable(&folder, &[]).unwrap();
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_disk_a_home_settings_and_the_systems_folders_may_not() {
        assert!(reason(Path::new("/")).contains("whole disk"));
        assert!(reason(Path::new("/dev")).contains("whole disk"));
        let home = std::env::home_dir().unwrap().canonicalize().unwrap();
        assert!(reason(&home).contains("home folder"));
        assert!(reason(Path::new("/usr/share")).contains("folder of the system"));
        let settings = home.join(".config");
        if settings.is_dir() && !settings.is_symlink() {
            assert!(reason(&settings).contains("settings"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_the_service_cannot_write_may_not() {
        use std::os::unix::fs::PermissionsExt;
        let place = anet_test_support::private_temp_dir();
        let folder = place.path().canonicalize().unwrap().join("notes");
        std::fs::create_dir(&folder).unwrap();
        std::fs::set_permissions(&folder, PermissionsExt::from_mode(0o555)).unwrap();
        let reason = reason(&folder);
        std::fs::set_permissions(&folder, PermissionsExt::from_mode(0o755)).unwrap();
        assert!(reason.contains("cannot write"), "{reason}");
    }

    #[test]
    fn a_place_a_connected_program_starts_from_may_not() {
        let place = anet_test_support::private_temp_dir();
        let folder = place.path().canonicalize().unwrap();
        let tools = folder.join("tools");
        std::fs::create_dir_all(tools.join("inner")).unwrap();
        std::fs::write(tools.join("serve.py"), "").unwrap();
        let script = tools.join("serve.py").to_str().unwrap().to_string();
        let as_folder = format!("--home={}", tools.display());
        for command in [vec![script], vec!["/bin/sh".to_string(), as_folder]] {
            assert!(touches_program(&tools, &command).unwrap(), "{command:?}");
            assert!(touches_program(&folder, &command).unwrap(), "{command:?}");
        }
        let named_folder = vec!["/bin/sh".to_string(), tools.display().to_string()];
        assert!(touches_program(&tools.join("inner"), &named_folder).unwrap());
        std::fs::create_dir(folder.join("notes")).unwrap();
        assert!(!touches_program(&folder.join("notes"), &named_folder).unwrap());
    }
}
