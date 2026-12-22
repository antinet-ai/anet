//! The name of a personal site's pipe, left in the site's home so that
//! programs find the site with no setting on Windows (specs/0151, QIN-8).

use crate::home::SiteHome;
use crate::{CliError, io_error};
use anet_client::personal_pipe::{PIPE_NAME_FILE, local_pipe_name};
use anet_trust::store::create_private_file;
use std::io::{ErrorKind, Write};
use std::path::Path;

const UNFINISHED_FILE: &str = "anet.pipe.new";
/// The longest name Windows gives a pipe, in UTF-16 units.
const LONGEST_NAME: usize = 256;

/// `pipe` as a name every client accepts, checked before the service opens
/// anything.
pub fn checked_name(pipe: &Path) -> Result<&str, CliError> {
    let refused = |reason: &str| {
        CliError::Usage(format!(
            "a personal site cannot listen on {}: {reason}",
            pipe.display()
        ))
    };
    let name = pipe.to_str().ok_or_else(|| refused("it is not Unicode"))?;
    if name.encode_utf16().count() > LONGEST_NAME {
        return Err(refused("a pipe's name has at most 256 characters"));
    }
    local_pipe_name(name.as_bytes()).map_err(refused)
}

/// Makes the file in `home` name the pipe. The caller has the site open,
/// so no other service writes the file at the same time.
pub fn publish(home: &SiteHome, name: &str) -> Result<(), CliError> {
    let path = home.root().join(PIPE_NAME_FILE);
    match std::fs::read(&path) {
        Ok(published) if published == name.as_bytes() => return Ok(()),
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(io_error("read", &path)(error)),
    }
    let unfinished = home.root().join(UNFINISHED_FILE);
    match std::fs::remove_file(&unfinished) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(io_error("remove", &unfinished)(error)),
    }
    let mut file = create_private_file(&unfinished)?;
    file.write_all(name.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", &unfinished))?;
    drop(file);
    std::fs::rename(&unfinished, &path).map_err(io_error("replace", &path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_client::personal_pipe::read_pipe_name;

    fn site_home() -> (tempfile::TempDir, SiteHome) {
        let folder = anet_test_support::private_temp_dir();
        let home = SiteHome::find(Some(folder.path())).unwrap();
        (folder, home)
    }

    #[test]
    fn the_name_is_written_when_missing_or_different_and_kept_when_the_same() {
        let (folder, home) = site_home();
        let path = folder.path().join(PIPE_NAME_FILE);
        std::fs::write(folder.path().join(UNFINISHED_FILE), "cut off").unwrap();

        publish(&home, r"\\.\pipe\anet-first").unwrap();
        assert_eq!(
            read_pipe_name(folder.path()).unwrap().unwrap(),
            Path::new(r"\\.\pipe\anet-first")
        );
        let written = std::fs::metadata(&path).unwrap().modified().unwrap();
        publish(&home, r"\\.\pipe\anet-first").unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            written
        );

        publish(&home, r"\\.\pipe\anet-second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), br"\\.\pipe\anet-second");
        assert!(!folder.path().join(UNFINISHED_FILE).exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn a_file_that_cannot_be_read_is_an_error_naming_it() {
        let (folder, home) = site_home();
        std::fs::create_dir(folder.path().join(PIPE_NAME_FILE)).unwrap();
        let error = publish(&home, r"\\.\pipe\anet").unwrap_err();
        assert!(error.to_string().contains(PIPE_NAME_FILE), "{error}");
    }

    #[test]
    fn a_pipe_no_client_would_accept_is_refused() {
        assert_eq!(
            checked_name(Path::new(r"\\.\pipe\anet-own")).unwrap(),
            r"\\.\pipe\anet-own"
        );
        for refused in [r"\\server\pipe\anet", r"\\.\pipe\a\b", r"C:\anet.sock"] {
            assert!(checked_name(Path::new(refused)).is_err(), "{refused}");
        }
        let own_name = LONGEST_NAME - r"\\.\pipe\".len();
        let longest = format!(r"\\.\pipe\{}", "ü".repeat(own_name));
        assert_eq!(checked_name(Path::new(&longest)).unwrap(), longest);
        assert!(checked_name(Path::new(&format!("{longest}a"))).is_err());
    }
}
