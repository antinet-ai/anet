//! How a client on Windows finds a personal site's pipe (specs/0151, QIN-8
//! to QIN-10): the site's service leaves the pipe's name in a file in the
//! site's home, because the name itself holds the account's SID. Nothing
//! here depends on Windows, so the rules are tested on every platform.

use crate::errors::AntinetError;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The file in a personal site's home that names its pipe.
pub const PIPE_NAME_FILE: &str = "anet.pipe";
/// Windows limits a pipe's whole name to 256 characters, which fit in this
/// many bytes in any script.
const LONGEST_FILE: u64 = 1024;
const LOCAL_PIPE_PREFIX: &str = r"\\.\pipe\";

/// `contents` as the name of a pipe on this machine. A pipe on another
/// machine and a name that Windows would resolve to something else are
/// refused.
pub fn local_pipe_name(contents: &[u8]) -> Result<&str, &'static str> {
    let name = std::str::from_utf8(contents).map_err(|_| "it is not UTF-8")?;
    let is_local = name
        .get(..LOCAL_PIPE_PREFIX.len())
        .is_some_and(|start| start.eq_ignore_ascii_case(LOCAL_PIPE_PREFIX));
    if !is_local {
        return Err(r"it does not name a pipe on this machine (\\.\pipe\<name>)");
    }
    let own_name = &name[LOCAL_PIPE_PREFIX.len()..];
    let leads_elsewhere = matches!(own_name, "" | "." | "..")
        || own_name
            .chars()
            .any(|character| matches!(character, '\\' | '/') || character.is_control());
    if leads_elsewhere {
        return Err(r"what follows \\.\pipe\ is not a pipe's name");
    }
    Ok(name)
}

/// The pipe named in the home of a personal site; `None` when the site's
/// service has never started there.
pub fn read_pipe_name(site_home: &Path) -> Result<Option<PathBuf>, AntinetError> {
    let path = site_home.join(PIPE_NAME_FILE);
    let file_error = |source| AntinetError::File {
        action: "read the name of the personal site's pipe from",
        path: path.clone(),
        source,
    };
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(file_error(error)),
    };
    let mut contents = Vec::new();
    file.take(LONGEST_FILE + 1)
        .read_to_end(&mut contents)
        .map_err(file_error)?;
    let refused = |reason| file_error(std::io::Error::new(std::io::ErrorKind::InvalidData, reason));
    if contents.len() as u64 > LONGEST_FILE {
        return Err(refused("it is longer than a pipe's name can be"));
    }
    let name = local_pipe_name(&contents).map_err(refused)?;
    Ok(Some(PathBuf::from(name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_pipe_on_this_machine_is_a_name() {
        for name in [
            r"\\.\pipe\anet-S-1-5-21-1-2-3-1001",
            r"\\.\PIPE\anet",
            r"\\.\pipe\türbin",
        ] {
            assert_eq!(local_pipe_name(name.as_bytes()), Ok(name));
        }
        for refused in [
            "",
            "anet",
            r"\\server\pipe\anet",
            r"\\.\pipe\",
            r"\\.\pipe\.",
            r"\\.\pipe\..",
            r"\\.\pipe\..\UNC\server\pipe\anet",
            r"\\.\pipe\a/../b",
            "\\\\.\\pipe\\anet\n",
            "\u{feff}\\\\.\\pipe\\anet",
        ] {
            assert!(
                local_pipe_name(refused.as_bytes()).is_err(),
                "{refused:?} was accepted"
            );
        }
        assert!(local_pipe_name(b"\\\\.\\pipe\\\xff").is_err());
    }

    #[test]
    fn the_file_in_the_home_names_the_pipe_and_a_damaged_one_is_an_error() {
        let home = anet_test_support::private_temp_dir();
        assert_eq!(read_pipe_name(home.path()).unwrap(), None);

        let file = home.path().join(PIPE_NAME_FILE);
        std::fs::write(&file, r"\\.\pipe\anet-S-1-5-21-7").unwrap();
        assert_eq!(
            read_pipe_name(home.path()).unwrap(),
            Some(PathBuf::from(r"\\.\pipe\anet-S-1-5-21-7"))
        );

        let oversized = format!(r"\\.\pipe\{}", "a".repeat(LONGEST_FILE as usize));
        for damaged in [r"\\server\pipe\anet", "", oversized.as_str()] {
            std::fs::write(&file, damaged).unwrap();
            let error = read_pipe_name(home.path()).unwrap_err();
            assert!(
                error.to_string().contains(&file.display().to_string()),
                "{error}"
            );
        }
    }
}
