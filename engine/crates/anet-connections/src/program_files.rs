//! What a connected program's command names (specs/0170, CNX-8, CNX-9): the files whose digests
//! its approval covers, and the places it needs to read to start.

use crate::call::{CallError, StopSignal};
use anet_trust::Sha256Digest;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// The longest file a command may name.
const MAX_NAMED_FILE_BYTES: u64 = 4 << 30;
const MAX_FIRST_LINE_BYTES: u64 = 4096;
/// What an installation keeps beside the folder its programs are in.
const INSTALLATION_PARTS: [&str; 5] = ["bin", "lib", "lib64", "libexec", "pyvenv.cfg"];

/// The files and folders a command names, by their resolved paths.
#[derive(Debug, Default)]
pub struct NamedPaths {
    pub files: BTreeSet<PathBuf>,
    pub folders: BTreeSet<PathBuf>,
}

impl NamedPaths {
    /// Looks at the program and at every argument that is a whole path, or
    /// an option that ends in one, such as `--notes=/home/mira/notes`.
    pub fn of(command: &[String]) -> io::Result<Self> {
        let mut named = Self::default();
        for (index, argument) in command.iter().enumerate() {
            let value = match argument.split_once('=') {
                Some((_, value)) if index > 0 && argument.starts_with('-') => value,
                _ => argument,
            };
            let path = Path::new(value);
            if !path.is_absolute() {
                continue;
            }
            let path = match path.canonicalize() {
                Ok(path) => path,
                // Only the program itself has to be there: an argument may look like a path and
                // be something else.
                Err(error) if index > 0 && error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error),
            };
            let kind = path.metadata()?;
            if kind.is_dir() {
                named.folders.insert(path);
            } else if kind.is_file() {
                named.files.insert(path);
            }
        }
        Ok(named)
    }

    fn digests(self, stop: &StopSignal) -> io::Result<BTreeMap<PathBuf, Sha256Digest>> {
        self.files
            .into_iter()
            .map(|path| {
                let mut file = UntilStopped {
                    file: File::open(&path)?,
                    stop,
                };
                let (digest, bytes) = Sha256Digest::of_reader(&mut file, MAX_NAMED_FILE_BYTES + 1)?;
                if bytes > MAX_NAMED_FILE_BYTES {
                    return Err(io::ErrorKind::FileTooLarge.into());
                }
                Ok((path, digest))
            })
            .collect()
    }
}

/// A file that can be read only while the call it is read for goes on.
struct UntilStopped<'call> {
    file: File,
    stop: &'call StopSignal,
}

impl Read for UntilStopped<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.stop.check().map_err(io::Error::other)?;
        self.file.read(buffer)
    }
}

/// The digest of every file the command names, as they are now.
pub(crate) fn digests_of(
    command: &[String],
    stop: &StopSignal,
) -> Result<BTreeMap<PathBuf, Sha256Digest>, CallError> {
    NamedPaths::of(command)
        .and_then(|named| named.digests(stop))
        .map_err(|error| {
            if let Err(stopped) = stop.check() {
                return stopped;
            }
            CallError::ProgramNotStarted(format!(
                "a file its command names cannot be read ({})",
                error.kind()
            ))
        })
}

/// Every place the program may read beside the system's: what its command
/// and its owner name, and the installation the program itself belongs to.
pub fn readable_places(command: &[String], readable: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let named = NamedPaths::of(command)?;
    let mut places: BTreeSet<PathBuf> = named.files.into_iter().chain(named.folders).collect();
    places.extend(readable.iter().cloned());
    if let Some(executable) = command.first().map(Path::new) {
        let resolved = executable.canonicalize()?;
        let mut executables = vec![executable.to_path_buf(), resolved.clone()];
        if let Some(interpreter) = interpreter_of(&resolved)? {
            executables.push(interpreter.canonicalize()?);
            executables.push(interpreter);
        }
        for executable in executables {
            places.extend(installation_of(&executable));
            places.insert(executable);
        }
    }
    Ok(places.into_iter().collect())
}

/// The program that a script's first line names by its whole path.
fn interpreter_of(script: &Path) -> io::Result<Option<PathBuf>> {
    let mut first_line = Vec::new();
    BufReader::new(File::open(script)?.take(MAX_FIRST_LINE_BYTES))
        .read_until(b'\n', &mut first_line)?;
    Ok(first_line
        .strip_prefix(b"#!")
        .and_then(|line| std::str::from_utf8(line).ok())
        .and_then(|line| line.split_whitespace().next())
        .map(PathBuf::from)
        .filter(|interpreter| interpreter.is_absolute()))
}

/// The parts of the installation whose `bin` holds `executable`. A program
/// that lies anywhere else, such as in a folder of downloads, opens nothing
/// around it.
fn installation_of(executable: &Path) -> Vec<PathBuf> {
    let Some(folder) = executable.parent() else {
        return Vec::new();
    };
    if folder.file_name().is_none_or(|name| name != "bin") {
        return Vec::new();
    }
    let Some(installation) = folder.parent() else {
        return Vec::new();
    };
    INSTALLATION_PARTS
        .iter()
        .map(|part| installation.join(part))
        .filter(|part| part.exists())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_file_is_read_no_longer_than_its_call_lasts() {
        let place = tempfile::tempdir().unwrap();
        let file = place.path().canonicalize().unwrap().join("notes");
        std::fs::write(&file, "The deposit is 900.").unwrap();
        let command = [file.to_str().unwrap().to_string()];
        let minute = StopSignal::after(Duration::from_secs(60));
        assert!(digests_of(&command, &minute).unwrap().contains_key(&file));
        minute.stop();
        assert_eq!(digests_of(&command, &minute), Err(CallError::Stopped));
        let over = StopSignal::after(Duration::ZERO);
        assert_eq!(digests_of(&command, &over), Err(CallError::TimedOut));
    }
}
