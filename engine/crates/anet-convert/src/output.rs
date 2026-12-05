use crate::errors::ConvertError;
use std::ffi::CString;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use tempfile::TempPath;

/// A file being written under a temporary name beside its destination. It
/// takes the destination's name only through `persist`, which refuses an
/// existing file, and is removed when dropped unpersisted, so a failed run
/// leaves no partial output.
pub struct NewOutput {
    temporary: TempPath,
    destination: PathBuf,
}

impl NewOutput {
    pub fn beside(destination: &Path) -> Result<Self, ConvertError> {
        refuse_existing(destination)?;
        let file_name = destination
            .file_name()
            .ok_or_else(|| ConvertError::UnusablePath {
                path: destination.to_path_buf(),
                reason: "it names no file",
            })?;
        let directory = match destination.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        let mut prefix = std::ffi::OsString::from(".");
        prefix.push(file_name);
        prefix.push(".");
        let temporary = tempfile::Builder::new()
            .prefix(&prefix)
            .suffix(".partial")
            .tempfile_in(directory)
            .map_err(|source| ConvertError::Io {
                action: "create a temporary file in",
                path: directory.to_path_buf(),
                source,
            })?
            .into_temp_path();
        Ok(Self {
            temporary,
            destination: destination.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.temporary
    }

    pub fn persist(self) -> Result<(), ConvertError> {
        let destination = self.destination;
        self.temporary
            .persist_noclobber(&destination)
            .map_err(|error| match error.error.kind() {
                ErrorKind::AlreadyExists => ConvertError::OutputExists {
                    path: destination.clone(),
                },
                _ => ConvertError::Io {
                    action: "move the finished file to",
                    path: destination.clone(),
                    source: error.error,
                },
            })
    }
}

pub fn refuse_existing(path: &Path) -> Result<(), ConvertError> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(ConvertError::OutputExists {
            path: path.to_path_buf(),
        }),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(ConvertError::Io {
            action: "check",
            path: path.to_path_buf(),
            source,
        }),
    }
}

pub fn require_file(path: &Path) -> Result<(), ConvertError> {
    let metadata = std::fs::metadata(path).map_err(|source| ConvertError::Io {
        action: "read",
        path: path.to_path_buf(),
        source,
    })?;
    if !metadata.is_file() {
        return Err(ConvertError::InputMissing {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

pub fn c_path(path: &Path) -> Result<CString, ConvertError> {
    let text = path.to_str().ok_or_else(|| ConvertError::UnusablePath {
        path: path.to_path_buf(),
        reason: "it is not UTF-8",
    })?;
    CString::new(text).map_err(|_| ConvertError::UnusablePath {
        path: path.to_path_buf(),
        reason: "it contains a NUL byte",
    })
}

pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, ConvertError> {
    let bytes = std::fs::read(path).map_err(|source| ConvertError::Io {
        action: "read",
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| ConvertError::Json {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_an_existing_destination() {
        let directory = anet_test_support::private_temp_dir();
        let existing = directory.path().join("model.gguf");
        std::fs::write(&existing, b"kept").unwrap();
        assert!(matches!(
            NewOutput::beside(&existing),
            Err(ConvertError::OutputExists { .. })
        ));
        assert_eq!(std::fs::read(&existing).unwrap(), b"kept");
    }

    #[test]
    fn leaves_nothing_when_dropped_and_refuses_a_file_that_appeared() {
        let directory = anet_test_support::private_temp_dir();
        let destination = directory.path().join("out.bin");
        let dropped = NewOutput::beside(&destination).unwrap();
        std::fs::write(dropped.path(), b"partial").unwrap();
        drop(dropped);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);

        let raced = NewOutput::beside(&destination).unwrap();
        std::fs::write(&destination, b"other").unwrap();
        assert!(matches!(
            raced.persist(),
            Err(ConvertError::OutputExists { .. })
        ));
        assert_eq!(std::fs::read(&destination).unwrap(), b"other");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
}
