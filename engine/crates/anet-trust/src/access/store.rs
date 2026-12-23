//! The access store on disk (ACC-20, ACC-21): a private directory under an
//! exclusive lock, each file written whole and carrying an HMAC tag under a
//! key derived from the site key, so an edit through the file system is
//! refused at open.

use crate::errors::AccessError;
use crate::store;
use aws_lc_rs::hmac;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) const PRINCIPALS_FILE: &str = "principals.json";
pub(crate) const POLICIES_FILE: &str = "policies.cedar";
pub(crate) const SETTINGS_FILE: &str = "settings.json";
pub(crate) const BINDINGS_FILE: &str = "bindings.json";
pub(crate) const CONNECTIONS_FILE: &str = "connections.json";
pub(crate) const EDITOR_FILE: &str = "editor.json";
const LOCK_FILE: &str = "access.lock";
const TEMPORARY_SUFFIX: &str = ".tmp";
const TAGGED_FORMAT_VERSION: u32 = 1;

/// The on-disk form of every store file: the tag sits with the content so
/// a write replaces both in one rename.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaggedFile {
    v: u32,
    name: String,
    tag: String,
    content: String,
}

pub(crate) struct AccessStore {
    directory: PathBuf,
    tag_key: hmac::Key,
    _lock: fs::File,
}

impl AccessStore {
    pub(crate) fn create(directory: &Path, tag_key: hmac::Key) -> Result<Self, AccessError> {
        let directory = checked_directory(directory)?;
        let lock = take_lock(&directory)?;
        if path_exists(&directory.join(PRINCIPALS_FILE))? {
            return Err(AccessError::AlreadyExists(directory));
        }
        Ok(Self {
            directory,
            tag_key,
            _lock: lock,
        })
    }

    pub(crate) fn open(directory: &Path, tag_key: hmac::Key) -> Result<Self, AccessError> {
        let directory = checked_directory(directory)?;
        let lock = take_lock(&directory)?;
        if !path_exists(&directory.join(PRINCIPALS_FILE))? {
            return Err(AccessError::NotCreated(directory));
        }
        Ok(Self {
            directory,
            tag_key,
            _lock: lock,
        })
    }

    pub(crate) fn directory(&self) -> &Path {
        &self.directory
    }

    pub(crate) fn exists(&self, name: &'static str) -> Result<bool, AccessError> {
        path_exists(&self.directory.join(name))
    }

    /// The content of a store file, after its tag has verified (ACC-21).
    pub(crate) fn read(&self, name: &'static str) -> Result<Vec<u8>, AccessError> {
        let path = self.directory.join(name);
        let metadata = fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
        store::ensure_private_file(&path, &metadata).map_err(protection_error(&path))?;
        let bytes = fs::read(&path).map_err(io_error("read", &path))?;
        untag(&self.tag_key, name, &bytes)
    }

    /// Writes a store file whole: a private temporary file, synced, then
    /// renamed over the old one (ACC-20).
    pub(crate) fn write(&self, name: &'static str, content: &[u8]) -> Result<(), AccessError> {
        let tag = hmac::sign(&self.tag_key, &tag_input(name, content));
        let tagged = TaggedFile {
            v: TAGGED_FORMAT_VERSION,
            name: name.to_string(),
            tag: crate::digest::encode_hex(tag.as_ref()),
            content: BASE64.encode(content),
        };
        let bytes = serde_json::to_vec_pretty(&tagged).map_err(AccessError::Serialize)?;
        let path = self.directory.join(name);
        let temporary = self.directory.join(format!("{name}{TEMPORARY_SUFFIX}"));
        // A temporary file left by a cut-off write is ours to replace.
        match fs::remove_file(&temporary) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(io_error("remove", &temporary)(source)),
        }
        let mut file =
            store::create_private_file(&temporary).map_err(protection_error(&temporary))?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(io_error("write", &temporary))?;
        drop(file);
        fs::rename(&temporary, &path).map_err(io_error("rename into place", &path))?;
        store::sync_directory(&self.directory).map_err(protection_error(&self.directory))?;
        Ok(())
    }
}

/// The content of a store file's bytes, once its name, format and tag check
/// out (ACC-21).
pub(crate) fn untag(
    tag_key: &hmac::Key,
    name: &'static str,
    bytes: &[u8],
) -> Result<Vec<u8>, AccessError> {
    let tagged: TaggedFile =
        serde_json::from_slice(bytes).map_err(|error| AccessError::MalformedStore {
            file: name,
            reason: error.to_string(),
        })?;
    if tagged.v != TAGGED_FORMAT_VERSION {
        return Err(AccessError::MalformedStore {
            file: name,
            reason: format!("format version {} is not {TAGGED_FORMAT_VERSION}", tagged.v),
        });
    }
    let content = BASE64
        .decode(&tagged.content)
        .map_err(|_| AccessError::MalformedStore {
            file: name,
            reason: "the content is not standard base64".to_string(),
        })?;
    let mut tag = [0u8; 32];
    let tag_valid = tagged.name == name
        && crate::digest::decode_hex(&tagged.tag, &mut tag).is_some()
        && hmac::verify(tag_key, &tag_input(name, &content), &tag).is_ok();
    if !tag_valid {
        return Err(AccessError::Tampered { file: name });
    }
    Ok(content)
}

fn tag_input(name: &str, content: &[u8]) -> Vec<u8> {
    let mut input = Vec::with_capacity(name.len() + 1 + content.len());
    input.extend_from_slice(name.as_bytes());
    input.push(0);
    input.extend_from_slice(content);
    input
}

fn checked_directory(directory: &Path) -> Result<PathBuf, AccessError> {
    store::open_private_directory(directory).map_err(protection_error(directory))
}

fn take_lock(directory: &Path) -> Result<fs::File, AccessError> {
    let path = directory.join(LOCK_FILE);
    let lock_file = store::open_or_create_private_file(&path).map_err(protection_error(&path))?;
    let metadata = lock_file.metadata().map_err(io_error("inspect", &path))?;
    store::ensure_private_file(&path, &metadata).map_err(protection_error(&path))?;
    match lock_file.try_lock() {
        Ok(()) => Ok(lock_file),
        Err(fs::TryLockError::WouldBlock) => Err(AccessError::InUse(directory.to_path_buf())),
        Err(fs::TryLockError::Error(source)) => Err(io_error("lock", &path)(source)),
    }
}

/// Whether a process holds the access store in `directory` open.
pub(super) fn is_in_use(directory: &Path) -> Result<bool, AccessError> {
    match take_lock(directory) {
        Ok(_) => Ok(false),
        Err(AccessError::InUse(_)) => Ok(true),
        Err(error) => Err(error),
    }
}

fn path_exists(path: &Path) -> Result<bool, AccessError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(io_error("inspect", path)(source)),
    }
}

fn protection_error(path: &Path) -> impl FnOnce(crate::errors::StoreError) -> AccessError {
    let path = path.to_path_buf();
    move |source| match source {
        crate::errors::StoreError::Io {
            action,
            path,
            source,
        } => AccessError::Io {
            action,
            path,
            source,
        },
        other => AccessError::Protection {
            path,
            source: Box::new(other),
        },
    }
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> AccessError {
    let path = path.to_path_buf();
    move |source| AccessError::Io {
        action,
        path,
        source,
    }
}
