//! Installing a checked release (REL-4) under the anti-rollback record
//! (REL-5): `<prefix>/releases/<number>` holds each release, and
//! `<prefix>/release-state.json` the highest one ever installed.

#[cfg(unix)]
use super::VISION_FOLDER;
use super::{
    EXECUTABLES, LINUX_EXECUTABLES, Release, ReleaseError, VISION_ARCHIVE, check_file, io_error,
};
use anet_trust::{ENVELOPE_FILE_NAME, Sha256Digest};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

const RELEASES_FOLDER: &str = "releases";
const STATE_FILE: &str = "release-state.json";
const PARTIAL_SUFFIX: &str = ".partial";

/// The highest release this machine has installed, and its digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseState {
    pub highest: u64,
    pub digest: Sha256Digest,
}

impl ReleaseState {
    pub fn read(prefix: &Path) -> Result<Option<Self>, ReleaseError> {
        let path = prefix.join(STATE_FILE);
        match fs::read(&path) {
            Ok(bytes) => {
                serde_json::from_slice(&bytes)
                    .map(Some)
                    .map_err(|error| ReleaseError::Io {
                        action: "read the release record",
                        path,
                        source: std::io::Error::new(std::io::ErrorKind::InvalidData, error),
                    })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(io_error("read", &path)(source)),
        }
    }

    fn write(self, prefix: &Path) -> Result<(), ReleaseError> {
        let path = prefix.join(STATE_FILE);
        let staged = prefix.join(format!("{STATE_FILE}{PARTIAL_SUFFIX}"));
        let bytes = serde_json::to_vec_pretty(&self).map_err(|error| ReleaseError::Io {
            action: "write the release record",
            path: path.clone(),
            source: std::io::Error::other(error),
        })?;
        let mut file = fs::File::create(&staged).map_err(io_error("create", &staged))?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(io_error("write", &staged))?;
        fs::rename(&staged, &path).map_err(io_error("replace", &path))?;
        sync_folder(prefix)
    }
}

pub fn release_folder(prefix: &Path, number: u64) -> PathBuf {
    prefix.join(RELEASES_FOLDER).join(number.to_string())
}

/// The installed releases' numbers, lowest first.
pub fn installed_releases(prefix: &Path) -> Result<Vec<u64>, ReleaseError> {
    let folder = prefix.join(RELEASES_FOLDER);
    let entries = match fs::read_dir(&folder) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(io_error("list", &folder)(source)),
    };
    let mut numbers = Vec::new();
    for entry in entries {
        let entry = entry.map_err(io_error("list", &folder))?;
        if let Ok(number) = entry.file_name().to_string_lossy().parse::<u64>() {
            numbers.push(number);
        }
    }
    numbers.sort_unstable();
    Ok(numbers)
}

/// Copies a checked release into `<prefix>/releases/<number>`, hashing
/// each file as it is copied, and moves the anti-rollback record up. A
/// release already installed with the same digest is left as it is; the
/// answer says whether anything was copied.
pub fn install_release(release: &Release, prefix: &Path) -> Result<bool, ReleaseError> {
    let state = ReleaseState::read(prefix)?;
    if state.is_none() {
        remove_cut_off_first_install(prefix)?;
    }
    if let Some(state) = state {
        if release.number < state.highest {
            return Err(ReleaseError::Older {
                offered: release.number,
                installed: state.highest,
            });
        }
        if release.number == state.highest {
            if release.digest != state.digest {
                return Err(ReleaseError::Reused {
                    number: release.number,
                    installed: state.digest,
                    offered: release.digest,
                });
            }
            return Ok(false);
        }
    }
    let target = release_folder(prefix, release.number);
    let releases = prefix.join(RELEASES_FOLDER);
    create_public_folder(prefix)?;
    create_public_folder(&releases)?;
    let partial = releases.join(format!("{}{PARTIAL_SUFFIX}", release.number));
    remove_if_present(&partial)?;
    remove_if_present(&target)?;
    create_public_folder(&partial)?;
    let copied = copy_release(release, &partial).and_then(|()| {
        fs::rename(&partial, &target).map_err(io_error("move into place", &target))?;
        sync_folder(&releases)
    });
    if let Err(error) = copied {
        remove_if_present(&partial)?;
        return Err(error);
    }
    ReleaseState {
        highest: release.number,
        digest: release.digest,
    }
    .write(prefix)?;
    Ok(true)
}

/// Takes back an install of release `number` that a later step of the service install refused:
/// its folder goes and the install record is put back as `record_before` held it, so a retry
/// copies the release again instead of finding it installed (specs/0144, LCF-15).
#[cfg(any(target_os = "linux", test))]
pub fn take_back_install(
    prefix: &Path,
    number: u64,
    record_before: Option<ReleaseState>,
) -> Result<(), ReleaseError> {
    remove_if_present(&release_folder(prefix, number))?;
    match record_before {
        Some(record) => record.write(prefix),
        None => {
            let path = prefix.join(STATE_FILE);
            match fs::remove_file(&path) {
                Ok(()) => sync_folder(prefix),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(source) => Err(io_error("remove", &path)(source)),
            }
        }
    }
}

/// With no record, one release folder is a first install cut off between
/// moving its folder into place and writing the record: it is named and
/// removed, so it does not block every later install (specs/0144,
/// LCF-16). More than one means a record that existed is gone, and the
/// machine no longer knows which releases are too old (REL-5).
fn remove_cut_off_first_install(prefix: &Path) -> Result<(), ReleaseError> {
    match installed_releases(prefix)?.as_slice() {
        [] => Ok(()),
        [cut_off] => {
            let folder = release_folder(prefix, *cut_off);
            eprintln!(
                "anet: {} has no install record, so its install was cut off; it is replaced",
                folder.display()
            );
            remove_if_present(&folder)
        }
        _ => Err(ReleaseError::RecordMissing(prefix.join(STATE_FILE))),
    }
}

fn copy_release(release: &Release, partial: &Path) -> Result<(), ReleaseError> {
    for file in &release.files {
        let source_path = release.folder.join(&file.name);
        let target_path = partial.join(&file.name);
        let mut source = fs::File::open(&source_path).map_err(io_error("open", &source_path))?;
        let mut target = create_file(&target_path, is_executable(&file.name))?;
        let (digest, size) =
            Sha256Digest::copy_from(&mut source, &mut target, file.size.saturating_add(1))
                .map_err(io_error("copy", &source_path))?;
        check_file(&release.folder, file, digest, size)?;
        target.sync_all().map_err(io_error("write", &target_path))?;
    }
    let envelope_path = partial.join(ENVELOPE_FILE_NAME);
    let mut envelope = create_file(&envelope_path, false)?;
    envelope
        .write_all(&release.envelope)
        .and_then(|()| envelope.sync_all())
        .map_err(io_error("write", &envelope_path))?;
    if release.has_vision {
        unpack_vision(partial)?;
    }
    sync_folder(partial)
}

/// VRL-6: the archive just copied and hashed is unpacked beside it, so the
/// tree comes from the signed bytes and never from the offered folder.
#[cfg(unix)]
fn unpack_vision(partial: &Path) -> Result<(), ReleaseError> {
    let archive_path = partial.join(VISION_ARCHIVE);
    let archive = fs::File::open(&archive_path).map_err(io_error("open", &archive_path))?;
    anet_trust::vision_archive::unpack_archive(
        std::io::BufReader::new(archive),
        &partial.join(VISION_FOLDER),
    )?;
    sync_folder(&partial.join(VISION_FOLDER))
}

#[cfg(not(unix))]
fn unpack_vision(partial: &Path) -> Result<(), ReleaseError> {
    Err(ReleaseError::NotARelease {
        folder: partial.to_path_buf(),
        reason: format!("it carries {VISION_ARCHIVE}, which only Linux takes"),
    })
}

fn is_executable(name: &str) -> bool {
    let stem = name.strip_suffix(".exe").unwrap_or(name);
    EXECUTABLES.contains(&stem) || LINUX_EXECUTABLES.contains(&stem)
}

#[cfg(unix)]
fn create_file(path: &Path, executable: bool) -> Result<fs::File, ReleaseError> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mode = if executable { 0o755 } else { 0o644 };
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
        .map_err(io_error("create", path))?;
    // The mode given at creation is narrowed by the umask; the release's
    // modes are set exactly.
    file.set_permissions(fs::Permissions::from_mode(mode))
        .map_err(io_error("set the mode of", path))?;
    Ok(file)
}

#[cfg(windows)]
fn create_file(path: &Path, _executable: bool) -> Result<fs::File, ReleaseError> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io_error("create", path))
}

#[cfg(unix)]
fn create_public_folder(path: &Path) -> Result<(), ReleaseError> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    match fs::DirBuilder::new().mode(0o755).create(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(source) => return Err(io_error("create", path)(source)),
    }
    fs::set_permissions(path, fs::Permissions::from_mode(0o755))
        .map_err(io_error("set the mode of", path))
}

#[cfg(windows)]
fn create_public_folder(path: &Path) -> Result<(), ReleaseError> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(source) => Err(io_error("create", path)(source)),
    }
}

fn remove_if_present(path: &Path) -> Result<(), ReleaseError> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_error("remove", path)(source)),
    }
}

#[cfg(unix)]
fn sync_folder(path: &Path) -> Result<(), ReleaseError> {
    fs::File::open(path)
        .and_then(|folder| folder.sync_all())
        .map_err(io_error("sync", path))
}

#[cfg(windows)]
fn sync_folder(_path: &Path) -> Result<(), ReleaseError> {
    Ok(())
}
