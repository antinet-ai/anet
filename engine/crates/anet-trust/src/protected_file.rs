//! Reading a file the engine trusts but need not keep secret, such as a
//! vendor public key file (specs/0067, TMF-10 to TMF-12). Anyone may read it;
//! only root, or SYSTEM and Administrators on Windows, and the engine's own
//! account may change it or any directory above it. The file is checked and
//! read through one open handle, so the file checked is the file read.

use crate::errors::StoreError;
use crate::store::{ensure_ancestors_protected, io_error};
use std::fs;
use std::io::Read;
use std::path::Path;

pub fn read_protected_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, StoreError> {
    let entry = fs::symlink_metadata(path).map_err(io_error("inspect", path))?;
    if !entry.is_file() {
        return Err(StoreError::NotAnOrdinaryFile(path.to_path_buf()));
    }
    let file = open_without_following_links(path)?;
    check_file(path, &file)?;
    ensure_ancestors_protected(path)?;
    let length = file.metadata().map_err(io_error("inspect", path))?.len();
    if length > max_bytes {
        return Err(StoreError::TrustedFileTooLarge {
            path: path.to_path_buf(),
            limit: max_bytes,
        });
    }
    let mut bytes = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error("read", path))?;
    if bytes.len() as u64 > max_bytes {
        return Err(StoreError::TrustedFileTooLarge {
            path: path.to_path_buf(),
            limit: max_bytes,
        });
    }
    Ok(bytes)
}

#[cfg(unix)]
fn open_without_following_links(path: &Path) -> Result<fs::File, StoreError> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
        .open(path)
        .map_err(io_error("open", path))
}

#[cfg(unix)]
fn check_file(path: &Path, file: &fs::File) -> Result<(), StoreError> {
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata().map_err(io_error("inspect", path))?;
    check_owner_and_mode(
        path,
        metadata.is_file(),
        metadata.uid(),
        metadata.mode(),
        crate::store::engine_account(),
    )
}

#[cfg(unix)]
fn check_owner_and_mode(
    path: &Path,
    is_file: bool,
    owner: u32,
    mode: u32,
    engine_account: u32,
) -> Result<(), StoreError> {
    const ROOT_ACCOUNT: u32 = 0;
    if !is_file {
        return Err(StoreError::NotAnOrdinaryFile(path.to_path_buf()));
    }
    if owner != ROOT_ACCOUNT && owner != engine_account {
        return Err(StoreError::UntrustedFileOwner {
            path: path.to_path_buf(),
            owner,
            engine_account,
        });
    }
    let mode = mode & 0o7777;
    if mode & 0o022 != 0 {
        return Err(StoreError::WritableByOthers {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn open_without_following_links(path: &Path) -> Result<fs::File, StoreError> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ, READ_CONTROL,
    };
    fs::OpenOptions::new()
        .access_mode(FILE_GENERIC_READ | READ_CONTROL)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(io_error("open", path))
}

#[cfg(windows)]
fn check_file(path: &Path, file: &fs::File) -> Result<(), StoreError> {
    use crate::windows_security::{is_reparse_point, read_security};
    if is_reparse_point(file).map_err(io_error("inspect", path))? {
        return Err(StoreError::ReparsePoint(path.to_path_buf()));
    }
    let security = read_security(file).map_err(io_error("read the access rights of", path))?;
    crate::windows_acl::check_read_only_file(path, &security, &crate::store::engine_account_sid()?)
}

#[cfg(not(any(unix, windows)))]
fn open_without_following_links(_path: &Path) -> Result<fs::File, StoreError> {
    Err(StoreError::AccessChecksUnsupported {
        platform: std::env::consts::OS,
    })
}

#[cfg(not(any(unix, windows)))]
fn check_file(_path: &Path, _file: &fs::File) -> Result<(), StoreError> {
    Err(StoreError::AccessChecksUnsupported {
        platform: std::env::consts::OS,
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const LIMIT: u64 = 1 << 10;

    fn protected_folder() -> tempfile::TempDir {
        let folder = anet_test_support::private_temp_dir();
        fs::set_permissions(folder.path(), fs::Permissions::from_mode(0o755)).unwrap();
        folder
    }

    #[test]
    fn a_file_only_its_owner_can_change_is_read() {
        let folder = protected_folder();
        let path = folder.path().join("vendor.json");
        fs::write(&path, b"{}").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(read_protected_file(&path, LIMIT).unwrap(), b"{}");
    }

    #[test]
    fn a_file_its_group_or_others_can_write_is_refused() {
        let folder = protected_folder();
        let path = folder.path().join("vendor.json");
        fs::write(&path, b"{}").unwrap();
        for mode in [0o664, 0o646, 0o666] {
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
            assert!(
                matches!(
                    read_protected_file(&path, LIMIT),
                    Err(StoreError::WritableByOthers { .. })
                ),
                "{mode:o}"
            );
        }
    }

    #[test]
    fn links_directories_and_large_files_are_refused() {
        let folder = protected_folder();
        let target = folder.path().join("vendor.json");
        fs::write(&target, b"{}").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).unwrap();
        let link = folder.path().join("link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            read_protected_file(&link, LIMIT),
            Err(StoreError::NotAnOrdinaryFile(_))
        ));
        assert!(matches!(
            read_protected_file(folder.path(), LIMIT),
            Err(StoreError::NotAnOrdinaryFile(_))
        ));
        let large = folder.path().join("large.json");
        fs::write(&large, vec![b' '; LIMIT as usize + 1]).unwrap();
        fs::set_permissions(&large, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            read_protected_file(&large, LIMIT),
            Err(StoreError::TrustedFileTooLarge { .. })
        ));
    }

    #[test]
    fn a_file_in_a_directory_others_can_write_is_refused() {
        let folder = protected_folder();
        let open_folder = folder.path().join("shared");
        fs::create_dir(&open_folder).unwrap();
        fs::set_permissions(&open_folder, fs::Permissions::from_mode(0o777)).unwrap();
        let path = open_folder.join("vendor.json");
        fs::write(&path, b"{}").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            read_protected_file(&path, LIMIT),
            Err(StoreError::UnprotectedAncestor { .. })
        ));
    }

    #[test]
    fn a_file_another_account_owns_is_refused() {
        let path = Path::new("vendor.json");
        let engine_account = 1000;
        assert!(matches!(
            check_owner_and_mode(path, true, 1001, 0o644, engine_account),
            Err(StoreError::UntrustedFileOwner { .. })
        ));
        check_owner_and_mode(path, true, 0, 0o644, engine_account).unwrap();
        check_owner_and_mode(path, true, engine_account, 0o600, engine_account).unwrap();
    }
}
