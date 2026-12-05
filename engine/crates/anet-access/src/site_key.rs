//! The site's 32-byte data key, read from a file only the engine's account
//! can read (specs/0009, specs/0014), shared by the tools and `anet`.

use anet_trust::SiteKey;
use anet_trust::errors::{KeyError, StoreError};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

#[derive(Debug, thiserror::Error)]
pub enum SiteKeyError {
    #[error("The site key file {path} is not protected: {source}")]
    Unprotected {
        path: PathBuf,
        #[source]
        source: Box<StoreError>,
    },
    #[error("The site key file {0} must hold exactly 32 bytes as 64 hex characters")]
    Malformed(PathBuf),
    #[error("Could not read the site key file {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Could not create the site key file {path}: {source}")]
    Create {
        path: PathBuf,
        #[source]
        source: Box<StoreError>,
    },
    #[error("{}", write_failure_message(path, source, cleanup.as_ref()))]
    Write {
        path: PathBuf,
        #[source]
        source: std::io::Error,
        cleanup: Option<std::io::Error>,
    },
    #[error(transparent)]
    Generate(#[from] KeyError),
}

fn write_failure_message(
    path: &Path,
    source: &std::io::Error,
    cleanup: Option<&std::io::Error>,
) -> String {
    match cleanup {
        None => format!(
            "Could not write the site key file {} ({source}); the partial file was removed",
            path.display()
        ),
        Some(cleanup) => format!(
            "Could not write the site key file {} ({source}), and the partial file could not be removed and must not be used: {cleanup}",
            path.display()
        ),
    }
}

/// Generates a new site key and writes it to a file that must not exist yet,
/// readable by the engine's account alone (specs/0049, SET-3). A file this
/// call created but could not finish is removed before the error returns.
pub fn create_site_key_file(path: &Path) -> Result<SiteKey, SiteKeyError> {
    let site_key = SiteKey::generate()?;
    let mut file =
        anet_trust::store::create_private_file(path).map_err(|source| SiteKeyError::Create {
            path: path.to_path_buf(),
            source: Box::new(source),
        })?;
    let text = site_key.to_hex();
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all());
    if let Err(source) = written {
        drop(file);
        let cleanup = fs::remove_file(path).err();
        return Err(SiteKeyError::Write {
            path: path.to_path_buf(),
            source,
            cleanup,
        });
    }
    Ok(site_key)
}

pub fn read_site_key(path: &Path) -> Result<SiteKey, SiteKeyError> {
    anet_trust::store::ensure_private_path(path).map_err(|source| SiteKeyError::Unprotected {
        path: path.to_path_buf(),
        source: Box::new(source),
    })?;
    let text = Zeroizing::new(
        fs::read_to_string(path).map_err(|source| SiteKeyError::Read {
            path: path.to_path_buf(),
            source,
        })?,
    );
    let mut bytes = Zeroizing::new([0u8; anet_trust::keys::SITE_KEY_BYTES]);
    anet_trust::digest::decode_hex(text.trim(), bytes.as_mut())
        .ok_or_else(|| SiteKeyError::Malformed(path.to_path_buf()))?;
    Ok(SiteKey::from_bytes(*bytes))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn site_key_file_is_checked() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = anet_test_support::private_temp_dir();
        let path = workspace.path().join("site.key");
        fs::write(&path, "0".repeat(64)).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            read_site_key(&path),
            Err(SiteKeyError::Unprotected { .. })
        ));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(read_site_key(&path).is_ok());
        fs::write(&path, "not hex at all").unwrap();
        assert!(matches!(
            read_site_key(&path),
            Err(SiteKeyError::Malformed(_))
        ));
    }

    #[test]
    fn a_created_site_key_file_is_private_reads_back_and_is_never_overwritten() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = anet_test_support::private_temp_dir();
        let path = workspace.path().join("site.key");
        let created = create_site_key_file(&path).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(*read_site_key(&path).unwrap().to_hex(), *created.to_hex());
        assert!(matches!(
            create_site_key_file(&path),
            Err(SiteKeyError::Create { .. })
        ));
        assert_eq!(*read_site_key(&path).unwrap().to_hex(), *created.to_hex());
    }
}
