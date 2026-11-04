//! The site's 32-byte data key, read from a file only the engine's account
//! can read (specs/0009, specs/0014), shared by the tools and `anet`.

use anet_trust::SiteKey;
use anet_trust::errors::StoreError;
use std::fs;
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
        let workspace = tempfile::tempdir().unwrap();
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
}
