//! The keys derived from the site key (REC-3, REC-8): the key that seals
//! the day key file, and the day keys themselves. The site key and the
//! pseudonym derivation live in `anet-trust` since specs/0014, so the
//! access layer and the records write the same pseudonym for the same
//! person. Every key lives in memory only and is zeroised when dropped.

use crate::errors::RecordsError;
pub use anet_trust::keys::SiteKey;
use aws_lc_rs::{aead, rand};
use zeroize::Zeroizing;

pub const DAY_KEY_BYTES: usize = 32;

const KEY_FILE_INFO: &[u8] = b"day key file";

/// The AES-256-GCM key that seals the day key file.
pub(crate) fn key_file_key(site_key: &SiteKey) -> Result<aead::LessSafeKey, RecordsError> {
    Ok(site_key.derive_aead_key(KEY_FILE_INFO)?)
}

/// The random key of one UTC day's records.
pub(crate) struct DayKey(Zeroizing<[u8; DAY_KEY_BYTES]>);

impl DayKey {
    pub(crate) fn generate() -> Result<Self, RecordsError> {
        let mut bytes = Zeroizing::new([0u8; DAY_KEY_BYTES]);
        rand::fill(bytes.as_mut()).map_err(|_| RecordsError::Random)?;
        Ok(Self(bytes))
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let array: [u8; DAY_KEY_BYTES] = bytes.try_into().ok()?;
        Some(Self(Zeroizing::new(array)))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        self.0.as_ref()
    }

    pub(crate) fn cipher(&self) -> Result<aead::LessSafeKey, RecordsError> {
        let unbound = aead::UnboundKey::new(&aead::AES_256_GCM, self.0.as_ref())
            .map_err(|_| RecordsError::Seal)?;
        Ok(aead::LessSafeKey::new(unbound))
    }
}
