//! The site data key and what is derived from it (REC-3, REC-8): the
//! pseudonym key and the key that seals the day key file. Every key lives
//! in memory only and is zeroised when dropped.

use crate::errors::RecordsError;
use aws_lc_rs::{aead, hkdf, hmac, rand};
use zeroize::Zeroizing;

pub const SITE_KEY_BYTES: usize = 32;
pub const DAY_KEY_BYTES: usize = 32;

/// Fixed for the life of the format; a change means a new record format.
const SALT: &[u8] = b"anet records v1";
const PSEUDONYM_INFO: &[u8] = b"operator pseudonym";
const KEY_FILE_INFO: &[u8] = b"day key file";

/// The 32-byte secret the vendor's product gives the engine at start. It is
/// never written by this crate.
pub struct SiteKey(Zeroizing<[u8; SITE_KEY_BYTES]>);

impl SiteKey {
    pub fn from_bytes(bytes: [u8; SITE_KEY_BYTES]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    fn pseudo_random_key(&self) -> hkdf::Prk {
        hkdf::Salt::new(hkdf::HKDF_SHA256, SALT).extract(self.0.as_ref())
    }

    /// The HMAC key that turns an operator identifier into its pseudonym.
    pub(crate) fn pseudonym_key(&self) -> Result<hmac::Key, RecordsError> {
        let pseudo_random_key = self.pseudo_random_key();
        let material = pseudo_random_key
            .expand(&[PSEUDONYM_INFO], hkdf::HKDF_SHA256.hmac_algorithm())
            .map_err(|_| RecordsError::Seal)?;
        Ok(hmac::Key::from(material))
    }

    /// The AES-256-GCM key that seals the day key file.
    pub(crate) fn key_file_key(&self) -> Result<aead::LessSafeKey, RecordsError> {
        let pseudo_random_key = self.pseudo_random_key();
        let material = pseudo_random_key
            .expand(&[KEY_FILE_INFO], &aead::AES_256_GCM)
            .map_err(|_| RecordsError::Seal)?;
        Ok(aead::LessSafeKey::new(aead::UnboundKey::from(material)))
    }
}

impl std::fmt::Debug for SiteKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SiteKey(..)")
    }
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
