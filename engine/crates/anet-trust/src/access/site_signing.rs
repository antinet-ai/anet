//! The site signing key pair (specs/0015, SRV-23): generated once by a
//! SecurityAdmin, kept in the access store encrypted under a key derived
//! from the site key, and used to sign the bundles a site imports itself.

use crate::errors::AccessError;
use crate::keys::{SignerKeyPair, SiteKey};
use aws_lc_rs::aead::{Aad, NONCE_LEN, Nonce};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

pub(crate) const SITE_SIGNING_KEY_FILE: &str = "site-signing-key.json";
const SITE_SIGNING_KEY_INFO: &[u8] = b"site signing key";
const SEALED_FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SealedKeyFile {
    format_version: u32,
    nonce: String,
    ciphertext: String,
}

/// The secret key file of `SignerKeyPair`, AES-256-GCM sealed with the
/// file name as associated data so the blob cannot be moved to another
/// name.
pub(crate) fn seal(site_key: &SiteKey, key_pair: &SignerKeyPair) -> Result<Vec<u8>, AccessError> {
    let key = site_key.derive_aead_key(SITE_SIGNING_KEY_INFO)?;
    let mut nonce_bytes = [0u8; NONCE_LEN];
    SystemRandom::new()
        .fill(&mut nonce_bytes)
        .map_err(|_| AccessError::Random)?;
    let mut in_out = Zeroizing::new(key_pair.to_secret_json()?);
    key.seal_in_place_append_tag(
        Nonce::assume_unique_for_key(nonce_bytes),
        Aad::from(SITE_SIGNING_KEY_FILE.as_bytes()),
        &mut *in_out,
    )
    .map_err(|_| AccessError::SiteSigningKeySealed)?;
    let file = SealedKeyFile {
        format_version: SEALED_FORMAT_VERSION,
        nonce: BASE64.encode(nonce_bytes),
        ciphertext: BASE64.encode(&*in_out),
    };
    serde_json::to_vec_pretty(&file).map_err(AccessError::Serialize)
}

pub(crate) fn unseal(site_key: &SiteKey, bytes: &[u8]) -> Result<SignerKeyPair, AccessError> {
    let file: SealedKeyFile =
        serde_json::from_slice(bytes).map_err(|error| AccessError::MalformedStore {
            file: SITE_SIGNING_KEY_FILE,
            reason: error.to_string(),
        })?;
    if file.format_version != SEALED_FORMAT_VERSION {
        return Err(AccessError::MalformedStore {
            file: SITE_SIGNING_KEY_FILE,
            reason: format!(
                "format version {} is not {SEALED_FORMAT_VERSION}",
                file.format_version
            ),
        });
    }
    let malformed = |reason: &str| AccessError::MalformedStore {
        file: SITE_SIGNING_KEY_FILE,
        reason: reason.to_string(),
    };
    let nonce_bytes: [u8; NONCE_LEN] = BASE64
        .decode(&file.nonce)
        .map_err(|_| malformed("the nonce is not standard base64"))?
        .try_into()
        .map_err(|_| malformed("the nonce is not 12 bytes"))?;
    let mut in_out = Zeroizing::new(
        BASE64
            .decode(&file.ciphertext)
            .map_err(|_| malformed("the ciphertext is not standard base64"))?,
    );
    let key = site_key.derive_aead_key(SITE_SIGNING_KEY_INFO)?;
    let plaintext = key
        .open_in_place(
            Nonce::assume_unique_for_key(nonce_bytes),
            Aad::from(SITE_SIGNING_KEY_FILE.as_bytes()),
            &mut in_out,
        )
        .map_err(|_| AccessError::SiteSigningKeySealed)?;
    Ok(SignerKeyPair::from_secret_json(plaintext)?)
}
