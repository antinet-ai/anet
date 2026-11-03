//! AES-256-GCM sealing of record bodies and day keys (REC-1, REC-5): a
//! random 96-bit nonce, the ciphertext and the 128-bit tag, carried as one
//! base64 string with the associated data bound in.

use crate::errors::RecordsError;
use aws_lc_rs::aead::{Aad, LessSafeKey, NONCE_LEN, Nonce};
use aws_lc_rs::rand;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;

pub(crate) fn seal(
    key: &LessSafeKey,
    aad: &[u8],
    plaintext: &[u8],
) -> Result<String, RecordsError> {
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::fill(&mut nonce_bytes).map_err(|_| RecordsError::Random)?;
    let nonce = Nonce::try_assume_unique_for_key(&nonce_bytes).map_err(|_| RecordsError::Seal)?;
    let mut in_out = plaintext.to_vec();
    key.seal_in_place_append_tag(nonce, Aad::from(aad), &mut in_out)
        .map_err(|_| RecordsError::Seal)?;
    let mut sealed = Vec::with_capacity(NONCE_LEN + in_out.len());
    sealed.extend_from_slice(&nonce_bytes);
    sealed.extend_from_slice(&in_out);
    Ok(BASE64.encode(sealed))
}

/// Opens what `seal` produced; any change to the bytes or the associated
/// data makes the tag fail and returns `None`.
pub(crate) fn open(key: &LessSafeKey, aad: &[u8], sealed: &str) -> Option<Vec<u8>> {
    let bytes = BASE64.decode(sealed).ok()?;
    if bytes.len() < NONCE_LEN {
        return None;
    }
    let (nonce_bytes, ciphertext) = bytes.split_at(NONCE_LEN);
    let nonce = Nonce::try_assume_unique_for_key(nonce_bytes).ok()?;
    let mut in_out = ciphertext.to_vec();
    let plaintext_len = key
        .open_in_place(nonce, Aad::from(aad), &mut in_out)
        .ok()?
        .len();
    in_out.truncate(plaintext_len);
    Some(in_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::aead::{AES_256_GCM, UnboundKey};

    fn key(byte: u8) -> LessSafeKey {
        LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &[byte; 32]).unwrap())
    }

    #[test]
    fn sealed_bodies_open_only_unchanged_with_the_same_key_and_data() {
        let sealed = seal(&key(1), b"aad", b"hello").unwrap();
        assert_eq!(open(&key(1), b"aad", &sealed).unwrap(), b"hello");
        assert!(open(&key(2), b"aad", &sealed).is_none());
        assert!(open(&key(1), b"other", &sealed).is_none());
        let mut bytes = BASE64.decode(&sealed).unwrap();
        bytes[NONCE_LEN] ^= 0x01;
        assert!(open(&key(1), b"aad", &BASE64.encode(bytes)).is_none());
        assert!(open(&key(1), b"aad", "not base64!").is_none());
        assert_ne!(
            seal(&key(1), b"aad", b"hello").unwrap(),
            sealed,
            "nonces repeat"
        );
    }
}
