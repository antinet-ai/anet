//! The detached signature of a model for a microcontroller (specs/0105, N6-3 and N6-6): Ed25519,
//! made with the Ed25519 half of a signer's key, over a fixed domain string followed by the
//! model's SHA-512, which `micro/src/stm32n6/model_signature.c` checks on the device before the
//! model is installed.

use aws_lc_rs::digest::{SHA512, digest};

use crate::keys::SignerKeyPair;

/// The domain string that starts every signed message, so a signature made for anything else
/// cannot pass as a model signature.
pub const MICRO_MODEL_DOMAIN: &[u8] = b"anet micro model v1\n";
pub const MICRO_MODEL_SIGNATURE_BYTES: usize = 64;
pub const MICRO_DEVICE_KEY_BYTES: usize = 32;
/// The bundle file that holds a board model's device signature beside the model, so the bundle's
/// own signature covers it (specs/0073, DGW-1).
pub const MICRO_DEVICE_SIGNATURE_FILE: &str = "device.sig";

/// The message a model's signature covers: the domain string, then the model's SHA-512.
pub fn micro_model_message(model: &[u8]) -> Vec<u8> {
    let mut message = Vec::with_capacity(MICRO_MODEL_DOMAIN.len() + 64);
    message.extend_from_slice(MICRO_MODEL_DOMAIN);
    message.extend_from_slice(digest(&SHA512, model).as_ref());
    message
}

impl crate::keys::SignerPublicKeys {
    /// The key a device holds to check model signatures this signer makes.
    pub fn micro_device_key(&self) -> [u8; MICRO_DEVICE_KEY_BYTES] {
        let mut fixed = [0u8; MICRO_DEVICE_KEY_BYTES];
        fixed.copy_from_slice(self.ed25519_bytes());
        fixed
    }
}

impl SignerKeyPair {
    /// The detached signature a device checks before it installs `model`.
    pub fn sign_micro_model(&self, model: &[u8]) -> [u8; MICRO_MODEL_SIGNATURE_BYTES] {
        let signature = self.sign_ed25519(&micro_model_message(model));
        let mut fixed = [0u8; MICRO_MODEL_SIGNATURE_BYTES];
        fixed.copy_from_slice(&signature);
        fixed
    }

    /// The key a device holds to check model signatures: the signer's Ed25519 public key.
    pub fn micro_device_key(&self) -> [u8; MICRO_DEVICE_KEY_BYTES] {
        let public = self.ed25519_public_key();
        let mut fixed = [0u8; MICRO_DEVICE_KEY_BYTES];
        fixed.copy_from_slice(public);
        fixed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model of the cross-language fixture: 4096 bytes, byte `i` = `(31 i + 7) mod 256`.
    /// `micro/tests/test_model_signature.cc` builds the same bytes and checks the signature below
    /// with the device's C code.
    fn fixture_model() -> Vec<u8> {
        (0..4096u32)
            .map(|index| ((31 * index + 7) % 256) as u8)
            .collect()
    }

    /// The seed of the fixture's test key: bytes 1 to 32. A test key, never a real one.
    const FIXTURE_SEED: [u8; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    /// The fixture's device key and signature, computed independently with Python's
    /// `cryptography` Ed25519 on 2026-11-25 and committed in the C test too.
    const FIXTURE_DEVICE_KEY: &str =
        "79b5562e8fe654f94078b112e8a98ba7901f853ae695bed7e0e3910bad049664";
    const FIXTURE_SIGNATURE: &str = "d67be1849a822e3e4f1443a50e56c394cf5088cfc29ce8e0736910c231c2f1510ab55cb67e4afc66308897df71a43fe4ee4af46f5c88ccf303c16db60d462504";

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn the_fixture_signature_matches_the_independent_one() {
        let signer = SignerKeyPair::from_ed25519_seed_for_tests(&FIXTURE_SEED);
        assert_eq!(hex(&signer.micro_device_key()), FIXTURE_DEVICE_KEY);
        assert_eq!(
            hex(&signer.sign_micro_model(&fixture_model())),
            FIXTURE_SIGNATURE
        );
    }

    #[test]
    fn the_message_is_the_domain_and_the_models_sha512() {
        let message = micro_model_message(b"abc");
        assert_eq!(&message[..MICRO_MODEL_DOMAIN.len()], MICRO_MODEL_DOMAIN);
        // SHA-512("abc"), FIPS 180-2 appendix C.1.
        assert_eq!(
            hex(&message[MICRO_MODEL_DOMAIN.len()..]),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
    }

    #[test]
    fn another_model_gets_another_signature() {
        let signer = SignerKeyPair::from_ed25519_seed_for_tests(&FIXTURE_SEED);
        let mut changed = fixture_model();
        changed[100] ^= 1;
        assert_ne!(
            signer.sign_micro_model(&changed),
            signer.sign_micro_model(&fixture_model())
        );
    }
}
