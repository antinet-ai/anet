//! DSSE envelopes (https://github.com/secure-systems-lab/dsse, protocol 1.0).

use crate::errors::{SignError, VerifyError};
use crate::keys::{SignerKeyPair, TrustAnchor, TrustAnchors};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};

/// Envelopes are small JSON documents; anything larger is refused before
/// parsing so a hostile file cannot exhaust memory.
pub const MAX_ENVELOPE_BYTES: u64 = 1 << 20;

const ED25519_KEY_ID_PREFIX: &str = "ed25519:";
const ML_DSA_65_KEY_ID_PREFIX: &str = "ml-dsa-65:";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct EnvelopeJson {
    payload: String,
    payload_type: String,
    signatures: Vec<SignatureJson>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SignatureJson {
    keyid: String,
    sig: String,
}

/// The pre-authentication encoding that DSSE signs. Binding the payload
/// type into the signed bytes stops a signature over one kind of document
/// being reused for another.
pub fn pre_authentication_encoding(payload_type: &str, payload: &[u8]) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(payload_type.len() + payload.len() + 32);
    encoded.extend_from_slice(b"DSSEv1 ");
    encoded.extend_from_slice(payload_type.len().to_string().as_bytes());
    encoded.push(b' ');
    encoded.extend_from_slice(payload_type.as_bytes());
    encoded.push(b' ');
    encoded.extend_from_slice(payload.len().to_string().as_bytes());
    encoded.push(b' ');
    encoded.extend_from_slice(payload);
    encoded
}

pub fn sign_envelope(
    payload_type: &str,
    payload: &[u8],
    signer: &SignerKeyPair,
) -> Result<Vec<u8>, SignError> {
    let message = pre_authentication_encoding(payload_type, payload);
    let public_keys = signer.public_keys()?;
    let envelope = EnvelopeJson {
        payload: BASE64.encode(payload),
        payload_type: payload_type.to_string(),
        signatures: vec![
            SignatureJson {
                keyid: public_keys.ed25519_key_id(),
                sig: BASE64.encode(signer.sign_ed25519(&message)),
            },
            SignatureJson {
                keyid: public_keys.ml_dsa_65_key_id(),
                sig: BASE64.encode(signer.sign_ml_dsa_65(&message)?),
            },
        ],
    };
    serde_json::to_vec_pretty(&envelope).map_err(SignError::Serialize)
}

/// A payload whose envelope carried a valid Ed25519 and a valid ML-DSA-65
/// signature from one trusted signer, over the expected payload type.
#[derive(Debug)]
pub struct VerifiedPayload<'anchors> {
    pub signer: &'anchors TrustAnchor,
    pub payload: Vec<u8>,
}

pub fn verify_envelope<'anchors>(
    envelope_bytes: &[u8],
    expected_payload_type: &'static str,
    anchors: &'anchors TrustAnchors,
) -> Result<VerifiedPayload<'anchors>, VerifyError> {
    if envelope_bytes.len() as u64 > MAX_ENVELOPE_BYTES {
        return Err(VerifyError::EnvelopeTooLarge {
            bytes: envelope_bytes.len() as u64,
            limit: MAX_ENVELOPE_BYTES,
        });
    }
    let envelope: EnvelopeJson =
        serde_json::from_slice(envelope_bytes).map_err(VerifyError::MalformedEnvelope)?;

    if envelope.payload_type != expected_payload_type {
        return Err(VerifyError::UnsupportedPayloadType {
            found: envelope.payload_type,
            expected: expected_payload_type,
        });
    }
    let payload = decode_base64(&envelope.payload, "payload")?;

    let [first, second] = envelope.signatures.as_slice() else {
        return Err(VerifyError::WrongSignatureCount(envelope.signatures.len()));
    };
    let (ed25519_signature, ml_dsa_65_signature) = match (
        first.keyid.starts_with(ED25519_KEY_ID_PREFIX),
        second.keyid.starts_with(ED25519_KEY_ID_PREFIX),
    ) {
        (true, false) => (first, second),
        (false, true) => (second, first),
        _ => return Err(VerifyError::SignatureAlgorithmsMissing),
    };
    if !ml_dsa_65_signature
        .keyid
        .starts_with(ML_DSA_65_KEY_ID_PREFIX)
    {
        return Err(VerifyError::SignatureAlgorithmsMissing);
    }

    let signer = anchors
        .find_by_key_ids(&ed25519_signature.keyid, &ml_dsa_65_signature.keyid)
        .ok_or(VerifyError::UnknownSigner)?;

    let message = pre_authentication_encoding(&envelope.payload_type, &payload);
    let ed25519_bytes = decode_base64(&ed25519_signature.sig, "signatures[].sig")?;
    if !signer.keys().verify_ed25519(&message, &ed25519_bytes) {
        return Err(VerifyError::BadEd25519Signature {
            signer: signer.name().to_string(),
        });
    }
    let ml_dsa_65_bytes = decode_base64(&ml_dsa_65_signature.sig, "signatures[].sig")?;
    if !signer.keys().verify_ml_dsa_65(&message, &ml_dsa_65_bytes) {
        return Err(VerifyError::BadMlDsaSignature {
            signer: signer.name().to_string(),
        });
    }

    Ok(VerifiedPayload { signer, payload })
}

fn decode_base64(text: &str, field: &'static str) -> Result<Vec<u8>, VerifyError> {
    BASE64
        .decode(text)
        .map_err(|_| VerifyError::InvalidBase64 { field })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keys::TrustAnchor;
    use crate::manifest::BundleKind;

    const PAYLOAD_TYPE: &str = "application/vnd.antinet.test";

    fn anchors_for(key_pairs: &[(&str, &SignerKeyPair)]) -> TrustAnchors {
        let anchors = key_pairs
            .iter()
            .map(|(name, key_pair)| {
                TrustAnchor::new(*name, key_pair.public_keys().unwrap(), [BundleKind::Base])
                    .unwrap()
            })
            .collect();
        TrustAnchors::new(anchors).unwrap()
    }

    fn envelope_value(envelope: &[u8]) -> serde_json::Value {
        serde_json::from_slice(envelope).unwrap()
    }

    #[test]
    fn pae_matches_the_dsse_specification_vector() {
        let encoded = pre_authentication_encoding("http://example.com/HelloWorld", b"hello world");
        assert_eq!(
            encoded,
            b"DSSEv1 29 http://example.com/HelloWorld 11 hello world"
        );
    }

    #[test]
    fn signed_envelope_verifies_and_names_the_signer() {
        let vendor = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let envelope = sign_envelope(PAYLOAD_TYPE, b"payload", &vendor).unwrap();

        let verified = verify_envelope(&envelope, PAYLOAD_TYPE, &anchors).unwrap();
        assert_eq!(verified.signer.name(), "vendor");
        assert_eq!(verified.payload, b"payload");
    }

    #[test]
    fn changed_payload_fails_verification() {
        let vendor = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let mut value = envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &vendor).unwrap());
        value["payload"] = BASE64.encode(b"payloaD").into();

        let result = verify_envelope(&serde_json::to_vec(&value).unwrap(), PAYLOAD_TYPE, &anchors);
        assert!(matches!(
            result,
            Err(VerifyError::BadEd25519Signature { .. })
        ));
    }

    #[test]
    fn changed_payload_type_is_refused() {
        let vendor = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let envelope = sign_envelope("application/other", b"payload", &vendor).unwrap();

        let result = verify_envelope(&envelope, PAYLOAD_TYPE, &anchors);
        assert!(matches!(
            result,
            Err(VerifyError::UnsupportedPayloadType { .. })
        ));
    }

    #[test]
    fn one_algorithm_alone_is_not_enough() {
        let vendor = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let mut value = envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &vendor).unwrap());
        value["signatures"].as_array_mut().unwrap().pop();

        let result = verify_envelope(&serde_json::to_vec(&value).unwrap(), PAYLOAD_TYPE, &anchors);
        assert!(matches!(result, Err(VerifyError::WrongSignatureCount(1))));
    }

    #[test]
    fn broken_ml_dsa_signature_fails_even_with_valid_ed25519() {
        let vendor = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let mut value = envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &vendor).unwrap());
        let mut ml_dsa_signature = BASE64
            .decode(value["signatures"][1]["sig"].as_str().unwrap())
            .unwrap();
        ml_dsa_signature[10] ^= 0x01;
        value["signatures"][1]["sig"] = BASE64.encode(ml_dsa_signature).into();

        let result = verify_envelope(&serde_json::to_vec(&value).unwrap(), PAYLOAD_TYPE, &anchors);
        assert!(matches!(result, Err(VerifyError::BadMlDsaSignature { .. })));
    }

    #[test]
    fn signatures_from_two_different_signers_are_refused() {
        let vendor = SignerKeyPair::generate().unwrap();
        let other = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor), ("other", &other)]);
        let mut mixed = envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &vendor).unwrap());
        let other_value = envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &other).unwrap());
        mixed["signatures"][1] = other_value["signatures"][1].clone();

        let result = verify_envelope(&serde_json::to_vec(&mixed).unwrap(), PAYLOAD_TYPE, &anchors);
        assert!(matches!(result, Err(VerifyError::UnknownSigner)));
    }

    #[test]
    fn untrusted_signer_is_refused() {
        let vendor = SignerKeyPair::generate().unwrap();
        let stranger = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let envelope = sign_envelope(PAYLOAD_TYPE, b"payload", &stranger).unwrap();

        let result = verify_envelope(&envelope, PAYLOAD_TYPE, &anchors);
        assert!(matches!(result, Err(VerifyError::UnknownSigner)));
    }

    #[test]
    fn forged_key_id_does_not_bypass_verification() {
        let vendor = SignerKeyPair::generate().unwrap();
        let stranger = SignerKeyPair::generate().unwrap();
        let anchors = anchors_for(&[("vendor", &vendor)]);
        let mut value =
            envelope_value(&sign_envelope(PAYLOAD_TYPE, b"payload", &stranger).unwrap());
        let vendor_keys = vendor.public_keys().unwrap();
        value["signatures"][0]["keyid"] = vendor_keys.ed25519_key_id().into();
        value["signatures"][1]["keyid"] = vendor_keys.ml_dsa_65_key_id().into();

        let result = verify_envelope(&serde_json::to_vec(&value).unwrap(), PAYLOAD_TYPE, &anchors);
        assert!(matches!(
            result,
            Err(VerifyError::BadEd25519Signature { .. })
        ));
    }
}
