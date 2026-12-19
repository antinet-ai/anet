use crate::digest::{Sha256Digest, encode_hex};
use crate::errors::KeyError;
use crate::manifest::{BundleKind, ModelRole};
use aws_lc_rs::signature::{
    ED25519, ED25519_PUBLIC_KEY_LEN, Ed25519KeyPair, KeyPair, ML_DSA_65, ML_DSA_65_SIGNING,
    ParsedPublicKey, PqdsaKeyPair,
};
use aws_lc_rs::{aead, hkdf, hmac};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use zeroize::Zeroizing;

const KEY_FILE_FORMAT_VERSION: u32 = 1;

pub const SITE_KEY_BYTES: usize = 32;
/// Fixed for the life of the record format (specs/0009); the pseudonym of
/// an operator must stay the same across releases.
const SITE_KEY_SALT: &[u8] = b"anet records v1";
const PSEUDONYM_INFO: &[u8] = b"operator pseudonym";

/// The 32-byte secret the vendor's product gives the engine at start, from
/// which the records' and the access layer's keys are derived (specs/0009
/// REC-3 and REC-8, specs/0014 ACC-6 and ACC-21). It lives in memory only;
/// the one time it is written is when `anet setup` creates a site's key
/// file (specs/0049).
#[derive(Clone)]
pub struct SiteKey(Zeroizing<[u8; SITE_KEY_BYTES]>);

impl SiteKey {
    pub fn from_bytes(bytes: [u8; SITE_KEY_BYTES]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// A new site key from the operating system's random source.
    pub fn generate() -> Result<Self, KeyError> {
        let mut bytes = Zeroizing::new([0u8; SITE_KEY_BYTES]);
        aws_lc_rs::rand::fill(bytes.as_mut()).map_err(|_| KeyError::Random)?;
        Ok(Self(bytes))
    }

    /// The key as the 64 lowercase hex characters of a site key file. The
    /// text is built in one buffer of its final size, so no copy of the
    /// key is left behind in memory that is not wiped.
    pub fn to_hex(&self) -> Zeroizing<String> {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut text = Zeroizing::new(String::with_capacity(SITE_KEY_BYTES * 2));
        for byte in self.0.iter() {
            text.push(char::from(DIGITS[usize::from(byte >> 4)]));
            text.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
        }
        text
    }

    fn pseudo_random_key(&self) -> hkdf::Prk {
        hkdf::Salt::new(hkdf::HKDF_SHA256, SITE_KEY_SALT).extract(self.0.as_ref())
    }

    /// An HMAC-SHA-256 key for one purpose, named by `info`.
    pub fn derive_hmac_key(&self, info: &[u8]) -> Result<hmac::Key, KeyError> {
        let pseudo_random_key = self.pseudo_random_key();
        let info = [info];
        let material = pseudo_random_key
            .expand(&info, hkdf::HKDF_SHA256.hmac_algorithm())
            .map_err(|_| KeyError::Derivation)?;
        Ok(hmac::Key::from(material))
    }

    /// An AES-256-GCM key for one purpose, named by `info`.
    pub fn derive_aead_key(&self, info: &[u8]) -> Result<aead::LessSafeKey, KeyError> {
        let pseudo_random_key = self.pseudo_random_key();
        let info = [info];
        let material = pseudo_random_key
            .expand(&info, &aead::AES_256_GCM)
            .map_err(|_| KeyError::Derivation)?;
        Ok(aead::LessSafeKey::new(aead::UnboundKey::from(material)))
    }

    /// 32 bytes of key material for one purpose, named by `info`.
    pub fn derive_bytes(&self, info: &[u8]) -> Result<Zeroizing<[u8; SITE_KEY_BYTES]>, KeyError> {
        let pseudo_random_key = self.pseudo_random_key();
        let info = [info];
        let material = pseudo_random_key
            .expand(&info, hkdf::HKDF_SHA256)
            .map_err(|_| KeyError::Derivation)?;
        let mut bytes = Zeroizing::new([0u8; SITE_KEY_BYTES]);
        material
            .fill(bytes.as_mut())
            .map_err(|_| KeyError::Derivation)?;
        Ok(bytes)
    }

    /// The pseudonym of an identifier under this site's key: HMAC-SHA-256
    /// as 64 hex characters, the same for the same identifier within a
    /// site and reversible by no one without the key.
    pub fn pseudonym(&self, identifier: &str) -> Result<String, KeyError> {
        let tag = hmac::sign(
            &self.derive_hmac_key(PSEUDONYM_INFO)?,
            identifier.as_bytes(),
        );
        Ok(encode_hex(tag.as_ref()))
    }
}

impl fmt::Debug for SiteKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SiteKey(..)")
    }
}

/// The two public keys of one signer. Every bundle must carry a valid
/// signature from both, so breaking either algorithm alone is not enough to
/// forge a bundle.
#[derive(Clone)]
pub struct SignerPublicKeys {
    ed25519_bytes: Vec<u8>,
    ml_dsa_65_bytes: Vec<u8>,
    ed25519: ParsedPublicKey,
    ml_dsa_65: ParsedPublicKey,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PublicKeyFile {
    format_version: u32,
    ed25519: String,
    ml_dsa_65: String,
}

impl SignerPublicKeys {
    pub fn from_raw(ed25519: &[u8], ml_dsa_65: &[u8]) -> Result<Self, KeyError> {
        if ed25519.len() != ED25519_PUBLIC_KEY_LEN {
            return Err(KeyError::WrongPublicKeyLength {
                algorithm: "Ed25519",
                expected: ED25519_PUBLIC_KEY_LEN,
                found: ed25519.len(),
            });
        }
        let ml_dsa_65_len = ML_DSA_65_SIGNING.public_key_len();
        if ml_dsa_65.len() != ml_dsa_65_len {
            return Err(KeyError::WrongPublicKeyLength {
                algorithm: "ML-DSA-65",
                expected: ml_dsa_65_len,
                found: ml_dsa_65.len(),
            });
        }
        let parsed_ed25519 =
            ParsedPublicKey::new(&ED25519, ed25519).map_err(|_| KeyError::InvalidPublicKey {
                algorithm: "Ed25519",
            })?;
        let parsed_ml_dsa_65 = ParsedPublicKey::new(&ML_DSA_65, ml_dsa_65).map_err(|_| {
            KeyError::InvalidPublicKey {
                algorithm: "ML-DSA-65",
            }
        })?;
        Ok(Self {
            ed25519_bytes: ed25519.to_vec(),
            ml_dsa_65_bytes: ml_dsa_65.to_vec(),
            ed25519: parsed_ed25519,
            ml_dsa_65: parsed_ml_dsa_65,
        })
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self, KeyError> {
        let file: PublicKeyFile =
            serde_json::from_slice(bytes).map_err(KeyError::MalformedKeyFile)?;
        if file.format_version != KEY_FILE_FORMAT_VERSION {
            return Err(KeyError::UnsupportedKeyFileVersion(file.format_version));
        }
        let ed25519 = decode_key_field(&file.ed25519, "ed25519")?;
        let ml_dsa_65 = decode_key_field(&file.ml_dsa_65, "ml_dsa_65")?;
        Self::from_raw(&ed25519, &ml_dsa_65)
    }

    pub fn to_json(&self) -> Result<Vec<u8>, KeyError> {
        let file = PublicKeyFile {
            format_version: KEY_FILE_FORMAT_VERSION,
            ed25519: BASE64.encode(&self.ed25519_bytes),
            ml_dsa_65: BASE64.encode(&self.ml_dsa_65_bytes),
        };
        serde_json::to_vec_pretty(&file).map_err(KeyError::MalformedKeyFile)
    }

    /// Key ids only narrow which trusted key to try; they are never treated
    /// as proof of who signed.
    pub(crate) fn ed25519_bytes(&self) -> &[u8] {
        &self.ed25519_bytes
    }

    pub fn ed25519_key_id(&self) -> String {
        format!("ed25519:{}", Sha256Digest::of_bytes(&self.ed25519_bytes))
    }

    pub fn ml_dsa_65_key_id(&self) -> String {
        format!(
            "ml-dsa-65:{}",
            Sha256Digest::of_bytes(&self.ml_dsa_65_bytes)
        )
    }

    pub fn key_ids(&self) -> SignerKeyIds {
        SignerKeyIds {
            ed25519: self.ed25519_key_id(),
            ml_dsa_65: self.ml_dsa_65_key_id(),
        }
    }

    pub(crate) fn verify_ed25519(&self, message: &[u8], signature: &[u8]) -> bool {
        self.ed25519.verify_sig(message, signature).is_ok()
    }

    pub(crate) fn verify_ml_dsa_65(&self, message: &[u8], signature: &[u8]) -> bool {
        self.ml_dsa_65.verify_sig(message, signature).is_ok()
    }
}

impl fmt::Debug for SignerPublicKeys {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignerPublicKeys")
            .field("ed25519", &self.ed25519_key_id())
            .field("ml_dsa_65", &self.ml_dsa_65_key_id())
            .finish()
    }
}

/// Identifies a signer by its public keys rather than by its anchor name, so
/// renaming an anchor in a later product release cannot reset the version
/// history the store keeps for that signer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignerKeyIds {
    pub ed25519: String,
    pub ml_dsa_65: String,
}

fn decode_key_field(text: &str, field: &'static str) -> Result<Vec<u8>, KeyError> {
    BASE64
        .decode(text)
        .map_err(|_| KeyError::InvalidBase64 { field })
}

/// The roles a signer may sign (specs/0032, VMT-1): exact role names,
/// prefixes written `prefix-*`, or `*` for every role, which must be stated
/// on its own so that no anchor trusts every role by omission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolePatterns(RolePatternSet);

#[derive(Debug, Clone, PartialEq, Eq)]
enum RolePatternSet {
    Every,
    Listed {
        exact: BTreeSet<ModelRole>,
        prefixes: BTreeSet<String>,
    },
}

impl RolePatterns {
    pub fn every_role() -> Self {
        Self(RolePatternSet::Every)
    }

    /// Exactly these roles, as the site anchor carries its two.
    pub fn exactly(roles: impl IntoIterator<Item = ModelRole>) -> Result<Self, KeyError> {
        let exact: BTreeSet<ModelRole> = roles.into_iter().collect();
        if exact.is_empty() {
            return Err(KeyError::InvalidRolePatterns(
                "at least one role is needed".to_string(),
            ));
        }
        Ok(Self(RolePatternSet::Listed {
            exact,
            prefixes: BTreeSet::new(),
        }))
    }

    /// Parses a comma-separated list such as `detector-*,explanation`.
    pub fn parse(text: &str) -> Result<Self, KeyError> {
        let invalid = |reason: String| Err(KeyError::InvalidRolePatterns(reason));
        if text == "*" {
            return Ok(Self::every_role());
        }
        let mut exact = BTreeSet::new();
        let mut prefixes = BTreeSet::new();
        for pattern in text.split(',') {
            if pattern == "*" {
                return invalid("`*` must be the only pattern".to_string());
            }
            if let Some(prefix) = pattern.strip_suffix("-*") {
                if ModelRole::new(prefix).is_err() {
                    return invalid(format!("{pattern:?} is not a role prefix followed by -*"));
                }
                prefixes.insert(format!("{prefix}-"));
            } else {
                match ModelRole::new(pattern) {
                    Ok(role) => {
                        exact.insert(role);
                    }
                    Err(_) => {
                        return invalid(format!(
                            "{pattern:?} is neither a role, a prefix ending in -* nor *"
                        ));
                    }
                }
            }
        }
        Ok(Self(RolePatternSet::Listed { exact, prefixes }))
    }

    pub fn allows(&self, role: &ModelRole) -> bool {
        match &self.0 {
            RolePatternSet::Every => true,
            RolePatternSet::Listed { exact, prefixes } => {
                exact.contains(role)
                    || prefixes
                        .iter()
                        .any(|prefix| role.as_str().starts_with(prefix.as_str()))
            }
        }
    }
}

impl fmt::Display for RolePatterns {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            RolePatternSet::Every => formatter.write_str("*"),
            RolePatternSet::Listed { exact, prefixes } => {
                let patterns: Vec<String> = exact
                    .iter()
                    .map(ToString::to_string)
                    .chain(prefixes.iter().map(|prefix| format!("{prefix}*")))
                    .collect();
                formatter.write_str(&patterns.join(","))
            }
        }
    }
}

/// A signer the engine trusts, and the bundle kinds and roles it may sign.
/// The embedding product builds these from keys compiled into its own
/// signed binary, so nothing written on site can add a trusted signer.
#[derive(Debug)]
pub struct TrustAnchor {
    name: String,
    keys: SignerPublicKeys,
    may_sign: BTreeSet<BundleKind>,
    roles: RolePatterns,
}

impl TrustAnchor {
    pub fn new(
        name: impl Into<String>,
        keys: SignerPublicKeys,
        may_sign: impl IntoIterator<Item = BundleKind>,
        roles: RolePatterns,
    ) -> Result<Self, KeyError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(KeyError::EmptySignerName);
        }
        let may_sign: BTreeSet<BundleKind> = may_sign.into_iter().collect();
        if may_sign.is_empty() {
            return Err(KeyError::SignerMaySignNothing(name));
        }
        Ok(Self {
            name,
            keys,
            may_sign,
            roles,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn keys(&self) -> &SignerPublicKeys {
        &self.keys
    }

    pub fn may_sign(&self, kind: BundleKind) -> bool {
        self.may_sign.contains(&kind)
    }

    pub fn may_sign_role(&self, role: &ModelRole) -> bool {
        self.roles.allows(role)
    }

    pub fn roles(&self) -> &RolePatterns {
        &self.roles
    }
}

#[derive(Debug)]
pub struct TrustAnchors {
    anchors: Vec<TrustAnchor>,
}

impl TrustAnchors {
    pub fn new(anchors: Vec<TrustAnchor>) -> Result<Self, KeyError> {
        if anchors.is_empty() {
            return Err(KeyError::NoTrustAnchors);
        }
        let mut names = BTreeSet::new();
        let mut key_ids = BTreeSet::new();
        for anchor in &anchors {
            if !names.insert(anchor.name.as_str()) {
                return Err(KeyError::DuplicateSignerName(anchor.name.clone()));
            }
            for key_id in [anchor.keys.ed25519_key_id(), anchor.keys.ml_dsa_65_key_id()] {
                if !key_ids.insert(key_id.clone()) {
                    return Err(KeyError::DuplicateSignerKey(key_id));
                }
            }
        }
        Ok(Self { anchors })
    }

    /// Key ids are unique across anchors (checked in `new`), so at most one
    /// anchor can match.
    pub(crate) fn find_by_key_ids(
        &self,
        ed25519_key_id: &str,
        ml_dsa_65_key_id: &str,
    ) -> Option<&TrustAnchor> {
        self.anchors.iter().find(|anchor| {
            anchor.keys.ed25519_key_id() == ed25519_key_id
                && anchor.keys.ml_dsa_65_key_id() == ml_dsa_65_key_id
        })
    }
}

/// The private half of a signer. Only the release build machine (vendor
/// keys) or the site training job (site keys) ever holds one.
pub struct SignerKeyPair {
    ed25519: Ed25519KeyPair,
    ml_dsa_65: PqdsaKeyPair,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SecretKeyFile {
    format_version: u32,
    ed25519_pkcs8: String,
    ml_dsa_65_pkcs8: String,
}

impl SignerKeyPair {
    pub fn generate() -> Result<Self, KeyError> {
        let ed25519 = Ed25519KeyPair::generate().map_err(|_| KeyError::KeyGeneration {
            algorithm: "Ed25519",
        })?;
        let ml_dsa_65 =
            PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).map_err(|_| KeyError::KeyGeneration {
                algorithm: "ML-DSA-65",
            })?;
        Ok(Self { ed25519, ml_dsa_65 })
    }

    pub fn from_secret_json(bytes: &[u8]) -> Result<Self, KeyError> {
        let file: SecretKeyFile =
            serde_json::from_slice(bytes).map_err(KeyError::MalformedKeyFile)?;
        if file.format_version != KEY_FILE_FORMAT_VERSION {
            return Err(KeyError::UnsupportedKeyFileVersion(file.format_version));
        }
        let ed25519_pkcs8 = decode_key_field(&file.ed25519_pkcs8, "ed25519_pkcs8")?;
        let ml_dsa_65_pkcs8 = decode_key_field(&file.ml_dsa_65_pkcs8, "ml_dsa_65_pkcs8")?;
        let ed25519 = Ed25519KeyPair::from_pkcs8(&ed25519_pkcs8).map_err(|_| {
            KeyError::InvalidPrivateKey {
                algorithm: "Ed25519",
            }
        })?;
        let ml_dsa_65 =
            PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, &ml_dsa_65_pkcs8).map_err(|_| {
                KeyError::InvalidPrivateKey {
                    algorithm: "ML-DSA-65",
                }
            })?;
        Ok(Self { ed25519, ml_dsa_65 })
    }

    pub fn to_secret_json(&self) -> Result<Vec<u8>, KeyError> {
        let ed25519_pkcs8 = self.ed25519.to_pkcs8().map_err(|_| KeyError::KeyExport {
            algorithm: "Ed25519",
        })?;
        let ml_dsa_65_pkcs8 = self
            .ml_dsa_65
            .to_pkcs8v1()
            .map_err(|_| KeyError::KeyExport {
                algorithm: "ML-DSA-65",
            })?;
        let file = SecretKeyFile {
            format_version: KEY_FILE_FORMAT_VERSION,
            ed25519_pkcs8: BASE64.encode(ed25519_pkcs8.as_ref()),
            ml_dsa_65_pkcs8: BASE64.encode(ml_dsa_65_pkcs8.as_ref()),
        };
        serde_json::to_vec_pretty(&file).map_err(KeyError::MalformedKeyFile)
    }

    pub fn public_keys(&self) -> Result<SignerPublicKeys, KeyError> {
        SignerPublicKeys::from_raw(
            self.ed25519.public_key().as_ref(),
            self.ml_dsa_65.public_key().as_ref(),
        )
    }

    pub(crate) fn ed25519_public_key(&self) -> &[u8] {
        self.ed25519.public_key().as_ref()
    }

    /// A signer whose Ed25519 half comes from a fixed seed, for test fixtures only.
    #[cfg(test)]
    pub(crate) fn from_ed25519_seed_for_tests(seed: &[u8; 32]) -> Self {
        Self {
            ed25519: Ed25519KeyPair::from_seed_unchecked(seed).expect("a 32-byte seed"),
            ml_dsa_65: PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).expect("ML-DSA-65 key"),
        }
    }

    pub(crate) fn sign_ed25519(&self, message: &[u8]) -> Vec<u8> {
        self.ed25519.sign(message).as_ref().to_vec()
    }

    pub(crate) fn sign_ml_dsa_65(&self, message: &[u8]) -> Result<Vec<u8>, KeyError> {
        let mut signature = vec![0u8; ML_DSA_65_SIGNING.signature_len()];
        let signature_len =
            self.ml_dsa_65
                .sign(message, &mut signature)
                .map_err(|_| KeyError::Signing {
                    algorithm: "ML-DSA-65",
                })?;
        signature.truncate(signature_len);
        Ok(signature)
    }
}

impl fmt::Debug for SignerKeyPair {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SignerKeyPair(<secret>)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_generated_site_key_is_new_each_time_and_written_as_lowercase_hex() {
        let first = SiteKey::generate().unwrap();
        let second = SiteKey::generate().unwrap();
        assert_ne!(*first.to_hex(), *second.to_hex());
        let mut bytes = [0u8; SITE_KEY_BYTES];
        bytes[0] = 0xab;
        bytes[SITE_KEY_BYTES - 1] = 0x0f;
        let text = SiteKey::from_bytes(bytes).to_hex();
        assert_eq!(text.len(), SITE_KEY_BYTES * 2);
        assert!(text.starts_with("ab00"));
        assert!(text.ends_with("000f"));
        assert_eq!(*text, encode_hex(&bytes));
    }

    #[test]
    fn secret_and_public_key_files_round_trip() {
        let key_pair = SignerKeyPair::generate().unwrap();
        let public_keys = key_pair.public_keys().unwrap();

        let restored =
            SignerKeyPair::from_secret_json(&key_pair.to_secret_json().unwrap()).unwrap();
        let restored_public = restored.public_keys().unwrap();
        assert_eq!(
            restored_public.ed25519_key_id(),
            public_keys.ed25519_key_id()
        );
        assert_eq!(
            restored_public.ml_dsa_65_key_id(),
            public_keys.ml_dsa_65_key_id()
        );

        let reread = SignerPublicKeys::from_json(&public_keys.to_json().unwrap()).unwrap();
        assert_eq!(reread.ml_dsa_65_key_id(), public_keys.ml_dsa_65_key_id());
    }

    #[test]
    fn wrong_length_public_keys_are_rejected() {
        let result = SignerPublicKeys::from_raw(&[0u8; 31], &[0u8; 1952]);
        assert!(matches!(result, Err(KeyError::WrongPublicKeyLength { .. })));
    }

    #[test]
    fn duplicate_signers_are_rejected() {
        let key_pair = SignerKeyPair::generate().unwrap();
        let first = TrustAnchor::new(
            "vendor",
            key_pair.public_keys().unwrap(),
            [BundleKind::Base],
            RolePatterns::every_role(),
        )
        .unwrap();
        let second = TrustAnchor::new(
            "vendor-copy",
            key_pair.public_keys().unwrap(),
            [BundleKind::Base],
            RolePatterns::every_role(),
        )
        .unwrap();
        assert!(matches!(
            TrustAnchors::new(vec![first, second]),
            Err(KeyError::DuplicateSignerKey(_))
        ));
    }

    #[test]
    fn signer_must_be_allowed_some_kind() {
        let key_pair = SignerKeyPair::generate().unwrap();
        let result = TrustAnchor::new(
            "vendor",
            key_pair.public_keys().unwrap(),
            [],
            RolePatterns::every_role(),
        );
        assert!(matches!(result, Err(KeyError::SignerMaySignNothing(_))));
    }

    #[test]
    fn role_patterns_allow_only_what_they_name() {
        let role = |name: &str| ModelRole::new(name).unwrap();
        let detector = RolePatterns::parse("detector-*,explanation").unwrap();
        assert!(detector.allows(&role("detector-6047042")));
        assert!(detector.allows(&role("explanation")));
        assert!(!detector.allows(&role("embedding")));
        assert!(!detector.allows(&role("detector")));
        assert!(!detector.allows(&role("detectors")));
        assert_eq!(detector.to_string(), "explanation,detector-*");
        let every = RolePatterns::parse("*").unwrap();
        assert!(every.allows(&role("inference-runtime")));
        let site =
            RolePatterns::exactly([ModelRole::explanation(), ModelRole::embedding()]).unwrap();
        assert!(site.allows(&role("embedding")));
        assert!(!site.allows(&role("detector-1")));
        for malformed in [
            "",
            "*,detector-*",
            "detector-",
            "Detector-*",
            "-*",
            "detector--*",
            "a,,b",
        ] {
            assert!(
                matches!(
                    RolePatterns::parse(malformed),
                    Err(KeyError::InvalidRolePatterns(_))
                ),
                "{malformed:?} was accepted"
            );
        }
        assert!(RolePatterns::exactly([]).is_err());
    }
}
