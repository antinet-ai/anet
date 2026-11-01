pub mod bundle;
pub mod digest;
pub mod envelope;
pub mod errors;
pub mod keys;
pub mod manifest;
pub mod sign;
pub mod store;

pub use bundle::VerifiedBundle;
pub use digest::Sha256Digest;
pub use keys::{SignerKeyPair, SignerPublicKeys, TrustAnchor, TrustAnchors};
pub use manifest::{BundleKind, Manifest, ModelRole};
pub use store::ModelStore;

/// Name of the signed envelope file inside every bundle directory.
pub const ENVELOPE_FILE_NAME: &str = "bundle.dsse.json";
