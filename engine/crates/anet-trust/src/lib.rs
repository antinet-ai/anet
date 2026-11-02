pub mod bundle;
pub mod digest;
pub mod envelope;
pub mod errors;
pub mod keys;
pub mod manifest;
pub mod sign;
pub mod store;
#[cfg(any(windows, test))]
mod windows_acl;
#[cfg(windows)]
pub mod windows_security;

pub use bundle::VerifiedBundle;
pub use digest::Sha256Digest;
pub use keys::{SignerKeyPair, SignerPublicKeys, TrustAnchor, TrustAnchors};
pub use manifest::{BundleKind, Manifest, ModelRole};
pub use store::ModelStore;

pub const ENVELOPE_FILE_NAME: &str = "bundle.dsse.json";

/// Tracing target for security events (imports, verifications, refusals and
/// model loads), so a subscriber can route them to the security log apart
/// from ordinary diagnostics.
pub const SECURITY_LOG_TARGET: &str = "anet::security";
