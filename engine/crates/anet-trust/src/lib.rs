pub mod access;
pub mod bundle;
pub mod digest;
pub mod envelope;
pub mod errors;
pub mod keys;
pub mod manifest;
pub mod micro_model;
pub mod platform;
pub mod protected_file;
pub mod security_log;
pub mod sign;
pub mod store;
pub mod typed;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod verified_chunks;
#[cfg(any(windows, test))]
mod windows_acl;
#[cfg(windows)]
pub mod windows_security;

pub use access::{
    AccessConfig, AccessControl, AccessLevel, Action, ApprovedProgram, Binding, CachePrecision,
    CachePrecisionSetting, Clock, ConnectedProgram, Connection, ConnectionSource, ConnectionUse,
    ConnectionUsers, EditorAddress, LoggedChange, ModelLimits, Password, PeerAccount, PeerIdentity,
    Permit, PrincipalKind, ProgramPurpose, ProgramTool, Resource, Role, SamplingValue,
    SamplingValues, ServeDevice, ServePriority, ServeSettings, Session, SessionId, Settings,
    SiteProfile, SystemClock, TaskDevice, TaskSettings, client_authority_digest, role_words,
    roles_named,
};
pub use bundle::{VerifiedBundle, VerifiedDrafter};
pub use digest::{Sha256Digest, Sha256Stream};
pub use keys::{RolePatterns, SignerKeyPair, SignerPublicKeys, SiteKey, TrustAnchor, TrustAnchors};
pub use manifest::{BundleKind, FileEntry, MAX_MODEL_PARTS, Manifest, ModelRole};
pub use security_log::{
    InitialKey, SecurityEvent, SecurityEventKind, SecurityLog, SecurityLogConfig,
};
pub use store::{
    BundleSummary, CheckedManifest, DRAFTER_FILE_NAME, MODEL_FILES_ARE_SEALED_COPIES, ModelStore,
    PROJECTOR_FILE_NAME,
};
pub use typed::{
    TypedBundleError, TypedModelEntry, TypedRuntimeCuda, TypedRuntimeEntry, check_typed_bundle,
    check_typed_manifest, check_typed_runtime_bundle,
};
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use verified_chunks::{
    ChunkReadError, VERIFIED_CHUNK_BYTES, VerifiedChunkReader, VerifiedChunks,
};

pub const ENVELOPE_FILE_NAME: &str = "bundle.dsse.json";

/// DSSE payload type of a release bill of materials (specs/0006), the
/// CycloneDX media type with its version, so a signature over an SBOM can
/// never be replayed as a bundle manifest or the other way round.
pub const SBOM_PAYLOAD_TYPE: &str = "application/vnd.cyclonedx+json; version=1.7";

/// Tracing target on which every security event is repeated once its
/// record is durable in the security log (specs/0003, LOG-13), so ordinary
/// diagnostics can show them apart from everything else.
pub const SECURITY_LOG_TARGET: &str = "anet::security";
