use crate::digest::Sha256Digest;
use crate::manifest::{BundleKind, ModelRole};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum DigestError {
    #[error("Expected a SHA-256 digest as 64 lowercase hex characters, got {0:?}")]
    InvalidHex(String),
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("Manifest is not valid JSON in the expected shape: {0}")]
    Malformed(#[source] serde_json::Error),
    #[error("Manifest format version {0} is not supported")]
    UnsupportedFormatVersion(u32),
    #[error("Manifest version must be at least 1")]
    VersionZero,
    #[error("Adapter manifest does not name the base bundle it was trained on")]
    AdapterWithoutBase,
    #[error("Base manifest must not name a base bundle")]
    BaseWithBaseBundle,
    #[error("Manifest lists no files")]
    NoFiles,
    #[error("Bundle file name {name:?} is not allowed: {reason}")]
    InvalidFileName { name: String, reason: String },
    #[error("Bundle file {0:?} is listed twice")]
    DuplicateFileName(String),
    #[error(
        "Bundle files {first:?} and {second:?} differ only by case, so they would be the same file on macOS and Windows"
    )]
    FileNamesDifferOnlyByCase { first: String, second: String },
    #[error("Entry file {0:?} is not listed in the manifest")]
    EntryNotListed(String),
    #[error("A split model lists {found} parts; it needs at least 2 and at most {limit}")]
    PartCount { found: usize, limit: usize },
    #[error("A split model's first part must be its entry file {entry:?}, not {first:?}")]
    FirstPartIsNotEntry { entry: String, first: String },
    #[error("Model part {0:?} is not listed in the manifest")]
    PartNotListed(String),
    #[error("Model part {0:?} is listed twice")]
    DuplicatePart(String),
    #[error("{0:?} names the projector or drafter file and cannot be a model part")]
    PartIsAnAddedFile(String),
    #[error(
        "Role {0:?} is not a name of 1 to 64 lower-case letters, digits and hyphens without a hyphen at either end or two in a row"
    )]
    InvalidRole(String),
}

#[derive(Debug, thiserror::Error)]
pub enum KeyError {
    #[error("{algorithm} public key must be {expected} bytes, got {found}")]
    WrongPublicKeyLength {
        algorithm: &'static str,
        expected: usize,
        found: usize,
    },
    #[error("{algorithm} public key is not a valid key")]
    InvalidPublicKey { algorithm: &'static str },
    #[error("Key file is not valid JSON in the expected shape: {0}")]
    MalformedKeyFile(#[source] serde_json::Error),
    #[error("Key file format version {0} is not supported")]
    UnsupportedKeyFileVersion(u32),
    #[error("Key file field {field} is not valid standard base64")]
    InvalidBase64 { field: &'static str },
    #[error("Signer name must not be empty")]
    EmptySignerName,
    #[error("Signer {0} is not allowed to sign any bundle kind")]
    SignerMaySignNothing(String),
    #[error("Invalid role patterns: {0}")]
    InvalidRolePatterns(String),
    #[error("At least one trusted signer is required")]
    NoTrustAnchors,
    #[error("Signer name {0} is used twice")]
    DuplicateSignerName(String),
    #[error("Public key {0} belongs to more than one signer")]
    DuplicateSignerKey(String),
    #[error("Could not generate a {algorithm} key pair")]
    KeyGeneration { algorithm: &'static str },
    #[error("{algorithm} private key is not a valid PKCS#8 key")]
    InvalidPrivateKey { algorithm: &'static str },
    #[error("Could not export the {algorithm} private key")]
    KeyExport { algorithm: &'static str },
    #[error("Could not produce a {algorithm} signature")]
    Signing { algorithm: &'static str },
    #[error("Could not derive a key from the site key")]
    Derivation,
    #[error("The random number source failed")]
    Random,
}

#[derive(Debug, thiserror::Error)]
pub enum AccessError {
    #[error(
        "The access store has no enabled person with the SecurityAdmin role, so it cannot be opened"
    )]
    NoSecurityAdmin,
    #[error(
        "The site would be left with nobody who can manage it; make another person admin first"
    )]
    LastSecurityAdmin,
    #[error(
        "{0:?} is not a role; the roles are Observer, Operator, Engineer, Supervisor, ConfigureAdmin and SecurityAdmin"
    )]
    UnknownRole(String),
    #[error("{0:?} is not a program purpose; the purposes are product, training and audit")]
    UnknownPurpose(String),
    #[error("Principal name {name:?} is not allowed: {reason}")]
    InvalidPrincipalName { name: String, reason: &'static str },
    #[error("A principal named {0:?} already exists")]
    PrincipalExists(String),
    #[error("No principal is named {0:?}")]
    UnknownPrincipal(String),
    #[error("Principal {0:?} is not a person")]
    NotAPerson(String),
    #[error("Principal {0:?} is not a program")]
    NotAProgram(String),
    #[error("The password is {chars} characters; it must be {min} to {max}")]
    PasswordLength {
        chars: usize,
        min: usize,
        max: usize,
    },
    #[error("The password is not allowed: {reason}")]
    PasswordBlocked { reason: &'static str },
    #[error("Password hashing failed: {0}")]
    PasswordHashing(String),
    #[error("The random number source failed")]
    Random,
    #[error(
        "{open} program login challenges are pending, the most the engine keeps; ask again once one is used or expires"
    )]
    TooManyChallenges { open: usize },
    #[error("Login refused")]
    LoginRefused,
    #[error("The session has ended")]
    SessionEnded,
    #[error("{message}")]
    Refused {
        message: String,
        principal: String,
        action: crate::access::Action,
        resource: crate::access::OwnedResource,
    },
    #[error("The access rules are not usable: {reason}")]
    Policy { reason: String },
    #[error("The settings are not allowed: {reason}")]
    Settings { reason: &'static str },
    #[error("{0:?} is not a session id")]
    InvalidSessionId(String),
    #[error("No open session has the id {0}")]
    UnknownSession(String),
    #[error("{path} failed the access checks the model store applies: {source}")]
    Protection {
        path: PathBuf,
        #[source]
        source: Box<StoreError>,
    },
    #[error(
        "Access store file {file} does not carry a valid tag; it was changed outside the engine"
    )]
    Tampered { file: &'static str },
    #[error("Access store file {file} is not usable: {reason}")]
    MalformedStore { file: &'static str, reason: String },
    #[error("Access store at {0} already exists; it is created once and opened afterwards")]
    AlreadyExists(PathBuf),
    #[error("Access store at {0} has not been created yet")]
    NotCreated(PathBuf),
    #[error("Access store at {0} is held open by another process or handle")]
    InUse(PathBuf),
    #[error(
        "This computer account ({0}) is not known to the site; sign in as a person with `--as <name>`, or have an administrator add a program that runs as it with `anet program add <name>`"
    )]
    UnboundPeer(String),
    #[error("a network peer has no operating-system identity, so no binding may name it")]
    NetworkBinding,
    #[error(
        "a site's profile changes only through `anet setup --enterprise`, and only from personal to enterprise"
    )]
    ProfileChange,
    #[error(
        "only a personal site has an address for editors, and only its owner opens or closes it"
    )]
    EditorAddressNotOffered,
    #[error("an address for editors needs a port from 1 to 65535")]
    EditorPort,
    #[error("No binding maps the client authority {0} to a program")]
    UnboundCertificate(String),
    #[error(
        "{account} already signs in as the program {program:?}; remove that program first, or run the new one as another account"
    )]
    AccountTaken { account: String, program: String },
    #[error("No binding exists for account {0}")]
    UnknownBinding(String),
    #[error("{0:?} cannot name a connection; use 1 to 64 lowercase letters, digits and hyphens")]
    InvalidConnectionName(String),
    #[error("No connection is named {0:?}")]
    UnknownConnection(String),
    #[error(
        "A connection named {0:?} already reads something else; remove it first with `anet disconnect`, or give this one another name"
    )]
    ConnectionExists(String),
    #[error("The site has {0} connections, the most it can have; remove one first")]
    TooManyConnections(usize),
    #[error("A site signing key already exists; it is created once")]
    SiteSigningKeyExists,
    #[error("No site signing key has been created; a SecurityAdmin creates it with anet-access")]
    NoSiteSigningKey,
    #[error("The site signing key file does not decrypt under this site key")]
    SiteSigningKeySealed,
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error("The security log could not record the event: {0}")]
    SecurityLog(#[from] SecurityLogError),
    #[error("{operation}; and the security log could not record it: {log}")]
    SecurityLogAfterFailure {
        operation: Box<AccessError>,
        #[source]
        log: SecurityLogError,
    },
    #[error("Could not serialise an access store file: {0}")]
    Serialize(#[source] serde_json::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum VerifyError {
    #[error("The envelope's manifest is not valid: {0}")]
    UnverifiedManifest(String),
    #[error("Envelope is {bytes} bytes, above the {limit} byte limit")]
    EnvelopeTooLarge { bytes: u64, limit: u64 },
    #[error("Envelope is not a valid DSSE JSON envelope: {0}")]
    MalformedEnvelope(#[source] serde_json::Error),
    #[error("Envelope payload type is {found:?}, expected {expected:?}")]
    UnsupportedPayloadType {
        found: String,
        expected: &'static str,
    },
    #[error("Envelope field {field} is not valid standard base64")]
    InvalidBase64 { field: &'static str },
    #[error("Envelope must carry exactly two signatures (Ed25519 and ML-DSA-65), found {0}")]
    WrongSignatureCount(usize),
    #[error("Envelope must carry one Ed25519 and one ML-DSA-65 signature")]
    SignatureAlgorithmsMissing,
    #[error("No trusted signer holds both keys named in the envelope")]
    UnknownSigner,
    #[error("Ed25519 signature from signer {signer} does not verify")]
    BadEd25519Signature { signer: String },
    #[error("ML-DSA-65 signature from signer {signer} does not verify")]
    BadMlDsaSignature { signer: String },
    #[error("Envelope names keys other than the ones it is checked against")]
    WrongKeys,
}

#[derive(Debug, thiserror::Error)]
pub enum SignError {
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("Could not serialize the envelope: {0}")]
    Serialize(#[source] serde_json::Error),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{0} is not a regular file; bundle directories hold only regular files")]
    NotARegularFile(PathBuf),
    #[error("{0} already holds a signed envelope; refusing to overwrite it")]
    EnvelopeExists(PathBuf),
    #[error("{path} holds {found} bytes, but {hashed} were hashed while it was written")]
    HashedSizeMismatch {
        path: PathBuf,
        hashed: u64,
        found: u64,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error(transparent)]
    Verify(#[from] VerifyError),
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Model store {0} does not exist or is not a directory")]
    StoreRootMissing(PathBuf),
    #[error(
        "{path} has mode {mode:o}; the model store must be accessible only to the engine's account"
    )]
    InsecurePermissions { path: PathBuf, mode: u32 },
    #[error(
        "{path} belongs to user id {owner}; the model store must belong to the engine's account (user id {engine_account})"
    )]
    UntrustedOwner {
        path: PathBuf,
        owner: u32,
        engine_account: u32,
    },
    #[error(
        "{path} (group id {group}, mode {mode:o}) is the socket's directory; it must belong to the engine's account, give others nothing, and give the socket's group (id {socket_group}) search permission and nothing more, as mode 0710 does"
    )]
    SocketDirectoryNotShared {
        path: PathBuf,
        group: u32,
        mode: u32,
        socket_group: u32,
    },
    #[error(
        "{path} (owner user id {owner}, mode {mode:o}) above the model store could let another account replace the store; every directory above it must belong to root or the engine's account and must not be writable by group or others unless the sticky bit is set (`chmod go-w {path}` fixes a folder of yours)"
    )]
    UnprotectedAncestor {
        path: PathBuf,
        owner: u32,
        mode: u32,
    },
    #[error(
        "The model store cannot check who may access its files on {platform}, so it refuses to open; it runs only on Unix systems until access checks for {platform} exist"
    )]
    AccessChecksUnsupported { platform: &'static str },
    #[error(
        "{path} is owned by {owner_sid}, which is not trusted to own the model store or a directory above it"
    )]
    UntrustedAclOwner { path: PathBuf, owner_sid: String },
    #[error("{0} has a NULL DACL, which grants everyone full access")]
    MissingDacl(PathBuf),
    #[error(
        "{0} inherits access entries from its parent; the model store root must have a protected DACL"
    )]
    UnprotectedDacl(PathBuf),
    #[error(
        "{path} grants {sid} the rights {rights:#x}; the model store must be accessible only to the engine's account, SYSTEM and Administrators"
    )]
    UntrustedAccessEntry {
        path: PathBuf,
        sid: String,
        rights: u32,
    },
    #[error(
        "{path} above the model store gives {sid} the rights {rights:#x}, which let it rename, delete or re-permission what the directory holds and so replace the store"
    )]
    UnprotectedAncestorAcl {
        path: PathBuf,
        sid: String,
        rights: u32,
    },
    #[error(
        "{path} has an access entry of type {ace_type}, which the model store's access checks do not accept"
    )]
    UnsupportedAccessEntry { path: PathBuf, ace_type: u8 },
    #[error("Could not read the account the engine runs as: {0}")]
    EngineAccountUnavailable(#[source] std::io::Error),
    #[error(
        "{0} is not an ordinary file; a file the engine trusts, such as a vendor public key file, must not be a link, directory or device"
    )]
    NotAnOrdinaryFile(PathBuf),
    #[error(
        "{path} belongs to user id {owner}; a file the engine trusts must belong to root or the engine's account (user id {engine_account})"
    )]
    UntrustedFileOwner {
        path: PathBuf,
        owner: u32,
        engine_account: u32,
    },
    #[error(
        "{path} (mode {mode:o}) can be written by its group or by others; a file the engine trusts must be writable only by its owner"
    )]
    WritableByOthers { path: PathBuf, mode: u32 },
    #[error(
        "{path} gives {sid} the rights {rights:#x}, which let it change the file; a file the engine trusts may be changed only by SYSTEM, Administrators and the engine's account"
    )]
    WritableByOtherAccount {
        path: PathBuf,
        sid: String,
        rights: u32,
    },
    #[error("{path} is larger than {limit} bytes, the most a file the engine trusts may hold")]
    TrustedFileTooLarge { path: PathBuf, limit: u64 },
    #[error(
        "Model store {0} is not on a local drive with a drive letter; network shares and other paths are refused because their access rights are not enforced locally"
    )]
    NotOnLocalDrive(PathBuf),
    #[error(
        "Model store {0} is on a volume that keeps no access rights, such as FAT32 or exFAT; it must be on NTFS or ReFS"
    )]
    VolumeWithoutAcls(PathBuf),
    #[error(
        "{0} is a junction, symbolic link or mount point; the model store and every directory above it must be ordinary directories and files"
    )]
    ReparsePoint(PathBuf),
    #[error(
        "{0} is open for writing or deletion, or mapped writable, by another process, so it cannot be verified until that process lets go"
    )]
    FileInUse(PathBuf),
    #[error(
        "{path} has {links} names; a bundle file may have only one, so it cannot be reached or changed through another path"
    )]
    MultipleLinks { path: PathBuf, links: u32 },
    #[error("Signer {signer} is not allowed to sign {kind:?} bundles")]
    SignerNotAllowed { signer: String, kind: BundleKind },
    #[error("role_not_allowed: signer {signer} is not allowed to sign {role} bundles")]
    SignerRoleNotAllowed { signer: String, role: ModelRole },
    #[error("Bundle {0} is already in the store")]
    AlreadyImported(Sha256Digest),
    #[error(
        "{role} {kind:?} version {version} from signer {signer} is not newer than version {highest} already imported from that signer"
    )]
    VersionNotNewer {
        role: ModelRole,
        kind: BundleKind,
        signer: String,
        version: u64,
        highest: u64,
    },
    #[error(
        "{role} {kind:?} version {version} from signer {signer} was already imported with different contents"
    )]
    VersionReusedWithDifferentContents {
        role: ModelRole,
        kind: BundleKind,
        signer: String,
        version: u64,
    },
    #[error("Base bundle {0} is not in the store")]
    BaseBundleMissing(Sha256Digest),
    #[error("Bundle {base} is a {found_role} {found_kind:?} bundle, not a {expected_role} base")]
    BaseBundleMismatch {
        base: Sha256Digest,
        expected_role: ModelRole,
        found_role: ModelRole,
        found_kind: BundleKind,
    },
    #[error("{0} is not a regular file")]
    NotARegularFile(PathBuf),
    #[error("Bundle file {name} should be {expected} bytes, found {found}")]
    FileSizeMismatch {
        name: String,
        expected: u64,
        found: u64,
    },
    #[error("Bundle file {name} does not match the SHA-256 digest in its signed manifest")]
    FileDigestMismatch { name: String },
    #[error("Bundle file {0} is not in the signed manifest")]
    FileNotListed(String),
    #[error("Bundle directory {0} holds a file the signed manifest does not list")]
    UnlistedFile(PathBuf),
    #[error(
        "{0} is a hidden metadata file that macOS adds when it copies or shows a folder; it is not part of the signed bundle, so delete it and try again"
    )]
    MacosMetadataFile(PathBuf),
    #[error("Bundle {0} is not in the store")]
    BundleNotFound(Sha256Digest),
    #[error("Bundle directory {directory} holds the envelope of bundle {found}")]
    BundleDirectoryMismatch {
        directory: PathBuf,
        found: Sha256Digest,
    },
    #[error("bundle_loaded: bundle {0} is loaded; unload it before removing it from the store")]
    BundleLoaded(Sha256Digest),
    #[error(
        "bundle_is_base: bundle {base} is the base of adapter {adapter} in the store; remove the adapter first"
    )]
    BundleIsBase {
        base: Sha256Digest,
        adapter: Sha256Digest,
    },
    #[error("Envelope stored under bundle {expected} actually signs bundle {found}")]
    BundleDigestMismatch {
        expected: Sha256Digest,
        found: Sha256Digest,
    },
    #[error("Model store state file is not valid: {0}")]
    MalformedState(#[source] serde_json::Error),
    #[error("Model store state format version {0} is not supported")]
    UnsupportedStateVersion(u32),
    #[error(
        "Model store holds bundles but its state file {0} is missing, so the rollback check cannot run"
    )]
    StateFileMissing(PathBuf),
    #[error("The security log could not record the event: {0}")]
    SecurityLog(#[from] SecurityLogError),
    #[error("{operation}; and the security log could not record it: {log}")]
    SecurityLogAfterFailure {
        operation: Box<StoreError>,
        #[source]
        log: SecurityLogError,
    },
    #[error(transparent)]
    Access(#[from] AccessError),
}

#[derive(Debug, thiserror::Error)]
pub enum SecurityLogError {
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "Security log directory {path} failed the access checks the model store applies to its root: {source}"
    )]
    Directory {
        path: PathBuf,
        #[source]
        source: Box<StoreError>,
    },
    #[error("Security log directory {0} does not exist or is not a directory")]
    DirectoryMissing(PathBuf),
    #[error("Security log at {0} already exists; a log is created once and opened afterwards")]
    AlreadyExists(PathBuf),
    #[error("Security log at {0} has not been created yet")]
    NotCreated(PathBuf),
    #[error("Security log at {0} is held open by another process or handle")]
    InUse(PathBuf),
    #[error("Could not generate the security log's initial key")]
    KeyGeneration,
    #[error("Security log key state is not valid JSON in the expected shape: {0}")]
    MalformedKeyState(#[source] serde_json::Error),
    #[error("Security log key state format version {0} is not supported")]
    UnsupportedKeyStateVersion(u32),
    #[error("{what} must be {expected_bytes} bytes as lowercase hex")]
    InvalidHex {
        what: &'static str,
        expected_bytes: usize,
    },
    #[error("Security log record file {0} does not end with a complete record")]
    IncompleteLastRecord(PathBuf),
    #[error("Security log record at {location} line {line} is not valid: {reason}")]
    MalformedRecord {
        location: String,
        line: usize,
        reason: String,
    },
    #[error("Security log record at {location} line {line} is longer than {limit} bytes")]
    RecordTooLong {
        location: String,
        line: usize,
        limit: usize,
    },
    #[error("Security log record file {path} is not named after its first record, {seq}")]
    FileNameMismatch { path: PathBuf, seq: u64 },
    #[error("Security log record {found} follows record {previous} instead of record {expected}")]
    SequenceGap {
        previous: u64,
        expected: u64,
        found: u64,
    },
    #[error("Security log record {seq} fails verification: {reason}")]
    RecordRejected { seq: u64, reason: &'static str },
    #[error(
        "Security log key state is for record {key_for}, but the last record written is {last_record}"
    )]
    KeyStateMismatch { key_for: u64, last_record: u64 },
    #[error(
        "Security log record file {path} ends with part of a line, but the key state is for record {key_for} and the last complete record is {last_complete}: a record that was complete has lost bytes, which a crash cannot do, so the log is refused"
    )]
    CompleteRecordCut {
        path: PathBuf,
        key_for: u64,
        last_complete: u64,
    },
    #[error(
        "Security log records end at record {found_seq} with hash {found_hash}, not at the expected record {expected_seq} with hash {expected_hash}"
    )]
    HeadMismatch {
        expected_seq: u64,
        expected_hash: Sha256Digest,
        found_seq: u64,
        found_hash: Sha256Digest,
    },
    #[error("No security log records were given")]
    NoRecords,
    #[error("Security log record range {from} to {to} is empty or starts before record 1")]
    InvalidRange { from: u64, to: u64 },
    #[error(
        "Security log records {from} to {to} were requested, but only {found} of them are stored"
    )]
    RangeIncomplete { from: u64, to: u64, found: u64 },
    #[error("Could not serialise a security log record: {0}")]
    Serialize(#[source] serde_json::Error),
    #[error(
        "The security log stopped accepting events in this process after a failure, so the engine must be restarted: {reason}"
    )]
    Broken { reason: String },
    #[error("A permit for {action} does not allow reading the security log")]
    NotPermitted { action: crate::access::Action },
}
