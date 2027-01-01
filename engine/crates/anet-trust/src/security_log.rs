//! The tamper-evident security log (specs/0003). Every record is chained to
//! the one before it by a hash and authenticated by a MAC under a key that
//! is replaced by a one-way function of itself after each record, so an
//! attacker who later gains the engine's account cannot change or remove
//! what was written earlier without a verifier holding the initial key
//! noticing.

use crate::SECURITY_LOG_TARGET;
use crate::access::{Action, Permit};
use crate::digest::{Sha256Digest, decode_hex, encode_hex};
use crate::errors::{SecurityLogError, StoreError};
use crate::store;
use aws_lc_rs::hmac;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use zeroize::Zeroizing;

pub const RECORD_FORMAT_VERSION: u32 = 1;
pub const DEFAULT_ROTATE_AFTER_BYTES: u64 = 16 << 20;
pub const DEFAULT_WARN_AFTER_BYTES: u64 = 512 << 20;
pub const MAX_RECORD_BYTES: usize = 1 << 20;
pub const KEY_BYTES: usize = 32;

const KEY_STATE_FILE: &str = "key.state";
const KEY_STATE_TEMPORARY_FILE: &str = "key.state.tmp";
const KEY_STATE_FORMAT_VERSION: u32 = 1;
const LOCK_FILE: &str = "security.lock";
const RECORD_FILE_PREFIX: &str = "security-";
const RECORD_FILE_SUFFIX: &str = ".jsonl";
const RECORD_FILE_SEQ_DIGITS: usize = 20;
const CUT_OFF_FILE_PREFIX: &str = "cut-off-";
const CUT_OFF_FILE_SUFFIX: &str = ".bytes";
const GENESIS: &[u8] = b"anet security log genesis v1";
const KEY_EVOLUTION: &[u8] = b"anet security log key evolution";
const HASH_MEMBER_START: &[u8] = b",\"hash\":\"";
const MAC_BYTES: usize = 32;

/// Where the log lives and when it rotates and warns. The directory must
/// exist and pass the same checks as a model store root.
#[derive(Clone, Debug)]
pub struct SecurityLogConfig {
    directory: PathBuf,
    rotate_after_bytes: u64,
    warn_after_bytes: u64,
}

impl SecurityLogConfig {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
            rotate_after_bytes: DEFAULT_ROTATE_AFTER_BYTES,
            warn_after_bytes: DEFAULT_WARN_AFTER_BYTES,
        }
    }

    /// A new record file is started once the current one has grown past
    /// this size.
    pub fn with_rotate_after_bytes(mut self, bytes: u64) -> Self {
        self.rotate_after_bytes = bytes;
        self
    }

    /// A `log_storage_warning` record is written once per record file while
    /// the record files together exceed this size.
    pub fn with_warn_after_bytes(mut self, bytes: u64) -> Self {
        self.warn_after_bytes = bytes;
        self
    }
}

/// The secret made when a log is created. It is handed out exactly once,
/// for the auditor to keep off the machine, and is what `verify` needs.
#[derive(Clone)]
pub struct InitialKey(Zeroizing<[u8; KEY_BYTES]>);

impl InitialKey {
    fn generate() -> Result<Self, SecurityLogError> {
        let mut bytes = Zeroizing::new([0u8; KEY_BYTES]);
        SystemRandom::new()
            .fill(bytes.as_mut())
            .map_err(|_| SecurityLogError::KeyGeneration)?;
        Ok(Self(bytes))
    }

    pub fn from_hex(text: &str) -> Result<Self, SecurityLogError> {
        let mut bytes = Zeroizing::new([0u8; KEY_BYTES]);
        decode_hex(text.trim_end_matches(['\r', '\n']), bytes.as_mut()).ok_or(
            SecurityLogError::InvalidHex {
                what: "The security log's initial key",
                expected_bytes: KEY_BYTES,
            },
        )?;
        Ok(Self(bytes))
    }

    pub fn to_hex(&self) -> Zeroizing<String> {
        Zeroizing::new(encode_hex(self.0.as_ref()))
    }

    /// Names the log without revealing the key, so an auditor can tell which
    /// initial key a set of records needs.
    pub fn log_id(&self) -> Sha256Digest {
        Sha256Digest::of_bytes(self.0.as_ref())
    }

    fn first_record_key(&self) -> RecordKey {
        RecordKey {
            for_seq: 1,
            bytes: self.0.clone(),
        }
    }
}

impl fmt::Debug for InitialKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "InitialKey(log id {})", self.log_id())
    }
}

/// The key record `for_seq` is authenticated with. Each one is derived from
/// the previous with HMAC-SHA-256, which is one way, so once the previous
/// key is dropped nothing on the machine can produce it again.
struct RecordKey {
    for_seq: u64,
    bytes: Zeroizing<[u8; KEY_BYTES]>,
}

impl RecordKey {
    fn evolve(&self) -> Self {
        let tag = hmac::sign(
            &hmac::Key::new(hmac::HMAC_SHA256, self.bytes.as_ref()),
            KEY_EVOLUTION,
        );
        let mut bytes = Zeroizing::new([0u8; KEY_BYTES]);
        bytes.copy_from_slice(tag.as_ref());
        Self {
            for_seq: self.for_seq + 1,
            bytes,
        }
    }

    fn evolved_to(mut self, seq: u64) -> Self {
        while self.for_seq < seq {
            self = self.evolve();
        }
        self
    }

    fn mac(&self, hash: &Sha256Digest) -> [u8; MAC_BYTES] {
        let tag = hmac::sign(
            &hmac::Key::new(hmac::HMAC_SHA256, self.bytes.as_ref()),
            hash.as_bytes(),
        );
        let mut mac = [0u8; MAC_BYTES];
        mac.copy_from_slice(tag.as_ref());
        mac
    }

    fn verify_mac(&self, hash: &Sha256Digest, mac: &[u8; MAC_BYTES]) -> bool {
        hmac::verify(
            &hmac::Key::new(hmac::HMAC_SHA256, self.bytes.as_ref()),
            hash.as_bytes(),
            mac,
        )
        .is_ok()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventCategory {
    Store,
    Model,
    Log,
    /// Decisions and operator actions (specs/0009).
    Decision,
    /// Logins, sessions, principals, roles and rules (specs/0014).
    Access,
    /// The local service: its listeners, peers and requests (specs/0015).
    Serve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventOutcome {
    Success,
    Refused,
    Failed,
}

/// Every security event the engine records. The category, outcome and
/// message are fixed per kind so the log stays uniform across crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityEventKind {
    StoreOpenRefused,
    BundleImported,
    BundleImportRefused,
    /// A model downloaded by `anet pull` was checked and imported, or
    /// refused (specs/0147, TWI-6).
    ModelPulled,
    ModelPullRefused,
    BundleVerified,
    BundleVerificationFailed,
    /// A stored bundle was removed from the model store (specs/0144, LCF-4).
    BundleRemoved,
    BundleRemovalRefused,
    ModelLoadRefused,
    ModelLoaded,
    RuntimeLoadRefused,
    RuntimeLoaded,
    DecisionRecorded,
    OperatorActionRecorded,
    ExplanationRecorded,
    /// A reply a board gave through the device gateway (specs/0073, DGW-8).
    BoardReplyRecorded,
    RecordsShredded,
    /// The decision records stream was created (specs/0049, SET-7).
    RecordsCreated,
    LogCreated,
    LogOpened,
    LogRotated,
    /// A record write cut off by a crash or a full disk was kept and the
    /// chain continued in a new file (specs/0127).
    LogRecovered,
    LogStorageWarning,
    AccessStoreCreated,
    AccessStoreOpened,
    AccessStoreOpenRefused,
    PrincipalCreated,
    PrincipalRemoved,
    PrincipalEnabled,
    PrincipalDisabled,
    PrincipalUnlocked,
    PrincipalLocked,
    CredentialChanged,
    RoleAssigned,
    RoleRevoked,
    PolicyChanged,
    SettingsChanged,
    LoginSucceeded,
    LoginRefused,
    SessionEnded,
    AccessPermitted,
    AccessRefused,
    PolicyError,
    ServeStarted,
    /// A personal site's service was asked to stop (specs/0156, CMD-11).
    ServeStopRequested,
    ServeStopped,
    PeerRefused,
    BindingChanged,
    /// A folder or database was opened to the site's models, its users
    /// changed, or it was removed (specs/0170, CNX-13).
    ConnectionAdded,
    ConnectionChanged,
    ConnectionApproved,
    ConnectionRemoved,
    /// A model read a connection while it answered (specs/0170, CNX-13).
    ConnectionUsed,
    /// Documents of a connection were not read, or a limit of reading them
    /// was reached (specs/0200, FIL-16).
    DocumentsLeftOut,
    /// What became of a change an answer prepared to a connection
    /// (specs/0177, CHG-28).
    ChangePrepared,
    ChangeApproved,
    ChangeDeclined,
    ChangeExpired,
    ChangeOutOfDate,
    ChangeMade,
    ChangeFailed,
    ChangeTakenBack,
    ChangeDropped,
    /// The address for editors was switched on or moved to another port, its
    /// key was replaced, or it was switched off (specs/0172, FIM-41).
    EditorAddressOpened,
    EditorKeyReplaced,
    EditorAddressClosed,
    /// Requests to the address for editors were refused at its door, counted
    /// over the time since the last such record (specs/0172, FIM-42).
    EditorRequestsRefused,
    RequestRefused,
    ModelUnloaded,
    TaskLoaded,
    TaskUnloaded,
    WorkerStarted,
    WorkerStopped,
    WorkerExited,
    /// The network listener opened (specs/0035, NET-5).
    NetworkListenerStarted,
    /// The running network listener took a replaced certificate and key
    /// into use for new connections (specs/0119, CRL-2).
    NetworkCertificateReloaded,
    /// The running network listener kept its certificate because the
    /// replaced files were refused (specs/0119, CRL-3).
    NetworkCertificateRefused,
    /// A request from a program on a certificate-bound connection that
    /// carried the platform's request ID (specs/0118, PCC-10).
    ProgramRequest,
    /// A typed-decision runner held more memory than its model reserved and
    /// was stopped (specs/0048, TRF-6).
    TypedRunnerOverBudget,
}

impl SecurityEventKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::StoreOpenRefused => "store_open_refused",
            Self::BundleImported => "bundle_imported",
            Self::BundleImportRefused => "bundle_import_refused",
            Self::ModelPulled => "model_pulled",
            Self::ModelPullRefused => "model_pull_refused",
            Self::BundleVerified => "bundle_verified",
            Self::BundleVerificationFailed => "bundle_verification_failed",
            Self::BundleRemoved => "bundle_removed",
            Self::BundleRemovalRefused => "bundle_removal_refused",
            Self::ModelLoadRefused => "model_load_refused",
            Self::ModelLoaded => "model_loaded",
            Self::RuntimeLoadRefused => "runtime_load_refused",
            Self::RuntimeLoaded => "runtime_loaded",
            Self::DecisionRecorded => "decision_recorded",
            Self::OperatorActionRecorded => "operator_action_recorded",
            Self::ExplanationRecorded => "explanation_recorded",
            Self::BoardReplyRecorded => "board_reply_recorded",
            Self::RecordsShredded => "records_shredded",
            Self::RecordsCreated => "records_created",
            Self::LogCreated => "log_created",
            Self::LogOpened => "log_opened",
            Self::LogRotated => "log_rotated",
            Self::LogRecovered => "log_recovered",
            Self::LogStorageWarning => "log_storage_warning",
            Self::AccessStoreCreated => "access_store_created",
            Self::AccessStoreOpened => "access_store_opened",
            Self::AccessStoreOpenRefused => "access_store_open_refused",
            Self::PrincipalCreated => "principal_created",
            Self::PrincipalRemoved => "principal_removed",
            Self::PrincipalEnabled => "principal_enabled",
            Self::PrincipalDisabled => "principal_disabled",
            Self::PrincipalUnlocked => "principal_unlocked",
            Self::PrincipalLocked => "principal_locked",
            Self::CredentialChanged => "credential_changed",
            Self::RoleAssigned => "role_assigned",
            Self::RoleRevoked => "role_revoked",
            Self::PolicyChanged => "policy_changed",
            Self::SettingsChanged => "settings_changed",
            Self::LoginSucceeded => "login_succeeded",
            Self::LoginRefused => "login_refused",
            Self::SessionEnded => "session_ended",
            Self::AccessPermitted => "access_permitted",
            Self::AccessRefused => "access_refused",
            Self::PolicyError => "policy_error",
            Self::ServeStarted => "serve_started",
            Self::ServeStopRequested => "serve_stop_requested",
            Self::ServeStopped => "serve_stopped",
            Self::PeerRefused => "peer_refused",
            Self::BindingChanged => "binding_changed",
            Self::ConnectionAdded => "connection_added",
            Self::ConnectionChanged => "connection_changed",
            Self::ConnectionApproved => "connection_approved",
            Self::ConnectionRemoved => "connection_removed",
            Self::ConnectionUsed => "connection_used",
            Self::DocumentsLeftOut => "documents_left_out",
            Self::ChangePrepared => "change_prepared",
            Self::ChangeApproved => "change_approved",
            Self::ChangeDeclined => "change_declined",
            Self::ChangeExpired => "change_expired",
            Self::ChangeOutOfDate => "change_out_of_date",
            Self::ChangeMade => "change_made",
            Self::ChangeFailed => "change_failed",
            Self::ChangeTakenBack => "change_taken_back",
            Self::ChangeDropped => "change_dropped",
            Self::EditorAddressOpened => "editor_address_opened",
            Self::EditorKeyReplaced => "editor_key_replaced",
            Self::EditorAddressClosed => "editor_address_closed",
            Self::EditorRequestsRefused => "editor_requests_refused",
            Self::RequestRefused => "request_refused",
            Self::ModelUnloaded => "model_unloaded",
            Self::TaskLoaded => "task_loaded",
            Self::TaskUnloaded => "task_unloaded",
            Self::WorkerStarted => "worker_started",
            Self::WorkerStopped => "worker_stopped",
            Self::WorkerExited => "worker_exited",
            Self::NetworkListenerStarted => "network_listener_started",
            Self::NetworkCertificateReloaded => "network_certificate_reloaded",
            Self::NetworkCertificateRefused => "network_certificate_refused",
            Self::ProgramRequest => "program_request",
            Self::TypedRunnerOverBudget => "typed_runner_over_budget",
        }
    }

    pub fn category(self) -> EventCategory {
        match self {
            Self::StoreOpenRefused
            | Self::BundleImported
            | Self::BundleImportRefused
            | Self::ModelPulled
            | Self::ModelPullRefused
            | Self::BundleVerified
            | Self::BundleVerificationFailed
            | Self::BundleRemoved
            | Self::BundleRemovalRefused => EventCategory::Store,
            Self::ModelLoadRefused
            | Self::ModelLoaded
            | Self::RuntimeLoadRefused
            | Self::RuntimeLoaded
            | Self::TypedRunnerOverBudget
            | Self::ModelUnloaded
            | Self::TaskLoaded
            | Self::TaskUnloaded => EventCategory::Model,
            Self::DecisionRecorded
            | Self::OperatorActionRecorded
            | Self::ExplanationRecorded
            | Self::BoardReplyRecorded
            | Self::RecordsShredded
            | Self::RecordsCreated => EventCategory::Decision,
            Self::LogCreated
            | Self::LogOpened
            | Self::LogRotated
            | Self::LogRecovered
            | Self::LogStorageWarning => EventCategory::Log,
            Self::AccessStoreCreated
            | Self::AccessStoreOpened
            | Self::AccessStoreOpenRefused
            | Self::PrincipalCreated
            | Self::PrincipalRemoved
            | Self::PrincipalEnabled
            | Self::PrincipalDisabled
            | Self::PrincipalUnlocked
            | Self::PrincipalLocked
            | Self::CredentialChanged
            | Self::RoleAssigned
            | Self::RoleRevoked
            | Self::PolicyChanged
            | Self::SettingsChanged
            | Self::LoginSucceeded
            | Self::LoginRefused
            | Self::SessionEnded
            | Self::AccessPermitted
            | Self::AccessRefused
            | Self::PolicyError
            | Self::BindingChanged
            | Self::ConnectionAdded
            | Self::ConnectionChanged
            | Self::ConnectionApproved
            | Self::ConnectionRemoved
            | Self::ConnectionUsed
            | Self::DocumentsLeftOut
            | Self::ChangePrepared
            | Self::ChangeApproved
            | Self::ChangeDeclined
            | Self::ChangeExpired
            | Self::ChangeOutOfDate
            | Self::ChangeMade
            | Self::ChangeFailed
            | Self::ChangeTakenBack
            | Self::ChangeDropped
            | Self::EditorAddressOpened
            | Self::EditorKeyReplaced
            | Self::EditorAddressClosed
            | Self::EditorRequestsRefused
            | Self::ProgramRequest => EventCategory::Access,
            Self::ServeStarted
            | Self::ServeStopRequested
            | Self::ServeStopped
            | Self::PeerRefused
            | Self::RequestRefused
            | Self::WorkerStarted
            | Self::WorkerStopped
            | Self::WorkerExited
            | Self::NetworkListenerStarted
            | Self::NetworkCertificateReloaded
            | Self::NetworkCertificateRefused => EventCategory::Serve,
        }
    }

    pub fn outcome(self) -> EventOutcome {
        match self {
            Self::BundleImported
            | Self::ModelPulled
            | Self::BundleRemoved
            | Self::BundleVerified
            | Self::ModelLoaded
            | Self::RuntimeLoaded
            | Self::DecisionRecorded
            | Self::OperatorActionRecorded
            | Self::ExplanationRecorded
            | Self::BoardReplyRecorded
            | Self::RecordsShredded
            | Self::RecordsCreated
            | Self::LogCreated
            | Self::LogOpened
            | Self::LogRotated
            | Self::AccessStoreCreated
            | Self::AccessStoreOpened
            | Self::PrincipalCreated
            | Self::PrincipalRemoved
            | Self::PrincipalEnabled
            | Self::PrincipalDisabled
            | Self::PrincipalUnlocked
            | Self::CredentialChanged
            | Self::RoleAssigned
            | Self::RoleRevoked
            | Self::PolicyChanged
            | Self::SettingsChanged
            | Self::LoginSucceeded
            | Self::SessionEnded
            | Self::AccessPermitted
            | Self::ServeStarted
            | Self::ServeStopRequested
            | Self::ServeStopped
            | Self::BindingChanged
            | Self::ConnectionAdded
            | Self::ConnectionChanged
            | Self::ConnectionApproved
            | Self::ConnectionRemoved
            | Self::ConnectionUsed
            | Self::DocumentsLeftOut
            | Self::ChangePrepared
            | Self::ChangeApproved
            | Self::ChangeDeclined
            | Self::ChangeExpired
            | Self::ChangeMade
            | Self::ChangeTakenBack
            | Self::ChangeDropped
            | Self::EditorAddressOpened
            | Self::EditorKeyReplaced
            | Self::EditorAddressClosed
            | Self::ModelUnloaded
            | Self::TaskLoaded
            | Self::TaskUnloaded
            | Self::WorkerStarted
            | Self::WorkerStopped
            | Self::NetworkListenerStarted
            | Self::NetworkCertificateReloaded
            | Self::ProgramRequest => EventOutcome::Success,
            Self::StoreOpenRefused
            | Self::BundleImportRefused
            | Self::ModelPullRefused
            | Self::BundleRemovalRefused
            | Self::ModelLoadRefused
            | Self::TypedRunnerOverBudget
            | Self::RuntimeLoadRefused
            | Self::AccessStoreOpenRefused
            | Self::PrincipalLocked
            | Self::LoginRefused
            | Self::AccessRefused
            | Self::PeerRefused
            | Self::RequestRefused
            | Self::EditorRequestsRefused
            | Self::NetworkCertificateRefused => EventOutcome::Refused,
            Self::BundleVerificationFailed
            | Self::LogRecovered
            | Self::LogStorageWarning
            | Self::PolicyError
            | Self::WorkerExited
            | Self::ChangeOutOfDate
            | Self::ChangeFailed => EventOutcome::Failed,
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            Self::StoreOpenRefused => "Refused to open the model store",
            Self::BundleImported => "Imported a signed bundle into the model store",
            Self::BundleImportRefused => "Refused to import a bundle into the model store",
            Self::ModelPulled => "Checked and imported a pulled or copied model",
            Self::ModelPullRefused => "Refused a pulled or copied model",
            Self::BundleVerified => "Verified a stored bundle before use",
            Self::BundleVerificationFailed => "A stored bundle failed verification",
            Self::BundleRemoved => "Removed a stored bundle from the model store",
            Self::BundleRemovalRefused => "Refused to remove a bundle from the model store",
            Self::ModelLoadRefused => "Refused to load a bundle as a model",
            Self::ModelLoaded => "Loaded a verified model",
            Self::RuntimeLoadRefused => "Refused to load a bundle as an inference runtime",
            Self::RuntimeLoaded => "Loaded a verified inference runtime",
            Self::DecisionRecorded => "Recorded a decision",
            Self::OperatorActionRecorded => "Recorded an operator's action on a decision",
            Self::ExplanationRecorded => "Recorded the explanation written for a decision",
            Self::BoardReplyRecorded => "Recorded a reply a board gave",
            Self::RecordsShredded => "Removed the key of a day of records past retention",
            Self::RecordsCreated => "Created the decision records stream",
            Self::LogCreated => "Created the security log",
            Self::LogOpened => "Opened the security log",
            Self::LogRotated => "Started a new security log record file",
            Self::LogRecovered => {
                "Kept a security log record write that was cut off and continued in a new file"
            }
            Self::LogStorageWarning => {
                "The security log record files exceed the configured warning size"
            }
            Self::AccessStoreCreated => "Created the access store with its first SecurityAdmin",
            Self::AccessStoreOpened => "Opened the access store",
            Self::AccessStoreOpenRefused => "Refused to open the access store",
            Self::PrincipalCreated => "Created a principal",
            Self::PrincipalRemoved => "Removed a principal",
            Self::PrincipalEnabled => "Enabled a principal",
            Self::PrincipalDisabled => "Disabled a principal",
            Self::PrincipalUnlocked => "Ended a principal's lock early",
            Self::PrincipalLocked => "Locked a principal after repeated failed logins",
            Self::CredentialChanged => "Changed a principal's credential",
            Self::RoleAssigned => "Assigned a role to a principal",
            Self::RoleRevoked => "Revoked a role from a principal",
            Self::PolicyChanged => "Changed the site's access policies",
            Self::SettingsChanged => "Changed the session settings",
            Self::LoginSucceeded => "A principal logged in",
            Self::LoginRefused => "Refused a login",
            Self::SessionEnded => "A session ended",
            Self::AccessPermitted => "Permitted an administrative action",
            Self::AccessRefused => "Refused an action",
            Self::PolicyError => "A policy failed to evaluate, so the action was refused",
            Self::ServeStarted => "The local service started listening",
            Self::ServeStopRequested => "The local service was asked to stop",
            Self::ServeStopped => "The local service stopped",
            Self::PeerRefused => "Refused a connection whose peer could not be identified",
            Self::BindingChanged => "Changed a binding from a peer account to a principal",
            Self::ConnectionAdded => "Connected something that models may read",
            Self::ConnectionChanged => "Changed who may use a connection",
            Self::ConnectionApproved => "Approved a connected program as it now is",
            Self::ConnectionRemoved => "Removed a connection",
            Self::ConnectionUsed => "Read a connection for an answer",
            Self::DocumentsLeftOut => "Left documents of a connection unread",
            Self::ChangePrepared => "An answer prepared a change that waits for a yes",
            Self::ChangeApproved => "A person said yes to a change",
            Self::ChangeDeclined => "A person said no to a change",
            Self::ChangeExpired => "A change expired before anybody decided",
            Self::ChangeOutOfDate => {
                "A change was not made, since something it touches had changed"
            }
            Self::ChangeMade => "Made a change to a connection",
            Self::ChangeFailed => "A change could not be made whole",
            Self::ChangeTakenBack => "Took back a change to a connection",
            Self::ChangeDropped => {
                "Dropped a waiting change whose connection is no longer open to its person"
            }
            Self::EditorAddressOpened => "Opened the address for editors on this computer",
            Self::EditorKeyReplaced => "Replaced the key of the address for editors",
            Self::EditorAddressClosed => "Closed the address for editors",
            Self::EditorRequestsRefused => {
                "Refused requests to the address for editors for their key, host, page or account"
            }
            Self::RequestRefused => "Refused a request that exceeded a bound",
            Self::ModelUnloaded => "Unloaded a model from the service",
            Self::TaskLoaded => "Loaded a decision task on the service",
            Self::TaskUnloaded => "Unloaded a decision task from the service",
            Self::WorkerStarted => "Started the worker process that holds the language models",
            Self::WorkerStopped => "Stopped the worker process in order",
            Self::WorkerExited => "The worker process exited or was ended while in use",
            Self::NetworkListenerStarted => "Opened the network listener over TLS",
            Self::NetworkCertificateReloaded => {
                "The network listener took a replaced certificate into use"
            }
            Self::NetworkCertificateRefused => {
                "The network listener refused a replaced certificate and kept its own"
            }
            Self::ProgramRequest => "A bound program sent a request with the platform's request ID",
            Self::TypedRunnerOverBudget => {
                "Stopped a typed-decision runner that held more memory than its model reserved"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldValue {
    Text(String),
    Number(u64),
    Flag(bool),
}

impl From<String> for FieldValue {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for FieldValue {
    fn from(text: &str) -> Self {
        Self::Text(text.to_string())
    }
}

impl From<u64> for FieldValue {
    fn from(number: u64) -> Self {
        Self::Number(number)
    }
}

impl From<bool> for FieldValue {
    fn from(flag: bool) -> Self {
        Self::Flag(flag)
    }
}

impl From<Sha256Digest> for FieldValue {
    fn from(digest: Sha256Digest) -> Self {
        Self::Text(digest.to_string())
    }
}

/// One event to record: its kind, the crate that produced it and the
/// details that vary per occurrence.
#[derive(Clone, Debug)]
pub struct SecurityEvent {
    kind: SecurityEventKind,
    source: &'static str,
    fields: BTreeMap<String, FieldValue>,
}

impl SecurityEvent {
    pub fn new(kind: SecurityEventKind, source: &'static str) -> Self {
        Self {
            kind,
            source,
            fields: BTreeMap::new(),
        }
    }

    pub fn field(mut self, name: &str, value: impl Into<FieldValue>) -> Self {
        self.fields.insert(name.to_string(), value.into());
        self
    }

    /// For errors, paths and other values that have a text form but are
    /// not text themselves.
    pub fn display_field(self, name: &str, value: impl fmt::Display) -> Self {
        self.field(name, value.to_string())
    }

    pub fn kind(&self) -> SecurityEventKind {
        self.kind
    }
}

/// The newest record a reader holds, which is what detects truncation: a
/// log that no longer reaches it has lost records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogHead {
    pub seq: u64,
    pub hash: Sha256Digest,
}

/// What `verify` accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedRange {
    pub first_seq: u64,
    pub head: LogHead,
    /// Records whose time is earlier than the record before them. The
    /// sequence number is the order of record; the clock is informative.
    pub clock_went_backwards_at: Vec<u64>,
}

#[derive(Serialize)]
struct RecordBody<'a> {
    v: u32,
    seq: u64,
    time: &'a str,
    source: &'a str,
    category: EventCategory,
    event: &'a str,
    outcome: EventOutcome,
    fields: &'a BTreeMap<String, FieldValue>,
    message: &'a str,
    prev: Sha256Digest,
}

#[derive(Deserialize)]
struct StoredRecord {
    v: u32,
    seq: u64,
    time: String,
    prev: Sha256Digest,
    hash: Sha256Digest,
    mac: String,
}

struct ParsedRecord {
    seq: u64,
    time: String,
    prev: Sha256Digest,
    hash: Sha256Digest,
    mac: [u8; MAC_BYTES],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KeyState {
    format_version: u32,
    log_id: Sha256Digest,
    next_seq: u64,
    key: String,
}

struct WriterState {
    next_seq: u64,
    prev_hash: Sha256Digest,
    key: RecordKey,
    log_id: Sha256Digest,
    current_file: fs::File,
    current_file_path: PathBuf,
    current_file_bytes: u64,
    retained_bytes: u64,
    warned_in_current_file: bool,
    broken: Option<String>,
}

/// An open security log. One per directory per process; the store and every
/// verified bundle hold it through an `Arc`.
pub struct SecurityLog {
    directory: PathBuf,
    log_id: Sha256Digest,
    config: SecurityLogConfig,
    state: Mutex<WriterState>,
    _lock_file: fs::File,
}

impl fmt::Debug for SecurityLog {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SecurityLog")
            .field("directory", &self.directory)
            .finish_non_exhaustive()
    }
}

impl SecurityLog {
    /// Whether a process holds the log in `directory` open (specs/0156,
    /// CMD-10).
    pub fn is_in_use(directory: &Path) -> Result<bool, SecurityLogError> {
        match take_lock(directory) {
            Ok(_) => Ok(false),
            Err(SecurityLogError::InUse(_)) => Ok(true),
            Err(error) => Err(error),
        }
    }

    /// Creates a log in an empty directory, writes its first record and
    /// returns the initial key, which is never stored again once the second
    /// record key has been derived from it (LOG-14).
    pub fn create(config: SecurityLogConfig) -> Result<(Arc<Self>, InitialKey), SecurityLogError> {
        let directory = checked_directory(&config.directory)?;
        let lock_file = take_lock(&directory)?;
        if path_exists(&directory.join(KEY_STATE_FILE))? || !record_files(&directory)?.is_empty() {
            return Err(SecurityLogError::AlreadyExists(directory));
        }

        let initial_key = InitialKey::generate()?;
        let log_id = initial_key.log_id();
        let key = initial_key.first_record_key();
        write_key_state(&directory, log_id, &key)?;

        let first_file_path = record_file_path(&directory, 1);
        let current_file = create_append_only_file(&first_file_path)?;
        sync_directory(&directory)?;

        let log = Arc::new(Self {
            state: Mutex::new(WriterState {
                next_seq: 1,
                prev_hash: Sha256Digest::of_bytes(GENESIS),
                key,
                log_id,
                current_file,
                current_file_path: first_file_path,
                current_file_bytes: 0,
                retained_bytes: 0,
                warned_in_current_file: false,
                broken: None,
            }),
            directory,
            log_id,
            config,
            _lock_file: lock_file,
        });
        log.record(
            SecurityEvent::new(SecurityEventKind::LogCreated, env!("CARGO_PKG_NAME"))
                .field("log_id", log_id),
        )?;
        Ok((log, initial_key))
    }

    /// Opens an existing log, checks the newest record file against the key
    /// state, recovers a record write cut off by a crash or a full disk
    /// (specs/0127, SLR-1 to SLR-4) and records where this run begins.
    pub fn open(config: SecurityLogConfig) -> Result<Arc<Self>, SecurityLogError> {
        let directory = checked_directory(&config.directory)?;
        let lock_file = take_lock(&directory)?;
        let key_state = read_key_state(&directory)?;
        let mut files = record_files(&directory)?;
        if files.is_empty() {
            return Err(SecurityLogError::KeyStateMismatch {
                key_for: key_state.next_seq,
                last_record: 0,
            });
        }

        // Every check runs before anything is written, moved or created.
        let newest_holds_only_a_cut_off_write = match files.last() {
            Some(newest) if newest.bytes > 0 => holds_only_a_cut_off_write(&newest.path)?,
            _ => None,
        };
        let file_to_move_aside = match newest_holds_only_a_cut_off_write {
            Some(cut_off_write) => files.pop().map(|file| (file, cut_off_write)),
            None => None,
        };
        let point = find_continuation_point(&files)?;
        let last_record = point.last.seq;
        if let Some((file, _)) = &file_to_move_aside
            && file.first_seq != last_record + 1
        {
            return Err(SecurityLogError::FileNameMismatch {
                path: file.path.clone(),
                seq: last_record + 1,
            });
        }
        let mut key = RecordKey {
            for_seq: key_state.next_seq,
            bytes: key_state.key_bytes()?,
        };
        // The process died after appending the last record and before
        // storing the key for the next one, so the step is taken now.
        let key_is_one_step_behind = key.for_seq == last_record;
        if !key_is_one_step_behind && key.for_seq != last_record + 1 {
            let cut_off_file = point
                .cut_off_write
                .as_ref()
                .map(|(path, _)| path)
                .or(file_to_move_aside.as_ref().map(|(file, _)| &file.path));
            return Err(match cut_off_file {
                Some(path) if key.for_seq > last_record + 1 => {
                    SecurityLogError::CompleteRecordCut {
                        path: path.clone(),
                        key_for: key.for_seq,
                        last_complete: last_record,
                    }
                }
                _ => SecurityLogError::KeyStateMismatch {
                    key_for: key.for_seq,
                    last_record,
                },
            });
        }

        if key_is_one_step_behind {
            key = key.evolve();
            write_key_state(&directory, key_state.log_id, &key)?;
        }
        let moved_to = match &file_to_move_aside {
            Some((file, _)) => Some(move_cut_off_file_aside(&directory, file)?),
            None => None,
        };
        let (current_file, current_file_path, current_file_bytes) = match point.file {
            ContinueIn::Existing { path, bytes } => (open_append_only_file(&path)?, path, bytes),
            ContinueIn::Empty(path) => (open_append_only_file(&path)?, path, 0),
            ContinueIn::New => {
                let path = record_file_path(&directory, last_record + 1);
                let file = create_append_only_file(&path)?;
                sync_directory(&directory)?;
                (file, path, 0)
            }
        };
        let retained_bytes = files.iter().map(|file| file.bytes).sum();
        let log = Arc::new(Self {
            state: Mutex::new(WriterState {
                next_seq: last_record + 1,
                prev_hash: point.last.hash,
                key,
                log_id: key_state.log_id,
                current_file,
                current_file_path,
                current_file_bytes,
                retained_bytes,
                warned_in_current_file: false,
                broken: None,
            }),
            directory,
            log_id: key_state.log_id,
            config,
            _lock_file: lock_file,
        });
        if let Some((path, cut_off_write)) = &point.cut_off_write {
            log.record(recovered_event(path, cut_off_write, None)?)?;
        }
        if let Some((file, cut_off_write)) = &file_to_move_aside {
            log.record(recovered_event(
                &file.path,
                cut_off_write,
                moved_to.as_deref(),
            )?)?;
        }
        log.record(
            SecurityEvent::new(SecurityEventKind::LogOpened, env!("CARGO_PKG_NAME"))
                .field("log_id", key_state.log_id)
                .field("head_seq", last_record)
                .field("head_hash", point.last.hash),
        )?;
        Ok(log)
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Appends the record for `event`, makes it and the next key durable,
    /// and only then returns its sequence number (LOG-1 to LOG-3, LOG-5).
    /// Any failure leaves the log refusing further events in this process,
    /// because a half-written record or an unevolved key must not be built
    /// upon (LOG-6).
    pub fn record(&self, event: SecurityEvent) -> Result<u64, SecurityLogError> {
        let mut state = self.state.lock().map_err(|_| SecurityLogError::Broken {
            reason: "a thread panicked while it held the security log".to_string(),
        })?;
        if let Some(reason) = &state.broken {
            return Err(SecurityLogError::Broken {
                reason: reason.clone(),
            });
        }
        match self.record_with_housekeeping(&mut state, event) {
            Ok(seq) => Ok(seq),
            Err(error) => {
                state.broken = Some(error.to_string());
                Err(error)
            }
        }
    }

    /// The newest record written so far.
    pub fn head(&self) -> Result<LogHead, SecurityLogError> {
        let state = self.state.lock().map_err(|_| SecurityLogError::Broken {
            reason: "a thread panicked while it held the security log".to_string(),
        })?;
        Ok(LogHead {
            seq: state.next_seq - 1,
            hash: state.prev_hash,
        })
    }

    /// The log's id: the SHA-256 of its initial key, which names the log
    /// without revealing the key.
    pub fn log_id(&self) -> Sha256Digest {
        self.log_id
    }

    /// Writes records `from_seq` to `to_seq` inclusive, byte for byte as
    /// stored (LOG-12), for a caller permitted to read them (specs/0014,
    /// ACC-23). Held under the writer's lock so no record is cut.
    pub fn export(
        &self,
        permit: &Permit,
        from_seq: u64,
        to_seq: u64,
        writer: &mut impl Write,
    ) -> Result<u64, SecurityLogError> {
        if !matches!(
            permit.action(),
            Action::ExportSecurityLog | Action::ReadDecisionRecords
        ) {
            return Err(SecurityLogError::NotPermitted {
                action: permit.action(),
            });
        }
        let _state = self.state.lock().map_err(|_| SecurityLogError::Broken {
            reason: "a thread panicked while it held the security log".to_string(),
        })?;
        export_records(&self.directory, from_seq, to_seq, writer)
    }

    fn record_with_housekeeping(
        &self,
        state: &mut WriterState,
        event: SecurityEvent,
    ) -> Result<u64, SecurityLogError> {
        if state.current_file_bytes > self.config.rotate_after_bytes {
            self.rotate(state)?;
        }
        if state.retained_bytes > self.config.warn_after_bytes && !state.warned_in_current_file {
            state.warned_in_current_file = true;
            let warning =
                SecurityEvent::new(SecurityEventKind::LogStorageWarning, env!("CARGO_PKG_NAME"))
                    .field("retained_bytes", state.retained_bytes)
                    .field("warn_after_bytes", self.config.warn_after_bytes);
            self.append(state, warning)?;
        }
        self.append(state, event)
    }

    fn rotate(&self, state: &mut WriterState) -> Result<(), SecurityLogError> {
        let previous_file_path = state.current_file_path.clone();
        let new_file_path = record_file_path(&self.directory, state.next_seq);
        let new_file = create_append_only_file(&new_file_path)?;
        sync_directory(&self.directory)?;
        state.current_file = new_file;
        state.current_file_path = new_file_path;
        state.current_file_bytes = 0;
        state.warned_in_current_file = false;
        let rotated = SecurityEvent::new(SecurityEventKind::LogRotated, env!("CARGO_PKG_NAME"))
            .display_field("previous_file", previous_file_path.display());
        self.append(state, rotated)?;
        Ok(())
    }

    fn append(
        &self,
        state: &mut WriterState,
        event: SecurityEvent,
    ) -> Result<u64, SecurityLogError> {
        let seq = state.next_seq;
        let time = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
        let body = RecordBody {
            v: RECORD_FORMAT_VERSION,
            seq,
            time: &time,
            source: event.source,
            category: event.kind.category(),
            event: event.kind.name(),
            outcome: event.kind.outcome(),
            fields: &event.fields,
            message: event.kind.message(),
            prev: state.prev_hash,
        };
        let mut line = serde_json::to_vec(&body).map_err(SecurityLogError::Serialize)?;
        // The serialised object ends with the closing brace; everything
        // before it is the chain input, and the two members below are
        // spliced in after it so the chain input is a prefix of the line.
        line.pop();
        let hash = Sha256Digest::of_bytes(&line);
        let mac = state.key.mac(&hash);
        line.extend_from_slice(HASH_MEMBER_START);
        line.extend_from_slice(hash.to_string().as_bytes());
        line.extend_from_slice(b"\",\"mac\":\"");
        line.extend_from_slice(encode_hex(&mac).as_bytes());
        line.extend_from_slice(b"\"}\n");

        state
            .current_file
            .write_all(&line)
            .and_then(|()| state.current_file.sync_all())
            .map_err(io_error("append to", &state.current_file_path))?;
        let next_key = state.key.evolve();
        write_key_state(&self.directory, state.log_id, &next_key)?;

        state.key = next_key;
        state.next_seq = seq + 1;
        state.prev_hash = hash;
        state.current_file_bytes += line.len() as u64;
        state.retained_bytes += line.len() as u64;

        repeat_on_tracing(seq, &event);
        Ok(seq)
    }
}

/// LOG-13: the event is shown to ordinary diagnostics only after its
/// record is durable, at the level the outcome deserves.
fn repeat_on_tracing(seq: u64, event: &SecurityEvent) {
    match event.kind.outcome() {
        EventOutcome::Success => tracing::info!(
            target: SECURITY_LOG_TARGET,
            seq,
            event = event.kind.name(),
            category = ?event.kind.category(),
            outcome = ?event.kind.outcome(),
            source = event.source,
            fields = ?event.fields,
            "{}",
            event.kind.message()
        ),
        EventOutcome::Refused | EventOutcome::Failed => tracing::error!(
            target: SECURITY_LOG_TARGET,
            seq,
            event = event.kind.name(),
            category = ?event.kind.category(),
            outcome = ?event.kind.outcome(),
            source = event.source,
            fields = ?event.fields,
            "{}",
            event.kind.message()
        ),
    }
}

/// Checks a contiguous range of records against the initial key (LOG-4):
/// every hash, every link to the record before, every MAC, and the genesis
/// value when the range starts at record 1. With `expected_head`, the range
/// must also end exactly there, which is what catches a truncated log.
pub fn verify(
    records: impl BufRead,
    initial_key: &InitialKey,
    expected_head: Option<LogHead>,
) -> Result<VerifiedRange, SecurityLogError> {
    let mut lines = LineReader::new(records, "the given records");
    let mut checker: Option<ChainChecker> = None;
    let mut key: Option<RecordKey> = None;
    let mut first_seq = 0;
    let mut clock_went_backwards_at = Vec::new();

    while let Some((line_number, line)) = lines.next_line()? {
        let parsed = parse_record(&line, &lines.location, line_number)?;
        let record_key = match key.take() {
            Some(key) => key.evolved_to(parsed.seq),
            None => {
                first_seq = parsed.seq;
                if parsed.seq == 1 && parsed.prev != Sha256Digest::of_bytes(GENESIS) {
                    return Err(SecurityLogError::RecordRejected {
                        seq: 1,
                        reason: "the first record does not chain to the genesis value",
                    });
                }
                initial_key.first_record_key().evolved_to(parsed.seq)
            }
        };
        if !record_key.verify_mac(&parsed.hash, &parsed.mac) {
            return Err(SecurityLogError::RecordRejected {
                seq: parsed.seq,
                reason: "its MAC does not verify under the record key",
            });
        }
        match checker.as_mut() {
            Some(checker) => {
                if checker.check_next(&parsed)? {
                    clock_went_backwards_at.push(parsed.seq);
                }
            }
            None => checker = Some(ChainChecker::starting_at(&parsed)),
        }
        key = Some(record_key);
    }

    let Some(checker) = checker else {
        return Err(SecurityLogError::NoRecords);
    };
    let head = checker.head();
    if let Some(expected) = expected_head
        && expected != head
    {
        return Err(SecurityLogError::HeadMismatch {
            expected_seq: expected.seq,
            expected_hash: expected.hash,
            found_seq: head.seq,
            found_hash: head.hash,
        });
    }
    Ok(VerifiedRange {
        first_seq,
        head,
        clock_went_backwards_at,
    })
}

/// Copies records `from_seq` to `to_seq` inclusive out of the log directory
/// without opening the log, so an auditor's tool can read a stopped
/// engine's log, and the engine itself reads under its writer lock.
pub fn export_records(
    directory: &Path,
    from_seq: u64,
    to_seq: u64,
    writer: &mut impl Write,
) -> Result<u64, SecurityLogError> {
    if from_seq == 0 || to_seq < from_seq {
        return Err(SecurityLogError::InvalidRange {
            from: from_seq,
            to: to_seq,
        });
    }
    let files = record_files(directory)?;
    let mut written = 0u64;
    for (index, file) in files.iter().enumerate() {
        let next_file_starts_at = files.get(index + 1).map(|next| next.first_seq);
        let holds_nothing_wanted =
            file.first_seq > to_seq || next_file_starts_at.is_some_and(|next| next <= from_seq);
        if holds_nothing_wanted {
            continue;
        }
        let mut lines = LineReader::open(&file.path)?.keeping_cut_off_write();
        let mut read_to_the_end = true;
        while let Some((line_number, line)) = lines.next_line()? {
            let parsed = parse_record(&line, &lines.location, line_number)?;
            if parsed.seq > to_seq {
                read_to_the_end = false;
                break;
            }
            if parsed.seq < from_seq {
                continue;
            }
            writer
                .write_all(&line)
                .and_then(|()| writer.write_all(b"\n"))
                .map_err(io_error("write the export to", Path::new("the export")))?;
            written += 1;
        }
        if read_to_the_end && let Some(cut_off_write) = lines.take_cut_off_write() {
            let recorded = match files.get(index + 1) {
                Some(next) => recovery_is_recorded(&next.path, &file.path, &cut_off_write)?,
                None => false,
            };
            if !recorded {
                return Err(SecurityLogError::IncompleteLastRecord(file.path.clone()));
            }
        }
    }
    if written != to_seq - from_seq + 1 {
        return Err(SecurityLogError::RangeIncomplete {
            from: from_seq,
            to: to_seq,
            found: written,
        });
    }
    Ok(written)
}

/// Follows the hash chain and sequence numbers through records in order.
struct ChainChecker {
    last_seq: u64,
    last_hash: Sha256Digest,
    last_time: String,
}

impl ChainChecker {
    fn starting_at(first: &ParsedRecord) -> Self {
        Self {
            last_seq: first.seq,
            last_hash: first.hash,
            last_time: first.time.clone(),
        }
    }

    /// Returns whether the clock went backwards between the two records.
    fn check_next(&mut self, record: &ParsedRecord) -> Result<bool, SecurityLogError> {
        if record.seq != self.last_seq + 1 {
            return Err(SecurityLogError::SequenceGap {
                previous: self.last_seq,
                expected: self.last_seq + 1,
                found: record.seq,
            });
        }
        if record.prev != self.last_hash {
            return Err(SecurityLogError::RecordRejected {
                seq: record.seq,
                reason: "its prev member is not the hash of the record before it",
            });
        }
        // Both times are RFC 3339 UTC with millisecond precision, so they
        // have the same length and compare as text.
        let clock_went_backwards = record.time < self.last_time;
        self.last_seq = record.seq;
        self.last_hash = record.hash;
        self.last_time = record.time.clone();
        Ok(clock_went_backwards)
    }

    fn head(&self) -> LogHead {
        LogHead {
            seq: self.last_seq,
            hash: self.last_hash,
        }
    }
}

/// A record write cut off by a crash or a full disk: the bytes after a
/// record file's last line break, which are never changed (specs/0127).
#[derive(Clone, Copy, Debug)]
struct CutOffWrite {
    at_byte: u64,
    bytes: u64,
    sha256: Sha256Digest,
}

/// What a record file holds: its last complete record, if any, and the
/// cut-off write after it, if any.
struct InspectedRecordFile {
    head: Option<LogHead>,
    cut_off_write: Option<CutOffWrite>,
}

/// Reads a record file at open: every complete record must parse, hash
/// correctly and chain to the one before it.
fn inspect_record_file(
    path: &Path,
    first_seq: u64,
) -> Result<InspectedRecordFile, SecurityLogError> {
    let mut lines = LineReader::open(path)?.keeping_cut_off_write();
    let mut checker: Option<ChainChecker> = None;
    while let Some((line_number, line)) = lines.next_line()? {
        let parsed = parse_record(&line, &lines.location, line_number)?;
        match checker.as_mut() {
            Some(checker) => {
                checker.check_next(&parsed)?;
            }
            None => {
                if parsed.seq != first_seq {
                    return Err(SecurityLogError::FileNameMismatch {
                        path: path.to_path_buf(),
                        seq: parsed.seq,
                    });
                }
                checker = Some(ChainChecker::starting_at(&parsed));
            }
        }
    }
    Ok(InspectedRecordFile {
        head: checker.map(|checker| checker.head()),
        cut_off_write: lines.take_cut_off_write(),
    })
}

/// The cut-off write a record file consists of, when it holds no line
/// break at all: a file whose first record's write was cut off (SLR-3).
fn holds_only_a_cut_off_write(path: &Path) -> Result<Option<CutOffWrite>, SecurityLogError> {
    let mut lines = LineReader::open(path)?.keeping_cut_off_write();
    if lines.next_line()?.is_some() {
        return Ok(None);
    }
    Ok(lines.take_cut_off_write())
}

/// Where the chain continues at open, found before anything is written.
struct ContinuationPoint {
    last: LogHead,
    /// A cut-off write after `last`, in the file named, still to be
    /// recorded.
    cut_off_write: Option<(PathBuf, CutOffWrite)>,
    file: ContinueIn,
}

enum ContinueIn {
    /// The newest file ends with a complete record.
    Existing { path: PathBuf, bytes: u64 },
    /// The newest file is empty: its creation, at the creation of the log,
    /// a rotation or a recovery, was cut off before its first record.
    Empty(PathBuf),
    /// The newest file ends with a cut-off write and is never appended to
    /// again, or there is no file: a file named after the next record is
    /// created.
    New,
}

fn find_continuation_point(files: &[RecordFile]) -> Result<ContinuationPoint, SecurityLogError> {
    let genesis = LogHead {
        seq: 0,
        hash: Sha256Digest::of_bytes(GENESIS),
    };
    let Some(newest) = files.last() else {
        return Ok(ContinuationPoint {
            last: genesis,
            cut_off_write: None,
            file: ContinueIn::New,
        });
    };
    if newest.bytes == 0 {
        let (last, cut_off_write) = match files.len().checked_sub(2).map(|index| &files[index]) {
            Some(previous) => {
                let inspected = inspect_record_file(&previous.path, previous.first_seq)?;
                let last = inspected
                    .head
                    .ok_or_else(|| SecurityLogError::IncompleteLastRecord(previous.path.clone()))?;
                let cut_off_write = inspected
                    .cut_off_write
                    .map(|cut_off_write| (previous.path.clone(), cut_off_write));
                (last, cut_off_write)
            }
            None => (genesis, None),
        };
        if newest.first_seq != last.seq + 1 {
            return Err(SecurityLogError::FileNameMismatch {
                path: newest.path.clone(),
                seq: last.seq + 1,
            });
        }
        return Ok(ContinuationPoint {
            last,
            cut_off_write,
            file: ContinueIn::Empty(newest.path.clone()),
        });
    }
    let inspected = inspect_record_file(&newest.path, newest.first_seq)?;
    let last = inspected
        .head
        .ok_or_else(|| SecurityLogError::IncompleteLastRecord(newest.path.clone()))?;
    Ok(match inspected.cut_off_write {
        Some(cut_off_write) => ContinuationPoint {
            last,
            cut_off_write: Some((newest.path.clone(), cut_off_write)),
            file: ContinueIn::New,
        },
        None => ContinuationPoint {
            last,
            cut_off_write: None,
            file: ContinueIn::Existing {
                path: newest.path.clone(),
                bytes: newest.bytes,
            },
        },
    })
}

/// Moves a record file holding only a cut-off write out of the record
/// files, unchanged, so the file for its sequence number can be created
/// (SLR-3). Returns the name it was given.
fn move_cut_off_file_aside(
    directory: &Path,
    file: &RecordFile,
) -> Result<String, SecurityLogError> {
    let mut attempt: u32 = 1;
    loop {
        let name = format!(
            "{CUT_OFF_FILE_PREFIX}{:0RECORD_FILE_SEQ_DIGITS$}-{attempt}{CUT_OFF_FILE_SUFFIX}",
            file.first_seq
        );
        let target = directory.join(&name);
        if !path_exists(&target)? {
            fs::rename(&file.path, &target).map_err(io_error("move aside", &file.path))?;
            sync_directory(directory)?;
            return Ok(name);
        }
        attempt = attempt.checked_add(1).ok_or_else(|| SecurityLogError::Io {
            action: "move aside",
            path: file.path.clone(),
            source: std::io::Error::other("every name for a cut-off write is taken"),
        })?;
    }
}

/// A record file's name, which `record_files` only accepts as ASCII.
fn file_name_of(path: &Path) -> Result<&str, SecurityLogError> {
    path.file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| SecurityLogError::Io {
            action: "name",
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "a security log record file must have a UTF-8 name",
            ),
        })
}

fn recovered_event(
    path: &Path,
    cut_off_write: &CutOffWrite,
    moved_to: Option<&str>,
) -> Result<SecurityEvent, SecurityLogError> {
    let event = SecurityEvent::new(SecurityEventKind::LogRecovered, env!("CARGO_PKG_NAME"))
        .field("file", file_name_of(path)?)
        .field("cut_off_at_byte", cut_off_write.at_byte)
        .field("cut_off_bytes", cut_off_write.bytes)
        .field("cut_off_sha256", cut_off_write.sha256);
    Ok(match moved_to {
        Some(name) => event.field("moved_to", name),
        None => event,
    })
}

/// Whether the first record of `next_file` is the `log_recovered` record
/// of `cut_off_write` at the end of `file` (SLR-6).
fn recovery_is_recorded(
    next_file: &Path,
    file: &Path,
    cut_off_write: &CutOffWrite,
) -> Result<bool, SecurityLogError> {
    #[derive(Deserialize)]
    struct RecordedEvent {
        event: String,
        fields: BTreeMap<String, serde_json::Value>,
    }
    let mut lines = LineReader::open(next_file)?;
    let Some((line_number, line)) = lines.next_line()? else {
        return Ok(false);
    };
    parse_record(&line, &lines.location, line_number)?;
    let recorded: RecordedEvent =
        serde_json::from_slice(&line).map_err(|error| SecurityLogError::MalformedRecord {
            location: lines.location.clone(),
            line: line_number,
            reason: error.to_string(),
        })?;
    let text_field = |name: &str| recorded.fields.get(name).and_then(|value| value.as_str());
    Ok(recorded.event == SecurityEventKind::LogRecovered.name()
        && text_field("file") == Some(file_name_of(file)?)
        && text_field("cut_off_sha256") == Some(cut_off_write.sha256.to_string().as_str()))
}

fn parse_record(
    line: &[u8],
    location: &str,
    line_number: usize,
) -> Result<ParsedRecord, SecurityLogError> {
    let malformed = |reason: String| SecurityLogError::MalformedRecord {
        location: location.to_string(),
        line: line_number,
        reason,
    };
    let stored: StoredRecord =
        serde_json::from_slice(line).map_err(|error| malformed(error.to_string()))?;
    if stored.v != RECORD_FORMAT_VERSION {
        return Err(malformed(format!(
            "record format version {} is not supported",
            stored.v
        )));
    }
    // Every quote inside a string is escaped by the serialiser, so this
    // byte sequence occurs exactly once per line, where the hash member
    // starts.
    let hash_member_at = line
        .windows(HASH_MEMBER_START.len())
        .rposition(|window| window == HASH_MEMBER_START)
        .ok_or_else(|| malformed("the hash member is missing".to_string()))?;
    let hash_of_chain_input = Sha256Digest::of_bytes(&line[..hash_member_at]);
    if hash_of_chain_input != stored.hash {
        return Err(SecurityLogError::RecordRejected {
            seq: stored.seq,
            reason: "its hash member is not the hash of its contents",
        });
    }
    let mut mac = [0u8; MAC_BYTES];
    decode_hex(&stored.mac, &mut mac)
        .ok_or_else(|| malformed("the mac member is not 32 bytes of lowercase hex".to_string()))?;
    Ok(ParsedRecord {
        seq: stored.seq,
        time: stored.time,
        prev: stored.prev,
        hash: stored.hash,
        mac,
    })
}

/// Hands out complete lines without their line break, and refuses a final
/// line that has none, because a record is only durable once its line
/// break is. A reader of a record file may instead keep that final part as
/// the file's cut-off write (specs/0127).
struct LineReader<R> {
    reader: R,
    location: String,
    line_number: usize,
    bytes_read: u64,
    keeps_cut_off_write: bool,
    cut_off_write: Option<Vec<u8>>,
}

impl LineReader<std::io::BufReader<fs::File>> {
    fn open(path: &Path) -> Result<Self, SecurityLogError> {
        let file = fs::File::open(path).map_err(io_error("open", path))?;
        Ok(Self::new(
            std::io::BufReader::new(file),
            path.display().to_string(),
        ))
    }
}

impl<R: BufRead> LineReader<R> {
    fn new(reader: R, location: impl Into<String>) -> Self {
        Self {
            reader,
            location: location.into(),
            line_number: 0,
            bytes_read: 0,
            keeps_cut_off_write: false,
            cut_off_write: None,
        }
    }

    /// Ends at a final part without a line break instead of refusing it,
    /// and keeps that part for `take_cut_off_write`.
    fn keeping_cut_off_write(mut self) -> Self {
        self.keeps_cut_off_write = true;
        self
    }

    /// The final part without a line break, once the lines have run out,
    /// with the byte offset where it starts.
    fn take_cut_off_write(&mut self) -> Option<CutOffWrite> {
        let bytes = self.cut_off_write.take()?;
        Some(CutOffWrite {
            at_byte: self.bytes_read - bytes.len() as u64,
            bytes: bytes.len() as u64,
            sha256: Sha256Digest::of_bytes(&bytes),
        })
    }

    fn next_line(&mut self) -> Result<Option<(usize, Vec<u8>)>, SecurityLogError> {
        let mut line = Vec::new();
        let bytes_read = self
            .reader
            .by_ref()
            .take(MAX_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)
            .map_err(io_error("read", Path::new(&self.location)))?;
        if bytes_read == 0 {
            return Ok(None);
        }
        self.line_number += 1;
        self.bytes_read += bytes_read as u64;
        if line.last() != Some(&b'\n') {
            if line.len() > MAX_RECORD_BYTES {
                return Err(SecurityLogError::RecordTooLong {
                    location: self.location.clone(),
                    line: self.line_number,
                    limit: MAX_RECORD_BYTES,
                });
            }
            if !self.keeps_cut_off_write {
                return Err(SecurityLogError::IncompleteLastRecord(PathBuf::from(
                    &self.location,
                )));
            }
            // read_until stops short of a line break only at the end of the
            // file, so nothing follows this part.
            self.cut_off_write = Some(line);
            return Ok(None);
        }
        line.pop();
        Ok(Some((self.line_number, line)))
    }
}

struct RecordFile {
    first_seq: u64,
    path: PathBuf,
    bytes: u64,
}

fn record_files(directory: &Path) -> Result<Vec<RecordFile>, SecurityLogError> {
    let mut files = Vec::new();
    for entry in fs::read_dir(directory).map_err(io_error("list", directory))? {
        let entry = entry.map_err(io_error("list", directory))?;
        let file_name = entry.file_name();
        let Some(first_seq) = file_name.to_str().and_then(record_file_first_seq) else {
            continue;
        };
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
        if !metadata.is_file() {
            return Err(SecurityLogError::Io {
                action: "read",
                path,
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a security log record file must be a regular file",
                ),
            });
        }
        files.push(RecordFile {
            first_seq,
            path,
            bytes: metadata.len(),
        });
    }
    files.sort_by_key(|file| file.first_seq);
    Ok(files)
}

fn record_file_first_seq(file_name: &str) -> Option<u64> {
    let digits = file_name
        .strip_prefix(RECORD_FILE_PREFIX)?
        .strip_suffix(RECORD_FILE_SUFFIX)?;
    if digits.len() != RECORD_FILE_SEQ_DIGITS || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn record_file_path(directory: &Path, first_seq: u64) -> PathBuf {
    directory.join(format!(
        "{RECORD_FILE_PREFIX}{first_seq:0RECORD_FILE_SEQ_DIGITS$}{RECORD_FILE_SUFFIX}"
    ))
}

impl KeyState {
    fn key_bytes(&self) -> Result<Zeroizing<[u8; KEY_BYTES]>, SecurityLogError> {
        let mut bytes = Zeroizing::new([0u8; KEY_BYTES]);
        decode_hex(&self.key, bytes.as_mut()).ok_or(SecurityLogError::InvalidHex {
            what: "The security log key state's key",
            expected_bytes: KEY_BYTES,
        })?;
        Ok(bytes)
    }
}

/// The key state file's parser, for its fuzz target (specs/0067, TMF-13).
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_key_state(bytes: &[u8]) {
    let _ = serde_json::from_slice::<KeyState>(bytes);
}

fn read_key_state(directory: &Path) -> Result<KeyState, SecurityLogError> {
    let path = directory.join(KEY_STATE_FILE);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(SecurityLogError::NotCreated(directory.to_path_buf()));
        }
        Err(source) => return Err(io_error("read", &path)(source)),
    };
    let metadata = fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
    store::ensure_private_file(&path, &metadata).map_err(directory_error(&path))?;
    let state: KeyState =
        serde_json::from_slice(&bytes).map_err(SecurityLogError::MalformedKeyState)?;
    if state.format_version != KEY_STATE_FORMAT_VERSION {
        return Err(SecurityLogError::UnsupportedKeyStateVersion(
            state.format_version,
        ));
    }
    Ok(state)
}

/// Replaces the key state by writing a private temporary file, syncing it
/// and renaming it over the old one, as the store does with its state.
fn write_key_state(
    directory: &Path,
    log_id: Sha256Digest,
    key: &RecordKey,
) -> Result<(), SecurityLogError> {
    let state = KeyState {
        format_version: KEY_STATE_FORMAT_VERSION,
        log_id,
        next_seq: key.for_seq,
        key: encode_hex(key.bytes.as_ref()),
    };
    let bytes = Zeroizing::new(serde_json::to_vec(&state).map_err(SecurityLogError::Serialize)?);
    let temporary_path = directory.join(KEY_STATE_TEMPORARY_FILE);
    let final_path = directory.join(KEY_STATE_FILE);
    if path_exists(&temporary_path)? {
        fs::remove_file(&temporary_path).map_err(io_error("remove", &temporary_path))?;
    }
    let mut file =
        store::create_private_file(&temporary_path).map_err(directory_error(&temporary_path))?;
    file.write_all(&bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", &temporary_path))?;
    drop(file);
    fs::rename(&temporary_path, &final_path).map_err(io_error("replace", &final_path))?;
    sync_directory(directory)
}

fn checked_directory(directory: &Path) -> Result<PathBuf, SecurityLogError> {
    let canonical = match fs::canonicalize(directory) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(SecurityLogError::DirectoryMissing(directory.to_path_buf()));
        }
        Err(source) => return Err(io_error("resolve", directory)(source)),
    };
    let metadata = fs::symlink_metadata(&canonical).map_err(io_error("inspect", &canonical))?;
    if !metadata.is_dir() {
        return Err(SecurityLogError::DirectoryMissing(canonical));
    }
    store::ensure_ancestors_protected(&canonical).map_err(directory_error(&canonical))?;
    store::ensure_private_root(&canonical, &metadata).map_err(directory_error(&canonical))?;
    Ok(canonical)
}

fn take_lock(directory: &Path) -> Result<fs::File, SecurityLogError> {
    let path = directory.join(LOCK_FILE);
    let lock_file = store::open_or_create_private_file(&path).map_err(directory_error(&path))?;
    let metadata = lock_file.metadata().map_err(io_error("inspect", &path))?;
    store::ensure_private_file(&path, &metadata).map_err(directory_error(&path))?;
    match lock_file.try_lock() {
        Ok(()) => Ok(lock_file),
        Err(fs::TryLockError::WouldBlock) => Err(SecurityLogError::InUse(directory.to_path_buf())),
        Err(fs::TryLockError::Error(source)) => Err(io_error("lock", &path)(source)),
    }
}

#[cfg(not(windows))]
fn create_append_only_file(path: &Path) -> Result<fs::File, SecurityLogError> {
    let mut options = fs::OpenOptions::new();
    options.append(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).map_err(io_error("create", path))
}

#[cfg(not(windows))]
fn open_append_only_file(path: &Path) -> Result<fs::File, SecurityLogError> {
    let metadata = fs::symlink_metadata(path).map_err(io_error("inspect", path))?;
    store::ensure_private_file(path, &metadata).map_err(directory_error(path))?;
    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(io_error("open", path))
}

/// The handle holds `FILE_APPEND_DATA` without `FILE_WRITE_DATA`, so it can
/// only add to the file, and it gets the store's protected DACL (LOG-5,
/// LOG-7).
#[cfg(windows)]
fn create_append_only_file(path: &Path) -> Result<fs::File, SecurityLogError> {
    let engine_sid = store::engine_account_sid().map_err(directory_error(path))?;
    crate::windows_security::create_append_only_file_for_accounts(
        path,
        &crate::windows_acl::store_account_sids(&engine_sid),
    )
    .map_err(io_error("create", path))
}

#[cfg(windows)]
fn open_append_only_file(path: &Path) -> Result<fs::File, SecurityLogError> {
    let metadata = fs::symlink_metadata(path).map_err(io_error("inspect", path))?;
    store::ensure_private_file(path, &metadata).map_err(directory_error(path))?;
    crate::windows_security::open_existing_append_only_file(path).map_err(io_error("open", path))
}

fn path_exists(path: &Path) -> Result<bool, SecurityLogError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(io_error("inspect", path)(source)),
    }
}

fn sync_directory(directory: &Path) -> Result<(), SecurityLogError> {
    store::sync_directory(directory).map_err(directory_error(directory))
}

/// The store's helpers report plain I/O failures and access-check failures
/// through one error type; the former keep their shape here and the latter
/// are wrapped so the message names the log directory.
fn directory_error(path: &Path) -> impl FnOnce(StoreError) -> SecurityLogError {
    let path = path.to_path_buf();
    move |error| match error {
        StoreError::Io {
            action,
            path,
            source,
        } => SecurityLogError::Io {
            action,
            path,
            source,
        },
        other => SecurityLogError::Directory {
            path,
            source: Box::new(other),
        },
    }
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> SecurityLogError {
    let path = path.to_path_buf();
    move |source| SecurityLogError::Io {
        action,
        path,
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LOG-5: the handle records are written through can only append.
    #[cfg(unix)]
    #[test]
    fn record_files_are_opened_for_append_only() {
        use rustix::fs::{OFlags, fcntl_getfl};
        use std::os::unix::fs::DirBuilderExt;

        let workspace = anet_test_support::private_temp_dir();
        let directory = workspace.path().join("security-log");
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&directory)
            .unwrap();
        let (log, _key) = SecurityLog::create(SecurityLogConfig::new(&directory)).unwrap();
        let flags = fcntl_getfl(&log.state.lock().unwrap().current_file).unwrap();
        assert!(flags.contains(OFlags::APPEND), "{flags:?}");
        drop(log);

        let log = SecurityLog::open(SecurityLogConfig::new(&directory)).unwrap();
        let flags = fcntl_getfl(&log.state.lock().unwrap().current_file).unwrap();
        assert!(flags.contains(OFlags::APPEND), "{flags:?}");
    }

    /// LOG-5 on Windows: the handle holds `FILE_APPEND_DATA` without
    /// `FILE_WRITE_DATA`, so a positioned write cannot change what is
    /// already in the file. Microsoft documents that such a write does not
    /// overwrite; whether it is appended or refused is settled here.
    #[cfg(windows)]
    #[test]
    fn record_files_cannot_be_overwritten_through_the_engine_handle() {
        use std::os::windows::fs::FileExt;

        let workspace = anet_test_support::private_temp_dir();
        let directory = workspace.path().join("security-log");
        let account = crate::windows_security::current_account_sid().unwrap();
        crate::windows_security::create_store_root(&directory, &account).unwrap();
        let (log, _key) = SecurityLog::create(SecurityLogConfig::new(&directory)).unwrap();
        let state = log.state.lock().unwrap();
        let before = fs::read(&state.current_file_path).unwrap();
        assert!(!before.is_empty());

        let positioned_write = state.current_file.seek_write(b"x", 0);
        let after = fs::read(&state.current_file_path).unwrap();
        assert_eq!(
            &after[..before.len()],
            &before[..],
            "the record was overwritten"
        );
        match positioned_write {
            Ok(_) => assert_eq!(after.len(), before.len() + 1, "the write was not appended"),
            Err(_) => assert_eq!(after, before, "a refused write changed the file"),
        }
    }

    #[test]
    fn record_file_names_round_trip() {
        let path = record_file_path(Path::new("/log"), 42);
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            "security-00000000000000000042.jsonl"
        );
        assert_eq!(
            record_file_first_seq("security-00000000000000000042.jsonl"),
            Some(42)
        );
        assert_eq!(record_file_first_seq("security-42.jsonl"), None);
        assert_eq!(
            record_file_first_seq("security-0000000000000000004a.jsonl"),
            None
        );
        assert_eq!(record_file_first_seq("key.state"), None);
    }

    #[test]
    fn record_keys_evolve_one_way_and_deterministically() {
        let initial = InitialKey(Zeroizing::new([7u8; KEY_BYTES]));
        let third = initial.first_record_key().evolved_to(3);
        let third_again = initial.first_record_key().evolve().evolve();
        assert_eq!(third.for_seq, 3);
        assert_eq!(third.bytes.as_ref(), third_again.bytes.as_ref());
        assert_ne!(third.bytes.as_ref(), initial.0.as_ref());
    }

    #[test]
    fn initial_key_hex_round_trips_and_rejects_other_spellings() {
        let key = InitialKey(Zeroizing::new([0xabu8; KEY_BYTES]));
        let hex = key.to_hex();
        assert_eq!(hex.len(), KEY_BYTES * 2);
        let parsed = InitialKey::from_hex(&format!("{}\n", *hex)).unwrap();
        assert_eq!(parsed.0.as_ref(), key.0.as_ref());
        assert!(InitialKey::from_hex(&hex.to_uppercase()).is_err());
        assert!(InitialKey::from_hex(&hex[..10]).is_err());
    }

    #[test]
    fn hash_member_is_found_even_when_a_field_contains_its_text() {
        let event = SecurityEvent::new(SecurityEventKind::BundleImportRefused, "test")
            .field("error", r#"a value holding ,"hash":" inside"#);
        let body = RecordBody {
            v: RECORD_FORMAT_VERSION,
            seq: 1,
            time: "2026-11-03T00:00:00.000Z",
            source: event.source,
            category: event.kind.category(),
            event: event.kind.name(),
            outcome: event.kind.outcome(),
            fields: &event.fields,
            message: event.kind.message(),
            prev: Sha256Digest::of_bytes(GENESIS),
        };
        let mut line = serde_json::to_vec(&body).unwrap();
        line.pop();
        let hash = Sha256Digest::of_bytes(&line);
        line.extend_from_slice(HASH_MEMBER_START);
        line.extend_from_slice(hash.to_string().as_bytes());
        line.extend_from_slice(b"\",\"mac\":\"");
        line.extend_from_slice(encode_hex(&[0u8; MAC_BYTES]).as_bytes());
        line.extend_from_slice(b"\"}");

        let parsed = parse_record(&line, "test", 1).unwrap();
        assert_eq!(parsed.hash, hash);
        assert_eq!(parsed.seq, 1);
    }
}
