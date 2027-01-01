//! Caller authentication and access rules (specs/0014). Every person and
//! every program that calls the engine logs in and gets a session; every
//! guarded operation takes that session and asks the rules, which are
//! Cedar policies checked against a schema; every login, refusal and
//! change of account, role, rule or setting is recorded in the security
//! log under pseudonyms.

mod accounts;
mod actions;
mod bindings;
mod changes;
mod connections;
mod editor;
#[cfg(fuzzing)]
#[doc(hidden)]
pub mod fuzzing;
#[cfg(test)]
mod lockout_tests;
#[cfg(test)]
mod login_race_tests;
mod model_limits;
mod offered;
mod passwords;
mod policy;
mod principals;
mod program_login;
mod refusal;
mod roles;
mod sampling_values;
mod sessions;
mod site_signing;
mod store;
mod stored_settings;

pub use actions::{Action, OwnedResource, Resource};
pub use bindings::{Binding, PeerAccount, PeerIdentity, client_authority_digest};
pub use changes::LoggedChange;
pub use connections::{
    ApprovedProgram, ConnectedProgram, Connection, ConnectionSource, ConnectionUse,
    ConnectionUsers, ProgramTool,
};
pub use editor::EditorAddress;
pub use model_limits::ModelLimits;
pub use passwords::{MAX_PASSWORD_CHARS, MIN_PASSWORD_CHARS, Password};
pub use principals::PrincipalSummary;
pub use program_login::{CHALLENGE_LIFETIME_SECONDS, Challenge, LOGIN_PAYLOAD_TYPE, LoginPayload};
pub use refusal::{AccessLevel, role_words, roles_named};
pub use roles::{PrincipalKind, ProgramPurpose, Role};
pub use sampling_values::{SamplingValue, SamplingValues};
pub use sessions::{
    CachePrecision, CachePrecisionSetting, ServeDevice, ServePriority, ServeSettings, Session,
    SessionEndReason, SessionId, Settings, SiteProfile, TaskDevice, TaskSettings,
};

use crate::digest::Sha256Digest;
use crate::envelope::verify_envelope_with_keys;
use crate::errors::AccessError;
use crate::keys::{SignerKeyPair, SignerPublicKeys, SiteKey};
use crate::security_log::{SecurityEvent, SecurityEventKind, SecurityLog};
use actions::ResourceEntity;
use bindings::BindingTable;
use chrono::{DateTime, Utc};
use connections::ConnectionTable;
use editor::EditorFile;
use policy::{Outcome, PolicyEngine};
use principals::{Credential, PrincipalRecord, PrincipalTable};
use program_login::{ChallengeCheck, ChallengeTable};
use sessions::SessionTable;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use zeroize::Zeroizing;

const SOURCE: &str = env!("CARGO_PKG_NAME");
const PEPPER_INFO: &[u8] = b"password pepper";
const TAG_KEY_INFO: &[u8] = b"access store";
/// Hashed at start and verified for every login that names no usable
/// person, so the time a refusal takes does not say whether the name
/// exists (CR 1.10).
const DECOY_PASSWORD: &str = "decoy password that is never accepted";

/// Where the access layer reads the time, so tests can move it.
pub trait Clock: Send + Sync {
    fn now(&self) -> DateTime<Utc>;
}

#[derive(Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> DateTime<Utc> {
        Utc::now()
    }
}

pub struct AccessConfig {
    directory: PathBuf,
    site_key: SiteKey,
    log: Arc<SecurityLog>,
    clock: Arc<dyn Clock>,
    serve_device: ServeDevice,
}

impl AccessConfig {
    pub fn new(directory: impl Into<PathBuf>, site_key: SiteKey, log: Arc<SecurityLog>) -> Self {
        Self {
            directory: directory.into(),
            site_key,
            log,
            clock: Arc::new(SystemClock),
            serve_device: ServeSettings::default().device,
        }
    }

    /// The device a new site's language models run on, chosen by setup
    /// from what the machine has (specs/0140, TBR-3).
    pub fn with_serve_device(mut self, device: ServeDevice) -> Self {
        self.serve_device = device;
        self
    }

    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }
}

/// Proof that a check passed, which only `authorize` makes. A guarded
/// operation that cannot hold the access control itself, such as the
/// security log, takes one of these.
pub struct Permit {
    principal: String,
    action: Action,
    resource: OwnedResource,
}

impl Permit {
    pub fn principal(&self) -> &str {
        &self.principal
    }

    pub fn action(&self) -> Action {
        self.action
    }

    pub fn resource(&self) -> &OwnedResource {
        &self.resource
    }
}

impl std::fmt::Debug for Permit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Permit")
            .field("principal", &self.principal)
            .field("action", &self.action)
            .field("resource", &self.resource)
            .finish()
    }
}

struct State {
    principals: PrincipalTable,
    sessions: SessionTable,
    challenges: ChallengeTable,
    site_policy_text: String,
    policies: cedar_policy::PolicySet,
    settings: Settings,
    bindings: BindingTable,
    connections: ConnectionTable,
    editor: EditorFile,
    site_signing_public_keys: Option<SignerPublicKeys>,
}

impl State {
    fn incarnation_of(&self, name: &str) -> Result<u64, AccessError> {
        self.principals
            .incarnation_of(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))
    }
}

enum LoginFailure {
    Refused(&'static str),
    Fault(AccessError),
}

impl From<AccessError> for LoginFailure {
    fn from(error: AccessError) -> Self {
        LoginFailure::Fault(error)
    }
}

/// What opening the settings file changed, for the log.
struct OpenedSettings {
    /// Those now at this release's defaults (specs/0182, RFW-13).
    moved: Vec<&'static str>,
    /// Those this release does not know (specs/0158, SRB-2).
    ignored: Vec<String>,
}

pub struct AccessControl {
    store: store::AccessStore,
    site_key: SiteKey,
    pepper: Zeroizing<[u8; 32]>,
    decoy_phc: String,
    log: Arc<SecurityLog>,
    clock: Arc<dyn Clock>,
    engine: PolicyEngine,
    state: Mutex<State>,
}

impl std::fmt::Debug for AccessControl {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AccessControl")
            .field("directory", &self.store.directory())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
thread_local! {
    /// What a test changes while this thread's next sign-in has its
    /// credential checked and the state is unlocked.
    static DURING_THE_CHECK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn change_during_the_check() {
    if let Some(change) = DURING_THE_CHECK.take() {
        change();
    }
}

impl AccessControl {
    /// Creates the store with exactly one principal, a person holding every
    /// role with the given password (specs/0165, OWN-3).
    pub fn create(
        config: AccessConfig,
        first_security_admin: &str,
        password: &Password,
    ) -> Result<Arc<Self>, AccessError> {
        principals::validate_name(first_security_admin)?;
        let normalised = passwords::normalise(password);
        passwords::check_rules(first_security_admin, &normalised)?;
        let pepper = config.site_key.derive_bytes(PEPPER_INFO)?;
        let phc = passwords::hash(pepper.as_ref(), &normalised)?;
        let first = PrincipalRecord {
            name: first_security_admin.to_string(),
            kind: PrincipalKind::Person,
            purpose: None,
            roles: BTreeSet::from(Role::ALL),
            enabled: true,
            credential: Credential::Password { phc },
            failed_logins: Vec::new(),
            locked_until: None,
        };
        Self::create_store(
            config,
            first,
            BindingTable::default(),
            SiteProfile::Enterprise,
        )
    }

    /// Whether a process, such as a service that is still stopping, holds
    /// the access store in `directory` open (specs/0156, CMD-10).
    pub fn is_in_use(directory: &Path) -> Result<bool, AccessError> {
        store::is_in_use(directory)
    }

    /// Creates a personal site's store (specs/0147, TWI-14): its one
    /// principal is `owner`, a person holding every role who signs in only
    /// as `account`, the computer account that created the site.
    pub fn create_personal(
        config: AccessConfig,
        owner: &str,
        account: PeerAccount,
    ) -> Result<Arc<Self>, AccessError> {
        principals::validate_name(owner)?;
        if !matches!(
            account,
            PeerAccount::Unix { .. } | PeerAccount::Windows { .. }
        ) {
            return Err(AccessError::NetworkBinding);
        }
        let first = PrincipalRecord {
            name: owner.to_string(),
            kind: PrincipalKind::Person,
            purpose: None,
            roles: BTreeSet::from(Role::ALL),
            enabled: true,
            credential: Credential::OperatingSystemAccount,
            failed_logins: Vec::new(),
            locked_until: None,
        };
        let mut bindings = BindingTable::default();
        bindings.set(Binding {
            principal: owner.to_string(),
            account,
            executable_sha256: None,
        });
        Self::create_store(config, first, bindings, SiteProfile::Personal)
    }

    fn create_store(
        config: AccessConfig,
        first: PrincipalRecord,
        bindings: BindingTable,
        profile: SiteProfile,
    ) -> Result<Arc<Self>, AccessError> {
        let first_security_admin = first.name.clone();
        let engine = PolicyEngine::new()?;
        let pepper = config.site_key.derive_bytes(PEPPER_INFO)?;
        let tag_key = config.site_key.derive_hmac_key(TAG_KEY_INFO)?;
        let store = store::AccessStore::create(&config.directory, tag_key)?;
        let mut principals = PrincipalTable::default();
        principals.insert_new(first)?;
        let mut settings = Settings::default();
        settings.serve.device = config.serve_device;
        settings.serve.allow_pull = profile == SiteProfile::Personal;
        // On a person's own machine the engine is the work they asked for,
        // so it computes at normal priority; an enterprise site keeps the
        // idle class so it never slows the site's other software.
        if profile == SiteProfile::Personal {
            settings.serve.compute_priority = ServePriority::Normal;
        }
        settings.profile = profile;
        store.write(
            store::PRINCIPALS_FILE,
            &principals.to_bytes().map_err(AccessError::Serialize)?,
        )?;
        store.write(store::POLICIES_FILE, b"")?;
        store.write(
            store::SETTINGS_FILE,
            &stored_settings::to_bytes(&settings).map_err(AccessError::Serialize)?,
        )?;
        store.write(
            store::BINDINGS_FILE,
            &bindings.to_bytes().map_err(AccessError::Serialize)?,
        )?;
        let policies = engine.combine("")?;
        let decoy_phc = passwords::hash(pepper.as_ref(), DECOY_PASSWORD)?;
        let control = Arc::new(Self {
            store,
            site_key: config.site_key,
            pepper,
            decoy_phc,
            log: config.log,
            clock: config.clock,
            engine,
            state: Mutex::new(State {
                principals,
                sessions: SessionTable::default(),
                challenges: ChallengeTable::default(),
                site_policy_text: String::new(),
                policies,
                settings,
                bindings,
                connections: ConnectionTable::default(),
                editor: EditorFile::default(),
                site_signing_public_keys: None,
            }),
        });
        let admin_pseudonym = control.pseudonym(&first_security_admin)?;
        control.record(
            SecurityEvent::new(SecurityEventKind::AccessStoreCreated, SOURCE)
                .display_field("directory", control.store.directory().display())
                .field("first_security_admin", admin_pseudonym)
                .field("profile", profile.name()),
        )?;
        Ok(control)
    }

    /// Opens the store, refusing one whose files fail their tags or that
    /// has no enabled SecurityAdmin (ACC-3, ACC-21).
    pub fn open(config: AccessConfig) -> Result<Arc<Self>, AccessError> {
        let log = Arc::clone(&config.log);
        match Self::open_unrecorded(config) {
            Ok((control, OpenedSettings { moved, ignored })) => {
                let mut event = SecurityEvent::new(SecurityEventKind::AccessStoreOpened, SOURCE)
                    .display_field("directory", control.store.directory().display());
                if !ignored.is_empty() {
                    event = event.field("ignored_settings", ignored.join(", "));
                }
                if !moved.is_empty() {
                    event = event.field("settings_at_new_defaults", moved.join(", "));
                }
                control.record(event)?;
                Ok(control)
            }
            Err(error) => {
                let event = SecurityEvent::new(SecurityEventKind::AccessStoreOpenRefused, SOURCE)
                    .display_field("error", &error);
                match log.record(event) {
                    Ok(_) => Err(error),
                    Err(log_error) => Err(AccessError::SecurityLogAfterFailure {
                        operation: Box::new(error),
                        log: log_error,
                    }),
                }
            }
        }
    }

    fn open_unrecorded(config: AccessConfig) -> Result<(Arc<Self>, OpenedSettings), AccessError> {
        let engine = PolicyEngine::new()?;
        let pepper = config.site_key.derive_bytes(PEPPER_INFO)?;
        let tag_key = config.site_key.derive_hmac_key(TAG_KEY_INFO)?;
        let store = store::AccessStore::open(&config.directory, tag_key)?;
        let principals =
            PrincipalTable::from_bytes(&store.read(store::PRINCIPALS_FILE)?).map_err(|reason| {
                AccessError::MalformedStore {
                    file: store::PRINCIPALS_FILE,
                    reason,
                }
            })?;
        if principals.enabled_security_admins() == 0 {
            return Err(AccessError::NoSecurityAdmin);
        }
        let site_policy_text =
            String::from_utf8(store.read(store::POLICIES_FILE)?).map_err(|_| {
                AccessError::MalformedStore {
                    file: store::POLICIES_FILE,
                    reason: "the file is not UTF-8".to_string(),
                }
            })?;
        let policies = engine.combine(&site_policy_text)?;
        let stored_settings::StoredSettings {
            settings,
            moved,
            ignored,
        } = stored_settings::from_bytes(&store.read(store::SETTINGS_FILE)?).map_err(|error| {
            AccessError::MalformedStore {
                file: store::SETTINGS_FILE,
                reason: error.to_string(),
            }
        })?;
        settings.validate()?;
        let bindings = if store.exists(store::BINDINGS_FILE)? {
            BindingTable::from_bytes(&store.read(store::BINDINGS_FILE)?).map_err(|reason| {
                AccessError::MalformedStore {
                    file: store::BINDINGS_FILE,
                    reason,
                }
            })?
        } else {
            BindingTable::default()
        };
        let connections = if store.exists(store::CONNECTIONS_FILE)? {
            ConnectionTable::from_bytes(&store.read(store::CONNECTIONS_FILE)?).map_err(
                |reason| AccessError::MalformedStore {
                    file: store::CONNECTIONS_FILE,
                    reason,
                },
            )?
        } else {
            ConnectionTable::default()
        };
        let editor = if store.exists(store::EDITOR_FILE)? {
            EditorFile::from_bytes(&store.read(store::EDITOR_FILE)?).map_err(|reason| {
                AccessError::MalformedStore {
                    file: store::EDITOR_FILE,
                    reason,
                }
            })?
        } else {
            EditorFile::default()
        };
        let site_signing_public_keys = if store.exists(site_signing::SITE_SIGNING_KEY_FILE)? {
            let key_pair = site_signing::unseal(
                &config.site_key,
                &store.read(site_signing::SITE_SIGNING_KEY_FILE)?,
            )?;
            Some(key_pair.public_keys()?)
        } else {
            None
        };
        let decoy_phc = passwords::hash(pepper.as_ref(), DECOY_PASSWORD)?;
        let control = Arc::new(Self {
            store,
            site_key: config.site_key,
            pepper,
            decoy_phc,
            log: config.log,
            clock: config.clock,
            engine,
            state: Mutex::new(State {
                principals,
                sessions: SessionTable::default(),
                challenges: ChallengeTable::default(),
                site_policy_text,
                policies,
                settings,
                bindings,
                connections,
                editor,
                site_signing_public_keys,
            }),
        });
        Ok((control, OpenedSettings { moved, ignored }))
    }

    pub fn directory(&self) -> &Path {
        self.store.directory()
    }

    pub fn log(&self) -> &Arc<SecurityLog> {
        &self.log
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    pub fn site_key(&self) -> &SiteKey {
        &self.site_key
    }

    /// The pseudonym under which a principal appears in every log (ACC-22).
    pub fn pseudonym(&self, principal_name: &str) -> Result<String, AccessError> {
        Ok(self.site_key.pseudonym(principal_name)?)
    }

    pub fn settings(&self) -> Settings {
        self.lock_state().settings.clone()
    }

    // ----- login -----

    /// A person's login (ACC-7). Every refusal is the same error; the log
    /// holds the reason.
    pub fn login_person(&self, name: &str, password: &Password) -> Result<Session, AccessError> {
        let now = self.clock.now();
        let normalised = passwords::normalise(password);
        let outcome = self.try_login_person(name, &normalised, now);
        self.finish_login(name, PrincipalKind::Person, outcome)
    }

    fn try_login_person(
        &self,
        name: &str,
        normalised: &str,
        now: DateTime<Utc>,
    ) -> Result<Session, LoginFailure> {
        let stored_phc = {
            let state = self.lock_state();
            match state.principals.get(name) {
                None => Err("unknown principal"),
                Some(record) if record.kind != PrincipalKind::Person => Err("not a person"),
                Some(record) if !record.enabled => Err("principal is disabled"),
                Some(record) if record.is_locked(now) => {
                    return Err(LoginFailure::Refused("principal is locked"));
                }
                Some(record) => match &record.credential {
                    Credential::Password { phc } => Ok(phc.clone()),
                    Credential::Keys { .. } => Err("person has no password"),
                    Credential::OperatingSystemAccount => {
                        Err("person signs in as their computer account")
                    }
                },
            }
        };
        let (phc, refusal) = match stored_phc {
            Ok(phc) => (phc, None),
            Err(reason) => (self.decoy_phc.clone(), Some(reason)),
        };
        let matches = passwords::verify(self.pepper.as_ref(), normalised, &phc)?;
        #[cfg(test)]
        change_during_the_check();
        if let Some(reason) = refusal {
            return Err(LoginFailure::Refused(reason));
        }
        let mut state = self.lock_state();
        // The lock was let go for the password check, which takes long
        // enough for an administrator to disable the principal, or for its
        // lock or its password to change. What was checked is then no
        // longer what the store holds (specs/0120, LCS-29).
        if !Self::still_holds_password(&state, name, &phc, now) {
            return Err(LoginFailure::Refused(
                "the principal changed during the login",
            ));
        }
        if !matches {
            self.note_wrong_password(&mut state, name, now)?;
            return Err(LoginFailure::Refused("wrong password"));
        }
        let Some(record) = state.principals.get(name) else {
            return Err(LoginFailure::Refused("unknown principal"));
        };
        if record.has_failures() {
            self.change_principals(&mut state, |principals| {
                principals.existing_mut(name)?.clear_failures();
                Ok(())
            })?;
        }
        self.end_expired_sessions(&mut state, now)?;
        let limit = state.settings.max_person_sessions as usize;
        while state.sessions.count_of_principal(name) >= limit {
            let Some(oldest) = state.sessions.oldest_of_principal(name) else {
                break;
            };
            self.end_session_in(&mut state, oldest, SessionEndReason::Displaced)?;
        }
        let incarnation = state.incarnation_of(name)?;
        Ok(state
            .sessions
            .open(name, incarnation, PrincipalKind::Person, now)?)
    }

    /// Whether `name` is still an enabled, unlocked person whose password
    /// is the one `phc` was read from.
    fn still_holds_password(state: &State, name: &str, phc: &str, now: DateTime<Utc>) -> bool {
        state.principals.get(name).is_some_and(|record| {
            record.enabled
                && !record.is_locked(now)
                && matches!(&record.credential, Credential::Password { phc: held } if held == phc)
        })
    }

    /// Whether `name` is still an enabled program whose keys are the ones
    /// `keys_json` holds.
    fn still_holds_keys(state: &State, name: &str, keys_json: &str) -> bool {
        state.principals.get(name).is_some_and(|record| {
            record.enabled
                && record.kind == PrincipalKind::Program
                && matches!(&record.credential, Credential::Keys { keys_json: held } if held == keys_json)
        })
    }

    /// Counts a wrong password against a person, at a login or at a change
    /// of their own password alike, and at the fifth within the window
    /// locks the principal and ends its sessions (ACC-8; specs/0120,
    /// LCS-28).
    fn note_wrong_password(
        &self,
        state: &mut State,
        name: &str,
        now: DateTime<Utc>,
    ) -> Result<(), AccessError> {
        if state.principals.get(name).is_none() {
            return Ok(());
        }
        let (locked, locked_until) = self.change_principals(state, |principals| {
            let record = principals.existing_mut(name)?;
            let locked = record.note_failed_login(now);
            Ok((locked, record.locked_until))
        })?;
        if locked {
            let pseudonym = self.pseudonym(name)?;
            self.record(
                SecurityEvent::new(SecurityEventKind::PrincipalLocked, SOURCE)
                    .field("subject", pseudonym)
                    .display_field(
                        "locked_until",
                        locked_until
                            .map(|until| until.to_rfc3339())
                            .unwrap_or_default(),
                    ),
            )?;
            self.end_sessions_of(state, name, SessionEndReason::PrincipalLocked)?;
        }
        Ok(())
    }

    /// A challenge for a program to sign (ACC-10).
    pub fn challenge(&self) -> Result<Challenge, AccessError> {
        let now = self.clock.now();
        self.lock_state().challenges.issue(now, self.log.log_id())
    }

    /// A program's login with the envelope it signed over a challenge
    /// (ACC-11).
    pub fn login_program(&self, name: &str, envelope: &[u8]) -> Result<Session, AccessError> {
        let now = self.clock.now();
        let outcome = self.try_login_program(name, envelope, now);
        self.finish_login(name, PrincipalKind::Program, outcome)
    }

    fn try_login_program(
        &self,
        name: &str,
        envelope: &[u8],
        now: DateTime<Utc>,
    ) -> Result<Session, LoginFailure> {
        let keys_json = {
            let state = self.lock_state();
            match state.principals.get(name) {
                None => return Err(LoginFailure::Refused("unknown principal")),
                Some(record) if record.kind != PrincipalKind::Program => {
                    return Err(LoginFailure::Refused("not a program"));
                }
                Some(record) if !record.enabled => {
                    return Err(LoginFailure::Refused("principal is disabled"));
                }
                Some(record) => match &record.credential {
                    Credential::Keys { keys_json } => keys_json.clone(),
                    Credential::Password { .. } | Credential::OperatingSystemAccount => {
                        return Err(LoginFailure::Refused("program has no keys"));
                    }
                },
            }
        };
        let keys = SignerPublicKeys::from_json(keys_json.as_bytes()).map_err(AccessError::Key)?;
        let payload = match verify_envelope_with_keys(envelope, LOGIN_PAYLOAD_TYPE, &keys) {
            Ok(payload) => payload,
            Err(_) => return Err(LoginFailure::Refused("envelope does not verify")),
        };
        let Ok(payload) = serde_json::from_slice::<LoginPayload>(&payload) else {
            return Err(LoginFailure::Refused("payload is malformed"));
        };
        if payload.principal != name {
            return Err(LoginFailure::Refused("payload names another principal"));
        }
        if payload.challenge.log_id != self.log.log_id() {
            return Err(LoginFailure::Refused("challenge is for another engine"));
        }
        let Some(nonce) = payload.nonce() else {
            return Err(LoginFailure::Refused("challenge is malformed"));
        };
        #[cfg(test)]
        change_during_the_check();
        let mut state = self.lock_state();
        match state.challenges.take(&nonce, now) {
            ChallengeCheck::Accepted => {}
            ChallengeCheck::Unknown => {
                return Err(LoginFailure::Refused("unknown or used challenge"));
            }
            ChallengeCheck::Expired => return Err(LoginFailure::Refused("expired challenge")),
        }
        // The lock was let go for the signature check. The keys that were
        // checked may have been replaced meanwhile, which ended the
        // sessions there were (specs/0120, LCS-30).
        if !Self::still_holds_keys(&state, name, &keys_json) {
            return Err(LoginFailure::Refused(
                "the principal changed during the login",
            ));
        }
        self.end_expired_sessions(&mut state, now)?;
        let incarnation = state.incarnation_of(name)?;
        Ok(state
            .sessions
            .open(name, incarnation, PrincipalKind::Program, now)?)
    }

    fn finish_login(
        &self,
        name: &str,
        kind: PrincipalKind,
        outcome: Result<Session, LoginFailure>,
    ) -> Result<Session, AccessError> {
        let pseudonym = self.pseudonym(name)?;
        match outcome {
            Ok(session) => {
                self.record(
                    SecurityEvent::new(SecurityEventKind::LoginSucceeded, SOURCE)
                        .field("principal", pseudonym)
                        .field("kind", kind.name())
                        .field("session", session.id().to_string()),
                )?;
                Ok(session)
            }
            Err(LoginFailure::Refused(reason)) => {
                self.record(
                    SecurityEvent::new(SecurityEventKind::LoginRefused, SOURCE)
                        .field("principal", pseudonym)
                        .field("kind", kind.name())
                        .field("reason", reason),
                )?;
                Err(AccessError::LoginRefused)
            }
            Err(LoginFailure::Fault(error)) => Err(error),
        }
    }

    // ----- sessions -----

    /// Ends the caller's own session.
    pub fn logout(&self, session: &Session) -> Result<(), AccessError> {
        self.end_session(session, session.id())
    }

    /// Ends a session: one's own, or any as a SecurityAdmin (ACC-13).
    pub fn end_session(&self, session: &Session, target: SessionId) -> Result<(), AccessError> {
        let target_principal = {
            let state = self.lock_state();
            state
                .sessions
                .get(target)
                .map(|open| open.principal().to_string())
                .ok_or_else(|| AccessError::UnknownSession(target.to_string()))?
        };
        self.authorize(
            session,
            Action::EndSession,
            Resource::Principal(&target_principal),
        )?;
        let reason = if target == session.id() {
            SessionEndReason::LoggedOut
        } else {
            SessionEndReason::EndedByAdmin
        };
        let mut state = self.lock_state();
        if state.sessions.get(target).is_none() {
            return Err(AccessError::UnknownSession(target.to_string()));
        }
        self.end_session_in(&mut state, target, reason)
    }

    /// Whether a session is still open, ending and recording it when its
    /// time ran out or its principal is no longer usable (ACC-13). The
    /// service checks browser sessions with it (specs/0042, CON-2).
    pub fn check_session(&self, session: &Session) -> Result<(), AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)
    }

    /// Checks the session is open and its principal is still usable,
    /// ending it when not (ACC-13).
    fn live_session(
        &self,
        state: &mut State,
        session: &Session,
        now: DateTime<Utc>,
    ) -> Result<(), AccessError> {
        match state.sessions.touch(session.id(), &state.settings, now) {
            Ok(_) => {}
            Err(Some(reason)) => {
                self.record_session_ended(session, reason)?;
                return Err(AccessError::SessionEnded);
            }
            Err(None) => return Err(AccessError::SessionEnded),
        }
        let principal_state = match state.principals.get(session.principal()) {
            None => Some(SessionEndReason::PrincipalRemoved),
            Some(record) if !record.enabled => Some(SessionEndReason::PrincipalDisabled),
            Some(record) if record.is_locked(now) => Some(SessionEndReason::PrincipalLocked),
            Some(_) => None,
        };
        if let Some(reason) = principal_state {
            self.end_session_in(state, session.id(), reason)?;
            return Err(AccessError::SessionEnded);
        }
        Ok(())
    }

    /// Ends every session whose limits ran out under the limit that ended
    /// it, so a login counts and displaces open sessions only (specs/0144,
    /// LCF-26).
    fn end_expired_sessions(
        &self,
        state: &mut State,
        now: DateTime<Utc>,
    ) -> Result<(), AccessError> {
        for (session, reason) in state.sessions.remove_expired(&state.settings, now) {
            self.record_session_ended(&session, reason)?;
        }
        Ok(())
    }

    fn end_session_in(
        &self,
        state: &mut State,
        id: SessionId,
        reason: SessionEndReason,
    ) -> Result<(), AccessError> {
        if let Some(session) = state.sessions.remove(id) {
            self.record_session_ended(&session, reason)?;
        }
        Ok(())
    }

    fn end_sessions_of(
        &self,
        state: &mut State,
        principal: &str,
        reason: SessionEndReason,
    ) -> Result<(), AccessError> {
        self.end_sessions_of_except(state, principal, None, reason)
    }

    /// Ends the principal's sessions, all but `kept`: the session a person
    /// changes their own password from stays open.
    fn end_sessions_of_except(
        &self,
        state: &mut State,
        principal: &str,
        kept: Option<SessionId>,
        reason: SessionEndReason,
    ) -> Result<(), AccessError> {
        for id in state.sessions.of_principal(principal) {
            if Some(id) != kept {
                self.end_session_in(state, id, reason)?;
            }
        }
        Ok(())
    }

    fn record_session_ended(
        &self,
        session: &Session,
        reason: SessionEndReason,
    ) -> Result<(), AccessError> {
        let pseudonym = self.pseudonym(session.principal())?;
        self.record(
            SecurityEvent::new(SecurityEventKind::SessionEnded, SOURCE)
                .field("principal", pseudonym)
                .field("session", session.id().to_string())
                .field("reason", reason.name()),
        )
    }

    // ----- the check -----

    /// The guarded operations' check (ACC-15, ACC-19).
    pub fn authorize(
        &self,
        session: &Session,
        action: Action,
        resource: Resource<'_>,
    ) -> Result<Permit, AccessError> {
        let now = self.clock.now();
        let mut state = self.lock_state();
        self.live_session(&mut state, session, now)?;
        let state = &*state;
        let principal = state
            .principals
            .get(session.principal())
            .ok_or_else(|| AccessError::UnknownPrincipal(session.principal().to_string()))?;
        let held_roles = (principal.kind == PrincipalKind::Person).then(|| principal.roles.clone());
        let (resource_entity, target) = match resource {
            Resource::Engine => (ResourceEntity::Engine, None),
            Resource::Task(name) => (ResourceEntity::Task(name.to_string()), None),
            Resource::Model(name) => (ResourceEntity::Model(name.to_string()), None),
            Resource::Connection(name) => {
                let connection = state
                    .connections
                    .get(name)
                    .ok_or_else(|| AccessError::UnknownConnection(name.to_string()))?;
                (connection.to_entity(name, &state.principals), None)
            }
            Resource::Principal(name) => {
                let target = state
                    .principals
                    .get(name)
                    .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))?;
                (
                    ResourceEntity::Principal {
                        name: name.to_string(),
                        kind: target.kind,
                    },
                    Some(target),
                )
            }
        };
        let outcome = self.engine.decide(
            &state.policies,
            principal,
            action,
            &resource_entity,
            target,
            now,
        )?;
        let owned = resource.to_owned();
        let pseudonym = self.pseudonym(session.principal())?;
        match outcome {
            Outcome::Allowed { policies } => {
                if action.is_recorded_when_permitted() {
                    self.record(
                        SecurityEvent::new(SecurityEventKind::AccessPermitted, SOURCE)
                            .field("principal", pseudonym)
                            .field("action", action.name())
                            .display_field("resource", &owned)
                            .field("policies", policies.join(" ")),
                    )?;
                }
                Ok(Permit {
                    principal: session.principal().to_string(),
                    action,
                    resource: owned,
                })
            }
            Outcome::Denied { policies } => {
                self.record(
                    SecurityEvent::new(SecurityEventKind::AccessRefused, SOURCE)
                        .field("principal", pseudonym)
                        .field("action", action.name())
                        .display_field("resource", &owned)
                        .field("policies", policies.join(" ")),
                )?;
                Err(AccessError::Refused {
                    message: refusal::message(
                        session.principal(),
                        held_roles.as_ref(),
                        action,
                        &owned,
                    ),
                    principal: session.principal().to_string(),
                    action,
                    resource: owned,
                })
            }
            Outcome::Errored { policies, errors } => {
                self.record(
                    SecurityEvent::new(SecurityEventKind::PolicyError, SOURCE)
                        .field("principal", pseudonym)
                        .field("action", action.name())
                        .display_field("resource", &owned)
                        .field("policies", policies.join(" "))
                        .field("errors", errors.join("; ")),
                )?;
                Err(AccessError::Refused {
                    message: refusal::message(
                        session.principal(),
                        held_roles.as_ref(),
                        action,
                        &owned,
                    ),
                    principal: session.principal().to_string(),
                    action,
                    resource: owned,
                })
            }
        }
    }

    // ----- principals (ACC-4, ACC-5) -----

    pub fn create_program(
        &self,
        admin: &Session,
        name: &str,
        purpose: ProgramPurpose,
        keys: &SignerPublicKeys,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        principals::validate_name(name)?;
        let keys_json = String::from_utf8(keys.to_json()?).map_err(|_| AccessError::Policy {
            reason: "the key file is not UTF-8".to_string(),
        })?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            principals.insert_new(PrincipalRecord {
                name: name.to_string(),
                kind: PrincipalKind::Program,
                purpose: Some(purpose),
                roles: BTreeSet::new(),
                enabled: true,
                credential: Credential::Keys { keys_json },
                failed_logins: Vec::new(),
                locked_until: None,
            })
        })?;
        self.record_change(admin, name, SecurityEventKind::PrincipalCreated, |event| {
            event
                .field("kind", PrincipalKind::Program.name())
                .field("purpose", purpose.name())
                .field("ed25519_key", keys.ed25519_key_id())
                .field("ml_dsa_65_key", keys.ml_dsa_65_key_id())
        })
    }

    pub fn remove_principal(&self, admin: &Session, name: &str) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let mut state = self.lock_state();
        let record = state
            .principals
            .get(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))?;
        if record.is_enabled_security_admin() && state.principals.enabled_security_admins() == 1 {
            return Err(AccessError::LastSecurityAdmin);
        }
        // The bindings go first: a binding left behind by a removal cut
        // off between the two files would log in a principal created later
        // under the same name (specs/0144, LCF-26).
        let removed_bindings =
            self.change_bindings(
                &mut state,
                |bindings| Ok(bindings.remove_of_principal(name)),
            )?;
        self.replace_connection_user(&mut state, name, None)?;
        self.change_principals(&mut state, |principals| {
            principals
                .remove(name)
                .map(|_| ())
                .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))
        })?;
        self.end_sessions_of(&mut state, name, SessionEndReason::PrincipalRemoved)?;
        drop(state);
        for binding in &removed_bindings {
            self.record_binding_change(
                admin,
                name,
                &binding.account,
                "removed",
                binding.executable_sha256.is_some(),
            )?;
        }
        self.record_change(admin, name, SecurityEventKind::PrincipalRemoved, |event| {
            event
        })
    }

    /// Turns a personal site into an enterprise site (specs/0147, TWI-10):
    /// `admin` becomes its administrator, holding every role, with
    /// `password`, and the owner, whose session this is, is removed with
    /// their binding. Models, logs
    /// and records stay as they are.
    pub fn become_enterprise(
        &self,
        owner: &Session,
        admin: &str,
        password: &Password,
    ) -> Result<(), AccessError> {
        if self.settings().profile != SiteProfile::Personal {
            return Err(AccessError::ProfileChange);
        }
        self.add_person(owner, admin, password, &BTreeSet::from(Role::ALL))?;
        {
            let mut state = self.lock_state();
            let mut settings = state.settings.clone();
            settings.profile = SiteProfile::Enterprise;
            self.store.write(
                store::SETTINGS_FILE,
                &stored_settings::to_bytes(&settings).map_err(AccessError::Serialize)?,
            )?;
            state.settings = settings;
        }
        self.close_editor_address(owner)?;
        let pseudonym = self.pseudonym(owner.principal())?;
        self.record(
            SecurityEvent::new(SecurityEventKind::SettingsChanged, SOURCE)
                .field("principal", pseudonym)
                .field("profile", SiteProfile::Enterprise.name()),
        )?;
        let owner_name = owner.principal().to_string();
        self.replace_connection_user(&mut self.lock_state(), &owner_name, Some(admin))?;
        self.remove_principal(owner, &owner_name)
    }

    /// Whether the principal a cache owner key names still exists, is
    /// enabled and is the same principal the key was made for. The
    /// service asks this for the owners whose prompts a model still holds,
    /// to drop those of one that is gone (specs/0063 PCH-8, specs/0077
    /// EFM-4).
    pub fn cache_owner_is_current(&self, owner: &str) -> bool {
        let Some((name, incarnation)) = sessions::parse_cache_owner_key(owner) else {
            return false;
        };
        let state = self.lock_state();
        state.principals.incarnation_of(name) == Some(incarnation)
            && state
                .principals
                .get(name)
                .is_some_and(|record| record.enabled)
    }

    pub fn set_enabled(
        &self,
        admin: &Session,
        name: &str,
        enabled: bool,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let mut state = self.lock_state();
        let record = state
            .principals
            .get(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))?;
        if !enabled
            && record.is_enabled_security_admin()
            && state.principals.enabled_security_admins() == 1
        {
            return Err(AccessError::LastSecurityAdmin);
        }
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.enabled = enabled;
            Ok(())
        })?;
        if !enabled {
            self.end_sessions_of(&mut state, name, SessionEndReason::PrincipalDisabled)?;
        }
        let kind = if enabled {
            SecurityEventKind::PrincipalEnabled
        } else {
            SecurityEventKind::PrincipalDisabled
        };
        self.record_change(admin, name, kind, |event| event)
    }

    /// Ends a lock early (ACC-8).
    pub fn unlock(&self, admin: &Session, name: &str) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.clear_failures();
            Ok(())
        })?;
        self.record_change(admin, name, SecurityEventKind::PrincipalUnlocked, |event| {
            event
        })
    }

    pub fn set_password(
        &self,
        admin: &Session,
        name: &str,
        password: &Password,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let normalised = passwords::normalise(password);
        passwords::check_rules(name, &normalised)?;
        let phc = passwords::hash(self.pepper.as_ref(), &normalised)?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            let record = principals.existing_mut(name)?;
            if record.kind != PrincipalKind::Person {
                return Err(AccessError::NotAPerson(name.to_string()));
            }
            record.credential = Credential::Password { phc };
            record.clear_failures();
            Ok(())
        })?;
        self.record_change(admin, name, SecurityEventKind::CredentialChanged, |event| {
            event.field("credential", "password")
        })?;
        // Whoever held the old password holds no session any more; an
        // administrator setting their own keeps the session they set it
        // from (specs/0120, LCS-30).
        let kept = (admin.principal() == name).then(|| admin.id());
        self.end_sessions_of_except(&mut state, name, kept, SessionEndReason::CredentialChanged)
    }

    /// A person's change of their own password (ACC-23, `ChangePassword`).
    pub fn change_own_password(
        &self,
        session: &Session,
        current: &Password,
        new: &Password,
    ) -> Result<(), AccessError> {
        self.authorize(
            session,
            Action::ChangePassword,
            Resource::Principal(session.principal()),
        )?;
        let name = session.principal();
        let current_normalised = passwords::normalise(current);
        let new_normalised = passwords::normalise(new);
        passwords::check_rules(name, &new_normalised)?;
        let stored_phc = {
            let state = self.lock_state();
            match state.principals.get(name).map(|record| &record.credential) {
                Some(Credential::Password { phc }) => phc.clone(),
                _ => return Err(AccessError::NotAPerson(name.to_string())),
            }
        };
        if !passwords::verify(self.pepper.as_ref(), &current_normalised, &stored_phc)? {
            // A wrong current password is a wrong password: without the
            // count, a session left open would let anyone at it guess the
            // password with no limit (specs/0120, LCS-28).
            let now = self.clock.now();
            let mut state = self.lock_state();
            if Self::still_holds_password(&state, name, &stored_phc, now) {
                self.note_wrong_password(&mut state, name, now)?;
            }
            return Err(AccessError::LoginRefused);
        }
        let phc = passwords::hash(self.pepper.as_ref(), &new_normalised)?;
        let mut state = self.lock_state();
        // The password that was checked may have been replaced while the
        // new one was hashed.
        if !Self::still_holds_password(&state, name, &stored_phc, self.clock.now()) {
            return Err(AccessError::LoginRefused);
        }
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.credential = Credential::Password { phc };
            Ok(())
        })?;
        self.record_change(
            session,
            name,
            SecurityEventKind::CredentialChanged,
            |event| event.field("credential", "password"),
        )?;
        self.end_sessions_of_except(
            &mut state,
            name,
            Some(session.id()),
            SessionEndReason::CredentialChanged,
        )
    }

    pub fn register_program_keys(
        &self,
        admin: &Session,
        name: &str,
        keys: &SignerPublicKeys,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let keys_json = String::from_utf8(keys.to_json()?).map_err(|_| AccessError::Policy {
            reason: "the key file is not UTF-8".to_string(),
        })?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            let record = principals.existing_mut(name)?;
            if record.kind != PrincipalKind::Program {
                return Err(AccessError::NotAProgram(name.to_string()));
            }
            record.credential = Credential::Keys { keys_json };
            Ok(())
        })?;
        self.record_change(admin, name, SecurityEventKind::CredentialChanged, |event| {
            event
                .field("credential", "keys")
                .field("ed25519_key", keys.ed25519_key_id())
                .field("ml_dsa_65_key", keys.ml_dsa_65_key_id())
        })?;
        self.end_sessions_of(&mut state, name, SessionEndReason::CredentialChanged)
    }

    pub fn assign_role(&self, admin: &Session, name: &str, role: Role) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageRoles, Resource::Engine)?;
        let mut state = self.lock_state();
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.roles.insert(role);
            Ok(())
        })?;
        self.record_change(admin, name, SecurityEventKind::RoleAssigned, |event| {
            event.field("role", role.name())
        })
    }

    pub fn revoke_role(&self, admin: &Session, name: &str, role: Role) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageRoles, Resource::Engine)?;
        let mut state = self.lock_state();
        let record = state
            .principals
            .get(name)
            .ok_or_else(|| AccessError::UnknownPrincipal(name.to_string()))?;
        if role == Role::SecurityAdmin
            && record.is_enabled_security_admin()
            && state.principals.enabled_security_admins() == 1
        {
            return Err(AccessError::LastSecurityAdmin);
        }
        self.change_principals(&mut state, |principals| {
            principals.existing_mut(name)?.roles.remove(&role);
            Ok(())
        })?;
        self.record_change(admin, name, SecurityEventKind::RoleRevoked, |event| {
            event.field("role", role.name())
        })
    }

    /// Every principal without its credential, for a SecurityAdmin.
    pub fn principals(&self, admin: &Session) -> Result<Vec<PrincipalSummary>, AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let now = self.clock.now();
        Ok(self.lock_state().principals.summaries(now))
    }

    // ----- rules and settings (ACC-18) -----

    pub fn site_policies(&self, admin: &Session) -> Result<String, AccessError> {
        self.authorize(admin, Action::ChangePolicy, Resource::Engine)?;
        Ok(self.lock_state().site_policy_text.clone())
    }

    pub fn set_site_policies(&self, admin: &Session, text: &str) -> Result<(), AccessError> {
        self.authorize(admin, Action::ChangePolicy, Resource::Engine)?;
        let policies = self.engine.combine(text)?;
        let mut state = self.lock_state();
        self.store.write(store::POLICIES_FILE, text.as_bytes())?;
        state.site_policy_text = text.to_string();
        state.policies = policies;
        let pseudonym = self.pseudonym(admin.principal())?;
        self.record(
            SecurityEvent::new(SecurityEventKind::PolicyChanged, SOURCE)
                .field("principal", pseudonym)
                .field("policies_digest", Sha256Digest::of_bytes(text.as_bytes()))
                .field("bytes", text.len() as u64),
        )
    }

    pub fn set_settings(&self, session: &Session, settings: Settings) -> Result<(), AccessError> {
        self.authorize(session, Action::ChangeSettings, Resource::Engine)?;
        settings.validate()?;
        let mut state = self.lock_state();
        if settings.profile != state.settings.profile {
            return Err(AccessError::ProfileChange);
        }
        self.store.write(
            store::SETTINGS_FILE,
            &stored_settings::to_bytes(&settings).map_err(AccessError::Serialize)?,
        )?;
        let sampling_changes = sampling_values::changes_to_log(
            &state.settings.serve.sampling_values,
            &settings.serve.sampling_values,
        );
        state.settings = settings.clone();
        let pseudonym = self.pseudonym(session.principal())?;
        self.record(
            SecurityEvent::new(SecurityEventKind::SettingsChanged, SOURCE)
                .field("principal", pseudonym.clone())
                .field(
                    "person_idle_minutes",
                    u64::from(settings.person_idle_minutes),
                )
                .field(
                    "person_lifetime_hours",
                    u64::from(settings.person_lifetime_hours),
                )
                .field(
                    "program_idle_minutes",
                    u64::from(settings.program_idle_minutes),
                )
                .field(
                    "program_lifetime_hours",
                    u64::from(settings.program_lifetime_hours),
                )
                .field(
                    "max_person_sessions",
                    u64::from(settings.max_person_sessions),
                )
                .field(
                    "serve_max_loaded_models",
                    u64::from(settings.serve.max_loaded_models),
                )
                .display_field(
                    "serve_keep_alive_seconds",
                    settings.serve.keep_alive_seconds,
                )
                .field(
                    "serve_max_response_tokens",
                    u64::from(settings.serve.max_response_tokens),
                )
                .field("serve_repack", settings.serve.repack)
                .field(
                    "serve_cache_precision",
                    settings.serve.cache_precision.as_str(),
                ),
        )?;
        for change in sampling_changes {
            let event = SecurityEvent::new(SecurityEventKind::SettingsChanged, SOURCE)
                .field("principal", pseudonym.clone())
                .field("model", change.model)
                .field("change", change.change);
            let event = change
                .values
                .into_iter()
                .fold(event, |event, (name, value)| event.field(name, value));
            self.record(event)?;
        }
        Ok(())
    }

    // ----- peer bindings (specs/0015, SRV-4, SRV-5) -----

    /// The binding of a connecting account, if a SecurityAdmin made one.
    /// The service reads it to decide whether the executable must be
    /// hashed before `login_bound`.
    pub fn peer_binding(&self, account: &PeerAccount) -> Option<Binding> {
        self.lock_state().bindings.get(account).cloned()
    }

    pub fn bindings(&self, admin: &Session) -> Result<Vec<Binding>, AccessError> {
        self.authorize(admin, Action::ManageBindings, Resource::Engine)?;
        Ok(self.lock_state().bindings.all())
    }

    /// Sets a binding, replacing any binding of the same account (SRV-5).
    pub fn set_binding(&self, admin: &Session, binding: Binding) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageBindings, Resource::Engine)?;
        if matches!(binding.account, PeerAccount::Network { .. }) {
            return Err(AccessError::NetworkBinding);
        }
        let mut state = self.lock_state();
        match state.principals.get(&binding.principal) {
            None => return Err(AccessError::UnknownPrincipal(binding.principal.clone())),
            Some(record) if record.kind != PrincipalKind::Program => {
                return Err(AccessError::NotAProgram(binding.principal.clone()));
            }
            Some(_) => {}
        }
        let account = binding.account.clone();
        let pinned = binding.executable_sha256.is_some();
        let principal = binding.principal.clone();
        self.change_bindings(&mut state, |bindings| {
            bindings.set(binding);
            Ok(())
        })?;
        self.record_binding_change(admin, &principal, &account, "set", pinned)
    }

    pub fn remove_binding(
        &self,
        admin: &Session,
        account: &PeerAccount,
    ) -> Result<(), AccessError> {
        self.authorize(admin, Action::ManageBindings, Resource::Engine)?;
        let mut state = self.lock_state();
        let removed = self.change_bindings(&mut state, |bindings| bindings.remove(account))?;
        self.record_binding_change(admin, &removed.principal, account, "removed", false)
    }

    /// A program's login by the account its connection comes from (SRV-4).
    /// `executable_sha256` is the hash of the connecting process's
    /// executable when the binding pins one; the service computes it only
    /// then.
    pub fn login_bound(
        &self,
        peer: &PeerIdentity,
        executable_sha256: Option<Sha256Digest>,
    ) -> Result<Session, AccessError> {
        let now = self.clock.now();
        let account_pseudonym = self.pseudonym(&peer.account.to_string())?;
        let address_pseudonym = match &peer.network_address {
            Some(address) => Some(self.pseudonym(address)?),
            None => None,
        };
        // A certificate peer's authority digest is public, so it is
        // recorded as it is beside the pseudonymised address (PCC-8).
        let authority = match &peer.account {
            PeerAccount::ClientAuthority { authority } => Some(authority.to_string()),
            _ => None,
        };
        let with_address = |event: SecurityEvent| {
            let event = match &address_pseudonym {
                Some(address) => event.field("address", address.clone()),
                None => event,
            };
            match &authority {
                Some(authority) => event.field("authority", authority.clone()),
                None => event,
            }
        };
        let mut state = self.lock_state();
        let Some(binding) = state.bindings.get(&peer.account).cloned() else {
            drop(state);
            let certificate = matches!(peer.account, PeerAccount::ClientAuthority { .. });
            self.record(with_address(
                SecurityEvent::new(SecurityEventKind::LoginRefused, SOURCE)
                    .field("peer", account_pseudonym)
                    .field("kind", PrincipalKind::Program.name())
                    .field(
                        "reason",
                        if certificate {
                            "unbound certificate"
                        } else {
                            "unbound peer"
                        },
                    ),
            ))?;
            return Err(if certificate {
                AccessError::UnboundCertificate(peer.account.to_string())
            } else {
                AccessError::UnboundPeer(peer.account.to_string())
            });
        };
        // A personal site's owner is a person bound to the computer account
        // that created the site (TWI-14); every other binding names a program.
        let owner = state.is_owner(&binding.principal);
        let kind = if owner {
            PrincipalKind::Person
        } else {
            PrincipalKind::Program
        };
        let refusal = match state.principals.get(&binding.principal) {
            None => Some("unknown principal"),
            Some(record) if record.kind != PrincipalKind::Program && !owner => {
                Some("not a program")
            }
            Some(record) if !record.enabled => Some("principal is disabled"),
            Some(_) => match binding.executable_sha256 {
                Some(expected) if executable_sha256 != Some(expected) => {
                    Some("executable does not match the binding")
                }
                _ => None,
            },
        };
        if refusal.is_none() {
            self.end_expired_sessions(&mut state, now)?;
        }
        let outcome = match refusal {
            Some(reason) => Err(LoginFailure::Refused(reason)),
            None => state
                .incarnation_of(&binding.principal)
                .and_then(|incarnation| {
                    state
                        .sessions
                        .open(&binding.principal, incarnation, kind, now)
                })
                .map_err(LoginFailure::Fault),
        };
        drop(state);
        let pseudonym = self.pseudonym(&binding.principal)?;
        match outcome {
            Ok(session) => {
                self.record(with_address(
                    SecurityEvent::new(SecurityEventKind::LoginSucceeded, SOURCE)
                        .field("principal", pseudonym)
                        .field("kind", kind.name())
                        .field("session", session.id().to_string())
                        .field("reason", "bound")
                        .field("peer", account_pseudonym),
                ))?;
                Ok(session)
            }
            Err(LoginFailure::Refused(reason)) => {
                self.record(with_address(
                    SecurityEvent::new(SecurityEventKind::LoginRefused, SOURCE)
                        .field("principal", pseudonym)
                        .field("kind", kind.name())
                        .field("reason", reason)
                        .field("peer", account_pseudonym),
                ))?;
                Err(AccessError::LoginRefused)
            }
            Err(LoginFailure::Fault(error)) => Err(error),
        }
    }

    // ----- the site signing key (specs/0015, SRV-23) -----

    /// Generates the site's signing key pair once, for a SecurityAdmin.
    pub fn create_site_signing_key(
        &self,
        admin: &Session,
    ) -> Result<SignerPublicKeys, AccessError> {
        self.authorize(admin, Action::ManagePrincipals, Resource::Engine)?;
        let mut state = self.lock_state();
        if state.site_signing_public_keys.is_some()
            || self.store.exists(site_signing::SITE_SIGNING_KEY_FILE)?
        {
            return Err(AccessError::SiteSigningKeyExists);
        }
        let key_pair = SignerKeyPair::generate()?;
        let public_keys = key_pair.public_keys()?;
        let sealed = site_signing::seal(&self.site_key, &key_pair)?;
        self.store
            .write(site_signing::SITE_SIGNING_KEY_FILE, &sealed)?;
        state.site_signing_public_keys = Some(public_keys.clone());
        drop(state);
        self.record(
            SecurityEvent::new(SecurityEventKind::CredentialChanged, SOURCE)
                .field("principal", self.pseudonym(admin.principal())?)
                .field("credential", "site signing key")
                .field("ed25519_key", public_keys.ed25519_key_id())
                .field("ml_dsa_65_key", public_keys.ml_dsa_65_key_id()),
        )?;
        Ok(public_keys)
    }

    /// The public half of the site signing key, for the store's `site`
    /// trust anchor; `None` until a SecurityAdmin creates it.
    pub fn site_signing_public_keys(&self) -> Option<SignerPublicKeys> {
        self.lock_state().site_signing_public_keys.clone()
    }

    /// The site signing key pair, for a caller permitted `ImportBundle`,
    /// to sign a bundle the site brings in. The caller drops it after
    /// signing.
    pub fn site_signing_key_pair(&self, session: &Session) -> Result<SignerKeyPair, AccessError> {
        self.authorize(session, Action::ImportBundle, Resource::Engine)?;
        if !self.store.exists(site_signing::SITE_SIGNING_KEY_FILE)? {
            return Err(AccessError::NoSiteSigningKey);
        }
        site_signing::unseal(
            &self.site_key,
            &self.store.read(site_signing::SITE_SIGNING_KEY_FILE)?,
        )
    }

    // ----- the security log (ACC-23) -----

    /// Writes records `from_seq` to `to_seq` of the security log for a
    /// principal permitted `ExportSecurityLog`.
    pub fn export_security_log(
        &self,
        session: &Session,
        from_seq: u64,
        to_seq: u64,
        writer: &mut impl Write,
    ) -> Result<u64, AccessError> {
        let permit = self.authorize(session, Action::ExportSecurityLog, Resource::Engine)?;
        Ok(self.log.export(&permit, from_seq, to_seq, writer)?)
    }

    // ----- helpers -----

    fn lock_state(&self) -> MutexGuard<'_, State> {
        // Every change to the state is applied whole, so a thread that
        // panicked while holding it left it consistent.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Applies `change` to a copy of the bindings and writes the copy; the
    /// state in memory takes it only once the file holds it, so a failed
    /// write leaves memory as the file is (specs/0144, LCF-1).
    fn change_bindings<T>(
        &self,
        state: &mut State,
        change: impl FnOnce(&mut BindingTable) -> Result<T, AccessError>,
    ) -> Result<T, AccessError> {
        let mut changed = state.bindings.clone();
        let outcome = change(&mut changed)?;
        let bytes = changed.to_bytes().map_err(AccessError::Serialize)?;
        self.store.write(store::BINDINGS_FILE, &bytes)?;
        state.bindings = changed;
        Ok(outcome)
    }

    fn record_binding_change(
        &self,
        actor: &Session,
        principal: &str,
        account: &PeerAccount,
        change: &str,
        pinned: bool,
    ) -> Result<(), AccessError> {
        self.record(
            SecurityEvent::new(SecurityEventKind::BindingChanged, SOURCE)
                .field("principal", self.pseudonym(actor.principal())?)
                .field("subject", self.pseudonym(principal)?)
                .field("peer", self.pseudonym(&account.to_string())?)
                .field("change", change)
                .field("executable_pinned", pinned),
        )
    }

    /// Applies `change` to a copy of the principals and writes the copy;
    /// the state in memory takes it only once the file holds it, so a
    /// failed write leaves memory as the file is (specs/0144, LCF-1).
    fn change_principals<T>(
        &self,
        state: &mut State,
        change: impl FnOnce(&mut PrincipalTable) -> Result<T, AccessError>,
    ) -> Result<T, AccessError> {
        let mut changed = state.principals.clone();
        let outcome = change(&mut changed)?;
        let bytes = changed.to_bytes().map_err(AccessError::Serialize)?;
        self.store.write(store::PRINCIPALS_FILE, &bytes)?;
        state.principals = changed;
        Ok(outcome)
    }

    fn record(&self, event: SecurityEvent) -> Result<(), AccessError> {
        self.log.record(event)?;
        Ok(())
    }

    /// Records an administrative change with the actor's and the subject's
    /// pseudonyms (ACC-4, ACC-22).
    fn record_change(
        &self,
        actor: &Session,
        subject: &str,
        kind: SecurityEventKind,
        details: impl FnOnce(SecurityEvent) -> SecurityEvent,
    ) -> Result<(), AccessError> {
        let event = SecurityEvent::new(kind, SOURCE)
            .field("principal", self.pseudonym(actor.principal())?)
            .field("subject", self.pseudonym(subject)?);
        self.record(details(event))
    }
}
