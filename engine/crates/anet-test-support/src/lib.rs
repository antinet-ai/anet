//! Fixtures the engine's test suites share. Every suite that calls a
//! guarded operation (specs/0014) needs an access store with a logged-in
//! principal of the right role or purpose; this builds one once.

use anet_trust::access::{LoginPayload, PrincipalKind};
use anet_trust::{
    AccessConfig, AccessControl, Clock, Password, ProgramPurpose, Role, SecurityLog, Session,
    SignerKeyPair, SiteKey,
};
use chrono::{DateTime, Duration, Utc};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

pub const SECURITY_ADMIN: &str = "security-admin";
pub const SECURITY_ADMIN_PASSWORD: &str = "factory floor seven lamps";
pub const PERSON_PASSWORD: &str = "turbine hall nine lanterns";

/// A clock the tests move by hand.
pub struct TestClock(Mutex<DateTime<Utc>>);

impl TestClock {
    pub fn starting_at(time: DateTime<Utc>) -> Arc<Self> {
        Arc::new(Self(Mutex::new(time)))
    }

    pub fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now += by;
    }

    pub fn set(&self, time: DateTime<Utc>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = time;
    }
}

impl Clock for TestClock {
    fn now(&self) -> DateTime<Utc> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A person per role and a program per purpose, each logged in.
pub struct AccessFixture {
    pub control: Arc<AccessControl>,
    pub clock: Arc<TestClock>,
    pub security_admin: Session,
    pub observer: Session,
    pub operator: Session,
    pub supervisor: Session,
    pub engineer: Session,
    pub configure_admin: Session,
    pub product: Session,
    pub training: Session,
    pub audit: Session,
    pub product_keys: SignerKeyPair,
    pub training_keys: SignerKeyPair,
    pub audit_keys: SignerKeyPair,
}

impl AccessFixture {
    /// Creates the store in `directory`, which must already be private,
    /// recording into `log`.
    pub fn create(directory: &Path, log: Arc<SecurityLog>, site_key: SiteKey) -> Self {
        let clock = TestClock::starting_at(Utc::now());
        let config = AccessConfig::new(directory, site_key, log).with_clock(clock.clone());
        let control = AccessControl::create(
            config,
            SECURITY_ADMIN,
            &Password::new(SECURITY_ADMIN_PASSWORD),
        )
        .expect("the access store is created");
        let security_admin = control
            .login_person(SECURITY_ADMIN, &Password::new(SECURITY_ADMIN_PASSWORD))
            .expect("the first SecurityAdmin logs in");
        let person = |name: &str, role: Role| -> Session {
            control
                .create_person(&security_admin, name, &Password::new(PERSON_PASSWORD))
                .expect("the person is created");
            control
                .assign_role(&security_admin, name, role)
                .expect("the role is assigned");
            control
                .login_person(name, &Password::new(PERSON_PASSWORD))
                .expect("the person logs in")
        };
        let observer = person("observer", Role::Observer);
        let operator = person("operator", Role::Operator);
        let supervisor = person("supervisor", Role::Supervisor);
        let engineer = person("engineer", Role::Engineer);
        let configure_admin = person("configure-admin", Role::ConfigureAdmin);
        let program = |name: &str, purpose: ProgramPurpose| -> (Session, SignerKeyPair) {
            let keys = SignerKeyPair::generate().expect("a key pair is generated");
            control
                .create_program(
                    &security_admin,
                    name,
                    purpose,
                    &keys.public_keys().expect("public keys"),
                )
                .expect("the program is created");
            let session = login_program(&control, name, &keys);
            (session, keys)
        };
        let (product, product_keys) = program("vendor-product", ProgramPurpose::Product);
        let (training, training_keys) = program("training-job", ProgramPurpose::Training);
        let (audit, audit_keys) = program("audit-tool", ProgramPurpose::Audit);
        Self {
            control,
            clock,
            security_admin,
            observer,
            operator,
            supervisor,
            engineer,
            configure_admin,
            product,
            training,
            audit,
            product_keys,
            training_keys,
            audit_keys,
        }
    }

    pub fn sessions_by_kind(&self, kind: PrincipalKind) -> Vec<(&'static str, &Session)> {
        match kind {
            PrincipalKind::Person => vec![
                ("security-admin", &self.security_admin),
                ("observer", &self.observer),
                ("operator", &self.operator),
                ("supervisor", &self.supervisor),
                ("engineer", &self.engineer),
                ("configure-admin", &self.configure_admin),
            ],
            PrincipalKind::Program => vec![
                ("vendor-product", &self.product),
                ("training-job", &self.training),
                ("audit-tool", &self.audit),
            ],
        }
    }
}

/// A program's full login: a challenge, signed, presented.
pub fn login_program(control: &AccessControl, name: &str, keys: &SignerKeyPair) -> Session {
    let challenge = control.challenge().expect("a challenge is issued");
    let envelope = LoginPayload::new(challenge, name)
        .sign(keys)
        .expect("the login payload is signed");
    control
        .login_program(name, &envelope)
        .expect("the program logs in")
}

/// A directory only the test account can read, as the engine requires.
pub fn private_directory(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(path)
            .expect("the private directory is created");
    }
    #[cfg(windows)]
    {
        let account = anet_trust::windows_security::current_account_sid()
            .expect("the account running the tests is known");
        anet_trust::windows_security::create_store_root(path, &account)
            .expect("the private directory is created");
    }
}
