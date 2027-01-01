//! A principal that is changed while its credential is being checked (specs/0120, LCS-29 and
//! LCS-30). The state is unlocked during that check. Each test makes its change exactly there,
//! in the thread that signs in, so nothing depends on how fast a machine is.

use super::program_login::LoginPayload;
use super::{
    AccessConfig, AccessControl, Action, DURING_THE_CHECK, Password, ProgramPurpose, Resource,
    Session,
};
use crate::errors::AccessError;
use crate::keys::SignerKeyPair;
use crate::security_log::{SecurityLog, SecurityLogConfig, export_records};
use crate::{SiteKey, store};
use std::path::PathBuf;
use std::sync::Arc;

const PERSON: &str = "operator";
const PROGRAM: &str = "audit-tool";
const CHANGED: &str = "the principal changed during the login";

struct Site {
    _workspace: tempfile::TempDir,
    log_folder: PathBuf,
    log: Arc<SecurityLog>,
    control: Arc<AccessControl>,
    admin: Session,
    keys: SignerKeyPair,
}

fn password(text: &str) -> Password {
    Password::new(text)
}

fn right_password() -> Password {
    password("turbine hall nine candles")
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let root = workspace.path().canonicalize().unwrap();
        let (access, log_folder) = (root.join("access"), root.join("log"));
        store::create_private_folder(&access).unwrap();
        store::create_private_folder(&log_folder).unwrap();
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_folder)).unwrap();
        let admin_password = password("correct horse battery staple");
        let control = AccessControl::create(
            AccessConfig::new(&access, SiteKey::generate().unwrap(), Arc::clone(&log)),
            "admin",
            &admin_password,
        )
        .unwrap();
        let admin = control.login_person("admin", &admin_password).unwrap();
        control
            .create_person(&admin, PERSON, &right_password())
            .unwrap();
        let keys = SignerKeyPair::generate().unwrap();
        control
            .create_program(
                &admin,
                PROGRAM,
                ProgramPurpose::Product,
                &keys.public_keys().unwrap(),
            )
            .unwrap();
        Self {
            _workspace: workspace,
            log_folder,
            log,
            control,
            admin,
            keys,
        }
    }

    /// Makes `change` while the next sign-in of this thread has its
    /// credential checked.
    fn during_the_next_check(&self, change: impl FnOnce(&AccessControl, &Session) + 'static) {
        let (control, admin) = (Arc::clone(&self.control), self.admin.clone());
        DURING_THE_CHECK.set(Some(Box::new(move || change(&control, &admin))));
    }

    fn sign_in_person(&self) -> Result<Session, AccessError> {
        self.control.login_person(PERSON, &right_password())
    }

    fn sign_in_program(&self) -> Result<Session, AccessError> {
        let payload = LoginPayload::new(self.control.challenge().unwrap(), PROGRAM);
        let envelope = payload.sign(&self.keys).unwrap();
        self.control.login_program(PROGRAM, &envelope)
    }

    fn is_ended(&self, session: &Session) -> bool {
        let asked = self
            .control
            .authorize(session, Action::ReadDecisionRecords, Resource::Engine);
        matches!(asked, Err(AccessError::SessionEnded))
    }

    fn last_reason_of(&self, event: &str) -> String {
        let mut exported = Vec::new();
        let last = self.log.head().unwrap().seq;
        export_records(&self.log_folder, 1, last, &mut exported).unwrap();
        String::from_utf8(exported)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .rfind(|record| record["event"] == event)
            .unwrap()["fields"]["reason"]
            .as_str()
            .unwrap()
            .to_string()
    }

    fn assert_refused_as_changed(&self, outcome: Result<Session, AccessError>) {
        assert!(
            DURING_THE_CHECK.take().is_none(),
            "the sign-in reached no check"
        );
        assert!(
            matches!(outcome, Err(AccessError::LoginRefused)),
            "{outcome:?}"
        );
        assert_eq!(self.last_reason_of("login_refused"), CHANGED);
    }
}

#[test]
fn a_principal_disabled_during_its_login_gets_no_session() {
    let site = Site::new();
    site.during_the_next_check(|control, admin| {
        control.set_enabled(admin, PERSON, false).unwrap();
    });
    site.assert_refused_as_changed(site.sign_in_person());

    site.during_the_next_check(|control, admin| {
        control.set_enabled(admin, PROGRAM, false).unwrap();
    });
    site.assert_refused_as_changed(site.sign_in_program());
}

#[test]
fn a_principal_disabled_after_its_login_loses_the_session() {
    let site = Site::new();
    for (name, session) in [
        (PERSON, site.sign_in_person().unwrap()),
        (PROGRAM, site.sign_in_program().unwrap()),
    ] {
        assert!(!site.is_ended(&session), "{name}");
        site.control.set_enabled(&site.admin, name, false).unwrap();
        assert!(site.is_ended(&session), "{name}");
        assert_eq!(site.last_reason_of("session_ended"), "principal_disabled");
    }
}

#[test]
fn a_credential_replaced_during_a_login_opens_no_session() {
    let site = Site::new();
    site.during_the_next_check(|control, admin| {
        let new = password("a garden of nine lanterns");
        control.set_password(admin, PERSON, &new).unwrap();
    });
    site.assert_refused_as_changed(site.sign_in_person());

    let new_keys = SignerKeyPair::generate().unwrap().public_keys().unwrap();
    site.during_the_next_check(move |control, admin| {
        control
            .register_program_keys(admin, PROGRAM, &new_keys)
            .unwrap();
    });
    site.assert_refused_as_changed(site.sign_in_program());
}

#[test]
fn a_program_replaced_by_a_person_during_its_login_opens_no_session() {
    let site = Site::new();
    site.during_the_next_check(|control, admin| {
        control.remove_principal(admin, PROGRAM).unwrap();
        control
            .create_person(admin, PROGRAM, &right_password())
            .unwrap();
    });
    site.assert_refused_as_changed(site.sign_in_program());
}
