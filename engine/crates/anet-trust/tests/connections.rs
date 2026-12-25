//! The connections of a site (specs/0170, CNX-13, CNX-14): who may add them,
//! who may use them, that they last, and what the security log says.

use anet_test_support::{AccessFixture, PERSON_PASSWORD, private_directory, private_temp_dir};
use anet_trust::errors::AccessError;
use anet_trust::security_log::export_records;
use anet_trust::{
    AccessConfig, AccessControl, Action, Connection, ConnectionSource, ConnectionUsers, Password,
    Resource, SecurityLog, SecurityLogConfig, Session, SiteKey,
};
use std::path::PathBuf;
use std::sync::Arc;

const SITE_KEY: [u8; 32] = [7; 32];
const PRIVATE_FOLDER: &str = "/home/ada/very-private-notes";

struct Site {
    _workspace: tempfile::TempDir,
    access: PathBuf,
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
    fixture: AccessFixture,
}

impl Site {
    fn new() -> Self {
        let workspace = private_temp_dir();
        let access = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        private_directory(&access);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(&access, log.clone(), SiteKey::from_bytes(SITE_KEY));
        Self {
            _workspace: workspace,
            access,
            log_directory,
            log,
            fixture,
        }
    }

    fn control(&self) -> &AccessControl {
        &self.fixture.control
    }

    fn connect(&self, name: &str, users: ConnectionUsers) -> Result<Connection, AccessError> {
        self.control().set_connection(
            &self.fixture.configure_admin,
            name,
            reading(folder(), users),
        )
    }

    fn usable_by(&self, session: &Session) -> Vec<String> {
        self.control()
            .usable_connections(session)
            .unwrap()
            .into_keys()
            .collect()
    }

    fn log_text(&self) -> String {
        let mut exported = Vec::new();
        let last = self.log.head().unwrap().seq;
        export_records(&self.log_directory, 1, last, &mut exported).unwrap();
        String::from_utf8(exported).unwrap()
    }
}

fn folder() -> ConnectionSource {
    ConnectionSource::Folder {
        path: PathBuf::from(PRIVATE_FOLDER),
    }
}

fn reading(source: ConnectionSource, users: ConnectionUsers) -> Connection {
    Connection {
        source,
        users,
        may_change: false,
    }
}

fn only(session: &Session) -> ConnectionUsers {
    ConnectionUsers::Named([session.principal().to_string()].into())
}

#[test]
fn a_connection_reaches_those_it_names_and_nobody_else() {
    let site = Site::new();
    let (admin, operator) = (&site.fixture.configure_admin, &site.fixture.operator);
    site.connect("notes", only(operator)).unwrap();
    assert_eq!(site.usable_by(operator), ["notes"]);
    assert!(site.usable_by(admin).is_empty());
    assert!(matches!(
        site.control()
            .authorize(admin, Action::UseConnection, Resource::Connection("notes")),
        Err(AccessError::Refused { .. })
    ));

    site.connect("notes", ConnectionUsers::Everyone).unwrap();
    assert_eq!(site.usable_by(admin), ["notes"]);
    assert_eq!(site.usable_by(operator), ["notes"]);

    site.control().remove_connection(admin, "notes").unwrap();
    assert!(site.usable_by(operator).is_empty());
    assert!(matches!(
        site.control().remove_connection(admin, "notes"),
        Err(AccessError::UnknownConnection(_))
    ));
}

#[test]
fn only_an_administrator_adds_lists_and_removes() {
    let site = Site::new();
    site.connect("notes", ConnectionUsers::Everyone).unwrap();
    let operator = &site.fixture.operator;
    let control = site.control();
    let refusals = [
        control
            .set_connection(operator, "mine", reading(folder(), only(operator)))
            .map(drop),
        control.connections(operator).map(drop),
        control.remove_connection(operator, "notes"),
    ];
    for refusal in refusals {
        assert!(
            matches!(refusal, Err(AccessError::Refused { .. })),
            "{refusal:?}"
        );
    }
}

#[test]
fn what_cannot_be_a_connection_is_refused() {
    let site = Site::new();
    for name in ["", "My notes", "notes/", "\u{e9}t\u{e9}", &"n".repeat(65)] {
        let refused = site.connect(name, ConnectionUsers::Everyone);
        assert!(
            matches!(refused, Err(AccessError::InvalidConnectionName(_))),
            "{name}"
        );
    }
    let nobody = ConnectionUsers::Named(["nobody-here".to_string()].into());
    assert!(matches!(
        site.connect("notes", nobody),
        Err(AccessError::UnknownPrincipal(_))
    ));
    site.connect("notes", ConnectionUsers::Everyone).unwrap();
    let other = ConnectionSource::Database {
        path: PathBuf::from("/home/ada/shop.db"),
    };
    assert!(matches!(
        site.control().set_connection(
            &site.fixture.configure_admin,
            "notes",
            reading(other, ConnectionUsers::Everyone)
        ),
        Err(AccessError::ConnectionExists(_))
    ));
    for number in 1..64 {
        site.connect(&format!("notes-{number}"), ConnectionUsers::Everyone)
            .unwrap();
    }
    assert!(matches!(
        site.connect("one-more", ConnectionUsers::Everyone),
        Err(AccessError::TooManyConnections(64))
    ));
}

#[test]
fn a_new_principal_does_not_inherit_a_removed_ones_connections() {
    let site = Site::new();
    let operator = &site.fixture.operator;
    let name = operator.principal().to_string();
    site.connect("notes", only(operator)).unwrap();
    site.control()
        .remove_principal(&site.fixture.security_admin, &name)
        .unwrap();
    let connections = site
        .control()
        .connections(&site.fixture.configure_admin)
        .unwrap();
    assert_eq!(
        connections["notes"].users,
        ConnectionUsers::Named(Default::default())
    );
}

#[test]
fn every_change_is_logged_without_a_path() {
    let site = Site::new();
    let operator = &site.fixture.operator;
    site.connect("notes", only(operator)).unwrap();
    site.connect("notes", only(operator)).unwrap();
    site.connect("notes", ConnectionUsers::Everyone).unwrap();
    site.control()
        .remove_connection(&site.fixture.configure_admin, "notes")
        .unwrap();
    let log = site.log_text();
    for event in [
        "connection_added",
        "connection_changed",
        "connection_removed",
    ] {
        let recorded = log
            .lines()
            .filter(|line| line.contains(&format!("\"event\":\"{event}\"")))
            .count();
        assert_eq!(recorded, 1, "{event}");
    }
    assert!(!log.contains("very-private-notes"));
}

#[test]
fn connections_last_through_a_restart_and_an_edit_of_the_file_is_refused() {
    let site = Site::new();
    let stored = site.connect("notes", ConnectionUsers::Everyone).unwrap();
    let Site {
        _workspace,
        access,
        log,
        fixture,
        ..
    } = site;
    let admin_name = fixture.configure_admin.principal().to_string();
    drop(fixture);
    let open = || {
        AccessControl::open(AccessConfig::new(
            &access,
            SiteKey::from_bytes(SITE_KEY),
            log.clone(),
        ))
    };
    let control = open().unwrap();
    let admin = control
        .login_person(&admin_name, &Password::new(PERSON_PASSWORD.to_string()))
        .unwrap();
    assert_eq!(control.connections(&admin).unwrap()["notes"], stored);
    drop(control);

    let file = access.join("connections.json");
    let text = std::fs::read_to_string(&file).unwrap();
    // The first bytes of the stored text, with its line break doubled.
    let edited = text.replacen("ewog", "ewoK", 1);
    assert_ne!(edited, text);
    std::fs::write(&file, edited).unwrap();
    assert!(matches!(open(), Err(AccessError::Tampered { .. })));
}

/// specs/0177, CHG-1, CHG-30: whose changes a connection is open to follows
/// the setting, its users and its place.
#[test]
fn a_connection_is_open_to_changes_only_as_it_is_set() {
    let site = Site::new();
    let (control, operator) = (site.control(), &site.fixture.operator);
    let person = control.pseudonym(operator.principal()).unwrap();
    let is_open = |place: &str| {
        control
            .is_open_to_changes_of(&person, "notes", place.as_ref())
            .unwrap()
    };
    let set = |users, may_change| {
        let wanted = Connection {
            may_change,
            ..reading(folder(), users)
        };
        control
            .set_connection(&site.fixture.configure_admin, "notes", wanted)
            .unwrap()
    };
    assert!(!is_open(PRIVATE_FOLDER));
    set(only(operator), false);
    assert!(!is_open(PRIVATE_FOLDER));
    assert!(set(only(operator), true).may_change);
    assert!(is_open(PRIVATE_FOLDER) && !is_open("/home/ada"));
    set(only(&site.fixture.configure_admin), true);
    assert!(!is_open(PRIVATE_FOLDER));
    set(only(operator), true);
    // A rule of the site that keeps a person from the connection keeps them from its changes.
    let rule = format!(
        "@id(\"not-notes\")\nforbid(principal == Person::{:?}, action == Action::\"UseConnection\", resource);",
        operator.principal()
    );
    let security_admin = &site.fixture.security_admin;
    let may_decide = || {
        let place = PRIVATE_FOLDER.as_ref();
        let may = control.may_decide_on_change(operator, "notes", place);
        let asked = control.authorize_change(operator, "notes", place);
        assert_eq!(may.unwrap(), asked.is_ok());
        asked.is_ok()
    };
    assert!(is_open(PRIVATE_FOLDER) && may_decide());
    control.set_site_policies(security_admin, &rule).unwrap();
    assert!(!is_open(PRIVATE_FOLDER) && !may_decide());
    control.set_site_policies(security_admin, "").unwrap();
    assert!(control.has_person(&person).unwrap());
    control
        .remove_principal(&site.fixture.security_admin, operator.principal())
        .unwrap();
    assert!(!is_open(PRIVATE_FOLDER) && !control.has_person(&person).unwrap());
}
