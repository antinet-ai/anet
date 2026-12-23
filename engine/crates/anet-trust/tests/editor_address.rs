//! The address a personal site's owner opens for editors, as the access
//! store keeps it (specs/0172, FIM-36, FIM-38, FIM-41, FIM-44).
#![cfg(unix)]

use anet_test_support::{AccessFixture, private_directory, private_temp_dir};
use anet_trust::errors::AccessError;
use anet_trust::security_log::export_records;
use anet_trust::{
    AccessConfig, AccessControl, EditorAddress, Password, PeerAccount, PeerIdentity, Role,
    SecurityLog, SecurityLogConfig, Session, Sha256Digest, SiteKey,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SITE_KEY: [u8; 32] = [7; 32];
const OWNER_ACCOUNT: PeerAccount = PeerAccount::Unix { uid: 4242 };
const PORT: u16 = 11435;
/// ` 11435,` and ` 11436,` as the store's file holds them.
const BASE64_OF_PORT_11435: &str = "IDExNDM1LA";
const BASE64_OF_PORT_11436: &str = "IDExNDM2LA";

struct Site {
    _workspace: tempfile::TempDir,
    access: PathBuf,
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
}

impl Site {
    fn new() -> Self {
        let workspace = private_temp_dir();
        let access = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        private_directory(&access);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        Self {
            _workspace: workspace,
            access,
            log_directory,
            log,
        }
    }

    fn config(&self) -> AccessConfig {
        AccessConfig::new(
            &self.access,
            SiteKey::from_bytes(SITE_KEY),
            Arc::clone(&self.log),
        )
    }

    fn personal(&self) -> Arc<AccessControl> {
        AccessControl::create_personal(self.config(), "owner", OWNER_ACCOUNT).unwrap()
    }

    fn editor_events(&self) -> Vec<(String, u64)> {
        let mut exported = Vec::new();
        let last = self.log.head().unwrap().seq;
        export_records(&self.log_directory, 1, last, &mut exported).unwrap();
        String::from_utf8(exported)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|record| record["event"].as_str().unwrap().starts_with("editor_"))
            .map(|record| {
                (
                    record["event"].as_str().unwrap().to_string(),
                    record["fields"]["port"].as_u64().unwrap(),
                )
            })
            .collect()
    }
}

fn owner_session(control: &AccessControl) -> Session {
    let owner = PeerIdentity {
        account: OWNER_ACCOUNT,
        pid: None,
        network_address: None,
    };
    control.login_bound(&owner, None).unwrap()
}

fn address(port: u16, key: &str) -> EditorAddress {
    EditorAddress {
        port,
        key_sha256: Sha256Digest::of_bytes(key.as_bytes()),
    }
}

fn editor_file(access: &Path) -> PathBuf {
    access.join("editor.json")
}

#[test]
fn the_address_lasts_until_its_owner_closes_it() {
    let site = Site::new();
    let control = site.personal();
    let owner = owner_session(&control);
    assert_eq!(control.editor_address(), None);
    assert!(!editor_file(&site.access).exists());
    assert_eq!(control.owner_account(), Some(OWNER_ACCOUNT));

    let first = address(PORT, "first");
    control.set_editor_address(&owner, first).unwrap();
    assert_eq!(control.editor_address(), Some(first));
    drop(control);

    let control = AccessControl::open(site.config()).unwrap();
    assert_eq!(control.editor_address(), Some(first));
    let owner = owner_session(&control);
    assert!(control.remove_editor_address(&owner).unwrap());
    assert_eq!(control.editor_address(), None);
    drop(control);

    let control = AccessControl::open(site.config()).unwrap();
    assert_eq!(control.editor_address(), None);
    assert!(
        !control
            .remove_editor_address(&owner_session(&control))
            .unwrap()
    );
}

#[test]
fn every_change_is_recorded_once_and_by_what_it_was() {
    let site = Site::new();
    let control = site.personal();
    let owner = owner_session(&control);
    for change in [
        address(PORT, "first"),
        address(PORT, "first"),
        address(PORT, "second"),
        address(PORT + 1, "second"),
    ] {
        control.set_editor_address(&owner, change).unwrap();
    }
    control.remove_editor_address(&owner).unwrap();
    control.remove_editor_address(&owner).unwrap();
    let expected = [
        ("editor_address_opened", PORT),
        ("editor_key_replaced", PORT),
        ("editor_address_opened", PORT + 1),
        ("editor_address_closed", PORT + 1),
    ]
    .map(|(event, port)| (event.to_string(), u64::from(port)));
    assert_eq!(site.editor_events(), expected);
}

#[test]
fn port_zero_is_refused_and_changes_nothing() {
    let site = Site::new();
    let control = site.personal();
    let owner = owner_session(&control);
    assert!(matches!(
        control.set_editor_address(&owner, address(0, "key")),
        Err(AccessError::EditorPort)
    ));
    assert_eq!(control.editor_address(), None);
    assert!(!editor_file(&site.access).exists());
}

#[test]
fn an_enterprise_site_has_no_such_address() {
    let site = Site::new();
    let fixture = AccessFixture::create(
        &site.access,
        Arc::clone(&site.log),
        SiteKey::from_bytes(SITE_KEY),
    );
    assert_eq!(fixture.control.owner_account(), None);
    for session in [&fixture.configure_admin, &fixture.security_admin] {
        let refused = fixture
            .control
            .set_editor_address(session, address(PORT, "key"));
        assert!(
            matches!(refused, Err(AccessError::EditorAddressNotOffered)),
            "{refused:?}"
        );
    }
    assert!(!editor_file(&site.access).exists());
    assert!(site.editor_events().is_empty());
}

#[test]
fn turning_into_an_enterprise_site_closes_the_address() {
    let site = Site::new();
    let control = site.personal();
    let owner = owner_session(&control);
    let opened = address(PORT, "key");
    control.set_editor_address(&owner, opened).unwrap();
    control
        .become_enterprise(
            &owner,
            "site-admin",
            &Password::new("factory floor seven lamps".to_string()),
        )
        .unwrap();
    assert_eq!(control.editor_address(), None);
    let stored = std::fs::read_to_string(editor_file(&site.access)).unwrap();
    assert!(!stored.contains(&opened.key_sha256.to_string()), "{stored}");
    assert_eq!(
        site.editor_events().last().unwrap().0,
        "editor_address_closed"
    );
}

#[test]
fn a_changed_file_is_refused_when_the_store_opens() {
    let site = Site::new();
    let control = site.personal();
    control
        .set_editor_address(&owner_session(&control), address(PORT, "key"))
        .unwrap();
    drop(control);
    let file = editor_file(&site.access);
    let stored = std::fs::read_to_string(&file).unwrap();
    let changed = stored.replace(BASE64_OF_PORT_11435, BASE64_OF_PORT_11436);
    assert_ne!(stored, changed);
    std::fs::write(&file, changed).unwrap();
    assert!(AccessControl::open(site.config()).is_err());
}

#[test]
fn a_change_that_cannot_be_recorded_leaves_the_earlier_address() {
    let site = Site::new();
    let access = site.personal();
    let owner = owner_session(&access);
    let [earlier, later] =
        [("first", PORT), ("second", PORT + 1)].map(|(key, port)| EditorAddress {
            port,
            key_sha256: Sha256Digest::of_bytes(key.as_bytes()),
        });
    access.set_editor_address(&owner, earlier).unwrap();
    // Stops the log's key from evolving, which fails the next record.
    std::fs::create_dir(site.log_directory.join("key.state.tmp")).unwrap();
    assert!(access.set_editor_address(&owner, later).is_err());
    assert_eq!(access.editor_address(), Some(earlier));
}

#[test]
fn another_administrator_of_the_site_cannot_open_it() {
    let site = Site::new();
    let access = site.personal();
    let owner = access
        .login_bound(
            &PeerIdentity {
                account: OWNER_ACCOUNT,
                pid: None,
                network_address: None,
            },
            None,
        )
        .unwrap();
    let password = || Password::new("a long enough passphrase for a test");
    access
        .add_person(
            &owner,
            "helper",
            &password(),
            &Role::ALL.into_iter().collect(),
        )
        .unwrap();
    let helper = access.login_person("helper", &password()).unwrap();
    let address = EditorAddress {
        port: PORT,
        key_sha256: Sha256Digest::of_bytes(b"key"),
    };
    assert!(matches!(
        access.set_editor_address(&helper, address),
        Err(AccessError::EditorAddressNotOffered)
    ));
    assert_eq!(access.editor_address(), None);
    access.set_editor_address(&owner, address).unwrap();
    assert!(access.remove_editor_address(&helper).is_err());
    assert_eq!(access.editor_address(), Some(address));
}
