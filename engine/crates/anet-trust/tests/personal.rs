//! A personal site's owner (specs/0147, TWI-10, TWI-14): a person with
//! every role who signs in only as the computer account that created the
//! site, and the step that turns the site into an enterprise site.
#![cfg(unix)]

use anet_test_support::private_directory;
use anet_trust::access::{PrincipalKind, SiteProfile};
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessConfig, AccessControl, Action, Connection, ConnectionSource, ConnectionUsers, Password,
    PeerAccount, PeerIdentity, Resource, Role, SecurityLog, SecurityLogConfig, Session, SiteKey,
};
use std::path::PathBuf;
use std::sync::Arc;

const OWNER: &str = "owner";
const NOTES: &str = "notes";

/// Connects a folder for `session` alone.
fn connect_notes(control: &AccessControl, session: &Session) {
    let source = ConnectionSource::Folder {
        path: PathBuf::from("/home/ada/notes"),
    };
    let users = ConnectionUsers::Named([session.principal().to_string()].into());
    control
        .set_connection(
            session,
            NOTES,
            Connection {
                source,
                users,
                may_change: false,
            },
        )
        .unwrap();
}

fn peer(account: PeerAccount) -> PeerIdentity {
    PeerIdentity {
        account,
        pid: None,
        network_address: None,
    }
}

fn personal_site(workspace: &tempfile::TempDir, account: PeerAccount) -> Arc<AccessControl> {
    let access_directory = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    private_directory(&access_directory);
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    AccessControl::create_personal(
        AccessConfig::new(&access_directory, SiteKey::generate().unwrap(), log),
        OWNER,
        account,
    )
    .unwrap()
}

#[test]
fn the_owner_signs_in_as_the_computer_account_with_every_role() {
    let workspace = anet_test_support::private_temp_dir();
    let mine = PeerAccount::Unix { uid: 4242 };
    let control = personal_site(&workspace, mine.clone());
    assert_eq!(control.settings().profile, SiteProfile::Personal);

    let session = control.login_bound(&peer(mine), None).unwrap();
    assert_eq!(session.principal(), OWNER);
    assert_eq!(session.kind(), PrincipalKind::Person);
    for action in [
        Action::ManagePrincipals,
        Action::ChangeSettings,
        Action::ReadModels,
    ] {
        control
            .authorize(&session, action, Resource::Engine)
            .unwrap();
    }
    let principals = control.principals(&session).unwrap();
    assert_eq!(principals.len(), 1);
    assert_eq!(principals[0].roles.len(), Role::ALL.len());

    let someone_else = control.login_bound(&peer(PeerAccount::Unix { uid: 4243 }), None);
    assert!(matches!(someone_else, Err(AccessError::UnboundPeer(_))));
}

/// specs/0165, OWN-1 and OWN-3: nothing an action guards is refused to
/// `session`. The match names every action, so a new one does not compile
/// until it is tried here.
fn assert_nothing_is_refused(control: &AccessControl, session: &Session) {
    for action in Action::ALL {
        let resource = match action {
            Action::Decide
            | Action::ReadExplanation
            | Action::ActOnDecision
            | Action::ChangeThreshold => Resource::Task("typed:largha:v1"),
            Action::Chat | Action::Embed => Resource::Model("assistant"),
            Action::UseConnection | Action::ApproveChange => Resource::Connection(NOTES),
            Action::EndSession | Action::ChangePassword => Resource::Principal(session.principal()),
            Action::LoadModel
            | Action::UnloadModel
            | Action::ReadModels
            | Action::ImportBundle
            | Action::PromoteModel
            | Action::RollBackModel
            | Action::StartTraining
            | Action::ExportTrainingData
            | Action::ReadDecisionRecords
            | Action::ShredRecords
            | Action::ChangeSettings
            | Action::ExportSecurityLog
            | Action::ManagePrincipals
            | Action::ManageRoles
            | Action::ManageBindings
            | Action::ManageConnections
            | Action::ChangePolicy => Resource::Engine,
        };
        if let Err(error) = control.authorize(session, action, resource) {
            panic!("{action}: {error}");
        }
    }
}

#[test]
fn nothing_is_refused_to_the_owner() {
    let workspace = anet_test_support::private_temp_dir();
    let mine = PeerAccount::Unix { uid: 4242 };
    let control = personal_site(&workspace, mine.clone());
    let owner = control.login_bound(&peer(mine), None).unwrap();
    connect_notes(&control, &owner);
    assert_nothing_is_refused(&control, &owner);
}

#[test]
fn nothing_is_refused_to_the_first_administrator() {
    let password = Password::new("factory floor seven lamps".to_string());

    let converted = anet_test_support::private_temp_dir();
    let mine = PeerAccount::Unix { uid: 4242 };
    let control = personal_site(&converted, mine.clone());
    let owner = control.login_bound(&peer(mine), None).unwrap();
    connect_notes(&control, &owner);
    control
        .become_enterprise(&owner, "site-admin", &password)
        .unwrap();
    let admin = control.login_person("site-admin", &password).unwrap();
    assert_nothing_is_refused(&control, &admin);

    let new = anet_test_support::private_temp_dir();
    let access_directory = new.path().join("access");
    let log_directory = new.path().join("log");
    private_directory(&access_directory);
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let control = AccessControl::create(
        AccessConfig::new(&access_directory, SiteKey::generate().unwrap(), log),
        "site-admin",
        &password,
    )
    .unwrap();
    let admin = control.login_person("site-admin", &password).unwrap();
    connect_notes(&control, &admin);
    assert_nothing_is_refused(&control, &admin);
}

#[test]
fn the_owner_has_no_password_to_guess() {
    let workspace = anet_test_support::private_temp_dir();
    let control = personal_site(&workspace, PeerAccount::Unix { uid: 4242 });
    let guessed = control.login_person(
        OWNER,
        &Password::new("factory floor seven lamps".to_string()),
    );
    assert!(
        matches!(guessed, Err(AccessError::LoginRefused)),
        "{guessed:?}"
    );
}

#[test]
fn the_profile_changes_only_through_the_upgrade() {
    let workspace = anet_test_support::private_temp_dir();
    let mine = PeerAccount::Unix { uid: 4242 };
    let control = personal_site(&workspace, mine.clone());
    let owner = control.login_bound(&peer(mine.clone()), None).unwrap();

    let mut settings = control.settings();
    settings.profile = SiteProfile::Enterprise;
    assert!(matches!(
        control.set_settings(&owner, settings),
        Err(AccessError::ProfileChange)
    ));

    let admin_password = Password::new("factory floor seven lamps".to_string());
    control
        .become_enterprise(&owner, "site-admin", &admin_password)
        .unwrap();
    assert_eq!(control.settings().profile, SiteProfile::Enterprise);
    let admin = control.login_person("site-admin", &admin_password).unwrap();
    let principals = control.principals(&admin).unwrap();
    assert_eq!(principals.len(), 1);
    assert_eq!(principals[0].name, "site-admin");
    assert!(control.login_bound(&peer(mine), None).is_err());
    assert!(control.check_session(&owner).is_err());
    assert!(matches!(
        control.become_enterprise(&admin, "another", &admin_password),
        Err(AccessError::ProfileChange)
    ));
}

#[test]
fn an_enterprise_site_cannot_bind_a_person() {
    let workspace = anet_test_support::private_temp_dir();
    let mine = PeerAccount::Unix { uid: 4242 };
    let control = personal_site(&workspace, mine.clone());
    let owner = control.login_bound(&peer(mine), None).unwrap();
    control
        .become_enterprise(
            &owner,
            "site-admin",
            &Password::new("factory floor seven lamps".to_string()),
        )
        .unwrap();
    let admin = control
        .login_person(
            "site-admin",
            &Password::new("factory floor seven lamps".to_string()),
        )
        .unwrap();
    let binding = anet_trust::Binding {
        principal: "site-admin".to_string(),
        account: PeerAccount::Unix { uid: 4244 },
        executable_sha256: None,
    };
    assert!(matches!(
        control.set_binding(&admin, binding),
        Err(AccessError::NotAProgram(_))
    ));
}
