//! A personal site's owner (specs/0147, TWI-10, TWI-14): a person with
//! every role who signs in only as the computer account that created the
//! site, and the step that turns the site into an enterprise site.
#![cfg(unix)]

use anet_test_support::private_directory;
use anet_trust::access::{PrincipalKind, SiteProfile};
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessConfig, AccessControl, Action, Password, PeerAccount, PeerIdentity, Resource, Role,
    SecurityLog, SecurityLogConfig, SiteKey,
};
use std::sync::Arc;

const OWNER: &str = "owner";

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
