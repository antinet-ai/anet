//! People and programs added while a site runs (specs/0165).
#![cfg(unix)]

use anet_test_support::{AccessFixture, private_directory};
use anet_trust::errors::AccessError;
use anet_trust::{
    AccessLevel, Action, Password, PeerAccount, PeerIdentity, ProgramPurpose, Resource, Role,
    SecurityLog, SecurityLogConfig, SiteKey, roles_named,
};
use std::collections::BTreeSet;

const NEW_PASSWORD: &str = "seven lamps on the factory floor";

fn site(workspace: &tempfile::TempDir) -> AccessFixture {
    let access_directory = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    private_directory(&access_directory);
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    AccessFixture::create(&access_directory, log, SiteKey::generate().unwrap())
}

fn peer(uid: u32) -> PeerIdentity {
    PeerIdentity {
        account: PeerAccount::Unix { uid },
        pid: None,
        network_address: None,
    }
}

#[test]
fn a_person_is_added_with_their_roles_and_changed_later() {
    let workspace = anet_test_support::private_temp_dir();
    let site = site(&workspace);
    let control = &site.control;
    let password = Password::new(NEW_PASSWORD);
    control
        .add_person(
            &site.security_admin,
            "maria",
            &password,
            &AccessLevel::Engineer.roles(),
        )
        .unwrap();
    let maria = control.login_person("maria", &password).unwrap();
    for (action, resource) in [
        (Action::ImportBundle, Resource::Engine),
        (Action::LoadModel, Resource::Engine),
        (Action::Decide, Resource::Task("quality-check")),
    ] {
        control.authorize(&maria, action, resource).unwrap();
    }

    let Err(refused) = control.authorize(
        &maria,
        Action::ActOnDecision,
        Resource::Task("quality-check"),
    ) else {
        panic!("an engineer acted on a decision");
    };
    let message = refused.to_string();
    assert!(
        message.ends_with("`anet person role maria operator engineer`"),
        "{message}"
    );

    // What the message says to type gives the person what was refused.
    let typed: BTreeSet<Role> = ["operator", "engineer"]
        .into_iter()
        .flat_map(|word| roles_named(word).unwrap())
        .collect();
    control
        .set_roles(&site.security_admin, "maria", &typed)
        .unwrap();
    control
        .authorize(
            &maria,
            Action::ActOnDecision,
            Resource::Task("quality-check"),
        )
        .unwrap();
}

#[test]
fn a_program_is_known_by_its_account_alone() {
    let workspace = anet_test_support::private_temp_dir();
    let site = site(&workspace);
    let control = &site.control;
    let account = PeerAccount::Unix { uid: 4242 };
    control
        .add_local_program(
            &site.security_admin,
            "line-monitor",
            ProgramPurpose::Product,
            &account,
        )
        .unwrap();
    let program = control.login_bound(&peer(4242), None).unwrap();
    assert_eq!(program.principal(), "line-monitor");
    control
        .authorize(&program, Action::Decide, Resource::Task("quality-check"))
        .unwrap();
    let Err(refused) = control.authorize(&program, Action::ImportBundle, Resource::Engine) else {
        panic!("a program imported a model");
    };
    assert!(refused.to_string().contains("engineer"), "{refused}");
    assert!(!refused.to_string().contains("anet person"), "{refused}");

    let again = control.add_local_program(
        &site.security_admin,
        "other-monitor",
        ProgramPurpose::Product,
        &account,
    );
    assert!(
        matches!(&again, Err(AccessError::AccountTaken { program, .. }) if program == "line-monitor"),
        "{again:?}"
    );
    assert!(
        control
            .login_program("line-monitor", b"not a signed login")
            .is_err()
    );

    control
        .remove_principal(&site.security_admin, "line-monitor")
        .unwrap();
    assert!(control.login_bound(&peer(4242), None).is_err());
}

#[test]
fn only_an_administrator_changes_accounts_and_one_always_remains() {
    let workspace = anet_test_support::private_temp_dir();
    let site = site(&workspace);
    let control = &site.control;
    let password = Password::new(NEW_PASSWORD);
    let everything = AccessLevel::Admin.roles();
    for session in [&site.engineer, &site.configure_admin, &site.product] {
        assert!(matches!(
            control.add_person(session, "maria", &password, &everything),
            Err(AccessError::Refused { .. })
        ));
        assert!(matches!(
            control.set_roles(session, session.principal(), &everything),
            Err(AccessError::Refused { .. })
        ));
        assert!(matches!(
            control.add_local_program(
                session,
                "line-monitor",
                ProgramPurpose::Product,
                &PeerAccount::Unix { uid: 4242 }
            ),
            Err(AccessError::Refused { .. })
        ));
    }
    let admin = site.security_admin.principal();
    assert!(matches!(
        control.set_roles(&site.security_admin, admin, &AccessLevel::Operator.roles()),
        Err(AccessError::LastSecurityAdmin)
    ));
    assert!(matches!(
        control.set_roles(&site.security_admin, "vendor-product", &everything),
        Err(AccessError::NotAPerson(_))
    ));
}
