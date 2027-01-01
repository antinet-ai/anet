//! What the policy allows a caller, asked only to know what to offer
//! (specs/0199, TSC-36, TSC-37): the answers equal what `authorize` then
//! does, and asking leaves no record.
#![cfg(unix)]

use anet_test_support::{AccessFixture, private_directory};
use anet_trust::errors::AccessError;
use anet_trust::security_log;
use anet_trust::{
    AccessControl, Action, Resource, SecurityLog, SecurityLogConfig, Session, SiteKey,
};
use std::path::PathBuf;
use std::sync::Arc;

const ON_THE_ENGINE: [Action; 4] = [
    Action::LoadModel,
    Action::UnloadModel,
    Action::ImportBundle,
    Action::ManageConnections,
];

struct Site {
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
    fixture: AccessFixture,
    _workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("access-log");
        private_directory(&access_directory);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(
            &access_directory,
            Arc::clone(&log),
            SiteKey::from_bytes([9u8; 32]),
        );
        Self {
            _workspace: workspace.into(),
            log_directory,
            log,
            fixture,
        }
    }

    fn control(&self) -> &AccessControl {
        &self.fixture.control
    }

    fn records(&self) -> Vec<serde_json::Value> {
        let head = self.log.head().unwrap();
        let mut exported = Vec::new();
        security_log::export_records(&self.log_directory, 1, head.seq, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect()
    }

    fn everyone(&self) -> [(&'static str, &Session); 9] {
        let fixture = &self.fixture;
        [
            ("security admin", &fixture.security_admin),
            ("observer", &fixture.observer),
            ("operator", &fixture.operator),
            ("supervisor", &fixture.supervisor),
            ("engineer", &fixture.engineer),
            ("configure admin", &fixture.configure_admin),
            ("product program", &fixture.product),
            ("training program", &fixture.training),
            ("audit program", &fixture.audit),
        ]
    }
}

fn is_permitted(control: &AccessControl, session: &Session, action: Action, on: Resource) -> bool {
    match control.authorize(session, action, on) {
        Ok(_) => true,
        Err(AccessError::Refused { .. }) => false,
        Err(other) => panic!("{other}"),
    }
}

/// Every answer is the one `authorize` gives for the same action and
/// resource, for a person of each role and for each kind of program.
fn the_answers_equal_the_checks(site: &Site, models: &[&str]) {
    let control = site.control();
    for (who, session) in site.everyone() {
        let recorded = site.records().len();
        let offered = control.offered_on_the_engine(session).unwrap();
        let chats = control.may_chat_with(session, models).unwrap();
        assert_eq!(
            site.records().len(),
            recorded,
            "asking what {who} may do left a record"
        );
        for action in ON_THE_ENGINE {
            assert_eq!(
                offered.contains(&action),
                is_permitted(control, session, action, Resource::Engine),
                "{who}, {action}"
            );
        }
        let mut chats_refused = 0;
        for (model, may_chat) in models.iter().zip(chats) {
            let permitted = is_permitted(control, session, Action::Chat, Resource::Model(model));
            assert_eq!(may_chat, permitted, "{who}, chat with {model}");
            chats_refused += usize::from(!permitted);
        }
        // Each of the four checks on the engine is recorded, permitted or
        // refused, and a chat only when it is refused (specs/0014, ACC-19).
        assert_eq!(
            site.records().len(),
            recorded + ON_THE_ENGINE.len() + chats_refused,
            "the checks of {who} were recorded, each once"
        );
    }
}

#[test]
fn what_is_offered_equals_what_is_permitted_and_asking_is_not_recorded() {
    let site = Site::new();
    the_answers_equal_the_checks(&site, &["open", "secret"]);

    let control = site.control();
    let operator = &site.fixture.operator;
    assert!(control.offered_on_the_engine(operator).unwrap().is_empty());
    assert_eq!(
        control.may_chat_with(operator, &["open"]).unwrap(),
        [true],
        "an operator may chat and may not load"
    );
    assert_eq!(
        control
            .offered_on_the_engine(&site.fixture.engineer)
            .unwrap(),
        [Action::LoadModel, Action::UnloadModel, Action::ImportBundle]
    );
}

#[test]
fn a_site_rule_about_one_model_changes_the_answer_for_that_model_only() {
    let site = Site::new();
    let control = site.control();
    let one_model_kept_from_operators = r#"
        @id("operators-without-secret")
        forbid(principal in Role::"Operator", action == Action::"Chat", resource == Model::"secret");
    "#;
    control
        .set_site_policies(&site.fixture.security_admin, one_model_kept_from_operators)
        .unwrap();
    assert_eq!(
        control
            .may_chat_with(&site.fixture.operator, &["open", "secret"])
            .unwrap(),
        [true, false]
    );
    assert_eq!(
        control
            .may_chat_with(&site.fixture.engineer, &["open", "secret"])
            .unwrap(),
        [true, true]
    );
    the_answers_equal_the_checks(&site, &["open", "secret"]);
}

/// A rule that errors is not hidden behind a key that is not offered: it
/// counts as offered, and the action's own check refuses and records it.
#[test]
fn a_rule_that_errors_is_offered_and_its_check_records_the_error() {
    let site = Site::new();
    let control = site.control();
    let overflowing = r#"
        @id("overflow")
        permit(principal in Role::"Observer", action == Action::"ImportBundle", resource is Engine)
        when { context.time + 9223372036854775807 > 0 };
        @id("overflow-in-a-chat")
        permit(principal in Role::"Observer", action == Action::"Chat", resource is Model)
        when { context.time + 9223372036854775807 > 0 };
    "#;
    control
        .set_site_policies(&site.fixture.security_admin, overflowing)
        .unwrap();
    let observer = &site.fixture.observer;
    let recorded = site.records().len();
    assert_eq!(
        control.offered_on_the_engine(observer).unwrap(),
        [Action::ImportBundle]
    );
    assert_eq!(control.may_chat_with(observer, &["open"]).unwrap(), [true]);
    assert_eq!(site.records().len(), recorded);
    for (action, on) in [
        (Action::ImportBundle, Resource::Engine),
        (Action::Chat, Resource::Model("open")),
    ] {
        assert!(!is_permitted(control, observer, action, on));
        let last = site.records().pop().unwrap();
        assert_eq!(last["event"], "policy_error");
        assert_eq!(last["fields"]["action"], action.name());
    }
    assert_eq!(site.records().len(), recorded + 2);
}

#[test]
fn a_session_that_ended_is_told_so() {
    let site = Site::new();
    let control = site.control();
    let operator = site.fixture.operator.clone();
    control.logout(&operator).unwrap();
    assert!(matches!(
        control.offered_on_the_engine(&operator),
        Err(AccessError::SessionEnded)
    ));
    assert!(matches!(
        control.may_chat_with(&operator, &["open"]),
        Err(AccessError::SessionEnded)
    ));
}
