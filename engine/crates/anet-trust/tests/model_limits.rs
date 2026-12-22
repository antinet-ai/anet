//! One model's own limits (specs/0171, CDA-14, CDA-15): who may change
//! them, that they last, and what the security log says.

use anet_test_support::{AccessFixture, private_directory, private_temp_dir};
use anet_trust::errors::AccessError;
use anet_trust::security_log::export_records;
use anet_trust::{
    AccessConfig, AccessControl, ModelLimits, SecurityLog, SecurityLogConfig, ServeSettings,
    SiteKey,
};
use std::path::PathBuf;
use std::sync::Arc;

const AGENT_LIMITS: ModelLimits = ModelLimits {
    context_tokens: 65_536,
    max_response_tokens: 8_192,
    max_messages: 4_096,
    max_tools: 128,
};
const SITE_KEY: [u8; 32] = [7; 32];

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

    fn changes(&self) -> Vec<serde_json::Value> {
        let mut exported = Vec::new();
        let last = self.log.head().unwrap().seq;
        export_records(&self.log_directory, 1, last, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
            .filter(|record| record["event"] == "settings_changed")
            .collect()
    }

    fn last_change(&self) -> serde_json::Value {
        self.changes()
            .pop()
            .expect("a change of settings is recorded")["fields"]
            .clone()
    }
}

#[test]
fn one_model_gets_its_own_limits_and_the_others_keep_the_sites() {
    let site = Site::new();
    let control = &site.fixture.control;
    let before = control.settings().serve;
    let earlier = control
        .set_model_limits(&site.fixture.configure_admin, "coder", Some(AGENT_LIMITS))
        .unwrap();
    assert_eq!(earlier, None);

    let serve = control.settings().serve;
    assert_eq!(serve.clone().for_model("coder").limits(), AGENT_LIMITS);
    assert_eq!(
        serve.clone().for_model("assistant").limits(),
        before.limits()
    );
    assert_eq!(serve.limits(), before.limits());
    let change = site.last_change();
    assert_eq!(change["change"], "model_limits_set");
    assert_eq!(change["model"], "coder");
    assert_eq!(change["context_tokens"], 65_536);

    let earlier = control
        .set_model_limits(&site.fixture.configure_admin, "coder", None)
        .unwrap();
    assert_eq!(earlier, Some(AGENT_LIMITS));
    assert_eq!(control.settings().serve, before);
    assert_eq!(site.last_change()["change"], "model_limits_reset");
}

#[test]
fn a_change_that_changes_nothing_is_not_recorded() {
    let site = Site::new();
    let admin = &site.fixture.configure_admin;
    let control = &site.fixture.control;
    let changes = || site.changes().len();
    let before = changes();
    control.set_model_limits(admin, "coder", None).unwrap();
    assert_eq!(changes(), before);
    for _ in 0..2 {
        control
            .set_model_limits(admin, "coder", Some(AGENT_LIMITS))
            .unwrap();
        assert_eq!(changes(), before + 1);
    }
}

#[test]
fn limits_last_through_a_restart() {
    let site = Site::new();
    site.fixture
        .control
        .set_model_limits(&site.fixture.configure_admin, "coder", Some(AGENT_LIMITS))
        .unwrap();
    let Site {
        _workspace,
        access,
        log,
        fixture,
        ..
    } = site;
    drop(fixture);
    let reopened = AccessControl::open(AccessConfig::new(
        &access,
        SiteKey::from_bytes(SITE_KEY),
        log,
    ))
    .unwrap();
    assert_eq!(
        reopened.settings().serve.for_model("coder").limits(),
        AGENT_LIMITS
    );
}

#[test]
fn only_who_may_change_settings_sets_limits() {
    let site = Site::new();
    for session in [&site.fixture.engineer, &site.fixture.product] {
        let refused = site
            .fixture
            .control
            .set_model_limits(session, "coder", Some(AGENT_LIMITS));
        assert!(
            matches!(refused, Err(AccessError::Refused { .. })),
            "{refused:?}"
        );
    }
    assert!(
        site.fixture
            .control
            .settings()
            .serve
            .model_limits
            .is_empty()
    );
}

#[test]
fn who_removes_a_model_removes_its_limits_and_the_log_says_so() {
    let site = Site::new();
    let control = &site.fixture.control;
    control
        .set_model_limits(&site.fixture.configure_admin, "coder", Some(AGENT_LIMITS))
        .unwrap();
    let refused = control.forget_removed_model_limits(&site.fixture.observer, "coder");
    assert!(matches!(refused, Err(AccessError::Refused { .. })));

    control
        .forget_removed_model_limits(&site.fixture.engineer, "coder")
        .unwrap();
    assert!(control.settings().serve.model_limits.is_empty());
    let change = site.last_change();
    assert_eq!(change["change"], "model_limits_removed_with_model");
    assert_eq!(change["model"], "coder");
}

#[test]
fn limits_out_of_bounds_are_refused_and_leave_the_settings_as_they_were() {
    let site = Site::new();
    let control = &site.fixture.control;
    let admin = &site.fixture.configure_admin;
    let outside = [
        ModelLimits {
            context_tokens: ServeSettings::MIN_CONTEXT_TOKENS - 1,
            ..AGENT_LIMITS
        },
        ModelLimits {
            context_tokens: ServeSettings::MAX_CONTEXT_TOKENS + 1,
            ..AGENT_LIMITS
        },
        ModelLimits {
            max_response_tokens: 0,
            ..AGENT_LIMITS
        },
        ModelLimits {
            max_response_tokens: ServeSettings::MAX_RESPONSE_TOKENS + 1,
            ..AGENT_LIMITS
        },
        ModelLimits {
            max_messages: 0,
            ..AGENT_LIMITS
        },
        ModelLimits {
            max_tools: 0,
            ..AGENT_LIMITS
        },
    ];
    for limits in outside {
        assert!(
            control
                .set_model_limits(admin, "coder", Some(limits))
                .is_err(),
            "{limits:?}"
        );
    }
    for name in [String::new(), "m".repeat(129)] {
        assert!(
            control
                .set_model_limits(admin, &name, Some(AGENT_LIMITS))
                .is_err()
        );
    }
    assert!(control.settings().serve.model_limits.is_empty());

    for index in 0..ServeSettings::MAX_LIMITED_MODELS {
        control
            .set_model_limits(admin, &format!("model-{index}"), Some(AGENT_LIMITS))
            .unwrap();
    }
    let one_more = control
        .set_model_limits(admin, "coder", Some(AGENT_LIMITS))
        .unwrap_err()
        .to_string();
    assert!(one_more.contains("at most 64 models"), "{one_more}");
}
