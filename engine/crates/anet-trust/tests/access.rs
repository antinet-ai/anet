//! Tests for specs/0014: principals, credentials, sessions, the rules and
//! the access store. The protection cases set Unix permission bits, as the
//! store tests do; the Windows pass repeats them with DACLs.
#![cfg(unix)]

use anet_test_support::{
    AccessFixture, PERSON_PASSWORD, SECURITY_ADMIN, SECURITY_ADMIN_PASSWORD, login_program,
    private_directory,
};
use anet_trust::access::{Challenge, LoginPayload, PrincipalKind};
use anet_trust::errors::AccessError;
use anet_trust::security_log;
use anet_trust::{
    AccessConfig, AccessControl, Action, Binding, Clock, Password, PeerAccount, PeerIdentity,
    ProgramPurpose, Resource, Role, SecurityLog, SecurityLogConfig, ServeDevice, Session, Settings,
    Sha256Digest, SignerKeyPair, SiteKey,
};
use base64::Engine;
use chrono::Duration;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TAG_KEY_INFO: &[u8] = b"access store";

struct Site {
    access_directory: PathBuf,
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
    fixture: AccessFixture,
    /// Last, so it is deleted after what holds its files open: Windows
    /// cannot delete a directory while a file in it is pinned.
    workspace: anet_test_support::TempWorkspace,
}

impl Site {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("access-log");
        private_directory(&access_directory);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(&access_directory, Arc::clone(&log), site_key());
        Self {
            workspace: workspace.into(),
            access_directory,
            log_directory,
            log,
            fixture,
        }
    }

    fn control(&self) -> &AccessControl {
        &self.fixture.control
    }

    fn admin(&self) -> &Session {
        &self.fixture.security_admin
    }

    /// Every record of the access log so far, as parsed JSON objects.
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

    fn events_named(&self, name: &str) -> Vec<serde_json::Value> {
        self.records()
            .into_iter()
            .filter(|record| record["event"] == name)
            .collect()
    }

    fn last_event_named(&self, name: &str) -> serde_json::Value {
        self.events_named(name)
            .pop()
            .unwrap_or_else(|| panic!("no {name} record"))
    }

    fn store_file(&self, name: &str) -> PathBuf {
        self.access_directory.join(name)
    }

    /// Writes a store file with a valid tag, as an attacker holding the
    /// site key could; the tests use it to craft states the API refuses to
    /// produce.
    fn write_tagged(&self, name: &str, content: &[u8]) {
        let key = site_key().derive_hmac_key(TAG_KEY_INFO).unwrap();
        let mut input = name.as_bytes().to_vec();
        input.push(0);
        input.extend_from_slice(content);
        let tag = aws_lc_rs_hmac(&key, &input);
        let tagged = serde_json::json!({
            "v": 1,
            "name": name,
            "tag": tag,
            "content": base64::engine::general_purpose::STANDARD.encode(content),
        });
        fs::write(self.store_file(name), serde_json::to_vec(&tagged).unwrap()).unwrap();
    }

    fn read_tagged_content(&self, name: &str) -> Vec<u8> {
        let tagged: serde_json::Value =
            serde_json::from_slice(&fs::read(self.store_file(name)).unwrap()).unwrap();
        base64::engine::general_purpose::STANDARD
            .decode(tagged["content"].as_str().unwrap())
            .unwrap()
    }

    /// Drops the live control and opens the directory again with a fresh
    /// log in a new directory, since a log is held open once per process.
    /// The workspace comes back with the result so the directory outlives
    /// the assertions.
    fn reopen(
        self,
    ) -> (
        Result<Arc<AccessControl>, AccessError>,
        anet_test_support::TempWorkspace,
    ) {
        let Site {
            workspace,
            access_directory,
            log,
            fixture,
            ..
        } = self;
        drop(fixture);
        drop(log);
        let log_directory = workspace.path().join("access-log-reopened");
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let result = AccessControl::open(AccessConfig::new(&access_directory, site_key(), log));
        (result, workspace)
    }
}

fn aws_lc_rs_hmac(key: &aws_lc_rs::hmac::Key, input: &[u8]) -> String {
    anet_trust::digest::encode_hex(aws_lc_rs::hmac::sign(key, input).as_ref())
}

fn site_key() -> SiteKey {
    SiteKey::from_bytes([9u8; 32])
}

fn password(text: &str) -> Password {
    Password::new(text)
}

fn pseudonym(site: &Site, name: &str) -> String {
    site.control().pseudonym(name).unwrap()
}

/// ACC-1
#[test]
fn roles_are_the_six_well_known_ones() {
    for name in [
        "Observer",
        "Operator",
        "Engineer",
        "Supervisor",
        "ConfigureAdmin",
        "SecurityAdmin",
    ] {
        assert_eq!(Role::parse(name).unwrap().name(), name);
    }
    assert_eq!(Role::ALL.len(), 6);
    for wrong in ["Admin", "operator", "Anonymous", "AuthenticatedUser", ""] {
        assert!(matches!(
            Role::parse(wrong),
            Err(AccessError::UnknownRole(_))
        ));
    }
}

/// ACC-2 and specs/0165, OWN-3: a fresh store holds one administrator with
/// every role and nothing else, and nothing in the crate ships a credential.
#[test]
fn create_makes_one_administrator_and_nothing_else() {
    let workspace = anet_test_support::private_temp_dir();
    let access_directory = workspace.path().join("access");
    let log_directory = workspace.path().join("log");
    private_directory(&access_directory);
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let control = AccessControl::create(
        AccessConfig::new(&access_directory, site_key(), log),
        "first-admin",
        &password("factory floor seven lamps"),
    )
    .unwrap();
    let admin = control
        .login_person("first-admin", &password("factory floor seven lamps"))
        .unwrap();
    let principals = control.principals(&admin).unwrap();
    assert_eq!(principals.len(), 1);
    assert_eq!(principals[0].name, "first-admin");
    assert_eq!(principals[0].kind, PrincipalKind::Person);
    assert_eq!(
        principals[0].roles.iter().copied().collect::<Vec<_>>(),
        Role::ALL
    );

    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in ["src/access/base.cedar", "src/access/access.cedarschema"] {
        let text = fs::read_to_string(crate_root.join(file)).unwrap();
        assert!(!text.contains("$argon2"), "{file} ships a hash");
    }
    let sources = fs::read_dir(crate_root.join("src/access")).unwrap();
    for entry in sources {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "rs") {
            let text = fs::read_to_string(&path).unwrap();
            assert!(!holds_a_full_hash(&text), "{} ships a hash", path.display());
        }
    }
}

/// specs/0140, TBR-3: the device setup chose is the new site's serve
/// device; without a choice the site starts on the CPU.
#[test]
fn a_new_site_starts_on_the_device_setup_chose() {
    for (chosen, expected) in [
        (Some(ServeDevice::Gpu), ServeDevice::Gpu),
        (None, ServeDevice::Cpu),
    ] {
        let workspace = anet_test_support::private_temp_dir();
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        private_directory(&access_directory);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let mut config = AccessConfig::new(&access_directory, site_key(), log);
        if let Some(device) = chosen {
            config = config.with_serve_device(device);
        }
        let control = AccessControl::create(
            config,
            "first-admin",
            &password("factory floor seven lamps"),
        )
        .unwrap();
        assert_eq!(control.settings().serve.device, expected);
    }
}

/// A complete PHC string has a salt and a hash after its parameters; a
/// parameter prefix alone, as a test asserts on, is not one.
fn holds_a_full_hash(text: &str) -> bool {
    text.match_indices("$argon2id$").any(|(start, _)| {
        let segments: Vec<&str> = text[start + 1..].splitn(6, '$').collect();
        segments.len() == 6 && segments[3].len() >= 16 && segments[4].len() >= 16
    })
}

/// ACC-3: a store whose only SecurityAdmin is disabled on disk does not
/// open.
#[test]
fn open_refuses_a_store_without_a_security_admin() {
    let site = Site::new();
    let mut principals: serde_json::Value =
        serde_json::from_slice(&site.read_tagged_content("principals.json")).unwrap();
    for principal in principals["principals"].as_array_mut().unwrap() {
        if principal["name"] == SECURITY_ADMIN {
            principal["enabled"] = serde_json::Value::Bool(false);
        }
    }
    site.write_tagged(
        "principals.json",
        &serde_json::to_vec_pretty(&principals).unwrap(),
    );
    let (result, _workspace) = site.reopen();
    assert!(
        matches!(result, Err(AccessError::NoSecurityAdmin)),
        "{:?}",
        result.err()
    );
}

/// ACC-4: every change needs a SecurityAdmin and is recorded with both
/// pseudonyms.
#[test]
fn principal_changes_need_a_security_admin_and_are_recorded() {
    let site = Site::new();
    let control = site.control();
    let keys = SignerKeyPair::generate().unwrap().public_keys().unwrap();
    let operator = &site.fixture.operator;
    let refused = |result: Result<(), AccessError>| {
        assert!(
            matches!(&result, Err(AccessError::Refused { action, .. }) if matches!(action, Action::ManagePrincipals | Action::ManageRoles)),
            "{result:?}"
        );
    };
    refused(control.create_person(operator, "newcomer", &password(PERSON_PASSWORD)));
    refused(control.create_program(operator, "tool", ProgramPurpose::Audit, &keys));
    refused(control.assign_role(operator, "observer", Role::Engineer));
    refused(control.revoke_role(operator, "engineer", Role::Engineer));
    refused(control.set_enabled(operator, "observer", false));
    refused(control.remove_principal(operator, "observer"));
    refused(control.unlock(operator, "observer"));
    refused(control.set_password(operator, "observer", &password(PERSON_PASSWORD)));
    refused(control.register_program_keys(operator, "audit-tool", &keys));
    assert!(matches!(
        control.principals(operator),
        Err(AccessError::Refused { .. })
    ));

    let admin = site.admin();
    control
        .create_person(admin, "newcomer", &password(PERSON_PASSWORD))
        .unwrap();
    control
        .create_program(admin, "tool", ProgramPurpose::Audit, &keys)
        .unwrap();
    control
        .assign_role(admin, "newcomer", Role::Observer)
        .unwrap();
    control
        .revoke_role(admin, "newcomer", Role::Observer)
        .unwrap();
    let newcomer_owner = control
        .login_person("newcomer", &password(PERSON_PASSWORD))
        .unwrap()
        .cache_owner();
    assert!(control.cache_owner_is_current(&newcomer_owner));
    control.set_enabled(admin, "newcomer", false).unwrap();
    assert!(!control.cache_owner_is_current(&newcomer_owner));
    control.set_enabled(admin, "newcomer", true).unwrap();
    assert!(control.cache_owner_is_current(&newcomer_owner));
    assert!(!control.cache_owner_is_current("nobody-by-this-name\n1"));
    assert!(!control.cache_owner_is_current("newcomer"));
    control.unlock(admin, "newcomer").unwrap();
    control
        .set_password(admin, "newcomer", &password("turbine hall nine candles"))
        .unwrap();
    control.register_program_keys(admin, "tool", &keys).unwrap();
    control.remove_principal(admin, "tool").unwrap();
    let admin_pseudonym = pseudonym(&site, SECURITY_ADMIN);
    for (event, subject) in [
        ("principal_created", "newcomer"),
        ("principal_created", "tool"),
        ("role_assigned", "newcomer"),
        ("role_revoked", "newcomer"),
        ("principal_disabled", "newcomer"),
        ("principal_enabled", "newcomer"),
        ("principal_unlocked", "newcomer"),
        ("credential_changed", "newcomer"),
        ("credential_changed", "tool"),
        ("principal_removed", "tool"),
    ] {
        let found = site.events_named(event).into_iter().any(|record| {
            record["fields"]["principal"] == admin_pseudonym
                && record["fields"]["subject"] == pseudonym(&site, subject)
        });
        assert!(found, "no {event} record for {subject} by the admin");
    }
    assert_eq!(site.events_named("access_refused").len(), 10);
    assert!(
        control
            .login_person("newcomer", &password("turbine hall nine candles"))
            .is_ok()
    );
}

/// ACC-5
#[test]
fn last_security_admin_cannot_be_removed_disabled_or_demoted() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    let last = |result: Result<(), AccessError>| {
        assert!(
            matches!(result, Err(AccessError::LastSecurityAdmin)),
            "{result:?}"
        );
    };
    last(control.remove_principal(admin, SECURITY_ADMIN));
    last(control.set_enabled(admin, SECURITY_ADMIN, false));
    last(control.revoke_role(admin, SECURITY_ADMIN, Role::SecurityAdmin));

    control
        .create_person(admin, "second-admin", &password(PERSON_PASSWORD))
        .unwrap();
    control
        .assign_role(admin, "second-admin", Role::SecurityAdmin)
        .unwrap();
    control
        .revoke_role(admin, SECURITY_ADMIN, Role::SecurityAdmin)
        .unwrap();
    let second = control
        .login_person("second-admin", &password(PERSON_PASSWORD))
        .unwrap();
    last(control.remove_principal(&second, "second-admin"));
    control
        .assign_role(&second, SECURITY_ADMIN, Role::SecurityAdmin)
        .unwrap();
    control.remove_principal(&second, "second-admin").unwrap();
}

/// ACC-6
#[test]
fn password_rules_follow_nist() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    let set = |text: &str| control.set_password(admin, "operator", &password(text));
    let length = |result: Result<(), AccessError>, chars: usize| {
        assert!(
            matches!(&result, Err(AccessError::PasswordLength { chars: found, .. }) if *found == chars),
            "{result:?}"
        );
    };
    let blocked = |result: Result<(), AccessError>| {
        assert!(
            matches!(result, Err(AccessError::PasswordBlocked { .. })),
            "{result:?}"
        );
    };
    length(set("fourteen chars"), 14);
    set("fifteen chars!!").unwrap();
    set(&"a".repeat(256)).unwrap();
    length(set(&"a".repeat(257)), 257);
    // "e" + combining acute (two code points) normalises to one code point.
    let combining = format!("{}{}", "e\u{301}".repeat(8), "x");
    assert_eq!(combining.chars().count(), 17);
    length(set(&combining), 9);
    blocked(set("123456789987654321"));
    blocked(set("1qaz2wsx3edc4rfv"));
    control
        .create_person(admin, "Line Seventeen Operator", &password(PERSON_PASSWORD))
        .unwrap();
    blocked(control.set_password(
        admin,
        "Line Seventeen Operator",
        &password("line seventeen operator"),
    ));
    blocked(set("the anet engine is here"));
    blocked(set("I use Antinet daily"));
    set("correct horse 🐴 battery staple with spaces and 64 characters!!!").unwrap();
    let content = String::from_utf8(site.read_tagged_content("principals.json")).unwrap();
    assert!(content.contains("$argon2id$v=19$m=19456,t=2,p=1$"));
    // Operator's own name in another case, and the plain password, never
    // reach the store.
    assert!(!content.contains("correct horse"));
}

/// EFM-4 (specs/0077): a principal removed and created again under the
/// same name gets a new cache owner key, so the first one's cached prompts
/// are never the second one's.
#[test]
fn a_principal_created_again_is_a_new_cache_owner() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    control
        .create_person(admin, "returning", &password(PERSON_PASSWORD))
        .unwrap();
    let first_owner = control
        .login_person("returning", &password(PERSON_PASSWORD))
        .unwrap()
        .cache_owner();
    let same_principal_again = control
        .login_person("returning", &password(PERSON_PASSWORD))
        .unwrap()
        .cache_owner();
    assert_eq!(first_owner, same_principal_again);

    control.remove_principal(admin, "returning").unwrap();
    assert!(!control.cache_owner_is_current(&first_owner));
    control
        .create_person(admin, "returning", &password(PERSON_PASSWORD))
        .unwrap();
    let second_owner = control
        .login_person("returning", &password(PERSON_PASSWORD))
        .unwrap()
        .cache_owner();
    assert_ne!(first_owner, second_owner);
    assert!(!control.cache_owner_is_current(&first_owner));
    assert!(control.cache_owner_is_current(&second_owner));
}

/// ACC-7: one error for every refusal; the log holds the reason.
#[test]
fn login_errors_are_indistinguishable() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    control.set_enabled(admin, "observer", false).unwrap();
    control
        .create_person(admin, "lockable", &password(PERSON_PASSWORD))
        .unwrap();
    for _ in 0..5 {
        assert!(
            control
                .login_person("lockable", &password("wrong password here"))
                .is_err()
        );
    }
    let attempts = [
        ("nobody", PERSON_PASSWORD, "unknown principal"),
        ("operator", "wrong password here", "wrong password"),
        ("observer", PERSON_PASSWORD, "principal is disabled"),
        ("lockable", PERSON_PASSWORD, "principal is locked"),
        ("vendor-product", PERSON_PASSWORD, "not a person"),
    ];
    for (name, given, reason) in attempts {
        let result = control.login_person(name, &password(given));
        assert!(
            matches!(result, Err(AccessError::LoginRefused)),
            "{result:?}"
        );
        let record = site.last_event_named("login_refused");
        assert_eq!(record["fields"]["reason"], reason, "{name}");
        assert_eq!(record["fields"]["principal"], pseudonym(&site, name));
        assert_eq!(record["outcome"], "refused");
    }
    assert_eq!(
        format!("{}", AccessError::LoginRefused),
        format!(
            "{}",
            control
                .login_person("nobody", &password(PERSON_PASSWORD))
                .unwrap_err()
        )
    );
}

/// ACC-8
#[test]
fn fifth_failure_locks_for_fifteen_minutes() {
    let site = Site::new();
    let control = site.control();
    let clock = &site.fixture.clock;
    for attempt in 1..=4 {
        assert!(
            control
                .login_person("operator", &password("wrong password here"))
                .is_err()
        );
        assert!(
            control
                .login_person("operator", &password(PERSON_PASSWORD))
                .is_ok(),
            "attempt {attempt} did not lock"
        );
        assert!(
            control
                .login_person("operator", &password("wrong password here"))
                .is_err()
        );
    }
    // Four failures spread over the window do not lock; five within it do.
    clock.advance(Duration::minutes(16));
    for _ in 0..4 {
        assert!(
            control
                .login_person("operator", &password("wrong password here"))
                .is_err()
        );
    }
    assert!(site.events_named("principal_locked").is_empty());
    assert!(
        control
            .login_person("operator", &password("wrong password here"))
            .is_err()
    );
    let locked = site.last_event_named("principal_locked");
    assert_eq!(locked["fields"]["subject"], pseudonym(&site, "operator"));
    assert!(
        site.events_named("session_ended")
            .iter()
            .any(|record| record["fields"]["reason"] == "principal_locked")
    );

    let result = control.login_person("operator", &password(PERSON_PASSWORD));
    assert!(matches!(result, Err(AccessError::LoginRefused)));
    assert_eq!(
        site.last_event_named("login_refused")["fields"]["reason"],
        "principal is locked"
    );

    clock.advance(Duration::minutes(14));
    assert!(
        control
            .login_person("operator", &password(PERSON_PASSWORD))
            .is_err()
    );
    clock.advance(Duration::minutes(2));
    assert!(
        control
            .login_person("operator", &password(PERSON_PASSWORD))
            .is_ok()
    );

    for _ in 0..5 {
        assert!(
            control
                .login_person("operator", &password("wrong password here"))
                .is_err()
        );
    }
    // The fixture's admin session idled out while the clock moved.
    let admin = control
        .login_person(SECURITY_ADMIN, &password(SECURITY_ADMIN_PASSWORD))
        .unwrap();
    control.unlock(&admin, "operator").unwrap();
    assert!(
        control
            .login_person("operator", &password(PERSON_PASSWORD))
            .is_ok()
    );
}

/// ACC-10, ACC-11
#[test]
fn program_login_with_signed_challenge() {
    let site = Site::new();
    let control = site.control();
    let session = login_program(control, "training-job", &site.fixture.training_keys);
    assert_eq!(session.principal(), "training-job");
    assert_eq!(session.kind(), PrincipalKind::Program);
    let record = site.last_event_named("login_succeeded");
    assert_eq!(
        record["fields"]["principal"],
        pseudonym(&site, "training-job")
    );
    assert_eq!(record["fields"]["kind"], "program");
    assert_eq!(record["fields"]["session"], session.id().to_string());
}

/// ACC-10, ACC-11
#[test]
fn program_login_refuses_replay_expiry_wrong_key_and_wrong_name() {
    let site = Site::new();
    let control = site.control();
    let keys = &site.fixture.audit_keys;
    let refused = |envelope: &[u8], name: &str, reason: &str| {
        let result = control.login_program(name, envelope);
        assert!(
            matches!(result, Err(AccessError::LoginRefused)),
            "{result:?}"
        );
        assert_eq!(
            site.last_event_named("login_refused")["fields"]["reason"],
            reason
        );
    };

    let challenge = control.challenge().unwrap();
    let envelope = LoginPayload::new(challenge.clone(), "audit-tool")
        .sign(keys)
        .unwrap();
    assert!(control.login_program("audit-tool", &envelope).is_ok());
    refused(&envelope, "audit-tool", "unknown or used challenge");

    let stale = control.challenge().unwrap();
    site.fixture.clock.advance(Duration::seconds(61));
    let envelope = LoginPayload::new(stale, "audit-tool").sign(keys).unwrap();
    refused(&envelope, "audit-tool", "expired challenge");

    let other_keys = SignerKeyPair::generate().unwrap();
    let envelope = LoginPayload::new(control.challenge().unwrap(), "audit-tool")
        .sign(&other_keys)
        .unwrap();
    refused(&envelope, "audit-tool", "envelope does not verify");

    let envelope = LoginPayload::new(control.challenge().unwrap(), "training-job")
        .sign(keys)
        .unwrap();
    refused(&envelope, "audit-tool", "payload names another principal");

    let envelope = LoginPayload::new(control.challenge().unwrap(), "audit-tool")
        .sign(keys)
        .unwrap();
    refused(&envelope, "training-job", "envelope does not verify");

    let mut value: serde_json::Value = serde_json::from_slice(&envelope).unwrap();
    value["signatures"].as_array_mut().unwrap().pop();
    refused(
        &serde_json::to_vec(&value).unwrap(),
        "audit-tool",
        "envelope does not verify",
    );

    let foreign = Challenge {
        challenge: control.challenge().unwrap().challenge,
        issued: site.fixture.clock.now(),
        log_id: anet_trust::Sha256Digest::of_bytes(b"another engine"),
    };
    let envelope = LoginPayload::new(foreign, "audit-tool").sign(keys).unwrap();
    refused(&envelope, "audit-tool", "challenge is for another engine");

    refused(&envelope, "operator", "not a program");
    refused(&envelope, "nobody", "unknown principal");
}

/// ACC-12: no password, pepper or private key reaches a store file.
#[test]
fn store_files_hold_no_secret() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    let secret_password = "turbine hall nine candles";
    control
        .set_password(admin, "operator", &password(secret_password))
        .unwrap();
    let keys = SignerKeyPair::generate().unwrap();
    control
        .register_program_keys(admin, "audit-tool", &keys.public_keys().unwrap())
        .unwrap();
    let private_key_json = keys.to_secret_json().unwrap();
    let private_key: serde_json::Value = serde_json::from_slice(&private_key_json).unwrap();
    let pepper = site_key().derive_bytes(b"password pepper").unwrap();
    for entry in fs::read_dir(&site.access_directory).unwrap() {
        let path = entry.unwrap().path();
        let bytes = fs::read(&path).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains(secret_password), "{}", path.display());
        assert!(
            !text.contains(SECURITY_ADMIN_PASSWORD),
            "{}",
            path.display()
        );
        assert!(!text.contains(PERSON_PASSWORD), "{}", path.display());
        assert!(
            !bytes.windows(32).any(|window| window == pepper.as_ref()),
            "{} holds the pepper",
            path.display()
        );
        for (name, value) in private_key.as_object().unwrap() {
            if let Some(secret) = value.as_str()
                && secret.len() > 16
            {
                assert!(!text.contains(secret), "{} holds {name}", path.display());
            }
        }
    }
    let tagged = site.read_tagged_content("principals.json");
    let content = String::from_utf8(tagged).unwrap();
    assert!(!content.contains(secret_password));
}

/// specs/0118, PCC-4: a certificate program's session keeps the program
/// session limits, and the next request on a live connection logs it in again.
#[test]
fn a_certificate_programs_session_keeps_the_program_limits() {
    let site = Site::new();
    let control = site.control();
    let account = PeerAccount::ClientAuthority {
        authority: Sha256Digest::of_bytes(b"a client authority certificate"),
    };
    control
        .set_binding(
            &site.fixture.security_admin,
            Binding {
                principal: "audit-tool".to_string(),
                account: account.clone(),
                executable_sha256: None,
            },
        )
        .unwrap();
    let peer = PeerIdentity {
        account,
        pid: None,
        network_address: Some("192.0.2.7:50000".to_string()),
    };
    let clock = &site.fixture.clock;
    let first = control.login_bound(&peer, None).unwrap();
    let login = site.last_event_named("login_succeeded");
    assert_eq!(login["fields"]["kind"], "program");
    assert!(login["fields"]["authority"].is_string());
    assert!(
        !login["fields"]["address"]
            .as_str()
            .unwrap()
            .contains("192.0.2.7")
    );
    clock.advance(Duration::hours(23));
    control
        .authorize(&first, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
    clock.advance(Duration::hours(2));
    let result = control.authorize(&first, Action::ReadDecisionRecords, Resource::Engine);
    assert!(
        matches!(result, Err(AccessError::SessionEnded)),
        "{result:?}"
    );
    assert_eq!(
        site.last_event_named("session_ended")["fields"]["reason"],
        "lifetime"
    );
    let second = control.login_bound(&peer, None).unwrap();
    assert_ne!(second.id(), first.id());
}

/// ACC-13
#[test]
fn sessions_end_on_idle_lifetime_disable_remove_lock_logout_and_admin() {
    let site = Site::new();
    let control = site.control();
    // The fixture's own engineer session would otherwise be ended by the
    // same changes and share the records with the sessions under test.
    control.logout(&site.fixture.engineer).unwrap();
    let clock = &site.fixture.clock;
    let ended = |session: &Session, reason: &str| {
        let result = control.authorize(session, Action::ReadDecisionRecords, Resource::Engine);
        assert!(
            matches!(result, Err(AccessError::SessionEnded)),
            "{reason}: {result:?}"
        );
        let record = site.last_event_named("session_ended");
        assert_eq!(record["fields"]["reason"], reason);
        assert_eq!(record["fields"]["session"], session.id().to_string());
    };
    let person = |name: &str| {
        control
            .login_person(name, &password(PERSON_PASSWORD))
            .unwrap()
    };

    let idle = person("engineer");
    clock.advance(Duration::minutes(14));
    control
        .authorize(&idle, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
    clock.advance(Duration::minutes(16));
    ended(&idle, "idle");

    let old = person("engineer");
    for _ in 0..51 {
        clock.advance(Duration::minutes(14));
        control
            .authorize(&old, Action::ReadDecisionRecords, Resource::Engine)
            .unwrap();
    }
    clock.advance(Duration::minutes(14));
    ended(&old, "lifetime");

    let program = login_program(control, "audit-tool", &site.fixture.audit_keys);
    clock.advance(Duration::hours(23));
    control
        .authorize(&program, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
    clock.advance(Duration::hours(2));
    ended(&program, "lifetime");

    // The fixture's admin session idled out while the clock moved.
    let admin = &control
        .login_person(SECURITY_ADMIN, &password(SECURITY_ADMIN_PASSWORD))
        .unwrap();
    let disabled = person("engineer");
    control.set_enabled(admin, "engineer", false).unwrap();
    ended(&disabled, "principal_disabled");
    control.set_enabled(admin, "engineer", true).unwrap();

    control
        .create_person(admin, "leaver", &password(PERSON_PASSWORD))
        .unwrap();
    control
        .assign_role(admin, "leaver", Role::Observer)
        .unwrap();
    let removed = person("leaver");
    control.remove_principal(admin, "leaver").unwrap();
    ended(&removed, "principal_removed");

    let locked = person("engineer");
    for _ in 0..5 {
        assert!(
            control
                .login_person("engineer", &password("wrong password here"))
                .is_err()
        );
    }
    ended(&locked, "principal_locked");
    control.unlock(admin, "engineer").unwrap();

    let leaving = person("engineer");
    control.logout(&leaving).unwrap();
    ended(&leaving, "logged_out");

    let thrown_out = person("engineer");
    // The fixture's operator session idled out while the clock moved too.
    let operator = person("operator");
    let not_allowed = control.end_session(&operator, thrown_out.id());
    assert!(
        matches!(not_allowed, Err(AccessError::Refused { .. })),
        "{not_allowed:?}"
    );
    control.end_session(admin, thrown_out.id()).unwrap();
    ended(&thrown_out, "ended_by_admin");
    assert!(matches!(
        control.end_session(admin, thrown_out.id()),
        Err(AccessError::UnknownSession(_))
    ));
}

/// ACC-14
#[test]
fn third_session_displaces_the_oldest() {
    let site = Site::new();
    let control = site.control();
    let first = &site.fixture.engineer;
    let second = control
        .login_person("engineer", &password(PERSON_PASSWORD))
        .unwrap();
    control
        .authorize(first, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
    let third = control
        .login_person("engineer", &password(PERSON_PASSWORD))
        .unwrap();
    let result = control.authorize(first, Action::ReadDecisionRecords, Resource::Engine);
    assert!(matches!(result, Err(AccessError::SessionEnded)));
    let record = site.last_event_named("session_ended");
    assert_eq!(record["fields"]["reason"], "displaced");
    assert_eq!(record["fields"]["session"], first.id().to_string());
    control
        .authorize(&second, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
    control
        .authorize(&third, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();

    let settings = Settings {
        max_person_sessions: 1,
        ..Settings::default()
    };
    control
        .set_settings(&site.fixture.configure_admin, settings)
        .unwrap();
    let fourth = control
        .login_person("engineer", &password(PERSON_PASSWORD))
        .unwrap();
    for gone in [&second, &third] {
        assert!(matches!(
            control.authorize(gone, Action::ReadDecisionRecords, Resource::Engine),
            Err(AccessError::SessionEnded)
        ));
    }
    control
        .authorize(&fourth, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
}

/// ACC-15
#[test]
fn refusals_name_the_policy_and_are_recorded() {
    let site = Site::new();
    let control = site.control();
    let result = control.authorize(
        &site.fixture.product,
        Action::ActOnDecision,
        Resource::Task("quality-check"),
    );
    assert!(
        matches!(&result, Err(AccessError::Refused { principal, action: Action::ActOnDecision, .. }) if principal == "vendor-product"),
        "{result:?}"
    );
    let record = site.last_event_named("access_refused");
    assert_eq!(
        record["fields"]["principal"],
        pseudonym(&site, "vendor-product")
    );
    assert_eq!(record["fields"]["action"], "ActOnDecision");
    assert_eq!(record["fields"]["resource"], "Task::\"quality-check\"");
    assert_eq!(
        record["fields"]["policies"],
        "forbid-program-acting-on-decisions"
    );
    assert_eq!(record["outcome"], "refused");

    let result = control.authorize(
        &site.fixture.observer,
        Action::ImportBundle,
        Resource::Engine,
    );
    assert!(matches!(result, Err(AccessError::Refused { .. })));
    assert_eq!(
        site.last_event_named("access_refused")["fields"]["policies"],
        ""
    );

    let permit = control
        .authorize(
            &site.fixture.engineer,
            Action::ImportBundle,
            Resource::Engine,
        )
        .unwrap();
    assert_eq!(permit.principal(), "engineer");
    assert_eq!(permit.action(), Action::ImportBundle);
    let record = site.last_event_named("access_permitted");
    assert_eq!(record["fields"]["policies"], "engineer-engine");
}

/// ACC-15: roles are read at check time, so a revocation applies at once.
#[test]
fn roles_are_read_at_check_time() {
    let site = Site::new();
    let control = site.control();
    let engineer = &site.fixture.engineer;
    control
        .authorize(engineer, Action::ImportBundle, Resource::Engine)
        .unwrap();
    control
        .revoke_role(site.admin(), "engineer", Role::Engineer)
        .unwrap();
    assert!(matches!(
        control.authorize(engineer, Action::ImportBundle, Resource::Engine),
        Err(AccessError::Refused { .. })
    ));
    control
        .assign_role(site.admin(), "engineer", Role::Observer)
        .unwrap();
    control
        .authorize(engineer, Action::ReadDecisionRecords, Resource::Engine)
        .unwrap();
}

/// ACC-15: a policy that errors refuses and is recorded as an error.
#[test]
fn erroring_policy_refuses() {
    let site = Site::new();
    let control = site.control();
    let overflowing = r#"
        @id("overflow")
        permit(principal in Role::"Observer", action == Action::"ShredRecords", resource is Engine)
        when { context.time + 9223372036854775807 > 0 };
    "#;
    control
        .set_site_policies(site.admin(), overflowing)
        .unwrap();
    let result = control.authorize(
        &site.fixture.observer,
        Action::ShredRecords,
        Resource::Engine,
    );
    assert!(
        matches!(result, Err(AccessError::Refused { .. })),
        "{result:?}"
    );
    let record = site.last_event_named("policy_error");
    let errors = record["fields"]["errors"].as_str().unwrap();
    assert!(errors.contains("site-overflow"), "{errors}");
    assert!(errors.contains("integer overflow"), "{errors}");
    assert_eq!(record["fields"]["action"], "ShredRecords");
    assert_eq!(record["outcome"], "failed");
    // Other principals are untouched by a policy whose scope they miss.
    control
        .authorize(
            &site.fixture.configure_admin,
            Action::ShredRecords,
            Resource::Engine,
        )
        .unwrap();
}

/// ACC-18
#[test]
fn site_policy_change_validates_records_and_applies() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    let observer = &site.fixture.observer;
    let refused = control.authorize(observer, Action::ImportBundle, Resource::Engine);
    assert!(matches!(refused, Err(AccessError::Refused { .. })));

    let invalid = r#"permit(principal, action == Action::"Fly", resource);"#;
    let result = control.set_site_policies(admin, invalid);
    assert!(
        matches!(&result, Err(AccessError::Policy { reason }) if reason.contains("Fly")),
        "{result:?}"
    );
    assert!(site.events_named("policy_changed").is_empty());

    let valid = r#"
        @id("observers-import")
        permit(principal in Role::"Observer", action == Action::"ImportBundle", resource is Engine);
    "#;
    control.set_site_policies(admin, valid).unwrap();
    let record = site.last_event_named("policy_changed");
    assert_eq!(
        record["fields"]["principal"],
        pseudonym(&site, SECURITY_ADMIN)
    );
    assert_eq!(
        record["fields"]["policies_digest"],
        anet_trust::Sha256Digest::of_bytes(valid.as_bytes()).to_string()
    );
    assert_eq!(control.site_policies(admin).unwrap(), valid);
    let permit = control
        .authorize(observer, Action::ImportBundle, Resource::Engine)
        .unwrap();
    assert_eq!(permit.action(), Action::ImportBundle);
    assert_eq!(
        site.last_event_named("access_permitted")["fields"]["policies"],
        "site-observers-import"
    );

    assert!(matches!(
        control.set_site_policies(observer, ""),
        Err(AccessError::Refused { .. })
    ));
    assert!(matches!(
        control.site_policies(observer),
        Err(AccessError::Refused { .. })
    ));

    let (reopened, _workspace) = site.reopen();
    let reopened = reopened.unwrap();
    let observer_again = reopened
        .login_person("observer", &password(PERSON_PASSWORD))
        .unwrap();
    reopened
        .authorize(&observer_again, Action::ImportBundle, Resource::Engine)
        .unwrap();
}

/// ACC-19
#[test]
fn administrative_permits_are_recorded_and_decisions_are_not() {
    let site = Site::new();
    let control = site.control();
    let before = site.events_named("access_permitted").len();
    let product = &site.fixture.product;
    control
        .authorize(product, Action::Decide, Resource::Task("quality-check"))
        .unwrap();
    control
        .authorize(
            product,
            Action::ReadExplanation,
            Resource::Task("quality-check"),
        )
        .unwrap();
    control
        .authorize(
            &site.fixture.operator,
            Action::ActOnDecision,
            Resource::Task("quality-check"),
        )
        .unwrap();
    control
        .authorize(
            &site.fixture.observer,
            Action::ReadDecisionRecords,
            Resource::Engine,
        )
        .unwrap();
    assert_eq!(site.events_named("access_permitted").len(), before);
    let mut counted: BTreeMap<&str, usize> = BTreeMap::new();
    for (session, action, resource) in [
        (product, Action::LoadModel, Resource::Engine),
        (
            &site.fixture.engineer,
            Action::ImportBundle,
            Resource::Engine,
        ),
        (
            &site.fixture.configure_admin,
            Action::ShredRecords,
            Resource::Engine,
        ),
        (
            &site.fixture.audit,
            Action::ExportSecurityLog,
            Resource::Engine,
        ),
        (
            &site.fixture.engineer,
            Action::ChangeThreshold,
            Resource::Task("quality-check"),
        ),
    ] {
        control.authorize(session, action, resource).unwrap();
        *counted.entry(action.name()).or_default() += 1;
        let record = site.last_event_named("access_permitted");
        assert_eq!(record["fields"]["action"], action.name());
        assert_eq!(
            record["fields"]["principal"],
            pseudonym(&site, session.principal())
        );
    }
    assert_eq!(
        site.events_named("access_permitted").len(),
        before + counted.values().sum::<usize>()
    );
}

/// ACC-20: the directory checks of spec 0002, and one opener at a time.
#[test]
fn store_directory_protection_is_the_model_stores() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::new();
    let twice = AccessControl::open(AccessConfig::new(
        &site.access_directory,
        site_key(),
        Arc::clone(&site.log),
    ));
    assert!(
        matches!(twice, Err(AccessError::InUse(_))),
        "{:?}",
        twice.err()
    );

    let directory = site.access_directory.clone();
    let log_directory = site.workspace.path().join("log-for-protection");
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    drop(site.fixture);
    for mode in [0o770, 0o705, 0o750] {
        fs::set_permissions(&directory, fs::Permissions::from_mode(mode)).unwrap();
        let result =
            AccessControl::open(AccessConfig::new(&directory, site_key(), Arc::clone(&log)));
        assert!(
            matches!(result, Err(AccessError::Protection { .. })),
            "mode {mode:o}: {:?}",
            result.err()
        );
    }
    fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)).unwrap();
    let principals = directory.join("principals.json");
    fs::set_permissions(&principals, fs::Permissions::from_mode(0o640)).unwrap();
    let result = AccessControl::open(AccessConfig::new(&directory, site_key(), Arc::clone(&log)));
    assert!(
        matches!(result, Err(AccessError::Protection { .. })),
        "{:?}",
        result.err()
    );
    fs::set_permissions(&principals, fs::Permissions::from_mode(0o600)).unwrap();
    AccessControl::open(AccessConfig::new(&directory, site_key(), log)).unwrap();
}

/// ACC-21
#[test]
fn edited_store_file_is_refused() {
    let site = Site::new();
    let mut content = site.read_tagged_content("principals.json");
    let tagged: serde_json::Value =
        serde_json::from_slice(&fs::read(site.store_file("principals.json")).unwrap()).unwrap();
    let position = content.iter().position(|byte| *byte == b'"').unwrap();
    content[position] = b'\'';
    let flipped = serde_json::json!({
        "v": 1,
        "name": "principals.json",
        "tag": tagged["tag"],
        "content": base64::engine::general_purpose::STANDARD.encode(&content),
    });
    let original = fs::read(site.store_file("principals.json")).unwrap();
    fs::write(
        site.store_file("principals.json"),
        serde_json::to_vec(&flipped).unwrap(),
    )
    .unwrap();
    let log_directory = site.workspace.path().join("log-for-tamper");
    private_directory(&log_directory);
    let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
    let directory = site.access_directory.clone();
    let policies_bytes = fs::read(site.store_file("policies.cedar")).unwrap();
    drop(site.fixture);
    let result = AccessControl::open(AccessConfig::new(&directory, site_key(), Arc::clone(&log)));
    assert!(
        matches!(
            result,
            Err(AccessError::Tampered {
                file: "principals.json"
            })
        ),
        "{:?}",
        result.err()
    );
    let head = log.head().unwrap();
    let mut exported = Vec::new();
    security_log::export_records(&log_directory, head.seq, head.seq, &mut exported).unwrap();
    assert!(
        String::from_utf8(exported)
            .unwrap()
            .contains("access_store_open_refused")
    );

    // A correctly tagged file under another file's name is refused too.
    fs::write(directory.join("principals.json"), &original).unwrap();
    fs::write(directory.join("policies.cedar"), &original).unwrap();
    let result = AccessControl::open(AccessConfig::new(&directory, site_key(), Arc::clone(&log)));
    assert!(
        matches!(
            result,
            Err(AccessError::Tampered {
                file: "policies.cedar"
            })
        ),
        "{:?}",
        result.err()
    );
    fs::write(directory.join("policies.cedar"), &policies_bytes).unwrap();
    AccessControl::open(AccessConfig::new(&directory, site_key(), log)).unwrap();
}

/// ACC-22
#[test]
fn log_holds_pseudonyms_only() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    control
        .create_person(admin, "Jane Example", &password(PERSON_PASSWORD))
        .unwrap();
    control
        .assign_role(admin, "Jane Example", Role::Operator)
        .unwrap();
    let jane = control
        .login_person("Jane Example", &password(PERSON_PASSWORD))
        .unwrap();
    assert!(
        control
            .authorize(&jane, Action::ImportBundle, Resource::Engine)
            .is_err()
    );
    assert!(
        control
            .login_person("Jane Example", &password("wrong password here"))
            .is_err()
    );
    assert!(
        control
            .login_person("Mallory Unknown", &password("wrong password here"))
            .is_err()
    );
    control.logout(&jane).unwrap();
    control.remove_principal(admin, "Jane Example").unwrap();
    let names = [
        "Jane Example",
        "Mallory Unknown",
        SECURITY_ADMIN,
        "observer",
        "operator",
        "supervisor",
        "engineer",
        "configure-admin",
        "vendor-product",
        "training-job",
        "audit-tool",
    ];
    for record in site.records() {
        let text = serde_json::to_string(&record["fields"]).unwrap();
        for name in names {
            assert!(
                !text.contains(&format!("\"{name}\"")),
                "{text} names {name}"
            );
        }
    }
    assert!(
        site.records()
            .iter()
            .any(|record| record["event"] == "login_refused")
    );
}

/// ACC-23: the security log is exported through the access control only
/// for a permitted principal.
#[test]
fn security_log_export_needs_the_permit() {
    let site = Site::new();
    let control = site.control();
    let head = site.log.head().unwrap();
    let mut sink = Vec::new();
    let refused = control.export_security_log(&site.fixture.engineer, 1, head.seq, &mut sink);
    assert!(
        matches!(refused, Err(AccessError::Refused { .. })),
        "{refused:?}"
    );
    assert!(sink.is_empty());
    let written = control
        .export_security_log(&site.fixture.audit, 1, head.seq, &mut sink)
        .unwrap();
    assert_eq!(written, head.seq);
    assert_eq!(
        sink.iter().filter(|byte| **byte == b'\n').count() as u64,
        head.seq
    );
    let mut again = Vec::new();
    control
        .export_security_log(site.admin(), 1, head.seq, &mut again)
        .unwrap();
    assert_eq!(again, sink);
}

/// ACC-13, ACC-23: a person changes their own password and nobody else's.
#[test]
fn own_password_change_needs_the_current_one() {
    let site = Site::new();
    let control = site.control();
    let operator = &site.fixture.operator;
    let wrong = control.change_own_password(
        operator,
        &password("wrong password here"),
        &password("turbine hall nine candles"),
    );
    assert!(matches!(wrong, Err(AccessError::LoginRefused)), "{wrong:?}");
    control
        .change_own_password(
            operator,
            &password(PERSON_PASSWORD),
            &password("turbine hall nine candles"),
        )
        .unwrap();
    assert!(
        control
            .login_person("operator", &password(PERSON_PASSWORD))
            .is_err()
    );
    assert!(
        control
            .login_person("operator", &password("turbine hall nine candles"))
            .is_ok()
    );
    let record = site.last_event_named("credential_changed");
    assert_eq!(record["fields"]["principal"], pseudonym(&site, "operator"));
    assert_eq!(record["fields"]["subject"], pseudonym(&site, "operator"));
    let program = control.change_own_password(
        &site.fixture.product,
        &password(PERSON_PASSWORD),
        &password("turbine hall nine candles"),
    );
    assert!(
        matches!(program, Err(AccessError::Refused { .. })),
        "{program:?}"
    );
}

/// specs/0120 LCS-28: a wrong current password counts as a failed login, so
/// an open session is no way to guess the password without limit.
#[test]
fn wrong_current_passwords_lock_the_principal() {
    let site = Site::new();
    let control = site.control();
    let operator = &site.fixture.operator;
    for _ in 0..4 {
        let wrong = control.change_own_password(
            operator,
            &password("wrong password here"),
            &password("turbine hall nine candles"),
        );
        assert!(matches!(wrong, Err(AccessError::LoginRefused)), "{wrong:?}");
    }
    assert!(site.events_named("principal_locked").is_empty());

    let fifth = control.change_own_password(
        operator,
        &password("wrong password here"),
        &password("turbine hall nine candles"),
    );
    assert!(matches!(fifth, Err(AccessError::LoginRefused)), "{fifth:?}");
    let locked = site.last_event_named("principal_locked");
    assert_eq!(locked["fields"]["subject"], pseudonym(&site, "operator"));

    // The lock ended the session the guesses came from, and the right
    // password no longer changes anything through it.
    let after = control.change_own_password(
        operator,
        &password(PERSON_PASSWORD),
        &password("turbine hall nine candles"),
    );
    assert!(matches!(after, Err(AccessError::SessionEnded)), "{after:?}");
    assert!(
        control
            .login_person("operator", &password(PERSON_PASSWORD))
            .is_err()
    );
}

/// specs/0120 LCS-30: a changed credential ends the sessions opened with the
/// old one; the session a person changes their own password from stays.
#[test]
fn a_credential_change_ends_the_sessions_of_the_old_credential() {
    let site = Site::new();
    let control = site.control();
    let ended = |session: &Session| {
        let result = control.authorize(session, Action::ReadDecisionRecords, Resource::Engine);
        matches!(result, Err(AccessError::SessionEnded))
    };
    let operator = &site.fixture.operator;
    let elsewhere = control
        .login_person("operator", &password(PERSON_PASSWORD))
        .unwrap();

    control
        .change_own_password(
            operator,
            &password(PERSON_PASSWORD),
            &password("turbine hall nine candles"),
        )
        .unwrap();
    assert!(ended(&elsewhere));
    assert_eq!(
        site.last_event_named("session_ended")["fields"]["reason"],
        "credential_changed"
    );
    assert!(!ended(operator));

    control
        .set_password(
            &site.fixture.security_admin,
            "operator",
            &password("reset by the administrator"),
        )
        .unwrap();
    assert!(ended(operator));

    let product = &site.fixture.product;
    assert!(!ended(product));
    let new_keys = SignerKeyPair::generate().unwrap();
    control
        .register_program_keys(
            &site.fixture.security_admin,
            "vendor-product",
            &new_keys.public_keys().unwrap(),
        )
        .unwrap();
    assert!(ended(product));
}

/// specs/0120 LCS-29: a principal disabled while its password is being
/// checked gets no session. Password checks run one at a time, so three
/// other logins queued first hold this one in its check long enough for the
/// administrator's change to land.
#[test]
fn a_principal_disabled_during_its_login_gets_no_session() {
    let site = Site::new();
    let control = site.control();
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let _ = control.login_person("engineer", &password("wrong password here"));
            });
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        let login = scope.spawn(|| control.login_person("operator", &password(PERSON_PASSWORD)));
        std::thread::sleep(std::time::Duration::from_millis(60));
        control
            .set_enabled(&site.fixture.security_admin, "operator", false)
            .unwrap();

        let outcome = login.join().unwrap();
        assert!(
            matches!(outcome, Err(AccessError::LoginRefused)),
            "{outcome:?}"
        );
    });
    let refusals = site.events_named("login_refused");
    assert!(
        refusals
            .iter()
            .any(|record| record["fields"]["reason"] == "the principal changed during the login"),
        "{refusals:?}"
    );
}

/// A lock that has run out is not listed as a lock.
#[test]
fn a_lock_that_ran_out_is_not_listed() {
    let site = Site::new();
    let control = site.control();
    for _ in 0..5 {
        assert!(
            control
                .login_person("operator", &password("wrong password here"))
                .is_err()
        );
    }
    let lock_of_operator = |admin: &Session| {
        control
            .principals(admin)
            .unwrap()
            .into_iter()
            .find(|principal| principal.name == "operator")
            .unwrap()
            .locked_until
    };
    assert!(lock_of_operator(site.admin()).is_some());
    // The fixture's own sessions are idle past their limit by then.
    site.fixture.clock.advance(Duration::minutes(16));
    let admin_again = control
        .login_person(
            anet_test_support::SECURITY_ADMIN,
            &password(anet_test_support::SECURITY_ADMIN_PASSWORD),
        )
        .unwrap();
    assert!(lock_of_operator(&admin_again).is_none());
}

/// specs/0158: the settings file of a newer release opens without the
/// settings this one does not know, the log names them, and what is written
/// is what every release needs.
#[test]
fn a_newer_releases_settings_file_opens_and_what_is_ignored_is_recorded() {
    let site = Site::new();
    let mut stored: serde_json::Value =
        serde_json::from_slice(&site.read_tagged_content("settings.json")).unwrap();
    assert!(stored["serve"].get("prefix_park_seconds").is_none());
    stored["serve"]["later_setting"] = serde_json::json!(5);
    site.write_tagged("settings.json", &serde_json::to_vec(&stored).unwrap());
    let (reopened, workspace) = site.reopen();
    assert_eq!(reopened.unwrap().settings(), Settings::default());
    let log = fs::read_dir(workspace.path().join("access-log-reopened"))
        .unwrap()
        .filter_map(|entry| fs::read_to_string(entry.unwrap().path()).ok())
        .collect::<String>();
    assert!(log.contains("serve.later_setting"), "{log}");
}

/// ACC-13: settings are bounded and only a ConfigureAdmin changes them.
#[test]
fn settings_are_bounded() {
    let site = Site::new();
    let control = site.control();
    let configure_admin = &site.fixture.configure_admin;
    assert_eq!(control.settings(), Settings::default());
    let too_long = Settings {
        person_idle_minutes: 61,
        ..Settings::default()
    };
    assert!(matches!(
        control.set_settings(configure_admin, too_long),
        Err(AccessError::Settings { .. })
    ));
    let no_idle = Settings {
        person_idle_minutes: 0,
        ..Settings::default()
    };
    assert!(matches!(
        control.set_settings(configure_admin, no_idle),
        Err(AccessError::Settings { .. })
    ));
    let long_life = Settings {
        program_lifetime_hours: 25,
        ..Settings::default()
    };
    assert!(matches!(
        control.set_settings(configure_admin, long_life),
        Err(AccessError::Settings { .. })
    ));
    let allowed = Settings {
        person_idle_minutes: 60,
        person_lifetime_hours: 24,
        program_idle_minutes: 30,
        program_lifetime_hours: 1,
        max_person_sessions: 10,
        serve: anet_trust::ServeSettings::default(),
        tasks: Default::default(),
        profile: anet_trust::access::SiteProfile::Enterprise,
    };
    assert!(matches!(
        control.set_settings(site.admin(), allowed.clone()),
        Err(AccessError::Refused { .. })
    ));
    control
        .set_settings(configure_admin, allowed.clone())
        .unwrap();
    assert_eq!(control.settings(), allowed);
    let record = site.last_event_named("settings_changed");
    assert_eq!(record["fields"]["max_person_sessions"], 10);
    let (reopened, _workspace) = site.reopen();
    assert_eq!(reopened.unwrap().settings(), allowed);
}

/// specs/0144, LCF-1: a change whose file cannot be written fails and
/// leaves the state in memory and the log as they were.
#[test]
fn a_change_whose_file_fails_leaves_memory_unchanged() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    // A directory where a store file's temporary file goes stops every
    // write of that file.
    let principals_blocker = site.store_file("principals.json.tmp");
    fs::create_dir(&principals_blocker).unwrap();
    let created_before = site.events_named("principal_created").len();
    assert!(
        control
            .create_person(admin, "newcomer", &password(PERSON_PASSWORD))
            .is_err()
    );
    assert!(
        control
            .assign_role(admin, "observer", Role::SecurityAdmin)
            .is_err()
    );
    let listed = control.principals(admin).unwrap();
    assert!(listed.iter().all(|principal| principal.name != "newcomer"));
    let observer = listed
        .iter()
        .find(|principal| principal.name == "observer")
        .unwrap();
    assert!(!observer.roles.contains(&Role::SecurityAdmin));
    assert_eq!(site.events_named("principal_created").len(), created_before);
    fs::remove_dir(&principals_blocker).unwrap();
    control
        .create_person(admin, "newcomer", &password(PERSON_PASSWORD))
        .unwrap();

    let bindings_blocker = site.store_file("bindings.json.tmp");
    fs::create_dir(&bindings_blocker).unwrap();
    let binding = Binding {
        principal: "audit-tool".to_string(),
        account: PeerAccount::Unix { uid: 4242 },
        executable_sha256: None,
    };
    assert!(control.set_binding(admin, binding).is_err());
    assert!(control.bindings(admin).unwrap().is_empty());
    assert!(
        control
            .peer_binding(&PeerAccount::Unix { uid: 4242 })
            .is_none()
    );
}

/// specs/0144, LCF-26: a session whose limit ran out ends under that
/// limit at the next login, and is not counted or displaced as open.
#[test]
fn an_expired_session_is_swept_not_displaced() {
    let site = Site::new();
    let control = site.control();
    let first = &site.fixture.engineer;
    site.fixture.clock.advance(Duration::minutes(16));
    let second = control
        .login_person("engineer", &password(PERSON_PASSWORD))
        .unwrap();
    let ended: Vec<serde_json::Value> = site
        .events_named("session_ended")
        .into_iter()
        .filter(|record| record["fields"]["session"] == first.id().to_string())
        .collect();
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert_eq!(ended[0]["fields"]["reason"], "idle");
    let third = control
        .login_person("engineer", &password(PERSON_PASSWORD))
        .unwrap();
    assert!(
        site.events_named("session_ended")
            .iter()
            .all(|record| record["fields"]["reason"] != "displaced")
    );
    for open in [&second, &third] {
        control
            .authorize(open, Action::ReadDecisionRecords, Resource::Engine)
            .unwrap();
    }
}

/// specs/0144, LCF-26: removing a program removes its bindings, so a
/// program created again under its name is not logged in by them.
#[test]
fn a_binding_is_removed_with_its_principal() {
    let site = Site::new();
    let control = site.control();
    let admin = site.admin();
    let account = PeerAccount::Unix { uid: 4343 };
    control
        .set_binding(
            admin,
            Binding {
                principal: "audit-tool".to_string(),
                account: account.clone(),
                executable_sha256: None,
            },
        )
        .unwrap();
    control.remove_principal(admin, "audit-tool").unwrap();
    assert!(control.peer_binding(&account).is_none());
    let removal = site.last_event_named("binding_changed");
    assert_eq!(removal["fields"]["change"], "removed");

    control
        .create_program(
            admin,
            "audit-tool",
            ProgramPurpose::Audit,
            &site.fixture.audit_keys.public_keys().unwrap(),
        )
        .unwrap();
    let peer = PeerIdentity {
        account,
        pid: None,
        network_address: None,
    };
    assert!(matches!(
        control.login_bound(&peer, None),
        Err(AccessError::UnboundPeer(_))
    ));
    let (reopened, _workspace) = site.reopen();
    assert!(
        reopened
            .unwrap()
            .peer_binding(&PeerAccount::Unix { uid: 4343 })
            .is_none()
    );
}
