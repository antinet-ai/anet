use super::*;
use crate::sessions::ConnectionSessions;
use anet_test_support::{AccessFixture, private_directory, private_temp_dir};
use anet_trust::security_log::export_records;
use anet_trust::{Binding, PeerIdentity, SecurityLog, SecurityLogConfig, SiteKey};
use std::path::PathBuf;

const PRINCIPAL: &str = "vendor-product";

struct Site {
    _workspace: tempfile::TempDir,
    log_directory: PathBuf,
    log: Arc<SecurityLog>,
    fixture: AccessFixture,
    records_before: u64,
}

impl Site {
    fn new() -> Self {
        let workspace = private_temp_dir();
        let [access, log_directory] = ["access", "log"].map(|name| workspace.path().join(name));
        private_directory(&access);
        private_directory(&log_directory);
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture =
            AccessFixture::create(&access, Arc::clone(&log), SiteKey::from_bytes([7; 32]));
        let site = Self {
            _workspace: workspace,
            log_directory,
            records_before: 0,
            log,
            fixture,
        };
        site.bind(PRINCIPAL);
        Self {
            records_before: site.log.head().unwrap().seq,
            ..site
        }
    }

    fn bind(&self, principal: &str) {
        let binding = Binding {
            principal: principal.to_string(),
            account: anet_test_support::current_peer_account(),
            executable_sha256: None,
        };
        self.fixture
            .control
            .set_binding(&self.fixture.security_admin, binding)
            .unwrap();
    }

    fn sessions(&self) -> Arc<ConnectionSessions> {
        ConnectionSessions::new(Arc::clone(&self.fixture.control), Arc::clone(&self.log)).0
    }

    fn shared(&self) -> SharedSessions {
        SharedSessions::new(Arc::clone(&self.fixture.control))
    }

    fn session(&self, shared: &SharedSessions, connection: &ConnectionInfo) -> Session {
        shared
            .session_for(connection, PRINCIPAL, || {
                self.fixture.control.login_bound(&connection.peer, None)
            })
            .unwrap()
    }

    /// The events recorded since the site was set up.
    fn events(&self) -> Vec<String> {
        let last = self.log.head().unwrap().seq;
        if last == self.records_before {
            return Vec::new();
        }
        let mut exported = Vec::new();
        export_records(
            &self.log_directory,
            self.records_before + 1,
            last,
            &mut exported,
        )
        .unwrap();
        String::from_utf8(exported)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .map(|record| record["event"].as_str().unwrap().to_string())
            .collect()
    }
}

fn connection(id: u64, entry: Entry, account: PeerAccount) -> ConnectionInfo {
    ConnectionInfo {
        id,
        peer: PeerIdentity {
            account,
            pid: None,
            network_address: None,
        },
        entry,
    }
}

fn mine(id: u64, entry: Entry) -> ConnectionInfo {
    connection(id, entry, anet_test_support::current_peer_account())
}

#[test]
fn a_hundred_connections_have_one_session_that_ends_a_minute_after_the_last() {
    let site = Site::new();
    let shared = site.shared();
    let start = Instant::now();
    for id in 0..100 {
        let connection = mine(id, Entry::LocalPort);
        site.session(&shared, &connection);
        shared.connection_closed(id, start);
        shared.end_unused(start).unwrap();
    }
    assert_eq!(site.events(), ["login_succeeded"]);

    let almost_a_minute = KEPT_AFTER_THE_LAST_CONNECTION.saturating_sub(Duration::from_millis(1));
    shared.end_unused(start + almost_a_minute).unwrap();
    assert_eq!(site.events().len(), 1);
    shared
        .end_unused(start + KEPT_AFTER_THE_LAST_CONNECTION)
        .unwrap();
    assert_eq!(
        site.events(),
        ["login_succeeded", "access_permitted", "session_ended"]
    );
}

#[test]
fn a_session_stays_while_one_of_its_connections_is_open() {
    let site = Site::new();
    let shared = site.shared();
    let start = Instant::now();
    let much_later = start + KEPT_AFTER_THE_LAST_CONNECTION * 10;
    let first = site.session(&shared, &mine(1, Entry::LocalPort));
    let second = site.session(&shared, &mine(2, Entry::LocalPort));
    assert_eq!(first.id(), second.id());
    shared.connection_closed(1, start);
    shared.end_unused(much_later).unwrap();
    assert_eq!(site.events(), ["login_succeeded"]);

    shared.connection_closed(2, start);
    let third = site.session(&shared, &mine(3, Entry::LocalPort));
    shared.end_unused(much_later).unwrap();
    assert_eq!(third.id(), first.id());
    assert_eq!(site.events(), ["login_succeeded"]);
}

#[test]
fn the_editors_session_lasts_until_their_port_is_closed() {
    let site = Site::new();
    let shared = site.shared();
    let editors = site.session(&shared, &mine(1, Entry::EditorPort));
    let apps = site.session(&shared, &mine(2, Entry::LocalPort));
    assert_ne!(editors.id(), apps.id());
    shared
        .end_unused(Instant::now() + KEPT_AFTER_THE_LAST_CONNECTION * 100)
        .unwrap();
    shared.end_entry(Entry::EditorPort).unwrap();
    let access = &site.fixture.control;
    assert!(access.check_session(&editors).is_err());
    assert!(access.check_session(&apps).is_ok());
    shared.end_all().unwrap();
    assert!(access.check_session(&apps).is_err());
}

#[test]
fn a_session_past_its_idle_limit_is_followed_by_a_new_one() {
    let site = Site::new();
    let control = &site.fixture.control;
    let mut settings = control.settings();
    settings.program_idle_minutes = 5;
    let admin = &site.fixture.configure_admin;
    control.set_settings(admin, settings).unwrap();
    let shared = site.shared();
    for entry in [Entry::LocalPort, Entry::EditorPort] {
        let first = site.session(&shared, &mine(1, entry));
        site.fixture.clock.advance(chrono::Duration::minutes(6));
        let second = site.session(&shared, &mine(1, entry));
        assert_ne!(first.id(), second.id(), "{entry:?}");
        assert!(control.check_session(&second).is_ok());
    }
}

#[test]
fn requests_that_arrive_together_open_one_session() {
    let site = Site::new();
    let shared = site.shared();
    std::thread::scope(|scope| {
        for id in 0..8 {
            let (site, shared) = (&site, &shared);
            scope.spawn(move || site.session(shared, &mine(id, Entry::EditorPort)));
        }
    });
    assert_eq!(site.events(), ["login_succeeded"]);
}

#[test]
fn every_connections_account_is_still_checked() {
    let site = Site::new();
    let sessions = site.sessions();
    let known = sessions
        .authenticate(&mine(1, Entry::LocalPort), None)
        .unwrap();
    assert_eq!(known.principal(), PRINCIPAL);
    let stranger = connection(2, Entry::LocalPort, another_account());
    assert!(sessions.authenticate(&stranger, None).is_err());

    site.bind("training-job");
    let rebound = sessions
        .authenticate(&mine(3, Entry::LocalPort), None)
        .unwrap();
    assert_eq!(rebound.principal(), "training-job");
    assert!(site.fixture.control.check_session(&known).is_err());
}

#[test]
fn the_own_socket_keeps_a_session_for_each_connection() {
    let site = Site::new();
    let sessions = site.sessions();
    let [first, second] = [1, 2].map(|id| {
        sessions
            .authenticate(&mine(id, Entry::OwnSocket), None)
            .unwrap()
    });
    assert_ne!(first.id(), second.id());
}

#[cfg(unix)]
fn another_account() -> PeerAccount {
    let PeerAccount::Unix { uid } = anet_test_support::current_peer_account() else {
        panic!("the tests run as a Unix account");
    };
    PeerAccount::Unix { uid: uid + 1 }
}

#[cfg(windows)]
fn another_account() -> PeerAccount {
    PeerAccount::Windows {
        sid: "S-1-5-21-1-2-3-9999".to_string(),
    }
}
