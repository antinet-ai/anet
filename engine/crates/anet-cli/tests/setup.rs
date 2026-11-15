//! `anet setup` and `anet serve` on the home it made (specs/0049): every
//! store opens, the printed keys verify both logs and are on no file, a
//! failed or refused setup leaves nothing, and the service serves the home.

#![cfg(unix)]

use anet_access::site_key::read_site_key;
use anet_records::DecisionRecords;
use anet_test_support::PERSON_PASSWORD;
use anet_trust::security_log::{self, InitialKey};
use anet_trust::{AccessConfig, AccessControl, Role, SecurityLog, SecurityLogConfig};
use std::fs;
use std::io::{BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::time::Duration;

const ADMIN: &str = "site-admin";

fn anet(arguments: &[&str], stdin: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(arguments)
        .env_remove("ANET_HOME")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn private_workspace() -> tempfile::TempDir {
    let workspace = tempfile::tempdir().unwrap();
    fs::set_permissions(workspace.path(), fs::Permissions::from_mode(0o700)).unwrap();
    workspace
}

/// `<label> <log id>: <key>` for each of the two lines setup prints.
fn printed_keys(stdout: &str) -> Vec<(String, String, InitialKey)> {
    stdout
        .lines()
        .map(|line| {
            let (label_and_id, key) = line.split_once(": ").unwrap();
            let (label, log_id) = label_and_id.rsplit_once(' ').unwrap();
            (
                label.to_string(),
                log_id.to_string(),
                InitialKey::from_hex(key).unwrap(),
            )
        })
        .collect()
}

/// Exports every record of a log and verifies it with the printed key, the
/// way `anet-audit export` and `anet-audit verify` do. Returns the export.
fn export_and_verify(directory: &Path, key: &InitialKey) -> String {
    let head = SecurityLog::open(SecurityLogConfig::new(directory))
        .unwrap()
        .head()
        .unwrap();
    let mut exported = Vec::new();
    security_log::export_records(directory, 1, head.seq, &mut exported).unwrap();
    let verified =
        security_log::verify(BufReader::new(exported.as_slice()), key, Some(head)).unwrap();
    assert_eq!(verified.first_seq, 1);
    text(&exported)
}

fn files_under(directory: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            files.push(path);
        }
    }
    files
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn setup_creates_a_whole_site_and_hands_over_both_keys_once() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let home_text = home.to_str().unwrap();
    let output = anet(
        &["setup", "--home", home_text, "--admin", ADMIN],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    let stdout = text(&output.stdout);
    let stderr = text(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(stderr.contains("auditor"), "{stderr}");
    assert!(
        stderr.contains(&format!("anet serve --home {home_text}")),
        "{stderr}"
    );

    let keys = printed_keys(&stdout);
    assert_eq!(keys.len(), 2, "{stdout}");
    let (log_label, log_id, log_key) = &keys[0];
    let (records_label, records_id, records_key) = &keys[1];
    assert_eq!(log_label, "security log");
    assert_eq!(records_label, "decision records");
    assert_eq!(&log_key.log_id().to_string(), log_id);
    assert_eq!(&records_key.log_id().to_string(), records_id);

    for folder in ["", "log", "access", "models", "records"] {
        assert_eq!(mode(&home.join(folder)), 0o700, "{folder}");
    }
    assert_eq!(mode(&home.join("site.key")), 0o600);
    assert_eq!(fs::read_dir(home.join("models")).unwrap().count(), 0);

    for file in files_under(&home) {
        let contents = fs::read(&file).unwrap();
        for (_, _, key) in &keys {
            let hex = key.to_hex();
            assert!(
                !contents
                    .windows(hex.len())
                    .any(|window| window == hex.as_bytes()),
                "{} holds an initial key",
                file.display()
            );
        }
    }

    let log_export = export_and_verify(&home.join("log"), log_key);
    let records_export = export_and_verify(&home.join("records"), records_key);
    assert!(records_export.contains("\"log_created\""));
    let created_event = log_export
        .lines()
        .find(|line| line.contains("\"records_created\""))
        .expect("no records_created event");
    assert!(
        created_event.contains(records_id.as_str()),
        "{created_event}"
    );
    assert!(created_event.contains("retention_days"), "{created_event}");
    assert!(created_event.contains("\"principal\""), "{created_event}");

    let site_key = read_site_key(&home.join("site.key")).unwrap();
    let log = SecurityLog::open(SecurityLogConfig::new(home.join("log"))).unwrap();
    let access = AccessControl::open(AccessConfig::new(
        home.join("access"),
        site_key.clone(),
        Arc::clone(&log),
    ))
    .unwrap();
    let admin = access
        .login_person(ADMIN, &anet_trust::Password::new(PERSON_PASSWORD))
        .unwrap();
    let principals = access.principals(&admin).unwrap();
    assert_eq!(principals.len(), 1);
    assert_eq!(principals[0].name, ADMIN);
    assert!(principals[0].roles.contains(&Role::SecurityAdmin));
    assert!(access.site_signing_public_keys().is_some());
    let retention = access.settings().serve.records_retention_days;
    DecisionRecords::open(&home.join("records"), site_key, retention, access).unwrap();
}

#[test]
fn setup_refuses_a_home_with_files_and_mismatched_passwords() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    fs::create_dir(&home).unwrap();
    fs::set_permissions(&home, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(home.join("notes.txt"), "kept").unwrap();
    let output = anet(
        &["setup", "--home", home.to_str().unwrap(), "--admin", ADMIN],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    assert!(!output.status.success());
    assert!(
        text(&output.stderr).contains("already holds files"),
        "{}",
        text(&output.stderr)
    );
    assert_eq!(output.stdout, b"");
    let left: Vec<_> = fs::read_dir(&home)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(left, ["notes.txt"]);

    let new_home = workspace.path().join("new-site");
    let output = anet(
        &[
            "setup",
            "--home",
            new_home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
        &format!("{PERSON_PASSWORD}\nanother password entirely\n"),
    );
    assert!(!output.status.success());
    assert!(
        text(&output.stderr).contains("do not match"),
        "{}",
        text(&output.stderr)
    );
    assert!(!new_home.exists());
}

#[test]
fn a_setup_that_fails_part_way_removes_everything_it_made() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    // The access store refuses a password this short only after the
    // security log and the site key file exist, so the clean-up runs.
    let output = anet(
        &["setup", "--home", home.to_str().unwrap(), "--admin", ADMIN],
        "short\nshort\n",
    );
    let stderr = text(&output.stderr);
    assert!(!output.status.success());
    assert!(
        stderr.contains("Setup failed and removed what it had created"),
        "{stderr}"
    );
    assert_eq!(output.stdout, b"");
    assert!(!home.exists());

    let existing = workspace.path().join("existing");
    fs::create_dir(&existing).unwrap();
    fs::set_permissions(&existing, fs::Permissions::from_mode(0o700)).unwrap();
    let output = anet(
        &[
            "setup",
            "--home",
            existing.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
        "short\nshort\n",
    );
    assert!(!output.status.success());
    assert!(existing.exists());
    assert_eq!(fs::read_dir(&existing).unwrap().count(), 0);
}

#[test]
fn serve_runs_the_site_in_the_home_with_its_decision_records() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let home_text = home.to_str().unwrap();
    let output = anet(
        &["setup", "--home", home_text, "--admin", ADMIN],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    let keys = printed_keys(&text(&output.stdout));

    let socket = workspace.path().join("anet.sock");
    let socket_text = socket.to_str().unwrap();
    let mut service = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args(["serve", "--home", home_text, "--socket", socket_text])
        .args(["--memory-mib", "512", "--threads", "1"])
        .env_remove("ANET_HOME")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut ready = false;
    for _ in 0..500 {
        if anet_test_support::listener_ready(&socket) {
            ready = true;
            break;
        }
        if let Some(status) = service.try_wait().unwrap() {
            let output = service.wait_with_output().unwrap();
            panic!("serve exited with {status}: {}", text(&output.stderr));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(ready, "the service never listened");

    // The setup's SecurityAdmin logs in over the socket, and every logged-in
    // principal may read the status.
    let output = anet(
        &["status", "--as", ADMIN, "--socket", socket_text],
        &format!("{PERSON_PASSWORD}\n"),
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(
        text(&output.stdout).contains("uptime:"),
        "{}",
        text(&output.stdout)
    );

    let stopped = Command::new("kill")
        .args(["-INT", &service.id().to_string()])
        .status()
        .unwrap();
    assert!(stopped.success());
    let output = service.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));

    let log_export = export_and_verify(&home.join("log"), &keys[0].2);
    assert!(log_export.contains("\"serve_started\""));
    assert!(log_export.contains("\"login_succeeded\""));
    let records_export = export_and_verify(&home.join("records"), &keys[1].2);
    assert!(
        records_export.contains("\"log_opened\""),
        "{records_export}"
    );

    let missing = workspace.path().join("no-site");
    let output = anet(
        &[
            "serve",
            "--home",
            missing.to_str().unwrap(),
            "--socket",
            socket_text,
        ],
        "",
    );
    assert!(!output.status.success());
    assert!(
        text(&output.stderr).contains("run `anet setup` first"),
        "{}",
        text(&output.stderr)
    );
}
