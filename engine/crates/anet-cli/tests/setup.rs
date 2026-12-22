//! `anet setup` and `anet serve` on the home it made (specs/0049): every
//! store opens, the printed keys verify both logs and are on no file, a
//! failed or refused setup leaves nothing, and the service serves the home.
//! On Windows the folders' and the key file's protected DACLs stand in for
//! the Unix modes.

use anet_access::site_key::read_site_key;
use anet_records::DecisionRecords;
use anet_test_support::PERSON_PASSWORD;
use anet_trust::security_log::{self, InitialKey};
use anet_trust::{AccessConfig, AccessControl, Role, SecurityLog, SecurityLogConfig};
use std::fs;
use std::io::{BufReader, Write};
#[cfg(unix)]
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
    let workspace = anet_test_support::private_temp_dir();
    #[cfg(unix)]
    fs::set_permissions(workspace.path(), fs::Permissions::from_mode(0o700)).unwrap();
    workspace
}

#[cfg(unix)]
fn mode_of(path: &Path) -> u32 {
    fs::metadata(path).unwrap().permissions().mode() & 0o777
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

/// Unix: the folder is 0700 and the key file 0600. Windows: the DACL is
/// protected and grants only SYSTEM, Administrators and the account running
/// the tests, the set the stores create and check (specs/0002).
#[cfg(unix)]
fn assert_private(path: &Path, is_folder: bool) {
    let mode = fs::metadata(path).unwrap().permissions().mode() & 0o777;
    let expected = if is_folder { 0o700 } else { 0o600 };
    assert_eq!(mode, expected, "{}", path.display());
}

#[cfg(windows)]
fn assert_private(path: &Path, is_folder: bool) {
    assert_eq!(path.is_dir(), is_folder, "{}", path.display());
    let account = anet_trust::windows_security::current_account_sid().unwrap();
    let sddl = anet_trust::windows_security::dacl_sddl(path).unwrap();
    assert!(sddl.starts_with("D:P"), "{}: {sddl}", path.display());
    let trustees: Vec<&str> = sddl
        .split('(')
        .skip(1)
        .map(|entry| entry.trim_end_matches(')').rsplit(';').next().unwrap())
        .collect();
    assert!(!trustees.is_empty(), "{}: {sddl}", path.display());
    for trustee in trustees {
        assert!(
            ["SY", "BA", account.as_str()].contains(&trustee),
            "{} grants {trustee}: {sddl}",
            path.display()
        );
    }
    assert!(sddl.contains(&account), "{}: {sddl}", path.display());
}

/// A folder only the account running the tests can open, made the way a
/// site's installer would.
fn private_folder(path: &Path) {
    #[cfg(unix)]
    {
        fs::create_dir(path).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    #[cfg(windows)]
    anet_test_support::private_directory(path);
}

/// Unix: SIGINT, and the service exits cleanly. Windows: a console program
/// cannot be sent Ctrl-C alone, so the service is ended there; everything
/// the test reads afterwards was written while it served.
fn stop(service: std::process::Child) {
    #[cfg(unix)]
    {
        let stopped = Command::new("kill")
            .args(["-INT", &service.id().to_string()])
            .status()
            .unwrap();
        assert!(stopped.success());
        let output = service.wait_with_output().unwrap();
        assert!(output.status.success(), "{}", text(&output.stderr));
    }
    #[cfg(windows)]
    {
        let mut service = service;
        service.kill().unwrap();
        service.wait().unwrap();
    }
}

#[test]
fn setup_creates_a_whole_site_and_hands_over_both_keys_once() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let home_text = home.to_str().unwrap();
    let output = anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home_text,
            "--admin",
            ADMIN,
        ],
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
        assert_private(&home.join(folder), true);
    }
    assert_private(&home.join("site.key"), false);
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

/// specs/0151 QIN-1: on a machine's first run the data folder holds no
/// `anet` folder yet; the personal site is made with the folders above it,
/// each private to the account.
#[cfg(unix)]
#[test]
fn a_personal_site_is_made_with_the_missing_folders_above_it() {
    let workspace = private_workspace();
    let data_folder = workspace.path().join("data");
    private_folder(&data_folder);
    let home = data_folder.join("anet").join("site");

    let output = anet(&["setup", "--home", home.to_str().unwrap()], "");
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(home.join("personal").is_file());
    for created in [data_folder.join("anet"), home.clone()] {
        assert_eq!(mode_of(&created), 0o700, "{}", created.display());
    }
}

/// specs/0164 FRU-2, FRU-3: the account's own group-writable folders above
/// a new site are closed when they are inside its home folder, and refused
/// untouched anywhere else.
#[cfg(unix)]
#[test]
fn group_writable_folders_are_closed_inside_the_account_home_only() {
    let workspace = private_workspace();
    let account_home = workspace.path().canonicalize().unwrap();
    let data_folder = account_home.join("data");
    private_folder(&data_folder);
    fs::set_permissions(&data_folder, fs::Permissions::from_mode(0o775)).unwrap();
    let home = data_folder.join("anet").join("site");
    let set_up_as = |account_home: &Path| {
        Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(["setup", "--home", home.to_str().unwrap()])
            .env("HOME", account_home)
            .env_remove("ANET_HOME")
            .stdin(Stdio::null())
            .output()
            .unwrap()
    };

    let elsewhere = account_home.join("elsewhere");
    private_folder(&elsewhere);
    let output = set_up_as(&elsewhere);
    assert_eq!(output.status.code(), Some(1));
    assert!(text(&output.stderr).contains("chmod go-w"));
    assert_eq!(mode_of(&data_folder), 0o775);
    assert!(!home.exists());

    let output = set_up_as(&account_home);
    let messages = text(&output.stderr);
    assert!(output.status.success(), "{messages}");
    assert!(
        messages.contains(&format!("no longer write to {}", data_folder.display())),
        "{messages}"
    );
    assert_eq!(mode_of(&data_folder), 0o755);
    assert!(home.join("personal").is_file());
}

#[test]
fn setup_refuses_a_home_with_files_and_mismatched_passwords() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    private_folder(&home);
    fs::write(home.join("notes.txt"), "kept").unwrap();
    let output = anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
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
            "--enterprise",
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
        &[
            "setup",
            "--enterprise",
            "--home",
            home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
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
    private_folder(&existing);
    let output = anet(
        &[
            "setup",
            "--enterprise",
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

/// Runs an enterprise setup in `home` with passwords that are accepted.
fn enterprise_setup(home: &Path) -> Output {
    anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    )
}

/// specs/0167 SPF-1: an account that owns the site's folder and may not
/// write beside it, as the service's account under `/var/lib`.
#[cfg(unix)]
#[test]
fn setup_needs_no_more_than_the_empty_folder_it_was_given() {
    use std::os::unix::fs::PermissionsExt;
    let workspace = private_workspace();
    let closed = workspace.path().join("closed");
    private_folder(&closed);
    let (enterprise, personal) = (closed.join("enterprise"), closed.join("personal"));
    private_folder(&enterprise);
    private_folder(&personal);
    fs::set_permissions(&closed, fs::Permissions::from_mode(0o500)).unwrap();

    let first = enterprise_setup(&enterprise);
    let second = anet(&["setup", "--home", personal.to_str().unwrap()], "");
    fs::set_permissions(&closed, fs::Permissions::from_mode(0o700)).unwrap();

    assert!(first.status.success(), "{}", text(&first.stderr));
    assert_eq!(printed_keys(&text(&first.stdout)).len(), 2);
    assert!(second.status.success(), "{}", text(&second.stderr));
    for home in [&enterprise, &personal] {
        read_site_key(&home.join("site.key")).unwrap();
        assert!(!home.join(".setup-partial").exists());
        assert_private(home, true);
    }
    assert_eq!(fs::read_dir(&closed).unwrap().count(), 2);
}

/// specs/0167 SPF-3.
#[test]
fn a_cut_off_build_in_the_site_s_folder_is_replaced_only_when_it_is_alone() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let cut_off = home.join(".setup-partial");
    private_folder(&home);
    private_folder(&cut_off);
    fs::write(cut_off.join("site.key"), b"left by a cut-off setup").unwrap();
    fs::write(home.join("notes.txt"), b"a person's file").unwrap();
    let output = enterprise_setup(&home);
    assert!(!output.status.success());
    assert!(cut_off.join("site.key").exists() && home.join("notes.txt").exists());

    fs::remove_file(home.join("notes.txt")).unwrap();
    let output = enterprise_setup(&home);
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(!cut_off.exists());
    read_site_key(&home.join("site.key")).unwrap();
}

#[test]
fn serve_runs_the_site_in_the_home_with_its_decision_records() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let home_text = home.to_str().unwrap();
    let output = anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home_text,
            "--admin",
            ADMIN,
        ],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    let keys = printed_keys(&text(&output.stdout));

    let socket = anet_test_support::listener_path(workspace.path(), workspace.path());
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
        text(&output.stdout).contains("service: anet"),
        "{}",
        text(&output.stdout)
    );

    stop(service);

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

#[cfg(unix)]
#[test]
fn serve_refuses_a_vendor_key_file_others_can_change() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let home_text = home.to_str().unwrap();
    let output = anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home_text,
            "--admin",
            ADMIN,
        ],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    let vendor_keys = workspace.path().join("vendor.json");
    fs::write(&vendor_keys, b"{}").unwrap();
    fs::set_permissions(&vendor_keys, fs::Permissions::from_mode(0o666)).unwrap();
    let socket = anet_test_support::listener_path(workspace.path(), workspace.path());
    let output = anet(
        &[
            "serve",
            "--home",
            home_text,
            "--socket",
            socket.to_str().unwrap(),
            "--vendor-keys",
            &format!("{}=explanation", vendor_keys.display()),
        ],
        "",
    );
    assert!(!output.status.success());
    assert!(
        text(&output.stderr).contains("can be written by its group or by others"),
        "{}",
        text(&output.stderr)
    );
}

/// specs/0144, LCF-5: keys that cannot be written out leave nothing of the
/// site at its place, and a staging folder a cut-off setup left behind is
/// replaced by the next setup, which then succeeds.
#[test]
fn a_setup_whose_keys_cannot_be_printed_leaves_no_site() {
    let workspace = private_workspace();
    let home = workspace.path().join("site");
    let mut child = Command::new(env!("CARGO_BIN_EXE_anet"))
        .args([
            "setup",
            "--enterprise",
            "--home",
            home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ])
        .env_remove("ANET_HOME")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The reading end goes before setup writes, so its writes fail.
    drop(child.stdout.take());
    child
        .stdin
        .take()
        .unwrap()
        .write_all(format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n").as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let stderr = text(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("standard output"), "{stderr}");
    assert!(!home.exists());
    assert_eq!(fs::read_dir(workspace.path()).unwrap().count(), 0);

    let cut_off = workspace.path().join(".site.setup-partial");
    private_folder(&cut_off);
    fs::write(cut_off.join("site.key"), b"left by a cut-off setup").unwrap();
    let output = anet(
        &[
            "setup",
            "--enterprise",
            "--home",
            home.to_str().unwrap(),
            "--admin",
            ADMIN,
        ],
        &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(!cut_off.exists());
    assert_eq!(printed_keys(&text(&output.stdout)).len(), 2);
    read_site_key(&home.join("site.key")).unwrap();
}
