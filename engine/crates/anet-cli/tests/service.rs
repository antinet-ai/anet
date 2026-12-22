//! `anet serve` as an operating-system service runs it (specs/0053): a
//! socket opened to one group, a live socket never taken over, a clean stop
//! on SIGTERM, and the development build's release line (specs/0054).

#![cfg(unix)]

use anet_test_support::PERSON_PASSWORD;
use anet_trust::{SecurityLog, SecurityLogConfig, security_log};
use std::fs;
use std::io::Write;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::Duration;

const ADMIN: &str = "site-admin";

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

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

struct Site {
    workspace: tempfile::TempDir,
    home: PathBuf,
}

impl Site {
    fn set_up(name: &str) -> Self {
        let workspace = anet_test_support::private_temp_dir();
        fs::set_permissions(workspace.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let home = workspace.path().join(name);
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
        Self { workspace, home }
    }

    fn serve(&self, socket: &Path, extra: &[&str]) -> Child {
        Command::new(env!("CARGO_BIN_EXE_anet"))
            .args(["serve", "--home", self.home.to_str().unwrap()])
            .args(["--socket", socket.to_str().unwrap()])
            .args(["--memory-mib", "512", "--threads", "1"])
            .args(extra)
            .env_remove("ANET_HOME")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }

    fn events_named(&self, name: &str) -> Vec<serde_json::Value> {
        self.events()
            .into_iter()
            .filter(|record| record["event"] == name)
            .collect()
    }

    fn events(&self) -> Vec<serde_json::Value> {
        let directory = self.home.join("log");
        let head = SecurityLog::open(SecurityLogConfig::new(&directory))
            .unwrap()
            .head()
            .unwrap();
        let mut exported = Vec::new();
        security_log::export_records(&directory, 1, head.seq, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
            .collect()
    }
}

fn wait_until_listening(service: &mut Child, socket: &Path) {
    for _ in 0..500 {
        if anet_test_support::listener_ready(socket) {
            return;
        }
        if let Some(status) = service.try_wait().unwrap() {
            let mut stderr = String::new();
            std::io::Read::read_to_string(service.stderr.as_mut().unwrap(), &mut stderr).unwrap();
            panic!("serve exited with {status}: {stderr}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("the service never listened on {}", socket.display());
}

fn signal(service: &Child, name: &str) {
    let sent = Command::new("kill")
        .args([&format!("-{name}"), &service.id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());
}

fn status_as_admin(socket: &Path) -> Output {
    anet(
        &[
            "status",
            "--as",
            ADMIN,
            "--socket",
            socket.to_str().unwrap(),
        ],
        &format!("{PERSON_PASSWORD}\n"),
    )
}

/// SVC-11 and SVC-10: SIGTERM stops the service as Ctrl-C does, and a
/// second service never takes over a socket that still answers.
#[test]
fn sigterm_stops_cleanly_and_a_live_socket_is_never_taken_over() {
    let first = Site::set_up("first");
    let second = Site::set_up("second");
    let socket = first.workspace.path().join("anet.sock");
    let mut running = first.serve(&socket, &[]);
    wait_until_listening(&mut running, &socket);

    let refused = second.serve(&socket, &[]).wait_with_output().unwrap();
    assert!(!refused.status.success());
    assert!(
        text(&refused.stderr).contains("another service is listening on"),
        "{}",
        text(&refused.stderr)
    );
    assert!(status_as_admin(&socket).status.success());

    signal(&running, "TERM");
    let output = running.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(!socket.exists(), "the socket was left behind");
    // Reading the log opens it, which adds `log_opened` after the service's
    // own last event.
    let names: Vec<String> = first
        .events()
        .iter()
        .map(|record| record["event"].as_str().unwrap().to_string())
        .collect();
    let stopped = names
        .iter()
        .rposition(|name| name == "serve_stopped")
        .unwrap();
    assert!(
        names[stopped + 1..].iter().all(|name| name == "log_opened"),
        "{names:?}"
    );
    let started = first.events_named("serve_started");
    assert_eq!(started.len(), 1);
    assert_eq!(
        started[0]["fields"]["release"], "development",
        "{}",
        started[0]
    );
}

/// SVC-9: with `--socket-group`, the socket is 0660 with that group in a
/// folder only that group may pass through; a group this account is not in,
/// or one that does not exist, is refused.
#[test]
fn the_socket_opens_to_one_group_only() {
    let site = Site::set_up("site");
    let run = site.workspace.path().join("run");
    fs::create_dir(&run).unwrap();
    let group_id = fs::metadata(site.workspace.path()).unwrap().gid();
    std::os::unix::fs::chown(&run, None, Some(group_id)).unwrap();
    fs::set_permissions(&run, fs::Permissions::from_mode(0o710)).unwrap();
    let group_name = text(&Command::new("id").arg("-gn").output().unwrap().stdout)
        .trim()
        .to_string();
    let socket = run.join("anet.sock");

    let refused = site.serve(&socket, &[]).wait_with_output().unwrap();
    assert!(
        !refused.status.success(),
        "a 0710 folder passed without the group"
    );

    let mut running = site.serve(&socket, &["--socket-group", &group_name]);
    wait_until_listening(&mut running, &socket);
    // The socket exists a moment before its group and mode are set; the
    // first answer comes after both.
    assert!(status_as_admin(&socket).status.success());
    let metadata = fs::symlink_metadata(&socket).unwrap();
    assert_eq!(metadata.mode() & 0o777, 0o660);
    assert_eq!(metadata.gid(), group_id);
    signal(&running, "TERM");
    assert!(running.wait_with_output().unwrap().status.success());

    for group in ["no-such-group-anet", "daemon"] {
        let refused = site
            .serve(&socket, &["--socket-group", group])
            .wait_with_output()
            .unwrap();
        assert!(!refused.status.success(), "{group} was accepted");
        assert!(
            text(&refused.stderr).contains(&format!("the socket group \"{group}\"")),
            "{}",
            text(&refused.stderr)
        );
    }
}

/// REL-1, REL-10: a build without release keys says it is a development
/// build.
#[test]
fn a_development_build_says_so() {
    let output = anet(&["version"], "");
    assert!(output.status.success(), "{}", text(&output.stderr));
    let printed = text(&output.stdout);
    if option_env!("ANET_RELEASE_KEYS").is_none() {
        assert!(printed.contains("release development"), "{printed}");
        assert!(
            printed.contains("release key none (development build)"),
            "{printed}"
        );
    }
}
