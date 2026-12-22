//! specs/0165 through the commands alone: an enterprise site from setup to
//! people and programs added while it runs, what a refusal says, and, with
//! a real typed-decision model, a first answer on a new site of each kind.
//! The model test needs `ANET_TEST_TYPED_RUNNER`, `ANET_TEST_TYPED_RUNTIME`
//! and `ANET_TEST_TYPED_MODEL`, as anet-serve's typed tests do.
#![cfg(unix)]

use anet_client::{Client, ConnectOptions};
use anet_test_support::{PERSON_PASSWORD, private_temp_dir};
use anet_trust::platform::Platform;
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::typed::TYPED_RUNTIME_ENTRY_FILE;
use anet_trust::{BundleKind, ModelRole, SignerKeyPair, TypedRuntimeEntry};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const ADMIN: &str = "site-admin";
const MODEL: &str = "largha:v1";

struct Answer {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

struct Site {
    workspace: tempfile::TempDir,
    service: Option<Child>,
}

impl Site {
    fn set_up(options: &[&str], stdin: &str) -> Self {
        let site = Self {
            workspace: private_temp_dir(),
            service: None,
        };
        let answer = site.anet(&[&["setup"], options].concat(), stdin);
        assert_eq!(answer.code, Some(0), "{}", answer.stderr);
        site
    }

    fn enterprise() -> Self {
        Self::set_up(
            &["--enterprise", "--admin", ADMIN],
            &format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n"),
        )
    }

    fn socket(&self) -> PathBuf {
        self.workspace.path().join("s")
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_anet"));
        command
            .env("ANET_HOME", self.workspace.path().join("site"))
            .env("ANET_SOCKET", self.socket());
        command
    }

    fn start(&mut self, options: &[&str]) {
        let log = std::fs::File::create(self.workspace.path().join("serve.log")).unwrap();
        let mut command = self.command();
        command
            .args(["serve", "--socket"])
            .arg(self.socket())
            .args(options)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log);
        let mut service = command.spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while !anet_test_support::listener_ready(&self.socket()) {
            let ended = service.try_wait().unwrap().is_some();
            assert!(
                !ended && Instant::now() < deadline,
                "{}",
                self.service_log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        self.service = Some(service);
    }

    fn service_log(&self) -> String {
        std::fs::read_to_string(self.workspace.path().join("serve.log")).unwrap()
    }

    fn anet(&self, arguments: &[&str], stdin: &str) -> Answer {
        let mut child = self
            .command()
            .args(arguments)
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
        let output = child.wait_with_output().unwrap();
        Answer {
            code: output.status.code(),
            stdout: String::from_utf8(output.stdout).unwrap(),
            stderr: String::from_utf8(output.stderr).unwrap(),
        }
    }

    /// The answer to a command run as `person`, with `typed` after their
    /// password.
    fn run_as(&self, person: &str, arguments: &[&str], typed: &str) -> Answer {
        self.anet(
            &[arguments, &["--as", person]].concat(),
            &format!("{PERSON_PASSWORD}\n{typed}"),
        )
    }

    fn done_as(&self, person: &str, arguments: &[&str], typed: &str) -> String {
        let answer = self.run_as(person, arguments, typed);
        assert_eq!(answer.code, Some(0), "{arguments:?}: {}", answer.stderr);
        answer.stdout
    }

    fn refused_as(&self, person: &str, arguments: &[&str]) -> String {
        let answer = self.run_as(person, arguments, "");
        assert_eq!(answer.code, Some(1), "{arguments:?}: {}", answer.stdout);
        answer.stderr
    }
}

impl Drop for Site {
    fn drop(&mut self) {
        if let Some(mut service) = self.service.take() {
            // The process may have ended already; the test's own failure is
            // what matters then.
            let _ = service.kill();
            let _ = service.wait();
        }
    }
}

#[test]
fn people_and_programs_are_added_while_an_enterprise_site_runs() {
    let mut site = Site::enterprise();
    site.start(&["--memory-mib", "512", "--threads", "1"]);
    let new_password = format!("{PERSON_PASSWORD}\n{PERSON_PASSWORD}\n");

    // An account nobody named is told both ways in.
    let stranger = site.anet(&["list"], "");
    assert_eq!(stranger.code, Some(1));
    for way_in in ["--as <name>", "anet program add <name>"] {
        assert!(stranger.stderr.contains(way_in), "{}", stranger.stderr);
    }

    let people = site.done_as(ADMIN, &["person", "list"], "");
    assert!(people.contains("site-admin   admin"), "{people}");

    let added = site.done_as(ADMIN, &["person", "add", "maria"], &new_password);
    assert_eq!(
        added,
        "added maria as operator; they sign in with `--as maria`\n"
    );
    site.done_as("maria", &["list"], "");

    // The refusal gives the command, and the command gives the permission.
    let refusal = site.refused_as("maria", &["typed", "load", "largha"]);
    let command = refusal
        .split('`')
        .nth(1)
        .unwrap_or_else(|| panic!("{refusal}"));
    assert_eq!(command, "anet person role maria operator engineer");
    let command: Vec<&str> = command.split(' ').skip(1).collect();
    site.done_as(ADMIN, &command, "");
    let after = site.refused_as("maria", &["typed", "load", "largha"]);
    assert!(!after.contains("may not"), "{after}");

    // A program on this account needs no key, no password and no restart.
    let added = site.done_as(ADMIN, &["program", "add", "line-monitor"], "");
    assert!(added.starts_with("added line-monitor"), "{added}");
    let listed = site.anet(&["list"], "");
    assert_eq!(listed.code, Some(0), "{}", listed.stderr);
    let refusal = site.anet(&["person", "list"], "");
    assert!(refusal.stderr.contains("admin role"), "{}", refusal.stderr);
    let programs = site.done_as(ADMIN, &["program", "list"], "");
    assert!(programs.contains("line-monitor"), "{programs}");
    let taken = site.refused_as(ADMIN, &["program", "add", "second-monitor"]);
    assert!(taken.contains("line-monitor"), "{taken}");
    let root = site.done_as(
        ADMIN,
        &["program", "add", "root-monitor", "--account", "root"],
        "",
    );
    assert!(root.contains("runs as root"), "{root}");
    let unknown = site.refused_as(
        ADMIN,
        &["program", "add", "ghost", "--account", "no-such-account"],
    );
    assert!(unknown.contains("no-such-account"), "{unknown}");

    // Each command removes its own kind, and the last administrator stays.
    let kind = site.refused_as(ADMIN, &["person", "remove", "line-monitor"]);
    assert!(kind.contains("is not a person"), "{kind}");
    site.done_as(ADMIN, &["program", "remove", "line-monitor"], "");
    assert_eq!(site.anet(&["list"], "").code, Some(1));
    for command in [
        &["person", "remove", ADMIN][..],
        &["person", "role", ADMIN, "operator"],
    ] {
        let last = site.refused_as(ADMIN, command);
        assert!(last.contains("make another person admin first"), "{last}");
    }
    site.done_as(ADMIN, &["person", "remove", "maria"], "");
    assert_eq!(site.run_as("maria", &["list"], "").code, Some(1));

    let mistyped = site.anet(&["person", "add", "ali", "enginer", "--as", ADMIN], "");
    assert_eq!(mistyped.code, Some(2));
    assert!(mistyped.stderr.contains("engineer"), "{}", mistyped.stderr);
}

#[test]
fn a_personal_site_has_no_accounts_to_manage() {
    let mut site = Site::set_up(&[], "");
    site.start(&["--memory-mib", "512", "--threads", "1"]);
    for command in [["person", "list"], ["program", "list"]] {
        let answer = site.anet(&command, "");
        assert_eq!(answer.code, Some(1), "{}", answer.stdout);
        assert!(
            answer.stderr.contains("everything on it is already yours")
                && answer.stderr.contains("anet setup --enterprise"),
            "{}",
            answer.stderr
        );
    }
}

fn directory_from(variable: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {what}")))
}

/// The runtime a vendor ships, signed, and the vendor's public keys.
fn signed_runtime(folder: &Path) -> (PathBuf, PathBuf) {
    let archive = directory_from(
        "ANET_TEST_TYPED_RUNTIME",
        "an unpacked ONNX Runtime archive",
    );
    let version = std::fs::read_to_string(archive.join("VERSION_NUMBER"))
        .unwrap()
        .trim()
        .to_string();
    let platform = Platform::host().unwrap();
    let library = match platform {
        Platform::MacosAarch64 => format!("libonnxruntime.{version}.dylib"),
        _ => format!("libonnxruntime.so.{version}"),
    };
    let bundle = folder.join("runtime");
    anet_test_support::private_directory(&bundle);
    std::fs::copy(archive.join("lib").join(&library), bundle.join(&library)).unwrap();
    let entry = TypedRuntimeEntry {
        format_version: 1,
        platform: platform.name().to_string(),
        version,
        library,
        cuda: None,
    };
    std::fs::write(
        bundle.join(TYPED_RUNTIME_ENTRY_FILE),
        serde_json::to_vec(&entry).unwrap(),
    )
    .unwrap();
    let vendor = SignerKeyPair::generate().unwrap();
    let spec = BundleSpec {
        role: ModelRole::typed_decision_runtime(),
        kind: BundleKind::Base,
        version: 1,
        base_bundle: None,
        entry: TYPED_RUNTIME_ENTRY_FILE.to_string(),
    };
    sign_bundle_directory(&bundle, &spec, &vendor).unwrap();
    let public_keys = folder.join("vendor.json");
    anet_trust::store::create_private_file(&public_keys)
        .unwrap()
        .write_all(&vendor.public_keys().unwrap().to_json().unwrap())
        .unwrap();
    (bundle, public_keys)
}

/// Imports, loads and asks, with nothing done to permissions on the way.
fn first_answer(site: &mut Site, person: Option<&str>) {
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let model = directory_from("ANET_TEST_TYPED_MODEL", "a typed-decision model directory");
    let (runtime, vendor) = signed_runtime(site.workspace.path());
    let vendor = format!("{}=typed-decision-runtime", vendor.display());
    site.start(&[
        "--memory-mib",
        "8192",
        "--typed-runner",
        runner.to_str().unwrap(),
        "--vendor-keys",
        &vendor,
    ]);
    let model = model.to_str().unwrap();
    for arguments in [
        &["import", runtime.to_str().unwrap()][..],
        &["typed", "import", model, "--name", MODEL, "--version", "1"],
        &["typed", "load", MODEL],
    ] {
        match person {
            Some(person) => {
                site.done_as(person, arguments, "");
            }
            None => {
                let answer = site.anet(arguments, "");
                assert_eq!(answer.code, Some(0), "{arguments:?}: {}", answer.stderr);
            }
        }
    }
    let answer = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(async {
            let mut client = Client::connect(&ConnectOptions {
                socket: Some(site.socket()),
                ..ConnectOptions::default()
            })
            .await
            .unwrap();
            if let Some(person) = person {
                client.login(person, PERSON_PASSWORD).await.unwrap();
            }
            client
                .request_json(
                    "POST",
                    "/v1/typed/decide",
                    Some(&serde_json::json!({
                        "model": MODEL,
                        "state": "You charged me twice. Refund it today or I am cancelling.",
                        "questions": { "urgent": { "type": "noul", "instructions": "Is this urgent?" } },
                    })),
                )
                .await
        })
        .unwrap_or_else(|error| panic!("{error}\n{}", site.service_log()));
    assert!(answer["answers"]["urgent"].is_object(), "{answer}");
}

#[test]
fn the_owner_of_a_new_personal_site_gets_a_decision() {
    first_answer(&mut Site::set_up(&[], ""), None);
}

#[test]
fn the_first_administrator_of_a_new_enterprise_site_gets_a_decision() {
    first_answer(&mut Site::enterprise(), Some(ADMIN));
}
