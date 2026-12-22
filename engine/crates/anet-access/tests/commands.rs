//! Tests of the `anet-access` binary (specs/0017 REV-4): every command run
//! the way a site's installer runs it, with the administrator's password
//! piped to standard input. Unix only, because the site key file's
//! protection is a file mode here and a binding names a Unix user id; the
//! Windows pass covers the DACL and `--sid`.
#![cfg(unix)]

use anet_trust::security_log::{self, InitialKey, LogHead};
use anet_trust::{SecurityLog, SecurityLogConfig, Sha256Digest, SignerKeyPair};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const ADMIN: &str = "site-admin";
const ADMIN_PASSWORD: &str = "seven quiet lanterns over the weir";
const OPERATOR: &str = "operator-ana";
const OPERATOR_PASSWORD: &str = "copper kettles hum before dawn";
const NEW_OPERATOR_PASSWORD: &str = "the night shift counts nine valves";
const PROGRAM: &str = "vendor-product";
const SITE_POLICY: &str = "permit(principal in Role::\"Observer\", action == Action::\"ImportBundle\", resource is Engine);\n";

/// An access store made by `anet-access init`, with the security log, the
/// site key file and the log's initial key the tests verify it with.
struct Installation {
    workspace: tempfile::TempDir,
    access_directory: PathBuf,
    log_directory: PathBuf,
    site_key_file: PathBuf,
    initial_key: InitialKey,
}

impl Installation {
    fn new() -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("access-log");
        anet_test_support::private_directory(&access_directory);
        anet_test_support::private_directory(&log_directory);
        let (log, initial_key) =
            SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        drop(log);
        let site_key_file = workspace.path().join("site.key");
        std::fs::write(&site_key_file, "5a".repeat(32)).unwrap();
        std::fs::set_permissions(&site_key_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let installation = Self {
            workspace,
            access_directory,
            log_directory,
            site_key_file,
            initial_key,
        };
        succeeded(installation.run(
            &[
                "init",
                installation.access(),
                "--log-dir",
                path_text(&installation.log_directory),
                "--site-key-file",
                path_text(&installation.site_key_file),
                "--admin",
                ADMIN,
            ],
            &[ADMIN_PASSWORD, ADMIN_PASSWORD],
        ));
        installation
    }

    fn access(&self) -> &str {
        path_text(&self.access_directory)
    }

    fn run(&self, arguments: &[&str], typed_lines: &[&str]) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_anet-access"))
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        for line in typed_lines {
            writeln!(stdin, "{line}").unwrap();
        }
        drop(stdin);
        child.wait_with_output().unwrap()
    }

    /// Runs `group command` on the store as `user`, typing `password` and
    /// then `more_lines`.
    fn command_as(
        &self,
        user: &str,
        password: &str,
        group_and_command: [&str; 2],
        options: &[&str],
        more_lines: &[&str],
    ) -> Output {
        let mut arguments = vec![
            group_and_command[0],
            group_and_command[1],
            self.access(),
            "--log-dir",
            path_text(&self.log_directory),
            "--site-key-file",
            path_text(&self.site_key_file),
            "--as",
            user,
        ];
        arguments.extend_from_slice(options);
        let mut typed_lines = vec![password];
        typed_lines.extend_from_slice(more_lines);
        self.run(&arguments, &typed_lines)
    }

    fn admin(&self, group_and_command: [&str; 2], options: &[&str], more_lines: &[&str]) -> Output {
        self.command_as(
            ADMIN,
            ADMIN_PASSWORD,
            group_and_command,
            options,
            more_lines,
        )
    }

    fn principals(&self) -> String {
        succeeded(self.admin(["principal", "list"], &[], &[]))
    }

    fn bindings(&self) -> String {
        succeeded(self.admin(["binding", "list"], &[], &[]))
    }

    /// A file holding a fresh program key pair's public keys.
    fn public_keys_file(&self, name: &str) -> PathBuf {
        let path = self.workspace.path().join(name);
        let keys = SignerKeyPair::generate().unwrap().public_keys().unwrap();
        std::fs::write(&path, keys.to_json().unwrap()).unwrap();
        path
    }

    fn add_program(&self) {
        let keys = self.public_keys_file("program-keys.json");
        succeeded(self.admin(
            ["program", "add"],
            &[
                "--name",
                PROGRAM,
                "--purpose",
                "product",
                "--keys",
                path_text(&keys),
            ],
            &[],
        ));
    }

    fn add_operator(&self) {
        succeeded(self.admin(
            ["person", "add"],
            &["--name", OPERATOR, "--role", "Operator"],
            &[OPERATOR_PASSWORD, OPERATOR_PASSWORD],
        ));
    }

    /// The log's head and every record so far, read after the binary has
    /// released the log.
    fn log(&self) -> (LogHead, Vec<u8>) {
        let log = SecurityLog::open(SecurityLogConfig::new(&self.log_directory)).unwrap();
        let head = log.head().unwrap();
        drop(log);
        let mut exported = Vec::new();
        security_log::export_records(&self.log_directory, 1, head.seq, &mut exported).unwrap();
        (head, exported)
    }

    fn events_named(&self, name: &str) -> Vec<serde_json::Value> {
        let (_, exported) = self.log();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
            .filter(|record| record["event"] == name)
            .collect()
    }

    /// The whole log still verifies against its initial key (LOG-4).
    fn assert_log_verifies(&self) {
        let (head, exported) = self.log();
        security_log::verify(exported.as_slice(), &self.initial_key, Some(head)).unwrap();
    }
}

fn path_text(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn succeeded(output: Output) -> String {
    assert!(
        output.status.success(),
        "the command failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn refused(output: Output) -> String {
    assert!(
        !output.status.success(),
        "the command succeeded: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn people_and_programs_are_managed() {
    let installation = Installation::new();
    let again = refused(installation.run(
        &[
            "init",
            installation.access(),
            "--log-dir",
            path_text(&installation.log_directory),
            "--site-key-file",
            path_text(&installation.site_key_file),
            "--admin",
            ADMIN,
        ],
        &[ADMIN_PASSWORD, ADMIN_PASSWORD],
    ));
    assert!(again.contains("already exists"), "{again}");

    installation.add_operator();
    installation.add_program();
    let principals = installation.principals();
    assert!(
        principals.contains(&format!("{OPERATOR} (person) roles Operator")),
        "{principals}"
    );
    assert!(
        principals.contains(&format!("{PROGRAM} (program) purpose product")),
        "{principals}"
    );

    succeeded(installation.admin(
        ["role", "assign"],
        &["--name", OPERATOR, "--role", "Supervisor"],
        &[],
    ));
    assert!(
        installation
            .principals()
            .contains("roles Operator,Supervisor")
    );
    succeeded(installation.admin(
        ["role", "revoke"],
        &["--name", OPERATOR, "--role", "Supervisor"],
        &[],
    ));
    assert!(
        installation
            .principals()
            .contains(&format!("{OPERATOR} (person) roles Operator\n"))
    );

    succeeded(installation.admin(
        ["password", "set"],
        &["--name", OPERATOR],
        &[NEW_OPERATOR_PASSWORD, NEW_OPERATOR_PASSWORD],
    ));
    let new_keys = installation.public_keys_file("new-program-keys.json");
    succeeded(installation.admin(
        ["keys", "set"],
        &["--name", PROGRAM, "--keys", path_text(&new_keys)],
        &[],
    ));

    succeeded(installation.admin(["principal", "disable"], &["--name", OPERATOR], &[]));
    assert!(
        installation
            .principals()
            .contains(&format!("{OPERATOR} (person) roles Operator disabled"))
    );
    succeeded(installation.admin(["principal", "enable"], &["--name", OPERATOR], &[]));
    assert!(!installation.principals().contains("disabled"));

    // The old password no longer works, and five refusals lock the person.
    for _ in 0..5 {
        refused(installation.command_as(
            OPERATOR,
            OPERATOR_PASSWORD,
            ["principal", "list"],
            &[],
            &[],
        ));
    }
    assert!(installation.principals().contains("locked until"));
    succeeded(installation.admin(["principal", "unlock"], &["--name", OPERATOR], &[]));
    assert!(!installation.principals().contains("locked until"));

    succeeded(installation.admin(["principal", "remove"], &["--name", OPERATOR], &[]));
    assert!(!installation.principals().contains(OPERATOR));

    for (event, count) in [
        ("access_store_created", 1),
        ("principal_created", 2),
        ("role_assigned", 2),
        ("role_revoked", 1),
        ("principal_disabled", 1),
        ("principal_enabled", 1),
        ("principal_locked", 1),
        ("principal_unlocked", 1),
        ("principal_removed", 1),
    ] {
        assert_eq!(
            installation.events_named(event).len(),
            count,
            "{event} records"
        );
    }
    assert!(installation.events_named("credential_changed").len() >= 2);
    installation.assert_log_verifies();
}

#[test]
fn site_policies_are_shown_and_set() {
    let installation = Installation::new();
    let before = succeeded(installation.admin(["policy", "show"], &[], &[]));

    let invalid = installation.workspace.path().join("invalid.cedar");
    std::fs::write(
        &invalid,
        "permit(principal, action == Action::\"Fly\", resource);\n",
    )
    .unwrap();
    let error =
        refused(installation.admin(["policy", "set"], &["--file", path_text(&invalid)], &[]));
    assert!(error.contains("Fly"), "{error}");
    assert_eq!(
        succeeded(installation.admin(["policy", "show"], &[], &[])),
        before
    );

    let valid = installation.workspace.path().join("site.cedar");
    std::fs::write(&valid, SITE_POLICY).unwrap();
    succeeded(installation.admin(["policy", "set"], &["--file", path_text(&valid)], &[]));
    let shown = succeeded(installation.admin(["policy", "show"], &[], &[]));
    assert!(shown.contains(SITE_POLICY.trim()), "{shown}");
    assert_eq!(installation.events_named("policy_changed").len(), 1);
    installation.assert_log_verifies();
}

#[test]
fn the_site_key_is_created_once() {
    let installation = Installation::new();
    let created = succeeded(installation.admin(["site-key", "create"], &[], &[]));
    assert!(created.is_empty(), "{created}");
    let error = refused(installation.admin(["site-key", "create"], &[], &[]));
    assert!(
        error.contains("A site signing key already exists"),
        "{error}"
    );

    let changes = installation.events_named("credential_changed");
    assert_eq!(changes.len(), 1, "{changes:?}");
    assert_eq!(changes[0]["fields"]["credential"], "site signing key");
    installation.assert_log_verifies();
}

#[test]
fn bindings_are_set_listed_and_removed() {
    let installation = Installation::new();
    installation.add_program();
    installation.add_operator();
    assert_eq!(installation.bindings(), "");

    succeeded(installation.admin(
        ["binding", "set"],
        &["--name", PROGRAM, "--uid", "4242"],
        &[],
    ));
    assert_eq!(
        installation.bindings(),
        format!("unix uid 4242  {PROGRAM}  any executable\n")
    );

    let executable = installation.workspace.path().join("product-executable");
    std::fs::write(&executable, b"the vendor's product").unwrap();
    let (digest, _) =
        Sha256Digest::of_reader(&mut std::fs::File::open(&executable).unwrap(), u64::MAX).unwrap();
    succeeded(installation.admin(
        ["binding", "set"],
        &[
            "--name",
            PROGRAM,
            "--uid",
            "4242",
            "--executable",
            path_text(&executable),
        ],
        &[],
    ));
    assert_eq!(
        installation.bindings(),
        format!("unix uid 4242  {PROGRAM}  executable {digest}\n")
    );

    let to_a_person = refused(installation.admin(
        ["binding", "set"],
        &["--name", OPERATOR, "--uid", "4343"],
        &[],
    ));
    assert!(to_a_person.contains(OPERATOR), "{to_a_person}");
    let to_nobody = refused(installation.admin(
        ["binding", "set"],
        &["--name", "unknown-program", "--uid", "4343"],
        &[],
    ));
    assert!(to_nobody.contains("unknown-program"), "{to_nobody}");
    let wrong_password = refused(installation.command_as(
        ADMIN,
        "not the administrator's password",
        ["binding", "set"],
        &["--name", PROGRAM, "--uid", "4343"],
        &[],
    ));
    assert!(
        wrong_password.contains("anet-access: Login refused"),
        "{wrong_password}"
    );
    assert_eq!(
        installation.bindings(),
        format!("unix uid 4242  {PROGRAM}  executable {digest}\n")
    );

    succeeded(installation.admin(["binding", "remove"], &["--uid", "4242"], &[]));
    assert_eq!(installation.bindings(), "");
    refused(installation.admin(["binding", "remove"], &["--uid", "4242"], &[]));

    let changes: Vec<(String, bool)> = installation
        .events_named("binding_changed")
        .iter()
        .map(|record| {
            (
                record["fields"]["change"].as_str().unwrap().to_string(),
                record["fields"]["executable_pinned"].as_bool().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        changes,
        [
            ("set".to_string(), false),
            ("set".to_string(), true),
            ("removed".to_string(), false),
        ]
    );
    assert_eq!(installation.events_named("login_refused").len(), 1);
    installation.assert_log_verifies();
}
