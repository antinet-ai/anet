//! A site, a stand-in for the agent on a `PATH` of its own, and `anet` run
//! against both.

use crate::MODEL;
use anet_test_support::{PERSON_PASSWORD, TEST_MODEL_VARIABLE, private_temp_dir};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

const SYSTEM_PATH: &str = "/usr/bin:/bin";
const PATIENCE: Duration = Duration::from_secs(120);

pub fn test_model() -> String {
    std::env::var(TEST_MODEL_VARIABLE)
        .unwrap_or_else(|_| panic!("Set {TEST_MODEL_VARIABLE} to a GGUF chat model"))
}

pub struct Place {
    pub folder: tempfile::TempDir,
}

impl Place {
    pub fn new() -> Self {
        Self {
            folder: private_temp_dir(),
        }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.folder.path().join(name)
    }

    pub fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name)).unwrap()
    }

    /// Installs the stand-in. `$KEEP` is the folder it keeps things in, and
    /// `ask <curl options>` sends a request with the key it was given.
    pub fn install(&self, version: &str, task: &str) {
        let start = format!(
            r#"cp "$2" "$KEEP/settings"
setting() {{ sed -n "s/^ *\"$1\": \"\(.*\)\",*$/\1/p" "$2"; }}
URL=$(setting ANTHROPIC_BASE_URL "$2")
KEY=$(setting ANTHROPIC_AUTH_TOKEN "$2")
CHAT='{{"model":"{MODEL}","max_tokens":8,"messages":[{{"role":"user","content":"Hello"}}]}}'"#
        );
        self.write_stand_in(&self.path("bin/claude"), version, &start, task);
    }

    /// The stand-in for Codex, as [`Self::install`], at `program`.
    pub fn install_codex(&self, program: &Path, version: &str, task: &str) {
        let start = r#"for argument; do
  case "$argument" in
    model_providers.anet_code.base_url=*) URL=$(printf %s "${argument#*=}" | tr -d '"');;
  esac
done
KEY=$ANET_CODE_KEY"#;
        self.write_stand_in(program, version, start, task);
    }

    fn write_stand_in(&self, program: &Path, version: &str, start: &str, task: &str) {
        let script = format!(
            r#"#!/bin/sh
KEEP='{keep}'
if [ "$1" = --version ]; then echo '{version} (stand-in)'; exit 0; fi
printf '%s\n' "$@" > "$KEEP/arguments"
pwd > "$KEEP/working-folder"
ask() {{ curl -s -m 600 -H "Authorization: Bearer $KEY" "$@"; }}
{start}
{task}
"#,
            keep = self.folder.path().display(),
        );
        std::fs::create_dir_all(program.parent().unwrap()).unwrap();
        std::fs::write(program, script).unwrap();
        std::fs::set_permissions(program, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    pub fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_anet"));
        command
            .args(arguments)
            .env("ANET_HOME", self.path("site"))
            .env_remove("ANET_SOCKET")
            .env("HOME", self.folder.path())
            .env(
                "PATH",
                format!("{}:{SYSTEM_PATH}", self.path("bin").display()),
            )
            .current_dir(self.folder.path())
            .stdin(Stdio::null());
        command
    }

    pub fn anet(&self, arguments: &[&str]) -> Output {
        self.command(arguments).output().unwrap()
    }

    pub fn done(&self, arguments: &[&str]) -> String {
        let output = self.anet(arguments);
        assert!(
            output.status.success(),
            "{arguments:?}: {}",
            stderr(&output)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    pub fn with_model(self) -> Self {
        self.done(&["setup"]);
        self.import(MODEL);
        self
    }

    pub fn import(&self, name: &str) {
        self.done(&["import", &test_model(), "--name", name]);
    }

    /// Imports a copy of the test model that states `tokens` as the context
    /// it was trained for, for an agent that needs more than it has.
    pub fn import_trained_for(&self, name: &str, tokens: u32) {
        const KEY: &[u8] = b".context_length";
        const TYPE_BYTES: usize = 4;
        let mut model = std::fs::read(test_model()).unwrap();
        let key = model
            .windows(KEY.len())
            .position(|bytes| bytes == KEY)
            .unwrap();
        let value = key + KEY.len() + TYPE_BYTES;
        model[value..value + 4].copy_from_slice(&tokens.to_le_bytes());
        let copy = self.path("trained-for-more.gguf");
        std::fs::write(&copy, model).unwrap();
        self.done(&["import", copy.to_str().unwrap(), "--name", name]);
        std::fs::remove_file(copy).unwrap();
    }

    /// `anet` for the person who signs in with their password.
    pub fn as_person(&self, person: &str, arguments: &[&str]) -> Output {
        self.with_typed(&[arguments, &["--as", person]].concat(), PERSON_PASSWORD)
    }

    pub fn with_typed(&self, arguments: &[&str], password: &str) -> Output {
        let mut running = self
            .command(arguments)
            .env("ANET_SOCKET", self.path("s"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let typed = format!("{password}\n").repeat(3);
        let mut stdin = running.stdin.take().unwrap();
        // A command that asks for fewer passwords closes its end.
        let _ = stdin.write_all(typed.as_bytes());
        drop(stdin);
        running.wait_with_output().unwrap()
    }

    pub fn run_files(&self) -> Vec<PathBuf> {
        let folder = self.path("site/agent-runs");
        if !folder.exists() {
            return Vec::new();
        }
        std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| !path.ends_with("folder.lock"))
            .collect()
    }

    pub fn wait_for(&self, name: &str) {
        let started = Instant::now();
        while !self.path(name).exists() {
            assert!(started.elapsed() < PATIENCE, "{name} did not come");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Starts a run in a process group of its own, as a shell does.
    pub fn start(&self, arguments: &[&str]) -> Child {
        self.command(arguments)
            .process_group(0)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    }
}

/// A failed check must not leave the test's service running.
impl Drop for Place {
    fn drop(&mut self) {
        if self.path("site").exists() {
            self.anet(&["stop"]);
        }
    }
}

pub fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

pub fn send_signal(signal: &str, process: &str) {
    let sent = Command::new("kill")
        .args([signal, "--", process])
        .status()
        .unwrap();
    assert!(sent.success());
}

pub struct Service(pub Child);

impl Drop for Service {
    fn drop(&mut self) {
        // It may have ended already; the test's own failure matters then.
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
