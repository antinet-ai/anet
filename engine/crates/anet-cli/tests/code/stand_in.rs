//! The stand-in for the agent, a shell script, and what only these tests do
//! with a [`Place`].

use crate::MODEL;
use crate::place::Place;
use anet_test_support::PERSON_PASSWORD;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};

impl Place {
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
