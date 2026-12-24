//! `anet code` on Windows with a stand-in for the agent and a real service
//! (specs/0171, CDA-1, CDA-2, CDA-6, CDA-7, CDA-9, CDA-27). The stand-in is
//! installed as an `.exe` file and as the `.cmd` file a package manager makes.
//! Needs `TEST_MODEL`, a chat model trained for 32,768 tokens.
#![cfg(windows)]

#[path = "../code/place.rs"]
mod place;

use place::{Place, stderr};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};

const MODEL: &str = "small";

/// A personal site listens on a pipe named after the account, so one account
/// runs one site at a time, and a command would reach the site of the person
/// who runs these tests if its service were up.
fn alone() -> MutexGuard<'static, ()> {
    static ONE_SITE: Mutex<()> = Mutex::new(());
    let guard = ONE_SITE.lock().unwrap_or_else(PoisonError::into_inner);
    let others: Vec<_> = std::fs::read_dir(r"\\.\pipe\")
        .unwrap()
        .filter_map(|pipe| pipe.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("anet-S-"))
        .collect();
    assert!(
        others.is_empty(),
        "stop this account's anet first: {others:?}"
    );
    guard
}

/// How the agent is installed.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Exe,
    Cmd,
}

impl Place {
    fn install(&self, agent: &str, kind: Kind) {
        let folder = self.path("bin");
        std::fs::create_dir_all(&folder).unwrap();
        for old in ["exe", "cmd"] {
            let old = folder.join(agent).with_extension(old);
            if old.exists() {
                std::fs::remove_file(old).unwrap();
            }
        }
        match kind {
            Kind::Exe => self.compile_stand_in(folder.join(agent).with_extension("exe")),
            Kind::Cmd => {
                self.compile_stand_in(self.path("package/stand-in.exe"));
                std::fs::write(
                    folder.join(agent).with_extension("cmd"),
                    "@ECHO off\r\nSETLOCAL\r\n\"%~dp0..\\package\\stand-in.exe\" %*\r\n",
                )
                .unwrap();
            }
        }
    }

    fn compile_stand_in(&self, program: PathBuf) {
        std::fs::create_dir_all(program.parent().unwrap()).unwrap();
        let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let compiled = Command::new(compiler)
            .args(["--edition", "2024", "-o"])
            .arg(program)
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/code_windows/stand_in.rs"
            ))
            .status()
            .unwrap();
        assert!(compiled.success());
    }

    fn given(&self, task: &str, model: &str, arguments: &[&str]) -> Command {
        let mut command = self.command(arguments);
        command
            .env("STAND_IN_KEEPS", self.folder.path())
            .env("STAND_IN_TASK", task)
            .env("STAND_IN_MODEL", model);
        command
    }

    fn run(&self, task: &str, model: &str, arguments: &[&str]) -> Output {
        self.given(task, model, arguments).output().unwrap()
    }
}

/// Words that a command line or a batch file could change on their way.
const WORDS: [&str; 7] = [
    "-p",
    "Fix it",
    "say \"hello world\"",
    "100% of %PATH%",
    "a & b | c > d ^ e",
    "C:\\a folder\\",
    "",
];

#[test]
fn an_agent_is_found_by_the_name_a_package_manager_gives_it() {
    let place = Place::new();
    let output = place.anet(&["code", "claude", "qwen3:4b"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("https://code.claude.com/docs/en/setup"));
    assert!(place.done(&["code"]).contains("not installed"));
    for kind in [Kind::Cmd, Kind::Exe] {
        place.install("claude", kind);
        let agents = place.done(&["code"]);
        assert!(agents.contains("installed, 9.9.9"), "{kind:?}: {agents}");
    }
    assert!(!place.path("site").exists());
}

#[test]
fn a_run_hands_the_agent_its_model_and_ends_as_the_agent_does() {
    let _alone = alone();
    let place = Place::new().with_model();
    for kind in [Kind::Exe, Kind::Cmd] {
        place.install("claude", kind);
        let arguments = [&["code", "claude", MODEL, "--"][..], &WORDS].concat();
        let output = place.run("ask", MODEL, &arguments);
        let said = stderr(&output);
        assert_eq!(output.status.code(), Some(7), "{kind:?}: {said}");
        assert_eq!(place.read("statuses"), "200 401", "{kind:?}: {said}");
        let arguments = place.read("arguments");
        let arguments: Vec<&str> = arguments.split('\n').collect();
        assert_eq!(arguments[0], "--settings");
        let expected = [
            &[
                "--tools",
                "Bash,Read,Edit,Write,Glob,Grep",
                "--model",
                MODEL,
            ][..],
            &WORDS,
        ]
        .concat();
        assert_eq!(arguments[2..], expected, "{kind:?}");
        assert_eq!(
            PathBuf::from(place.read("working-folder"))
                .canonicalize()
                .unwrap(),
            place.folder.path().canonicalize().unwrap()
        );
        let settings: serde_json::Value = serde_json::from_str(&place.read("settings")).unwrap();
        let key = settings["env"]["ANTHROPIC_AUTH_TOKEN"].as_str().unwrap();
        for file in ["arguments", "site/service.log"] {
            assert!(!place.read(file).contains(key), "{file}");
        }
        assert!(!said.contains(key) && !said.contains("sent no request"));
        assert!(place.run_files().is_empty());
    }

    let output = place.run("ask", MODEL, &["code", "claude", MODEL, "--", "a\nb"]);
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(1), "{said}");
    assert!(said.contains("batch file arguments are invalid"), "{said}");
    assert!(place.run_files().is_empty());
}

#[test]
fn codex_gets_its_settings_as_arguments_and_the_key_as_a_variable() {
    const LARGE: &str = "large";
    let _alone = alone();
    let place = Place::new();
    place.done(&["setup"]);
    place.import_trained_for(LARGE, 49_152);
    for kind in [Kind::Exe, Kind::Cmd] {
        place.install("codex", kind);
        let start = ["code", "codex", LARGE, "--context", "49152", "--", "exec"];
        let output = place.run("ask", LARGE, &[&start[..], &["Fix it"]].concat());
        let said = stderr(&output);
        assert_eq!(output.status.code(), Some(7), "{kind:?}: {said}");
        assert_eq!(place.read("statuses"), "200 401", "{kind:?}: {said}");
        let arguments = place.read("arguments");
        for setting in [
            "model=\"large\"",
            "model_provider=\"anet_code\"",
            "model_auto_compact_token_limit=30720",
        ] {
            assert!(arguments.lines().any(|line| line == setting), "{arguments}");
        }
        assert!(arguments.ends_with("\nexec\nFix it"), "{arguments}");
        let key = place.read("key");
        assert!(!arguments.contains(&key) && !said.contains(&key));
        assert!(place.run_files().is_empty());
    }
}

#[test]
fn an_interrupt_is_the_agents_and_a_killed_run_is_cleaned_up_by_the_next() {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let _alone = alone();
    let place = Place::new().with_model();
    place.install("claude", Kind::Exe);
    let run = ["code", "claude", MODEL];
    // A console of its own, so that Ctrl-C reaches this run alone.
    let interrupted = place
        .given("interrupt", MODEL, &run)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .unwrap();
    let said = stderr(&interrupted);
    assert_eq!(interrupted.status.code(), Some(9), "{said}");
    assert!(place.path("went-on").exists());
    assert!(place.run_files().is_empty());

    let start = || {
        let started = place
            .given("wait", MODEL, &run)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        place.wait_for("ready");
        std::fs::remove_file(place.path("ready")).unwrap();
        started
    };
    let mut killed = start();
    let left_behind = place.run_files();
    assert_eq!(left_behind.len(), 2);
    let mut living = start();
    assert_eq!(place.run_files().len(), 4);
    end_with_its_programs(&killed);
    killed.wait().unwrap();
    assert_eq!(place.run("ask", MODEL, &run).status.code(), Some(7));
    assert_eq!(place.run_files().len(), 2, "the living run keeps its file");
    assert!(left_behind.iter().all(|file| !file.exists()));
    end_with_its_programs(&living);
    living.wait().unwrap();
    assert_eq!(place.run("ask", MODEL, &run).status.code(), Some(7));
    assert!(place.run_files().is_empty());
}

fn end_with_its_programs(run: &std::process::Child) {
    let ended = Command::new("taskkill")
        .args(["/T", "/F", "/PID", &run.id().to_string()])
        .stdout(Stdio::null())
        .status()
        .unwrap();
    assert!(ended.success());
}
