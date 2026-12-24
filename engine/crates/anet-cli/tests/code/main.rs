//! `anet code` with a stand-in for the agent and a real service (specs/0171,
//! CDA-1 to CDA-17). The stand-in is a shell script named `claude` on a
//! `PATH` of its own, which keeps what it was given and asks the bridge with
//! `curl`. Needs `TEST_MODEL`, a chat model trained for 32,768 tokens.
#![cfg(unix)]

mod codex;
mod limits;
mod place;
mod stand_in;

use anet_test_support::PERSON_PASSWORD;
use place::{Place, stderr, test_model};
use stand_in::{Service, send_signal};
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::Duration;

const MODEL: &str = "small";

#[test]
fn a_missing_agent_is_said_before_anything_is_made() {
    let place = Place::new();
    let output = place.anet(&["code", "claude", "qwen3:4b"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).contains("https://code.claude.com/docs/en/setup"),
        "{}",
        stderr(&output)
    );
    assert!(!place.path("site").exists());
    assert!(place.done(&["code"]).contains("not installed"));
    place.install("2.1.281", "exit 0");
    assert!(place.done(&["code"]).contains("installed, 2.1.281"));
    for wrong in [
        &["code", "nobody"][..],
        &["code", "claude", "a", "b"],
        &["code", "--context", "32768"],
        &["code", "claude", "m", "--", "--settings", "x"],
        &["code", "claude", "m", "--as", "ada"],
    ] {
        assert_eq!(place.anet(wrong).status.code(), Some(2), "{wrong:?}");
    }
    assert!(!place.path("site").exists());
}

#[test]
fn a_run_hands_the_agent_its_model_and_ends_as_the_agent_does() {
    let place = Place::new().with_model();
    place.install(
        "2.1.200",
        r#"
status() { ask -o /dev/null -w '%{http_code}\n' "$@"; }
status -H "$(printf 'x-api-key: another')" "$URL/v1/messages" -d "$CHAT" > "$KEEP/statuses"
status "$URL/v1/messages/count_tokens" -d "$CHAT" >> "$KEEP/statuses"
status "$URL/v1/status" >> "$KEEP/statuses"
KEY=wrong
status "$URL/v1/messages" -d "$CHAT" >> "$KEEP/statuses"
ps -axww -o command > "$KEEP/processes"
exit 7"#,
    );
    let output = place.anet(&["code", "claude", MODEL, "--", "-p", "Fix it", "--help"]);
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(7), "{said}");
    assert_eq!(place.read("statuses"), "200\n200\n404\n401\n", "{said}");
    let arguments = place.read("arguments");
    let arguments: Vec<&str> = arguments.lines().collect();
    assert_eq!(arguments[0], "--settings");
    assert_eq!(
        arguments[2..],
        [
            "--tools",
            "Bash,Read,Edit,Write,Glob,Grep",
            "--model",
            MODEL,
            "-p",
            "Fix it",
            "--help"
        ]
    );
    let expected_folder = place.folder.path().canonicalize().unwrap();
    assert_eq!(
        Path::new(place.read("working-folder").trim())
            .canonicalize()
            .unwrap(),
        expected_folder
    );

    let settings: serde_json::Value = serde_json::from_str(&place.read("settings")).unwrap();
    let environment = &settings["env"];
    assert_eq!(environment["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768");
    assert_eq!(environment["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "4096");
    let key = environment["ANTHROPIC_AUTH_TOKEN"].as_str().unwrap();
    assert!(!said.contains(key));
    assert!(!place.read("processes").contains(key));
    for file in ["site/service.log", "arguments"] {
        assert!(!place.read(file).contains(key), "{file}");
    }
    assert!(place.run_files().is_empty());

    for stated in [
        "older than 2.1.281",
        "a context of 32768 tokens",
        "its tools are Bash",
        "another maker's program",
    ] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    assert!(!said.contains("sent no request"), "{said}");
    let shown = place.done(&["show", MODEL]);
    assert!(shown.contains("a context of 32768 tokens"), "{shown}");

    // The same limits a second time change nothing, and the person may name
    // the tools and leave the model to anet.
    place.install("2.1.281", "exit 0");
    let output = place.anet(&["code", "claude", "--", "--tools", "Read"]);
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(0), "{said}");
    assert!(said.contains(&format!("taking {MODEL}")), "{said}");
    assert!(said.contains("sent no request to anet"), "{said}");
    assert!(
        !said.contains("its tools are") && !said.contains("older than"),
        "{said}"
    );
    let log = std::fs::read_dir(place.path("site/log")).unwrap();
    let records: String = log
        .filter_map(|entry| std::fs::read(entry.unwrap().path()).ok())
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .collect();
    assert_eq!(records.matches("model_limits_set").count(), 1);

    for (context, reason) in [("16384", "too small"), ("65536", "was trained for")] {
        let output = place.anet(&["code", "claude", MODEL, "--context", context]);
        assert_eq!(output.status.code(), Some(1));
        assert!(stderr(&output).contains(reason), "{}", stderr(&output));
    }
    place.done(&["code", "--reset", MODEL]);
    place.done(&["stop", MODEL]);
    assert!(
        place
            .done(&["show", MODEL])
            .contains("a context of 4096 tokens")
    );
    let prepared = place.done(&["code", "--prepare", MODEL, "--context", "32768"]);
    assert!(prepared.contains("a context of 32768 tokens"), "{prepared}");
    assert!(
        place
            .done(&["show", MODEL])
            .contains("a context of 32768 tokens")
    );
}

#[test]
fn signals_are_the_agents_and_a_killed_run_is_cleaned_up_by_the_next() {
    let place = Place::new().with_model();
    place.install(
        "2.1.281",
        r#"
trap 'touch "$KEEP/interrupted"' INT
trap 'exit 9' TERM
touch "$KEEP/ready"
while true; do sleep 0.05; done"#,
    );
    let mut run = place.start(&["code", "claude", MODEL]);
    place.wait_for("ready");
    let group = format!("-{}", run.id());
    send_signal("-INT", &group);
    place.wait_for("interrupted");
    std::thread::sleep(Duration::from_millis(200));
    assert!(run.try_wait().unwrap().is_none(), "the command goes on");
    send_signal("-TERM", &run.id().to_string());
    assert_eq!(run.wait().unwrap().code(), Some(9));
    assert!(place.run_files().is_empty());

    std::fs::remove_file(place.path("ready")).unwrap();
    let mut killed = place.start(&["code", "claude", MODEL]);
    place.wait_for("ready");
    assert_eq!(place.run_files().len(), 2);
    let left_behind = place.run_files();
    std::fs::remove_file(place.path("ready")).unwrap();
    let mut living = place.start(&["code", "claude", MODEL]);
    place.wait_for("ready");
    assert_eq!(place.run_files().len(), 4);

    let killed_group = format!("-{}", killed.id());
    send_signal("-KILL", &killed_group);
    killed.wait().unwrap();
    place.install("2.1.281", "exit 0");
    place.done(&["code", "claude", MODEL]);
    assert_eq!(place.run_files().len(), 2, "the living run keeps its file");
    assert!(left_behind.iter().all(|file| !file.exists()));
    send_signal("-TERM", &living.id().to_string());
    assert_eq!(living.wait().unwrap().code(), Some(9));
    assert!(place.run_files().is_empty());
}

/// CDA-15 on an enterprise site: an administrator prepares the model once,
/// and a program's account then starts the agent without any right of its own.
#[test]
fn an_administrator_prepares_a_model_for_the_others() {
    const ADMIN: &str = "site-admin";
    let place = Place::new();
    place.install(
        "2.1.281",
        r#"ask -o /dev/null -w '%{http_code}' "$URL/v1/messages" -d "$CHAT" > "$KEEP/status""#,
    );
    let succeeded = |output: Output| {
        assert!(output.status.success(), "{}", stderr(&output));
        String::from_utf8(output.stdout).unwrap()
    };
    let refused = |output: Output| {
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        stderr(&output)
    };
    succeeded(place.with_typed(
        &["setup", "--enterprise", "--admin", ADMIN],
        PERSON_PASSWORD,
    ));
    let _service = Service(
        place
            .command(&[
                "serve",
                "--memory-mib",
                "6144",
                "--threads",
                "4",
                "--socket",
            ])
            .arg(place.path("s"))
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(place.path("serve.log")).unwrap())
            .spawn()
            .unwrap(),
    );
    place.wait_for("s");
    succeeded(place.as_person(ADMIN, &["import", &test_model(), "--name", MODEL]));

    let run = ["code", "claude", MODEL];
    let unknown = refused(place.with_typed(&run, ""));
    assert!(
        unknown.contains("anet program add <name> --account"),
        "{unknown}"
    );
    succeeded(place.as_person(ADMIN, &["program", "add", "agents"]));
    let unprepared = refused(place.with_typed(&run, ""));
    let command = format!("anet code --prepare {MODEL}");
    assert!(unprepared.contains(&command), "{unprepared}");
    let not_allowed = refused(place.with_typed(&["code", "--prepare", MODEL], ""));
    assert!(not_allowed.contains("admin"), "{not_allowed}");

    succeeded(place.as_person(ADMIN, &["code", "--prepare", MODEL, "--context", "32768"]));
    let output = place.with_typed(&run, "");
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(0), "{said}");
    assert!(said.contains("a context of 32768 tokens"), "{said}");
    assert_eq!(place.read("status"), "200");
    refused(place.with_typed(&["code", "--reset", MODEL], ""));
    succeeded(place.as_person(ADMIN, &["code", "--reset", MODEL]));
}
