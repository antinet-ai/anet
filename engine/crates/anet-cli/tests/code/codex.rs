//! The same command with a stand-in for Codex (specs/0171, CDA-27, CDA-32,
//! CDA-33), which gets its settings as arguments and its key as a variable.

use crate::MODEL;
use crate::place::{Place, stderr};

const VERSION: &str = "0.179.0";
#[cfg(target_os = "macos")]
const IN_THE_APP: &str = "Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex";

#[test]
fn a_run_gives_codex_its_model_and_one_route() {
    let place = Place::new();
    place.done(&["setup"]);
    place.import(MODEL);
    let codex = place.path("bin/codex");
    place.install_codex(&codex, VERSION, "exit 0");
    let refused = place.anet(&["code", "codex", MODEL]);
    assert_eq!(refused.status.code(), Some(1));
    let said = stderr(&refused);
    assert!(
        said.contains("Codex needs at least 49152"),
        "the test model is trained for less: {said}"
    );

    const LARGE: &str = "large";
    place.import_trained_for(LARGE, 65_536);
    let task = r#"
CHAT='{"model":"large","max_output_tokens":16,"input":"Hello","reasoning":{"effort":"high"}}'
OTHER='{"model":"small","max_output_tokens":16,"input":"Hello"}'
status() { ask -o "$KEEP/answer" -w '%{http_code}\n' "$@"; }
status "$URL/responses" -d "$CHAT" > "$KEEP/statuses"
cp "$KEEP/answer" "$KEEP/first-answer"
status "$URL/responses" -d "$OTHER" >> "$KEEP/statuses"
status "$URL/responses/input_tokens" -d "$CHAT" >> "$KEEP/statuses"
status "$URL/messages" -d "$CHAT" >> "$KEEP/statuses"
KEY=wrong
status "$URL/responses" -d "$CHAT" >> "$KEEP/statuses"
ps -axww -o command > "$KEEP/processes"
printf %s "$ANET_CODE_KEY" > "$KEEP/key"
printf %s "$NO_PROXY" > "$KEEP/no-proxy"
exit 7"#;
    place.install_codex(&codex, VERSION, task);
    let output = place.anet(&[
        "code",
        "codex",
        "--context",
        "49152",
        "--",
        "exec",
        "Fix it",
    ]);
    let said = stderr(&output);
    assert_eq!(output.status.code(), Some(7), "{said}");
    assert!(said.contains(&format!("taking {LARGE}")), "{said}");
    assert_eq!(
        place.read("statuses"),
        "200\n404\n404\n404\n401\n",
        "{said}"
    );
    let answer: serde_json::Value = serde_json::from_str(&place.read("first-answer")).unwrap();
    assert_eq!(answer["output"][0]["type"], "reasoning", "{answer}");

    let arguments = place.read("arguments");
    for setting in [
        "model=\"large\"",
        "model_context_window=49152",
        "model_auto_compact_token_limit=30720",
        "tool_output_token_limit=3072",
    ] {
        assert!(arguments.lines().any(|line| line == setting), "{arguments}");
    }
    assert!(arguments.ends_with("--disable\nmulti_agent\n--disable\ngoals\nexec\nFix it\n"));
    let key = place.read("key");
    assert!(!key.is_empty());
    for kept in ["arguments", "processes", "site/service.log"] {
        assert!(!place.read(kept).contains(&key), "{kept}");
    }
    assert!(
        !said.contains(&key) && !said.contains("sent no request"),
        "{said}"
    );
    assert!(place.read("no-proxy").contains("127.0.0.1"));
    assert!(place.run_files().is_empty());
}

#[cfg(target_os = "macos")]
#[test]
fn codex_is_taken_from_the_path_and_else_from_the_app() {
    let place = Place::new();
    // The person's own folder comes before the shared one, which may hold
    // the real app.
    let in_the_app = place.path(IN_THE_APP);
    place.install_codex(&in_the_app, "0.178.2", "exit 0");
    assert!(place.done(&["code"]).contains("installed, 0.178.2"));
    let said = stderr(&place.anet(&["code", "codex"]));
    assert!(said.contains(in_the_app.to_str().unwrap()), "{said}");
    assert!(said.contains("Codex 0.178.2 is older than"), "{said}");

    place.install_codex(&place.path("bin/codex"), VERSION, "exit 0");
    assert!(place.done(&["code"]).contains("installed, 0.179.0"));
    let said = stderr(&place.anet(&["code", "codex"]));
    assert!(!said.contains("on the PATH"), "{said}");
}

#[test]
fn codex_is_not_started_for_another_service() {
    let place = Place::new();
    for own in [&["--oss"][..], &["-c", "model_provider=openai"]] {
        let arguments = [&["code", "codex", MODEL, "--"], own].concat();
        assert_eq!(place.anet(&arguments).status.code(), Some(2), "{own:?}");
    }
    assert!(!place.path("site").exists());
}
