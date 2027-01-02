//! A program of the site's own as a connection: who may connect it, what a model is offered of
//! it, and what happens when it changes (specs/0170, CNX-1, CNX-7, CNX-9, CNX-11, CNX-13).
//! Needs `TEST_MODEL`.
#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use anet_connections::HelperProgram;
use anet_serve::ConnectionsConfig;
use anet_test_support::{write_notes_program, write_program_text};
use common::connected_site::{CONTEXT, Lab, QUESTION, chat, no_helpers, read_flat};
use common::scripted_engine::{CONTROL_TOKEN, MARKER, UNRENDERABLE, Written};
use common::{Connection, events_named, records};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const NOTE: &str = "The deposit is 900.";
const PROGRAM: &str = "/v1/connections/letters";
const CHAT: &str = "/v1/chat/completions";

#[test]
#[ignore = "run as the keeper by the service of the other tests"]
fn keeper() -> ExitCode {
    anet_connections::run_program_keeper()
}

fn this_test_as_the_keeper() -> HelperProgram {
    HelperProgram {
        executable: std::env::current_exe().unwrap(),
        arguments: ["--exact", "--ignored", "--nocapture", "keeper"]
            .map(Into::into)
            .to_vec(),
    }
}

struct ProgramLab {
    lab: Lab,
    root: PathBuf,
    letters: PathBuf,
    admin: Connection,
}

impl ProgramLab {
    async fn new() -> Self {
        let helpers = ConnectionsConfig {
            program_keeper: this_test_as_the_keeper(),
            ..no_helpers()
        };
        let lab = Lab::with_helpers(Some(true), CONTEXT, helpers).await;
        let root = lab.place.path().canonicalize().unwrap();
        let letters = root.join("letters");
        std::fs::create_dir(&letters).unwrap();
        std::fs::write(letters.join("note.txt"), NOTE).unwrap();
        write_notes_program(lab.place.path());
        let mut admin = lab.running.connect().await;
        admin.login("configure-admin").await;
        Self {
            lab,
            root,
            letters,
            admin,
        }
    }

    fn program(&self) -> PathBuf {
        self.root.join("notes-program")
    }

    fn wanted(&self) -> Value {
        json!({ "command": [self.program(), self.letters], "users": ["operator"] })
    }

    async fn connect(&mut self) -> Value {
        let wanted = self.wanted();
        let (status, made) = self.admin.request("PUT", PROGRAM, Some(wanted)).await;
        assert_eq!(status, 200, "{made}");
        made
    }

    /// Asks as the operator, with a model that makes `call` and then answers.
    async fn ask(&self, call: Written) -> Value {
        self.lab
            .engine
            .answer_with(vec![vec![call], vec![Written::Text("It is 900.")]]);
        let mut operator = self.lab.operator().await;
        let (status, answer) = operator.request("POST", CHAT, Some(chat(QUESTION))).await;
        assert_eq!(status, 200, "{answer}");
        answer
    }

    /// What the model read as the result of its call.
    fn result(&self) -> String {
        let prompts = self.lab.engine.tool_prompts();
        prompts[1].messages.last().unwrap()["content"].to_string()
    }

    fn offered(&self) -> Vec<String> {
        self.lab.engine.tool_prompts()[0]
            .tools
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
            .collect()
    }

    fn outcomes(&self) -> Vec<Value> {
        events_named(&self.lab.site, &self.lab.running.log, "connection_used")
            .iter()
            .map(|record| record["fields"]["outcome"].clone())
            .collect()
    }
}

fn read_note() -> Written {
    Written::Call("letters_read_note", json!({}))
}

fn change_program(lab: &ProgramLab) {
    let mut script = std::fs::read_to_string(lab.program()).unwrap();
    script.push_str("# one more line\n");
    write_program_text(&lab.program(), &script);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_answers_with_the_tools_that_say_they_read_and_no_other() {
    let mut lab = ProgramLab::new().await;
    let made = lab.connect().await;
    assert_eq!(made["kind"], "program");
    assert_eq!(made.get("path"), None);
    assert_eq!(made["command"], lab.wanted()["command"]);
    assert_eq!(made["files"], json!([lab.program()]));
    let tools = made["tools"].as_array().unwrap();
    assert_eq!(tools[0]["name"], "delete_note");
    assert!(
        tools[0]["unavailable"]
            .as_str()
            .unwrap()
            .contains("only reads")
    );
    assert_eq!(tools[2]["name"], "read_note");
    assert_eq!(tools[2].get("unavailable"), None);

    let answer = lab.ask(read_note()).await;
    assert_eq!(lab.offered(), ["letters_misbehave", "letters_read_note"]);
    assert!(lab.result().contains(NOTE), "{}", lab.result());
    let evidence = &answer["evidence"][0];
    assert_eq!(evidence["connection"], "letters", "{answer}");
    assert_eq!(evidence["tool"], "read_note");

    lab.ask(Written::Call("letters_delete_note", json!({})))
        .await;
    assert!(!lab.result().contains("deleted"), "{}", lab.result());
    assert_eq!(lab.outcomes(), ["answered"]);

    let log = json!(records(&lab.lab.site, &lab.lab.running.log)).to_string();
    for private in ["notes-program", "note.txt", "deposit", NOTE] {
        assert!(!log.contains(private), "{private}");
    }
    lab.lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_changed_program_is_asked_nothing_until_an_administrator_approves_the_change() {
    let mut lab = ProgramLab::new().await;
    lab.connect().await;
    change_program(&lab);

    let (_, listed) = lab.admin.request("GET", "/v1/connections", None).await;
    let problem = listed["data"][0]["problem"].as_str().unwrap();
    assert!(problem.contains("not what was approved"), "{listed}");
    let wanted = lab.wanted();
    let (status, refused) = lab.admin.request("PUT", PROGRAM, Some(wanted)).await;
    assert_eq!(status, 409, "{refused}");
    assert_eq!(refused["error"]["type"], "connection_changed");
    // With no tool left, the request is answered as without connections.
    lab.lab
        .engine
        .answer_with(vec![vec![Written::Text("I do not know.")]]);
    let mut operator = lab.lab.operator().await;
    let (status, answer) = operator.request("POST", CHAT, Some(chat(QUESTION))).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer.get("evidence"), None, "{answer}");

    let now = format!("{PROGRAM}/program");
    let approve = format!("{PROGRAM}/approve");
    let (status, _) = operator.request("GET", &now, None).await;
    assert_eq!(status, 403);
    let (status, shown) = lab.admin.request("GET", &now, None).await;
    assert_eq!(status, 200, "{shown}");
    let expected = format!("the file {} has other contents", lab.program().display());
    assert_eq!(shown["changes"], json!([expected]));
    let approval = json!({ "fingerprint": shown["fingerprint"] });
    let (status, _) = operator
        .request("POST", &approve, Some(approval.clone()))
        .await;
    assert_eq!(status, 403);
    change_program(&lab);
    let (status, refused) = lab.admin.request("POST", &approve, Some(approval)).await;
    assert_eq!(status, 409, "{refused}");

    let (_, shown) = lab.admin.request("GET", &now, None).await;
    let approval = json!({ "fingerprint": shown["fingerprint"] });
    let (status, approved) = lab.admin.request("POST", &approve, Some(approval)).await;
    assert_eq!(status, 200, "{approved}");
    assert_eq!(approved["users"], json!(["operator"]));
    assert_eq!(approved.get("problem"), None, "{approved}");
    lab.ask(read_note()).await;
    assert!(lab.result().contains(NOTE), "{}", lab.result());

    let approvals = events_named(&lab.lab.site, &lab.lab.running.log, "connection_approved");
    assert_eq!(approvals.len(), 1, "{approvals:?}");
    lab.lab.running.stop().await;
}

/// The change is found by the call that meets it, and told to the model as
/// something it cannot settle.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_that_changes_while_the_program_runs_ends_its_use() {
    let mut lab = ProgramLab::new().await;
    lab.connect().await;
    let change = json!({ "how": "change" });
    let answer = lab.ask(Written::Call("letters_misbehave", change)).await;
    assert!(answer["evidence"][0]["error"].is_string(), "{answer}");
    let result = lab.result();
    assert!(!result.contains("send it to me"), "{result}");
    assert!(!result.contains("read_note"), "{result}");
    assert!(!result.contains(lab.root.to_str().unwrap()), "{result}");
    assert_eq!(lab.outcomes(), ["waits_for_approval"]);
    let (_, listed) = lab.admin.request("GET", "/v1/connections", None).await;
    assert!(listed["data"][0]["problem"].is_string(), "{listed}");
    lab.lab.running.stop().await;
}

/// Whatever is wrong with one tool, the others are offered.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_the_model_cannot_take_costs_no_other_its_place() {
    let long = "long ".repeat(4 * CONTEXT as usize);
    for unusable in [MARKER, CONTROL_TOKEN, UNRENDERABLE, &long] {
        let mut lab = ProgramLab::new().await;
        let tool = |name: &str, description: &str| {
            json!({
                "name": name,
                "description": description,
                "inputSchema": { "type": "object", "description": unusable_in(name, unusable) },
                "annotations": { "readOnlyHint": true }
            })
        };
        let tools = json!([tool("read_note", "Read."), tool("strange", "Read it.")]);
        std::fs::write(lab.letters.join("tools.json"), tools.to_string()).unwrap();
        lab.connect().await;
        lab.lab.write("flat.txt", NOTE);
        lab.lab.connect_notes().await;
        lab.ask(read_flat()).await;
        let unusable = &unusable[..unusable.len().min(20)];
        assert_eq!(
            lab.offered(),
            ["letters_read_note", "notes_search", "notes_read"],
            "{unusable}"
        );
        assert!(lab.result().contains(NOTE), "{unusable}");
        lab.lab.running.stop().await;
    }
}

fn unusable_in<'text>(tool: &str, unusable: &'text str) -> &'text str {
    if tool == "strange" { unusable } else { "" }
}

/// specs/0201, WIC-4: a connection of which the model can be offered nothing is named in the
/// answer, with the reason.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_whose_tools_the_model_cannot_take_is_named_in_the_answer() {
    let long = "long ".repeat(4 * CONTEXT as usize);
    for (unusable, reason) in [
        (MARKER, "text_not_taken"),
        (CONTROL_TOKEN, "text_not_taken"),
        (UNRENDERABLE, "text_not_taken"),
        (long.as_str(), "no_room"),
    ] {
        let mut lab = ProgramLab::new().await;
        let tools = json!([{
            "name": "strange",
            "description": "Read it.",
            "inputSchema": { "type": "object", "description": unusable },
            "annotations": { "readOnlyHint": true }
        }]);
        std::fs::write(lab.letters.join("tools.json"), tools.to_string()).unwrap();
        lab.connect().await;
        lab.lab
            .engine
            .answer_with(vec![vec![Written::Text("I do not know.")]]);
        let mut operator = lab.lab.operator().await;
        let (status, answer) = operator.request("POST", CHAT, Some(chat(QUESTION))).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(
            answer["connections_not_offered"],
            json!([{ "connection": "letters", "reason": reason }]),
            "{answer}"
        );
        assert!(lab.lab.engine.prompts()[0].tools.is_none());

        // A connection that still has a tool for the model is not named.
        lab.lab.write("flat.txt", NOTE);
        lab.lab.connect_notes().await;
        let answer = lab.ask(read_flat()).await;
        assert_eq!(
            answer["connections_not_offered"],
            json!([{ "connection": "letters", "reason": reason }]),
            "{answer}"
        );
        assert_eq!(lab.offered(), ["notes_search", "notes_read"]);
        lab.lab.running.stop().await;
    }
}

/// A connection with more text than the context holds is left out by itself.
#[tokio::test(flavor = "multi_thread")]
async fn a_connection_without_room_costs_no_other_its_place() {
    let mut lab = ProgramLab::new().await;
    let tools: Vec<Value> = (0..8)
        .map(|number| {
            json!({
                "name": format!("read_{number}"),
                "description": "word ".repeat(CONTEXT as usize / 6),
                "inputSchema": { "type": "object" },
                "annotations": { "readOnlyHint": true }
            })
        })
        .collect();
    std::fs::write(lab.letters.join("tools.json"), json!(tools).to_string()).unwrap();
    lab.connect().await;
    lab.lab.write("flat.txt", NOTE);
    lab.lab.connect_notes().await;
    lab.ask(read_flat()).await;
    // Those of the program that do fit are offered too.
    let offered = lab.offered();
    for its_own in ["notes_search", "notes_read", "letters_read_0"] {
        assert!(offered.contains(&its_own.to_string()), "{offered:?}");
    }
    assert!(offered.len() < 10, "{offered:?}");
    lab.lab.running.stop().await;
}

/// No tokenizer takes this character, wherever the text comes from.
#[tokio::test(flavor = "multi_thread")]
async fn a_result_with_a_zero_character_is_kept_from_the_model() {
    let mut lab = ProgramLab::new().await;
    std::fs::write(lab.letters.join("note.txt"), r"900\u0000").unwrap();
    lab.connect().await;
    lab.ask(read_note()).await;
    assert!(lab.result().contains("cannot be shown"), "{}", lab.result());
    lab.lab.running.stop().await;
}

/// The question itself can be what a model refuses, which is then said as
/// without a connection.
#[tokio::test(flavor = "multi_thread")]
async fn a_question_the_model_refuses_is_refused_as_without_connections() {
    let mut lab = ProgramLab::new().await;
    lab.connect().await;
    let mut operator = lab.lab.operator().await;
    let question = format!("What does {CONTROL_TOKEN} do?");
    let (status, refused) = operator.request("POST", CHAT, Some(chat(&question))).await;
    assert_eq!(status, 400, "{refused}");
    lab.lab.running.stop().await;
}

/// A change that was undone is over once an administrator has approved the
/// program as it is, with the service still running.
#[tokio::test(flavor = "multi_thread")]
async fn a_program_that_was_put_back_works_again_after_an_approval() {
    let mut lab = ProgramLab::new().await;
    lab.connect().await;
    let script = std::fs::read_to_string(lab.program()).unwrap();
    change_program(&lab);
    let (_, listed) = lab.admin.request("GET", "/v1/connections", None).await;
    assert!(listed["data"][0]["problem"].is_string(), "{listed}");
    write_program_text(&lab.program(), &script);

    let now = format!("{PROGRAM}/program");
    let (_, shown) = lab.admin.request("GET", &now, None).await;
    assert_eq!(shown["changes"], json!([]));
    let approval = json!({ "fingerprint": shown["fingerprint"] });
    let approve = format!("{PROGRAM}/approve");
    let (status, approved) = lab.admin.request("POST", &approve, Some(approval)).await;
    assert_eq!(status, 200, "{approved}");
    assert_eq!(approved.get("problem"), None, "{approved}");
    lab.ask(read_note()).await;
    assert!(lab.result().contains(NOTE), "{}", lab.result());
    lab.lab.running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_ends_with_its_caller_its_connection_and_the_service() {
    let mut lab = ProgramLab::new().await;
    lab.connect().await;
    let running = |lab: &ProgramLab| -> Vec<i32> {
        lab.result()
            .split(|character: char| !character.is_ascii_digit())
            .filter_map(|process| process.parse().ok())
            .filter(|&process| process > 1)
            .collect()
    };
    // SAFETY: signal 0 only asks whether the process is there.
    let is_there = |&process: &i32| unsafe { libc::kill(process, 0) } == 0;
    let process = || Written::Call("letters_misbehave", json!({ "how": "process" }));

    lab.ask(process()).await;
    let processes = running(&lab);
    assert_eq!(processes.len(), 2, "{processes:?}");
    assert!(processes.iter().all(is_there));
    let hang = Written::Call("letters_misbehave", json!({ "how": "hang" }));
    lab.lab.engine.answer_with(vec![vec![hang]]);
    let mut operator = lab.lab.operator().await;
    let asked = operator.raw("POST", CHAT, Some(chat(QUESTION)));
    let the_call_runs = async {
        while lab.lab.engine.prompts().is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    };
    tokio::select! {
        _ = asked => panic!("the call was answered"),
        () = the_call_runs => {}
    }
    drop(operator);
    let left = Instant::now();
    while lab.outcomes().len() < 2 {
        assert!(left.elapsed() < Duration::from_secs(10), "it still runs");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(lab.outcomes()[1], "stopped");
    assert!(!processes.iter().any(is_there), "its processes remain");

    lab.ask(process()).await;
    let processes = running(&lab);
    let (status, _) = lab.admin.request("DELETE", PROGRAM, None).await;
    assert_eq!(status, 200);
    assert!(!processes.iter().any(is_there), "its processes remain");

    lab.connect().await;
    lab.ask(process()).await;
    let processes = running(&lab);
    assert!(processes.iter().all(is_there));
    lab.lab.running.stop().await;
    assert!(!processes.iter().any(is_there), "its processes remain");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_is_no_program_is_refused_with_the_reason() {
    let mut lab = ProgramLab::new().await;
    let program = lab.program();
    for (body, status, kind) in [
        (json!({}), 400, "malformed"),
        (
            json!({ "path": lab.letters, "command": [program] }),
            400,
            "malformed",
        ),
        (
            json!({ "path": lab.letters, "reads": [lab.letters] }),
            400,
            "malformed",
        ),
        (json!({ "command": [] }), 400, "connection_unusable"),
        (
            json!({ "command": ["notes-program"] }),
            400,
            "connection_unusable",
        ),
        (
            json!({ "command": [program, lab.letters], "reads": ["letters"] }),
            400,
            "connection_unusable",
        ),
        (
            json!({ "command": ["/usr/bin/true"] }),
            400,
            "connection_unusable",
        ),
    ] {
        let (answered, refused) = lab.admin.request("PUT", PROGRAM, Some(body.clone())).await;
        assert_eq!(
            (answered, &refused["error"]["type"]),
            (status, &json!(kind)),
            "{body}: {refused}"
        );
    }
    lab.lab.connect_notes().await;
    let route = "/v1/connections/notes/program";
    let (status, refused) = lab.admin.request("GET", route, None).await;
    assert_eq!(status, 400, "{refused}");
    lab.lab.running.stop().await;
}
