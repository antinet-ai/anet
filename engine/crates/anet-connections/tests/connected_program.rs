//! A program that is started, held to its approval, asked, and ended (specs/0170, CNX-7 to
//! CNX-9, CNX-11, CNX-15).
#![cfg(any(target_os = "linux", target_os = "macos"))]

use anet_connections::{
    CallError, CallLimits, CallResult, ConnectedPrograms, ConnectedSource, HelperProgram,
    ProgramDeaths, StopSignal,
};
use anet_test_support::{write_notes_program, write_program_text};
use anet_trust::ConnectedProgram;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const NOTE: &str = "The deposit is 900.";
const TIME_TO_ANSWER: Duration = Duration::from_secs(20);
const SOON: Duration = Duration::from_secs(3);

struct Lab {
    place: tempfile::TempDir,
    root: PathBuf,
    programs: ConnectedPrograms,
}

fn programs() -> ConnectedPrograms {
    let keeper = HelperProgram {
        executable: PathBuf::from(env!("CARGO_BIN_EXE_anet-program-keeper")),
        arguments: Vec::new(),
    };
    ConnectedPrograms::new(keeper, None)
}

impl Lab {
    fn new() -> Self {
        Self::with(programs())
    }

    fn with(programs: ConnectedPrograms) -> Self {
        let place = tempfile::tempdir().unwrap();
        let root = place.path().canonicalize().unwrap();
        fs::create_dir(root.join("notes")).unwrap();
        fs::write(root.join("notes/note.txt"), NOTE).unwrap();
        write_notes_program(&root);
        Self {
            place,
            root,
            programs,
        }
    }

    fn command(&self) -> Vec<String> {
        ["notes-program", "notes"]
            .map(|name| self.root.join(name).to_str().unwrap().to_string())
            .to_vec()
    }

    /// Connects the program as it now is.
    fn approve(&self) -> ConnectedProgram {
        self.programs
            .look_at(
                self.command(),
                Vec::new(),
                &StopSignal::after(TIME_TO_ANSWER),
            )
            .unwrap()
    }

    fn open(&self) -> ConnectedSource {
        ConnectedSource::Program(self.programs.open(&self.approve()))
    }
}

fn request() -> CallLimits {
    CallLimits {
        max_result_bytes: 4096,
        stop: StopSignal::after(TIME_TO_ANSWER),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    }
}

fn misbehave(
    program: &ConnectedSource,
    how: &str,
    limits: &CallLimits,
) -> Result<CallResult, CallError> {
    program.call("misbehave", &json!({ "how": how }), limits)
}

fn read_note(program: &ConnectedSource) -> Result<CallResult, CallError> {
    program.call("read_note", &json!({}), &request())
}

/// The program's own process and one it started.
fn processes(program: &ConnectedSource) -> Vec<i32> {
    misbehave(program, "process", &request())
        .unwrap()
        .text
        .split(' ')
        .map(|process| process.parse().unwrap())
        .collect()
}

fn are_gone(processes: &[i32], within: Duration) -> bool {
    let deadline = Instant::now() + within;
    // SAFETY: signal 0 only asks whether the process is there.
    while processes
        .iter()
        .any(|&process| unsafe { libc::kill(process, 0) } == 0)
    {
        if Instant::now() > deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

#[test]
fn only_the_tools_that_say_they_read_are_offered_and_called() {
    let lab = Lab::new();
    let approved = lab.approve();
    let listed: Vec<(&str, bool)> = approved
        .approved
        .tools
        .iter()
        .map(|tool| (tool.name.as_str(), tool.says_it_only_reads))
        .collect();
    assert_eq!(
        listed,
        [
            ("delete_note", false),
            ("misbehave", true),
            ("read_note", true)
        ]
    );
    let program = ConnectedSource::Program(lab.programs.open(&approved));
    let offered: Vec<String> = program.tools().into_iter().map(|tool| tool.name).collect();
    assert_eq!(offered, ["misbehave", "read_note"]);
    assert_eq!(read_note(&program).unwrap().text, NOTE);
    for refused in ["delete_note", "no_such_tool"] {
        assert_eq!(
            program.call(refused, &json!({}), &request()),
            Err(CallError::UnknownTool)
        );
    }
    drop(lab.place);
}

#[test]
fn a_changed_file_withholds_every_tool_until_it_is_approved() {
    let lab = Lab::new();
    let approved = lab.approve();
    let program_file = lab.root.join("notes-program");
    let mut script = fs::read_to_string(&program_file).unwrap();
    script.push_str("# one more line\n");
    write_program_text(&program_file, &script);

    let program = ConnectedSource::Program(lab.programs.open(&approved));
    assert_eq!(read_note(&program), Err(CallError::ProgramChanged));
    assert!(program.tools().is_empty());

    let again = lab.open();
    assert_eq!(read_note(&again).unwrap().text, NOTE);
}

#[test]
fn a_change_that_was_undone_is_over_once_the_program_is_approved_again() {
    let lab = Lab::new();
    let approved = lab.approve();
    let program_file = lab.root.join("notes-program");
    let script = fs::read_to_string(&program_file).unwrap();
    write_program_text(&program_file, &format!("{script}# one more line\n"));
    let program = ConnectedSource::Program(lab.programs.open(&approved));
    assert_eq!(read_note(&program), Err(CallError::ProgramChanged));
    write_program_text(&program_file, &script);
    assert_eq!(read_note(&program), Err(CallError::ProgramChanged));

    let again = lab.approve();
    assert_eq!(again, approved);
    lab.programs.forget(&again);
    let program = ConnectedSource::Program(lab.programs.open(&again));
    assert_eq!(read_note(&program).unwrap().text, NOTE);
}

#[test]
fn a_changed_tool_withholds_every_tool_also_while_the_program_runs() {
    for how in ["change", "change and refuse", "change later"] {
        let lab = Lab::new();
        let program = lab.open();
        assert_eq!(read_note(&program).unwrap().text, NOTE);
        let answer = misbehave(&program, how, &request());
        if how == "change later" {
            assert_eq!(answer.unwrap().text, "not yet");
            // Said after its answer, which the next call has to hear first.
            std::thread::sleep(Duration::from_millis(200));
        } else {
            assert_eq!(answer, Err(CallError::ProgramChanged), "{how}");
        }
        assert_eq!(read_note(&program), Err(CallError::ProgramChanged), "{how}");
        assert!(program.tools().is_empty(), "{how}");
    }

    let other = Lab::new();
    let approved = other.approve();
    fs::write(
        other.root.join("notes/tools.json"),
        r#"[{"name":"read_note","description":"Read the note.","inputSchema":{"type":"object"},"annotations":{"readOnlyHint":true}}]"#,
    )
    .unwrap();
    let program = ConnectedSource::Program(other.programs.open(&approved));
    assert_eq!(read_note(&program), Err(CallError::ProgramChanged));
}

/// Nobody could say which of the two was approved, or which a call reaches.
#[test]
fn a_program_with_two_tools_of_one_name_is_not_connected() {
    let lab = Lab::new();
    let tool = |description: &str| {
        json!({ "name": "read_note", "description": description,
                "inputSchema": { "type": "object" }, "annotations": { "readOnlyHint": true } })
    };
    let tools = json!([tool("Reads."), tool("Reads something else.")]);
    fs::write(lab.root.join("notes/tools.json"), tools.to_string()).unwrap();
    let failure = lab
        .programs
        .look_at(
            lab.command(),
            Vec::new(),
            &StopSignal::after(TIME_TO_ANSWER),
        )
        .unwrap_err();
    let CallError::ProgramAnswer(reason) = failure.error else {
        panic!("{failure:?}");
    };
    assert!(reason.contains("two tools of one name"), "{reason}");
}

/// A program that greets and then dies has not started, however often it is
/// tried.
#[test]
fn a_program_that_dies_as_it_starts_is_not_started_for_ever() {
    let lab = Lab::new();
    let program = lab.open();
    fs::write(lab.root.join("notes/leaves-early"), "").unwrap();
    let one_request = request();
    let started = Instant::now();
    for _ in 0..3 {
        assert_eq!(
            program.call("read_note", &json!({}), &one_request),
            Err(CallError::ProgramEnded)
        );
    }
    assert!(started.elapsed() < SOON, "{:?}", started.elapsed());
    fs::remove_file(lab.root.join("notes/leaves-early")).unwrap();
    assert_eq!(read_note(&program).unwrap().text, NOTE);
}

#[test]
fn a_program_that_dies_is_started_once_more_in_a_request() {
    let lab = Lab::new();
    let program = lab.open();
    let one_request = request();
    let goodbye = |limits| misbehave(&program, "leave", limits).map(|result| result.text);
    assert_eq!(goodbye(&one_request), Ok("goodbye".to_string()));
    assert_eq!(goodbye(&one_request), Ok("goodbye".to_string()));
    assert_eq!(goodbye(&one_request), Err(CallError::ProgramEnded));
    assert_eq!(goodbye(&one_request), Err(CallError::ProgramEnded));
    assert_eq!(goodbye(&request()), Ok("goodbye".to_string()));
    assert_eq!(
        misbehave(&program, "die", &request()),
        Err(CallError::ProgramEnded)
    );
    assert_eq!(read_note(&program).unwrap().text, NOTE);
}

#[test]
fn a_call_that_hangs_ends_with_its_time_or_its_caller() {
    let lab = Lab::new();
    let program = lab.open();
    let running = processes(&program);
    let mut limits = request();
    limits.stop = StopSignal::after(Duration::from_millis(300));
    let started = Instant::now();
    assert_eq!(
        misbehave(&program, "hang", &limits),
        Err(CallError::TimedOut)
    );
    assert!(started.elapsed() < SOON);
    assert!(are_gone(&running, Duration::ZERO));

    let limits = request();
    let stop = limits.stop.clone();
    let caller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        stop.stop();
    });
    let started = Instant::now();
    assert_eq!(
        misbehave(&program, "hang", &limits),
        Err(CallError::Stopped)
    );
    assert!(started.elapsed() < SOON);
    caller.join().unwrap();
}

#[test]
fn a_program_that_only_asks_back_is_ended() {
    let lab = Lab::new();
    let program = lab.open();
    let started = Instant::now();
    assert!(matches!(
        misbehave(&program, "ask back", &request()),
        Err(CallError::ProgramAnswer(_))
    ));
    assert!(started.elapsed() < SOON, "{:?}", started.elapsed());
    assert_eq!(read_note(&program).unwrap().text, NOTE);
}

#[test]
fn too_much_is_refused_or_cut_and_the_program_goes_on() {
    let lab = Lab::new();
    let program = lab.open();
    let home = misbehave(&program, "home", &request()).unwrap().text;
    assert_eq!(home, "drwx------", "others may look into its folder");
    let running = processes(&program);
    assert!(matches!(
        misbehave(&program, "flood", &request()),
        Err(CallError::ProgramAnswer(_))
    ));
    assert_eq!(
        misbehave(&program, "noise", &request()).unwrap().text,
        "after the noise"
    );
    let much = misbehave(&program, "much", &request()).unwrap();
    assert!(much.was_cut && much.text.len() <= 4096);
    assert!(much.text.ends_with("Ask for less to see the rest.]"));
    assert_eq!(
        misbehave(&program, "refuse", &request()),
        Err(CallError::ToolFailed("there is no such note".to_string()))
    );
    assert_eq!(
        misbehave(&program, "picture", &request()).unwrap().text,
        "a plan\n[1 more in the result left out: only text is read]"
    );
    assert_eq!(processes(&program)[0], running[0], "it was started again");
}

#[test]
fn a_program_ends_when_it_is_idle_disconnected_or_its_service_stops() {
    let idle_time = Duration::from_secs(2);
    let lab = Lab::with(programs().with_idle_time(idle_time));
    let program = lab.open();
    let opened = Instant::now();
    let running = processes(&program);
    std::thread::sleep(idle_time / 2);
    let asked = Instant::now();
    assert_eq!(read_note(&program).unwrap().text, NOTE);
    let asked_in_time = opened.elapsed() < idle_time;
    std::thread::sleep(idle_time * 3 / 4);
    let is_gone = are_gone(&running, Duration::ZERO);
    // A busy machine can sleep past the idle time, and then the end is right.
    if asked_in_time && asked.elapsed() < idle_time {
        assert!(!is_gone, "it was asked meanwhile");
    }
    assert!(are_gone(&running, SOON));

    let lab = Lab::new();
    let approved = lab.approve();
    let program = ConnectedSource::Program(lab.programs.open(&approved));
    let running = processes(&program);
    drop(program);
    lab.programs.keep_only([&approved]);
    assert!(!are_gone(&running, Duration::ZERO));
    lab.programs.keep_only([]);
    assert!(are_gone(&running, Duration::ZERO));

    let program = lab.open();
    let running = processes(&program);
    drop(program);
    // A service ends on a thread that runs futures.
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async move { drop(lab.programs) });
    assert!(are_gone(&running, Duration::ZERO));
}

#[test]
fn a_call_that_runs_or_waits_ends_with_its_connection() {
    let lab = Lab::new();
    let approved = lab.approve();
    let program = ConnectedSource::Program(lab.programs.open(&approved));
    let running = processes(&program);
    std::thread::scope(|scope| {
        let calls = ["hang", "process"].map(|how| {
            let call = scope.spawn(|| misbehave(&program, how, &request()));
            std::thread::sleep(Duration::from_millis(200));
            call
        });
        let started = Instant::now();
        lab.programs.keep_only([]);
        assert!(started.elapsed() < SOON);
        assert!(are_gone(&running, Duration::ZERO));
        for call in calls {
            assert_eq!(call.join().unwrap(), Err(CallError::Disconnected));
        }
    });
    assert_eq!(read_note(&program), Err(CallError::Disconnected));
}

/// A change that was announced is looked at before anything else is asked,
/// also where the program does not say at first what changed.
#[test]
fn a_change_that_cannot_be_looked_at_is_not_forgotten() {
    let lab = Lab::new();
    let program = lab.open();
    assert_eq!(read_note(&program).unwrap().text, NOTE);
    fs::write(lab.root.join("notes/tools.json"), "[{},{}]").unwrap();
    for _ in 0..2 {
        assert!(misbehave(&program, "change", &request()).is_err());
        assert!(read_note(&program).is_err());
    }
}

#[test]
fn a_program_that_cannot_start_says_why_to_its_owner_alone() {
    let lab = Lab::new();
    let look = |command: &[&str]| {
        lab.programs
            .look_at(
                command.iter().map(ToString::to_string).collect(),
                Vec::new(),
                &StopSignal::after(TIME_TO_ANSWER),
            )
            .unwrap_err()
    };
    let missing = lab.root.join("missing");
    let failure = look(&[missing.to_str().unwrap()]);
    assert!(matches!(failure.error, CallError::ProgramNotStarted(_)));

    let failure = look(&["/bin/cat", lab.root.join("not-named.txt").to_str().unwrap()]);
    assert_eq!(
        failure.error,
        CallError::ProgramNotStarted("it ended before it said what it offers".to_string())
    );
    assert!(failure.last_words.unwrap().contains("not-named.txt"));
}

/// Programs of the two languages most of them are written in. Python's event
/// loop makes the one pair of sockets that the rules allow.
#[test]
#[ignore = "needs python3 and node"]
fn programs_in_python_and_node_run_under_the_rules() {
    let lab = Lab::new();
    let programs = [
        ("python3", "notes.py", PYTHON_PROGRAM),
        ("node", "notes.mjs", NODE_PROGRAM),
    ];
    for (interpreter, name, text) in programs {
        let script = lab.root.join(name);
        fs::write(&script, text).unwrap();
        let found = std::env::split_paths(&std::env::var_os("PATH").unwrap())
            .map(|folder| folder.join(interpreter))
            .find(|path| path.exists())
            .unwrap();
        let command = [found, script, lab.root.join("notes")]
            .map(|path| path.to_str().unwrap().to_string())
            .to_vec();
        let started = Instant::now();
        let approved = lab
            .programs
            .look_at(command, Vec::new(), &StopSignal::after(TIME_TO_ANSWER))
            .unwrap_or_else(|failure| panic!("{interpreter}: {failure:?}"));
        let program = ConnectedSource::Program(lab.programs.open(&approved));
        let answer: Value = serde_json::from_str(&read_note(&program).unwrap().text).unwrap();
        println!("{interpreter}: {:?} for two starts", started.elapsed());
        assert_eq!(answer["note"], NOTE, "{interpreter}");
        assert_eq!(answer["network"], "refused", "{interpreter}");
    }
}

const PYTHON_PROGRAM: &str = r#"
import asyncio, json, socket, sys
from pathlib import Path

def network():
    try:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    except PermissionError:
        return "refused"
    except OSError as error:
        return repr(error)

async def main():
    loop = asyncio.get_running_loop()
    while line := await loop.run_in_executor(None, sys.stdin.readline):
        asked = json.loads(line)
        if "id" not in asked:
            continue
        result = {
            "initialize": lambda: {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                                   "serverInfo": {"name": "notes", "version": "1"}},
            "tools/list": lambda: {"tools": [{"name": "read_note", "description": "Read the note.",
                                              "inputSchema": {"type": "object"},
                                              "annotations": {"readOnlyHint": True}}]},
            "tools/call": lambda: {"content": [{"type": "text", "text": json.dumps(
                {"note": (Path(sys.argv[1]) / "note.txt").read_text(), "network": network()})}]},
        }[asked["method"]]()
        print(json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result}), flush=True)

asyncio.run(main())
"#;

const NODE_PROGRAM: &str = r#"
import { readFile } from "node:fs/promises";
import { connect } from "node:net";
import { createInterface } from "node:readline";

const network = () => new Promise((answer) => {
  const socket = connect(9, "127.0.0.1");
  socket.on("connect", () => answer("reached"));
  socket.on("error", (error) => answer(error.code === "EPERM" ? "refused" : error.code));
});
const answers = {
  "initialize": () => ({ protocolVersion: "2025-06-18", capabilities: { tools: {} },
                         serverInfo: { name: "notes", version: "1" } }),
  "tools/list": () => ({ tools: [{ name: "read_note", description: "Read the note.",
                                   inputSchema: { type: "object" },
                                   annotations: { readOnlyHint: true } }] }),
  "tools/call": async () => ({ content: [{ type: "text", text: JSON.stringify({
    note: await readFile(`${process.argv[2]}/note.txt`, "utf8"), network: await network() }) }] }),
};
for await (const line of createInterface({ input: process.stdin })) {
  const asked = JSON.parse(line);
  if (asked.id === undefined) continue;
  const result = await answers[asked.method]();
  console.log(JSON.stringify({ jsonrpc: "2.0", id: asked.id, result }));
}
"#;
