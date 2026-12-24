//! Compiled by the tests of this folder and put where the agent would be. It
//! keeps what it was given in the folder `STAND_IN_KEEPS` names, asks the
//! bridge once, and does what `STAND_IN_TASK` says.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const PAUSE: Duration = Duration::from_millis(20);
const CTRL_C: u32 = 0;
/// The console this program shares with the command that started it.
const THIS_CONSOLE: u32 = 0;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetConsoleCtrlHandler(
        handler: Option<unsafe extern "system" fn(u32) -> i32>,
        add: i32,
    ) -> i32;
    fn GenerateConsoleCtrlEvent(event: u32, group: u32) -> i32;
}

unsafe extern "system" fn note_the_interrupt(_event: u32) -> i32 {
    INTERRUPTED.store(true, Ordering::SeqCst);
    1
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments == ["--version"] {
        println!("9.9.9 (stand-in)");
        return;
    }
    let keep = PathBuf::from(std::env::var_os("STAND_IN_KEEPS").unwrap());
    write(&keep, "arguments", &arguments.join("\n"));
    let folder = std::env::current_dir().unwrap();
    write(&keep, "working-folder", folder.to_str().unwrap());
    let task = std::env::var("STAND_IN_TASK").unwrap();
    match task.as_str() {
        "ask" => {
            let request = Request::given(&keep, &arguments);
            let right = request.status(&request.key);
            let wrong = request.status("wrong");
            write(&keep, "statuses", &format!("{right} {wrong}"));
            std::process::exit(7);
        }
        "wait" => {
            write(&keep, "ready", "");
            loop {
                std::thread::sleep(PAUSE);
            }
        }
        "interrupt" => {
            // SAFETY: the handler is a function of this program, which lives
            // as long as the process.
            let raised = unsafe {
                SetConsoleCtrlHandler(Some(note_the_interrupt), 1) != 0
                    && GenerateConsoleCtrlEvent(CTRL_C, THIS_CONSOLE) != 0
            };
            assert!(raised, "{}", std::io::Error::last_os_error());
            while !INTERRUPTED.load(Ordering::SeqCst) {
                std::thread::sleep(PAUSE);
            }
            std::thread::sleep(PAUSE * 25);
            write(&keep, "went-on", "");
            std::process::exit(9);
        }
        other => panic!("no such task: {other}"),
    }
}

fn write(folder: &Path, name: &str, contents: &str) {
    std::fs::write(folder.join(name), contents).unwrap();
}

struct Request {
    address: String,
    path: &'static str,
    key: String,
    body: String,
}

impl Request {
    /// As Claude Code is told, in a file, or as Codex is, in its arguments.
    fn given(keep: &Path, arguments: &[String]) -> Self {
        let model = std::env::var("STAND_IN_MODEL").unwrap();
        if arguments[0] == "--settings" {
            let settings = std::fs::read_to_string(&arguments[1]).unwrap();
            write(keep, "settings", &settings);
            return Self {
                address: setting(&settings, "ANTHROPIC_BASE_URL"),
                path: "/v1/messages",
                key: setting(&settings, "ANTHROPIC_AUTH_TOKEN"),
                body: format!(
                    r#"{{"model":"{model}","max_tokens":8,"messages":[{{"role":"user","content":"Hello"}}]}}"#
                ),
            };
        }
        let key = std::env::var("ANET_CODE_KEY").unwrap();
        write(keep, "key", &key);
        let address = arguments
            .iter()
            .find_map(|argument| argument.strip_prefix("model_providers.anet_code.base_url="))
            .unwrap();
        Self {
            address: address
                .trim_matches('"')
                .trim_end_matches("/v1")
                .to_string(),
            path: "/v1/responses",
            key,
            body: format!(r#"{{"model":"{model}","max_output_tokens":16,"input":"Hello"}}"#),
        }
    }

    fn status(&self, key: &str) -> String {
        let host = self.address.strip_prefix("http://").unwrap();
        let mut connection = std::net::TcpStream::connect(host).unwrap();
        write!(
            connection,
            "POST {} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.path,
            self.body.len(),
            self.body
        )
        .unwrap();
        let mut answer = String::new();
        connection.read_to_string(&mut answer).unwrap();
        answer.split(' ').nth(1).unwrap().to_string()
    }
}

fn setting(settings: &str, name: &str) -> String {
    let start = format!("\"{name}\": \"");
    let (_, rest) = settings.split_once(&start).unwrap();
    rest.split('"').next().unwrap().to_string()
}
