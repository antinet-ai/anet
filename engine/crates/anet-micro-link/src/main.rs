//! `anet-micro-link`: talks to one microcontroller over the serial port named on the command line
//! (specs/0112, ES3-13, and specs/0113, ES3C-12) and prints each record the device answers with
//! as JSON.
//!
//! Usage:
//!   anet-micro-link info
//!   anet-micro-link put <model> --signature <file> --kind runtime|trees|chat
//!   anet-micro-link infer <input file> [--repeat <runs>]
//!   anet-micro-link rollback
//!   anet-micro-link chat [--records] [--log <file>] [--json]
//!
//! Every command talks to the one ESP32-S3 board plugged in over USB; `--port <path>` names the
//! port when none or several are found.
//!
//! `chat` starts a new conversation and sends each line read from standard input as a message,
//! and the reply prints as it streams. Each reply's record (specs/0113, ES3C-6) is kept apart from
//! the conversation: the line `/record` prints the last one, `--records` prints each after its
//! reply, and `--log <file>` appends each to the file as one JSON line, without the message or the
//! reply. A line `/reset` starts a new conversation. With `--json`, each reply prints once, as one
//! JSON line holding the message, the reply and its record. Pressing Enter at a terminal while a
//! reply streams stops it.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc;

use anet_micro_link::{ChatRecord, Link, LinkError, ModelKind, find_board, open_serial};

const USAGE: &str = "usage: anet-micro-link [--port <path>] info | put <model> --signature <file> \
                     --kind runtime|trees|chat | infer <input file> [--repeat <runs>] | rollback \
                     | chat [--records] [--log <file>] [--json]";
const RESET_LINE: &str = "/reset";
const RECORD_LINE: &str = "/record";

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("{0}")]
    Usage(String),
    #[error("{path} could not be read: {source}")]
    Read {
        path: String,
        source: std::io::Error,
    },
    #[error(transparent)]
    Link(#[from] LinkError),
    #[error("the record could not be printed: {0}")]
    Print(#[from] serde_json::Error),
    #[error("standard output could not be written: {0}")]
    Write(std::io::Error),
}

fn read(path: &str) -> Result<Vec<u8>, CliError> {
    std::fs::read(Path::new(path)).map_err(|source| CliError::Read {
        path: path.to_string(),
        source,
    })
}

fn option<'a>(arguments: &'a [String], flag: &str) -> Result<Option<&'a str>, CliError> {
    match arguments.iter().position(|argument| argument == flag) {
        None => Ok(None),
        Some(index) => arguments
            .get(index + 1)
            .map(|value| Some(value.as_str()))
            .ok_or_else(|| CliError::Usage(format!("{flag} needs a value"))),
    }
}

fn print_device_log<T: std::io::Read + std::io::Write>(link: &mut Link<T>) {
    let log = link.take_device_log();
    if !log.is_empty() {
        eprint!("device: {}", String::from_utf8_lossy(&log));
    }
}

fn run(arguments: &[String]) -> Result<(), CliError> {
    let command: Vec<&String> = arguments
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            let previous = index.checked_sub(1).map(|at| arguments[at].as_str());
            !arguments[*index].starts_with("--")
                && !matches!(
                    previous,
                    Some("--port" | "--signature" | "--kind" | "--repeat" | "--log")
                )
        })
        .map(|(_, argument)| argument)
        .collect();
    if command.is_empty() {
        return Err(CliError::Usage(USAGE.to_string()));
    }
    let port = match option(arguments, "--port")? {
        Some(port) => port.to_string(),
        None => find_board()?,
    };
    let mut link = Link::new(open_serial(&port)?);
    let mut stdout = std::io::stdout();
    match command.as_slice() {
        [name] if name.as_str() == "info" => {
            let info = link.device_info();
            print_device_log(&mut link);
            serde_json::to_writer_pretty(&mut stdout, &info?)?;
        }
        [name, model] if name.as_str() == "put" => {
            let signature_path = option(arguments, "--signature")?
                .ok_or_else(|| CliError::Usage("put needs --signature".to_string()))?;
            let signature: [u8; 64] = read(signature_path)?
                .try_into()
                .map_err(|_| CliError::Usage(format!("{signature_path} does not hold 64 bytes")))?;
            let kind = match option(arguments, "--kind")? {
                Some("runtime") => ModelKind::Runtime,
                Some("trees") => ModelKind::Trees,
                Some("chat") => ModelKind::Chat,
                _ => {
                    return Err(CliError::Usage(
                        "put needs --kind runtime|trees|chat".to_string(),
                    ));
                }
            };
            let model = read(model)?;
            if kind == ModelKind::Chat {
                let record = link.put_chat(&model, &signature);
                print_device_log(&mut link);
                serde_json::to_writer_pretty(&mut stdout, &record?)?;
            } else {
                let record = link.put(&model, &signature, kind);
                print_device_log(&mut link);
                serde_json::to_writer_pretty(&mut stdout, &record?)?;
            }
        }
        [name, input] if name.as_str() == "infer" => {
            let input = read(input)?;
            let runs: usize = match option(arguments, "--repeat")? {
                None => 1,
                Some(value) => value.parse().ok().filter(|runs| *runs > 0).ok_or_else(|| {
                    CliError::Usage("--repeat needs a positive whole number".into())
                })?,
            };
            let mut times = Vec::with_capacity(runs);
            let mut last = None;
            for _ in 0..runs {
                let answer = link.infer(&input);
                print_device_log(&mut link);
                let answer = answer?;
                times.push(answer.microseconds);
                last = Some(answer);
            }
            times.sort_unstable();
            let summary = serde_json::json!({
                "answer": last,
                "runs": runs,
                "median_microseconds": times[times.len() / 2],
                "worst_microseconds": times[times.len() - 1],
            });
            serde_json::to_writer_pretty(&mut stdout, &summary)?;
        }
        [name] if name.as_str() == "chat" => {
            let flag = |name: &str| arguments.iter().any(|argument| argument == name);
            let options = ChatOptions {
                json: flag("--json"),
                records: flag("--records"),
                log: option(arguments, "--log")?.map(PathBuf::from),
            };
            return chat(&mut link, &options);
        }
        [name] if name.as_str() == "rollback" => {
            let record = link.rollback();
            print_device_log(&mut link);
            serde_json::to_writer_pretty(&mut stdout, &record?)?;
        }
        _ => return Err(CliError::Usage(USAGE.to_string())),
    }
    writeln!(stdout).map_err(|source| CliError::Read {
        path: "standard output".to_string(),
        source,
    })?;
    Ok(())
}

/// Standard input's lines, read on their own thread so a line typed while a reply streams can
/// stop it.
fn input_lines() -> mpsc::Receiver<String> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    receiver
}

struct ChatOptions {
    json: bool,
    records: bool,
    log: Option<PathBuf>,
}

/// Appends a reply's record to the log file as one JSON line; the message and the reply stay out
/// of it.
fn log_record(path: &Path, record: &ChatRecord) -> Result<(), CliError> {
    let failed = |source: std::io::Error| CliError::Read {
        path: path.display().to_string(),
        source,
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(failed)?;
    let mut line = serde_json::to_vec(record)?;
    line.push(b'\n');
    file.write_all(&line).map_err(failed)
}

fn new_conversation<T: std::io::Read + std::io::Write>(link: &mut Link<T>) -> Result<(), CliError> {
    let used = link.chat_reset();
    print_device_log(link);
    used?;
    eprintln!("(new conversation)");
    Ok(())
}

fn chat<T: std::io::Read + std::io::Write>(
    link: &mut Link<T>,
    options: &ChatOptions,
) -> Result<(), CliError> {
    let at_terminal = std::io::stdin().is_terminal();
    let lines = input_lines();
    let mut stdout = std::io::stdout();
    let written = |result: std::io::Result<()>| result.map_err(CliError::Write);
    let mut last_record: Option<ChatRecord> = None;
    // Each chat starts a new conversation, so it never continues one an earlier session left.
    new_conversation(link)?;
    loop {
        if at_terminal && !options.json {
            eprint!("> ");
        }
        let Ok(line) = lines.recv() else {
            return Ok(());
        };
        if line.is_empty() {
            continue;
        }
        if line == RESET_LINE {
            new_conversation(link)?;
            continue;
        }
        if line == RECORD_LINE {
            match &last_record {
                Some(record) => {
                    serde_json::to_writer_pretty(&mut stdout, record)?;
                    written(writeln!(stdout))?;
                }
                None => eprintln!("(no reply yet)"),
            }
            continue;
        }
        let mut reply = Vec::new();
        let mut display_error = None;
        let record = link.chat(
            line.as_bytes(),
            |_| {},
            |text| {
                reply.extend_from_slice(text);
                if !options.json
                    && display_error.is_none()
                    && let Err(error) = stdout.write_all(text).and_then(|()| stdout.flush())
                {
                    display_error = Some(error);
                }
            },
            || at_terminal && lines.try_recv().is_ok(),
        );
        print_device_log(link);
        let record = record?;
        if let Some(error) = display_error {
            return Err(CliError::Write(error));
        }
        if let Some(path) = &options.log {
            log_record(path, &record)?;
        }
        if options.json {
            // One flat line, with the same fields as anet-chat-host prints for the host build.
            let mut line_record = serde_json::to_value(&record)?;
            let fields = line_record
                .as_object_mut()
                .ok_or_else(|| CliError::Usage("a chat record is not a JSON object".into()))?;
            fields.insert("prompt".into(), line.clone().into());
            fields.insert(
                "reply".into(),
                String::from_utf8_lossy(&reply).into_owned().into(),
            );
            fields.insert(
                "reply_hex".into(),
                reply
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
                    .into(),
            );
            serde_json::to_writer(&mut stdout, &line_record)?;
            written(writeln!(stdout))?;
        } else {
            written(writeln!(stdout))?;
            if record.end == anet_micro_link::ReplyEnd::StopRequest {
                eprintln!("(stopped)");
            }
            if options.records {
                serde_json::to_writer(&mut stdout, &record)?;
                written(writeln!(stdout))?;
            }
        }
        written(stdout.flush())?;
        last_record = Some(record);
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-micro-link: {error}");
            ExitCode::FAILURE
        }
    }
}
