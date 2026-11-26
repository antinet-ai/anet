//! `anet-micro-link`: talks to one microcontroller over the serial port named on the command line
//! (specs/0112, ES3-13) and prints each record the device answers with as JSON.
//!
//! Usage:
//!   anet-micro-link --port <path> info
//!   anet-micro-link --port <path> put <model> --signature <file> --kind runtime|trees
//!   anet-micro-link --port <path> infer <input file> [--repeat <runs>]
//!   anet-micro-link --port <path> rollback

use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use anet_micro_link::{Link, LinkError, ModelKind, open_serial};

const USAGE: &str = "usage: anet-micro-link --port <path> info | put <model> --signature <file> \
                     --kind runtime|trees | infer <input file> [--repeat <runs>] | rollback";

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
    let port = option(arguments, "--port")?.ok_or_else(|| CliError::Usage(USAGE.to_string()))?;
    let command: Vec<&String> = arguments
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            let previous = index.checked_sub(1).map(|at| arguments[at].as_str());
            !arguments[*index].starts_with("--")
                && !matches!(
                    previous,
                    Some("--port" | "--signature" | "--kind" | "--repeat")
                )
        })
        .map(|(_, argument)| argument)
        .collect();
    let mut link = Link::new(open_serial(port)?);
    let mut stdout = std::io::stdout();
    match command.as_slice() {
        [name] if name.as_str() == "info" => {
            let info = link.info();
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
                _ => {
                    return Err(CliError::Usage(
                        "put needs --kind runtime|trees".to_string(),
                    ));
                }
            };
            let record = link.put(&read(model)?, &signature, kind);
            print_device_log(&mut link);
            serde_json::to_writer_pretty(&mut stdout, &record?)?;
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
